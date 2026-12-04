/* Token sampling.
 *
 * The filter chain runs in a fixed order: temperature, then top-k, then min-p
 * and top-n-sigma, then top-p.  Order is a real choice rather than a detail --
 * min-p thresholds against the most likely token, so running it after top-k
 * means the threshold is computed from whatever top-k left, which is what
 * callers expect from the name.
 *
 * Top-n-sigma (Tang et al., arXiv 2411.07641) keeps the tokens whose logit is
 * within n standard deviations of the largest: most of a vocabulary's logits
 * are roughly Gaussian noise, and the tokens worth sampling stand clear of it.
 * Unlike min-p and top-p it keeps the same set at every temperature, because
 * temperature scales the gap to the mode and the spread alike.  The spread is
 * of the whole vocabulary, so it is taken before top-k narrows anything; after
 * that it is a threshold against the mode exactly as min-p is, and the two
 * share one pass -- whichever is stricter decides.
 *
 * The full vocabulary is 248320 entries and sorting it costs more than a decode
 * step can spare, so nothing is sorted until the distribution has been pruned.
 * min-p prunes hardest and is cheap, so it runs as a threshold pass over the
 * raw probabilities first, and only the survivors -- usually a few dozen -- are
 * ever ordered.  With every filter disabled, no sort happens at all: the
 * cumulative walk over the unsorted distribution samples the same law. */

#include "qwasar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* xoshiro-style splitmix64; small, seedable, and good enough for sampling. */
static uint64_t qw_rng_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float qw_rng_float(uint64_t *state) {
    /* 24 bits of mantissa is plenty and keeps the result strictly below 1. */
    return (float)(qw_rng_next(state) >> 40) / 16777216.0f;
}

typedef struct { int32_t id; float p; } qw_cand;

static int qw_cand_desc(const void *a, const void *b) {
    float x = ((const qw_cand *)a)->p, y = ((const qw_cand *)b)->p;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* The filter chain, factored out because the sampled verify needs the same
 * pruned candidate set three ways: to sample from, to read one token's
 * probability out of, and to sample from with a token removed.  Fills `*out`
 * with candidates carrying unnormalised weights, ordered descending, and
 * returns how many survived -- or -1 when the scratch allocation failed, in
 * which case callers fall back to argmax exactly as qwasar_sample always has. */
/* The k largest logits, ids in `top` ordered by logit descending (ties to
 * the lower id): a size-k min-heap over one pass, so the vocabulary is never
 * sorted.  Returns k (n if smaller). */
static void qw_heap_down(int32_t *h, int32_t k, int32_t i, const float *l) {
    for (;;) {
        int32_t c = 2 * i + 1;
        if (c >= k) return;
        /* The heap's root is the weakest kept: smallest logit, highest id. */
        if (c + 1 < k && (l[h[c + 1]] < l[h[c]] || (l[h[c + 1]] == l[h[c]] && h[c + 1] > h[c]))) c++;
        if (l[h[i]] < l[h[c]] || (l[h[i]] == l[h[c]] && h[i] > h[c])) return;
        const int32_t t = h[i]; h[i] = h[c]; h[c] = t;
        i = c;
    }
}

static int qw_by_logit_desc(const void *a, const void *b, void *ctx) {
    const float *l = ctx;
    const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return l[x] > l[y] ? -1 : l[x] < l[y] ? 1 : (x < y ? -1 : x > y);
}

/* qsort_r's comparator takes the context first on this platform. */
static int qw_by_logit_desc_r(void *ctx, const void *a, const void *b) {
    return qw_by_logit_desc(a, b, ctx);
}

static int32_t qw_top_k(const float *logits, int32_t n, int32_t k, int32_t *top) {
    if (k > n) k = n;
    for (int32_t i = 0; i < k; i++) top[i] = i;
    for (int32_t i = k / 2 - 1; i >= 0; i--) qw_heap_down(top, k, i, logits);
    for (int32_t i = k; i < n; i++) {
        if (logits[i] > logits[top[0]]) { top[0] = i; qw_heap_down(top, k, 0, logits); }
    }
    qsort_r(top, (size_t)k, sizeof *top, (void *)logits, qw_by_logit_desc_r);
    return k;
}

/* Logits at or below this are masked rather than scored -- the tool-call
 * constraint in qwasar_sessions.c writes -1e30 -- and stay out of the spread.
 * A comparison, not isinf: the build is -ffast-math. */
#define QW_LOGIT_MASKED (-1e29f)

/* The unnormalised weight exp((l - max) / T) a candidate must reach: min-p's
 * threshold, or top-n-sigma's l >= max - n*sigma in the same terms, whichever
 * is higher.  0 when neither is on. */
static float qw_keep_threshold(const float *logits, int32_t n, const qwasar_sampling *sp,
                               float inv_t) {
    float keep = sp->min_p > 0.0f ? sp->min_p : 0.0f;
    if (sp->top_n_sigma > 0.0f) {
        double sum = 0.0, sq = 0.0;
        int32_t live = 0;
        for (int32_t i = 0; i < n; i++) {
            if (logits[i] <= QW_LOGIT_MASKED) continue;
            sum += logits[i];
            sq += (double)logits[i] * logits[i];
            live++;
        }
        if (live > 1) {
            const double mean = sum / live, var = sq / live - mean * mean;
            const double sigma = var > 0.0 ? sqrt(var) : 0.0;
            const float w = (float)exp(-(double)sp->top_n_sigma * sigma * inv_t);
            if (w > keep) keep = w;
        }
    }
    return keep;
}

static int32_t qw_filter(const float *logits, int32_t n, const qwasar_sampling *sp,
                         float max_logit, qw_cand **out) {
    const float inv_t = 1.0f / sp->temperature;
    const float keep = qw_keep_threshold(logits, n, sp, inv_t);
    /* With top_k -- the model's own defaults set 20 -- only the k largest
     * logits can survive, and min_p and top_p only ever keep a prefix of
     * that ranking, so the vocabulary is never weighted or sorted whole:
     * one pass with a k-heap, then the k.  Sorting all 248K candidates, as
     * below, was ~15 ms of every sampled token. */
    if (sp->top_k > 0 && sp->top_k < n) {
        int32_t *top = malloc((size_t)sp->top_k * sizeof *top);
        qw_cand *cand = malloc((size_t)sp->top_k * sizeof *cand);
        *out = cand;
        if (!top || !cand) { free(top); return -1; }
        const int32_t k = qw_top_k(logits, n, sp->top_k, top);
        int32_t m = 0;
        for (int32_t i = 0; i < k; i++) {
            const float w = (float)exp((double)(logits[top[i]] - max_logit) * inv_t);
            if (w < keep) break;                  /* the rest weigh less still */
            cand[m].id = top[i];
            cand[m].p = w;
            m++;
        }
        free(top);
        if (sp->top_p > 0.0f && sp->top_p < 1.0f && m > 0) {
            double total = 0.0;
            for (int32_t i = 0; i < m; i++) total += cand[i].p;
            double want = total * (double)sp->top_p, acc = 0.0;
            int32_t cut = m;
            for (int32_t i = 0; i < m; i++) {
                acc += cand[i].p;
                if (acc >= want) { cut = i + 1; break; }
            }
            m = cut;
        }
        return m;
    }
    /* Prune before ordering.  exp(x - max) is 1 at the mode, so a candidate is
     * kept when its unnormalised weight clears min_p; that is the same test as
     * against the normalised max probability, without needing the sum yet. */
    qw_cand *cand = malloc((size_t)n * sizeof *cand);
    *out = cand;
    if (!cand) return -1;

    int32_t m = 0;
    for (int32_t i = 0; i < n; i++) {
        float w = (float)exp((double)(logits[i] - max_logit) * inv_t);
        if (w < keep) continue;
        cand[m].id = i;
        cand[m].p = w;
        m++;
    }
    if (m == 0) return 0;

    qsort(cand, (size_t)m, sizeof *cand, qw_cand_desc);

    if (sp->top_k > 0 && sp->top_k < m) m = sp->top_k;

    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        /* Recompute the mass over what survived top-k, so top_p is a fraction
         * of the candidates actually in play. */
        double total = 0.0;
        for (int32_t i = 0; i < m; i++) total += cand[i].p;
        double want = total * (double)sp->top_p, acc = 0.0;
        int32_t cut = m;
        for (int32_t i = 0; i < m; i++) {
            acc += cand[i].p;
            if (acc >= want) { cut = i + 1; break; }
        }
        m = cut;
    }
    return m;
}

void qwasar_sampling_defaults(qwasar_sampling *sp) {
    /* Matches the model's own generation_config. */
    sp->temperature = 1.0f;
    sp->top_k = 20;
    sp->top_p = 0.95f;
    sp->min_p = 0.0f;
    sp->top_n_sigma = 0.0f;
    sp->thinking_budget = 0;
    sp->presence_penalty = -1.0f;   /* resolved against the model by the caller */
    sp->seed = 0;
}

bool qwasar_presence_init(qwasar_presence *p, int32_t vocab, float penalty) {
    memset(p, 0, sizeof *p);
    p->penalty = penalty > 0.0f ? penalty : 0.0f;
    p->vocab = vocab;
    if (p->penalty == 0.0f) return true;
    p->seen = calloc((size_t)vocab, 1);
    p->ids = malloc((size_t)vocab * sizeof *p->ids);
    if (!p->seen || !p->ids) { qwasar_presence_free(p); return false; }
    return true;
}

void qwasar_presence_add(qwasar_presence *p, int32_t token) {
    if (!p->seen || token < 0 || token >= p->vocab || p->seen[token]) return;
    p->seen[token] = 1;
    p->ids[p->n++] = token;
}

/* Only the distinct tokens seen are touched, so a reply costs as many
 * subtractions as it has distinct tokens -- a few hundred -- not a pass over
 * the vocabulary. */
void qwasar_presence_apply(const qwasar_presence *p, float *logits) {
    for (int32_t i = 0; i < p->n; i++) logits[p->ids[i]] -= p->penalty;
}

void qwasar_presence_free(qwasar_presence *p) {
    free(p->seen);
    free(p->ids);
    p->seen = NULL;
    p->ids = NULL;
    p->n = 0;
}

/* The repetition lock -- see qwasar.h.  A model that cannot resolve a prompt
 * sometimes locks onto a cycle, drawing from a small fixed vocabulary -- "OK.
 * Go. Writing." round and round -- instead of answering.  What separates a
 * lock from legitimate repetition is persistence, and that is what this
 * measures: count the distinct tokens in the last QW_LOCK_WINDOW; a reply
 * that has used no more than QW_LOCK_BUDGET of them across that entire span
 * has stopped bringing anything new and is replaying itself.  A burst the
 * model then abandons leaves the window mostly new tokens and clears; only a
 * cycle that fills the window trips it.  The constants are the tuning knobs
 * -- lower the budget to tolerate more repetitive structure, widen the window
 * to judge a longer stretch, lower the penalty to push more gently. */

/* The distinct tokens of the window, into `out` if given, stopping at `most`
 * -- the caller only ever asks whether there are more than the budget. */
static int32_t toklog_distinct(const qwasar_toklog *l, int32_t *out, int32_t most) {
    const int32_t s = l->n > QW_LOCK_WINDOW ? l->n - QW_LOCK_WINDOW : 0;
    int32_t distinct = 0;
    for (int32_t i = s; i < l->n && distinct <= most; i++) {
        bool fresh = true;
        for (int32_t j = s; j < i; j++)
            if (l->id[j] == l->id[i]) { fresh = false; break; }
        if (!fresh) continue;
        if (out && distinct < most) out[distinct] = l->id[i];
        distinct++;
    }
    return distinct;
}

bool qwasar_toklog_locked(const qwasar_toklog *l) {
    if (l->n < QW_LOCK_WINDOW) return false;       /* too little history to judge yet */
    return toklog_distinct(l, NULL, QW_LOCK_BUDGET) <= QW_LOCK_BUDGET;
}

bool qwasar_toklog_escalating(const qwasar_toklog *l) { return l->n < l->until; }

/* The lock is judged here, as each token arrives, so the cycle is on record
 * -- which tokens, and until when they are held down -- by the time anything
 * asks.  A lock found once the last one's hold has run out is a new one, a
 * relapse, and holds a window longer. */
bool qwasar_toklog_add(qwasar_toklog *l, int32_t tok) {
    if (tok < 0) return true;                  /* nothing to remember */
    if (l->n == l->cap) {
        int32_t cap = l->cap ? l->cap * 2 : 256;
        int32_t *id = realloc(l->id, (size_t)cap * sizeof *id);
        if (!id) return false;
        l->id = id;
        l->cap = cap;
    }
    l->id[l->n++] = tok;
    if (qwasar_toklog_locked(l)) {
        if (l->n > l->until) l->locks++;
        l->until = l->n + QW_LOCK_WINDOW * l->locks;
        /* The cycle is what recurs within the window.  A token there once is
         * not it -- most likely the reply's first step off, which is the last
         * thing to hold down. */
        int32_t cand[QW_LOCK_BUDGET];
        const int32_t nc = toklog_distinct(l, cand, QW_LOCK_BUDGET);
        l->n_cyc = 0;
        for (int32_t i = 0; i < nc; i++) {
            int32_t c = 0;
            for (int32_t j = l->n - QW_LOCK_WINDOW; j < l->n; j++) c += l->id[j] == cand[i];
            if (c > 1) l->cyc[l->n_cyc++] = cand[i];
        }
    }
    return true;
}

/* Each token of the cycle is marked down by the penalty times its count over
 * the whole reply: at most QW_LOCK_BUDGET passes over it -- nothing beside
 * the forward pass that follows. */
void qwasar_toklog_escalate(const qwasar_toklog *l, float *logits, int32_t vocab) {
    if (!qwasar_toklog_escalating(l)) return;
    for (int32_t i = 0; i < l->n_cyc; i++) {
        const int32_t t = l->cyc[i];
        if (t >= vocab) continue;
        int32_t count = 0;
        for (int32_t j = 0; j < l->n; j++) count += l->id[j] == t;
        logits[t] -= QW_LOCK_PENALTY * (float)count;
    }
}

void qwasar_toklog_free(qwasar_toklog *l) {
    free(l->id);
    memset(l, 0, sizeof *l);
}

/* Whether any filter is on, given `n` live logits: off, every entry point
 * takes the streaming no-filter path, so they share the same law. */
static bool qw_filtering(const qwasar_sampling *sp, int32_t n) {
    return (sp->top_k > 0 && sp->top_k < n)
        || (sp->top_p > 0.0f && sp->top_p < 1.0f)
        || (sp->min_p > 0.0f)
        || (sp->top_n_sigma > 0.0f);
}

int32_t qwasar_sample(const float *logits, int32_t n, const qwasar_sampling *sp,
                      uint64_t *rng) {
    if (n <= 0) return 0;

    /* Greedy is not a special case of the chain -- it is what callers mean by
     * temperature 0, and it must be exactly reproducible. */
    if (!sp || sp->temperature <= 0.0f) {
        int32_t best = 0;
        for (int32_t i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    float max_logit = logits[0];
    for (int32_t i = 1; i < n; i++) if (logits[i] > max_logit) max_logit = logits[i];

    const float inv_t = 1.0f / sp->temperature;
    if (!qw_filtering(sp, n)) {
        /* Sample straight from the unsorted distribution: two passes, no
         * allocation, no ordering. */
        double sum = 0.0;
        for (int32_t i = 0; i < n; i++) sum += exp((double)(logits[i] - max_logit) * inv_t);
        double target = (double)qw_rng_float(rng) * sum;
        for (int32_t i = 0; i < n; i++) {
            target -= exp((double)(logits[i] - max_logit) * inv_t);
            if (target <= 0.0) return i;
        }
        return n - 1;
    }

    qw_cand *cand;
    int32_t m = qw_filter(logits, n, sp, max_logit, &cand);
    if (m < 0) {
        int32_t best = 0;
        for (int32_t i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    if (m == 0) { free(cand); return 0; }

    double total = 0.0;
    for (int32_t i = 0; i < m; i++) total += cand[i].p;
    double target = (double)qw_rng_float(rng) * total;
    int32_t chosen = cand[m - 1].id;
    for (int32_t i = 0; i < m; i++) {
        target -= cand[i].p;
        if (target <= 0.0) { chosen = cand[i].id; break; }
    }
    free(cand);
    return chosen;
}

float qwasar_rng_uniform(uint64_t *state) { return qw_rng_float(state); }

float qwasar_sample_prob(const float *logits, int32_t n,
                         const qwasar_sampling *sp, int32_t token) {
    if (n <= 0 || token < 0 || token >= n) return 0.0f;
    if (!sp || sp->temperature <= 0.0f) {
        /* Greedy is a point mass at the first argmax -- the same tie-break
         * qwasar_sample uses, so the two agree on which token has mass 1. */
        int32_t best = 0;
        for (int32_t i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return token == best ? 1.0f : 0.0f;
    }

    float max_logit = logits[0];
    for (int32_t i = 1; i < n; i++) if (logits[i] > max_logit) max_logit = logits[i];
    const float inv_t = 1.0f / sp->temperature;

    if (!qw_filtering(sp, n)) {
        double sum = 0.0;
        for (int32_t i = 0; i < n; i++)
            sum += exp((double)(logits[i] - max_logit) * inv_t);
        return sum > 0.0
            ? (float)(exp((double)(logits[token] - max_logit) * inv_t) / sum)
            : 0.0f;
    }

    qw_cand *cand;
    int32_t m = qw_filter(logits, n, sp, max_logit, &cand);
    if (m <= 0) { if (m == 0) free(cand); return 0.0f; }
    double total = 0.0, w = 0.0;
    for (int32_t i = 0; i < m; i++) {
        total += cand[i].p;
        if (cand[i].id == token) w = cand[i].p;
    }
    free(cand);
    return total > 0.0 ? (float)(w / total) : 0.0f;
}

int32_t qwasar_sample_excluding(const float *logits, int32_t n,
                                const qwasar_sampling *sp, uint64_t *rng,
                                int32_t banned) {
    if (n <= 0) return 0;
    if (!sp || sp->temperature <= 0.0f) {
        int32_t best = -1;
        for (int32_t i = 0; i < n; i++) {
            if (i == banned) continue;
            if (best < 0 || logits[i] > logits[best]) best = i;
        }
        return best >= 0 ? best : 0;
    }

    float max_logit = logits[0];
    for (int32_t i = 1; i < n; i++) if (logits[i] > max_logit) max_logit = logits[i];
    const float inv_t = 1.0f / sp->temperature;

    if (!qw_filtering(sp, n)) {
        double sum = 0.0;
        for (int32_t i = 0; i < n; i++) {
            if (i == banned) continue;
            sum += exp((double)(logits[i] - max_logit) * inv_t);
        }
        double target = (double)qw_rng_float(rng) * sum;
        int32_t last = banned == n - 1 ? n - 2 : n - 1;
        for (int32_t i = 0; i < n; i++) {
            if (i == banned) continue;
            target -= exp((double)(logits[i] - max_logit) * inv_t);
            if (target <= 0.0) return i;
        }
        return last >= 0 ? last : 0;
    }

    qw_cand *cand;
    int32_t m = qw_filter(logits, n, sp, max_logit, &cand);
    if (m < 0) return qwasar_sample_excluding(logits, n, NULL, rng, banned);
    double total = 0.0;
    int32_t live = 0;
    for (int32_t i = 0; i < m; i++) {
        if (cand[i].id == banned) continue;
        total += cand[i].p;
        live++;
    }
    if (live == 0 || total <= 0.0) {
        /* The filtered support was exactly the banned token.  Unreachable
         * from rejection (a token with mass 1 is never rejected), but a
         * caller can construct it; the least-wrong answer is the best token
         * the raw distribution has besides the ban. */
        free(cand);
        return qwasar_sample_excluding(logits, n, NULL, rng, banned);
    }
    double target = (double)qw_rng_float(rng) * total;
    int32_t chosen = -1;
    for (int32_t i = 0; i < m; i++) {
        if (cand[i].id == banned) continue;
        chosen = cand[i].id;
        target -= cand[i].p;
        if (target <= 0.0) break;
    }
    free(cand);
    return chosen;
}
