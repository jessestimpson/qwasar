/* Sampling: the filter chain and its edges.
 *
 * Runs without a model, so it can afford to check distributions statistically
 * rather than just spot-checking a few draws. */

#include "qwasar.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                   fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fails++; } \
} while (0)

/* A distribution with a clear ordering and a long tail. */
static void make_logits(float *v, int32_t n) {
    for (int32_t i = 0; i < n; i++) v[i] = -0.02f * (float)i;
    v[7] = 5.0f;      /* mode */
    v[3] = 4.0f;
    v[9] = 3.0f;
    v[1] = 2.0f;
}

static void test_greedy(void) {
    const int32_t n = 5000;
    float *v = malloc((size_t)n * sizeof *v);
    make_logits(v, n);

    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    sp.temperature = 0.0f;

    uint64_t rng = 12345;
    for (int i = 0; i < 8; i++)
        CHECK(qwasar_sample(v, n, &sp, &rng) == 7, "greedy must always pick the mode");

    /* Greedy must not depend on the generator at all. */
    uint64_t a = 1, b = 999999;
    CHECK(qwasar_sample(v, n, &sp, &a) == qwasar_sample(v, n, &sp, &b),
          "greedy must not consume randomness");
    free(v);
    printf("  greedy                  picks the mode, ignores the seed\n");
}

static void test_top_k(void) {
    const int32_t n = 5000;
    float *v = malloc((size_t)n * sizeof *v);
    make_logits(v, n);

    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    sp.top_k = 2;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;

    uint64_t rng = 7;
    int seen[5000] = { 0 };
    for (int i = 0; i < 4000; i++) seen[qwasar_sample(v, n, &sp, &rng)]++;

    CHECK(seen[7] > 0 && seen[3] > 0, "both of the top 2 should appear");
    int others = 0;
    for (int32_t i = 0; i < n; i++) if (i != 7 && i != 3) others += seen[i];
    CHECK(others == 0, "top_k=2 admitted %d draws outside the top 2", others);
    /* The mode is e^1 times more likely than the runner-up. */
    double ratio = (double)seen[7] / (double)seen[3];
    CHECK(ratio > 2.0 && ratio < 3.5, "top-2 ratio %.2f, expected about e", ratio);
    printf("  top_k=2                 only ids 7 and 3, ratio %.2f (e = 2.72)\n", ratio);
    free(v);
}

static void test_top_p(void) {
    const int32_t n = 5000;
    float *v = malloc((size_t)n * sizeof *v);
    make_logits(v, n);

    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    sp.top_k = 0;
    sp.min_p = 0.0f;
    sp.top_p = 0.5f;   /* the mode alone carries more than half the mass here */

    uint64_t rng = 99;
    int outside = 0;
    for (int i = 0; i < 2000; i++) if (qwasar_sample(v, n, &sp, &rng) != 7) outside++;
    CHECK(outside == 0, "top_p=0.5 drew outside the nucleus %d times", outside);
    printf("  top_p=0.5               nucleus is the mode alone\n");
    free(v);
}

static void test_min_p(void) {
    const int32_t n = 5000;
    float *v = malloc((size_t)n * sizeof *v);
    make_logits(v, n);

    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.1f;   /* keeps tokens within 10x of the mode */

    uint64_t rng = 4242;
    int seen[5000] = { 0 };
    for (int i = 0; i < 4000; i++) seen[qwasar_sample(v, n, &sp, &rng)]++;

    /* exp(5-5)=1, exp(4-5)=0.37, exp(3-5)=0.14 all clear 0.1; exp(2-5)=0.05
     * does not, and neither does anything in the tail. */
    CHECK(seen[7] && seen[3] && seen[9], "ids 7, 3 and 9 clear min_p and should appear");
    CHECK(seen[1] == 0, "id 1 is below min_p and must not be drawn");
    int others = 0;
    for (int32_t i = 0; i < n; i++)
        if (i != 7 && i != 3 && i != 9) others += seen[i];
    CHECK(others == 0, "min_p admitted %d draws it should have cut", others);
    printf("  min_p=0.1               keeps 7, 3, 9; cuts 1 and the tail\n");
    free(v);
}

static void test_unfiltered_is_still_the_right_law(void) {
    /* With no filters the sampler skips sorting entirely and walks the
     * unsorted distribution.  That shortcut has to produce the same law. */
    const int32_t n = 4;
    float v[4];
    v[0] = logf(0.1f); v[1] = logf(0.2f); v[2] = logf(0.3f); v[3] = logf(0.4f);

    qwasar_sampling sp = { .temperature = 1.0f, .top_k = 0, .top_p = 1.0f,
                           .min_p = 0.0f, .seed = 0 };
    uint64_t rng = 2024;
    int seen[4] = { 0 };
    const int draws = 200000;
    for (int i = 0; i < draws; i++) seen[qwasar_sample(v, n, &sp, &rng)]++;

    const float want[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    double worst = 0.0;
    for (int i = 0; i < 4; i++) {
        double got = (double)seen[i] / draws;
        double d = fabs(got - want[i]);
        if (d > worst) worst = d;
    }
    CHECK(worst < 0.01, "unfiltered draws deviate from the distribution by %.4f", worst);
    printf("  unfiltered              matches 0.1/0.2/0.3/0.4 within %.4f\n", worst);
}

static void test_seed_reproducibility(void) {
    const int32_t n = 5000;
    float *v = malloc((size_t)n * sizeof *v);
    make_logits(v, n);
    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);

    uint64_t a = 555, b = 555;
    bool same = true;
    for (int i = 0; i < 200; i++)
        if (qwasar_sample(v, n, &sp, &a) != qwasar_sample(v, n, &sp, &b)) same = false;
    CHECK(same, "the same seed must produce the same sequence");

    uint64_t c = 556;
    int diff = 0;
    a = 555;
    for (int i = 0; i < 200; i++)
        if (qwasar_sample(v, n, &sp, &a) != qwasar_sample(v, n, &sp, &c)) diff++;
    CHECK(diff > 0, "different seeds should diverge");
    printf("  seeding                 reproducible, and distinct seeds differ\n");
    free(v);
}

static void test_edges(void) {
    float one = 1.0f;
    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    uint64_t rng = 1;
    CHECK(qwasar_sample(&one, 1, &sp, &rng) == 0, "a single-token vocabulary");

    float v[3] = { 1.0f, 1.0f, 1.0f };
    sp.top_k = 100;              /* larger than the vocabulary */
    CHECK(qwasar_sample(v, 3, &sp, &rng) < 3, "top_k larger than n must be safe");

    sp.top_k = 0; sp.top_p = 0.0f;   /* degenerate nucleus */
    CHECK(qwasar_sample(v, 3, &sp, &rng) < 3, "top_p = 0 must still return a token");

    sp.top_p = 1.0f; sp.min_p = 2.0f;  /* threshold above any probability */
    CHECK(qwasar_sample(v, 3, &sp, &rng) < 3, "an impossible min_p must still return");
    printf("  edges                   n=1, top_k>n, top_p=0, min_p>1\n");
}

/* The exact filtered distribution, by brute force, mirroring the chain's
 * order and its cut semantics.  Small n only. */
static void exact_dist(const float *v, int32_t n, const qwasar_sampling *sp,
                       double *p) {
    float mx = v[0];
    for (int32_t i = 1; i < n; i++) if (v[i] > mx) mx = v[i];
    /* top-n-sigma in its own terms -- a logit floor below the mode, over the
     * spread of the unmasked logits -- rather than the sampler's weights. */
    double floor_logit = -1e300;
    if (sp->top_n_sigma > 0.0f) {
        double sum = 0.0, sq = 0.0;
        int32_t live = 0;
        for (int32_t i = 0; i < n; i++) {
            if (v[i] <= -1e29f) continue;
            sum += v[i]; sq += (double)v[i] * v[i]; live++;
        }
        const double mean = sum / live;
        floor_logit = mx - sp->top_n_sigma * sqrt(sq / live - mean * mean);
    }
    typedef struct { int32_t id; double w; } ent;
    ent e[256];
    int32_t m = 0;
    for (int32_t i = 0; i < n; i++) {
        double w = exp((double)(v[i] - mx) / (double)sp->temperature);
        if (sp->min_p > 0.0 && w < (double)sp->min_p) continue;
        if ((double)v[i] < floor_logit) continue;
        e[m].id = i; e[m].w = w; m++;
    }
    for (int32_t i = 0; i < m; i++)          /* insertion sort, descending */
        for (int32_t k = i; k > 0 && e[k].w > e[k - 1].w; k--) {
            ent t = e[k]; e[k] = e[k - 1]; e[k - 1] = t;
        }
    if (sp->top_k > 0 && sp->top_k < m) m = sp->top_k;
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        double total = 0.0;
        for (int32_t i = 0; i < m; i++) total += e[i].w;
        double want = total * (double)sp->top_p, acc = 0.0;
        int32_t cut = m;
        for (int32_t i = 0; i < m; i++) {
            acc += e[i].w;
            if (acc >= want) { cut = i + 1; break; }
        }
        m = cut;
    }
    double total = 0.0;
    for (int32_t i = 0; i < m; i++) total += e[i].w;
    for (int32_t i = 0; i < n; i++) p[i] = 0.0;
    for (int32_t i = 0; i < m; i++) p[e[i].id] = e[i].w / total;
}

/* Top-n-sigma keeps the logits within n standard deviations of the mode, and
 * keeps the same ones at every temperature -- the property it exists for, and
 * the one min-p, on the same logits, does not have.  Checked exactly through
 * qwasar_sample_prob against brute force, on both of qw_filter's paths (with
 * and without top-k), then by drawing. */
static void test_top_n_sigma(void) {
    const int32_t n = 200;
    float v[201];
    /* A noise floor, plus a few tokens standing clear of it.  The spread of
     * this vocabulary is ~0.83, so n = 1 keeps logits above ~5.18: ids 7, 3
     * and 9, not 1 -- none within 0.1 of the floor, so float rounding in the
     * sampler's weight test cannot move one across it. */
    for (int32_t i = 0; i < n; i++) v[i] = -0.5f + 0.004f * (float)((i * 37) % 200) * 0.25f;
    v[7] = 6.0f; v[3] = 5.6f; v[9] = 5.35f; v[1] = 4.9f;

    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    sp.top_p = 1.0f;
    sp.top_n_sigma = 1.0f;

    const float temps[] = { 0.3f, 1.0f, 4.0f };
    for (int path = 0; path < 2; path++) {
        sp.top_k = path ? 20 : 0;
        for (size_t t = 0; t < sizeof temps / sizeof *temps; t++) {
            sp.temperature = temps[t];
            double p[201];
            exact_dist(v, n, &sp, p);
            int32_t support = 0;
            for (int32_t i = 0; i < n; i++) {
                const float got = qwasar_sample_prob(v, n, &sp, i);
                CHECK(fabs((double)got - p[i]) < 1e-5, "T=%.1f top_k=%d prob(%d): %g vs %g",
                      (double)temps[t], sp.top_k, i, (double)got, p[i]);
                support += got > 0.0f;
            }
            CHECK(support == 3 && p[7] > 0 && p[3] > 0 && p[9] > 0,
                  "T=%.1f top_k=%d: support %d, want exactly ids 7, 3, 9",
                  (double)temps[t], sp.top_k, support);
        }
    }

    /* min-p on the same logits widens as the temperature rises: 3 tokens at
     * T=0.3, the whole vocabulary at T=4.  Asserted so the comparison above
     * means something. */
    qwasar_sampling mp;
    qwasar_sampling_defaults(&mp);
    mp.top_k = 0; mp.top_p = 1.0f; mp.min_p = 0.1f;
    int32_t cold = 0, hot = 0;
    mp.temperature = 0.3f;
    for (int32_t i = 0; i < n; i++) cold += qwasar_sample_prob(v, n, &mp, i) > 0.0f;
    mp.temperature = 4.0f;
    for (int32_t i = 0; i < n; i++) hot += qwasar_sample_prob(v, n, &mp, i) > 0.0f;
    CHECK(cold < hot, "min-p should widen with temperature (%d vs %d)", cold, hot);

    /* Masked logits -- the tool-call constraint writes -1e30 -- stay out of
     * the spread: masking the tail changes nothing about who survives. */
    sp.top_k = 0;
    sp.temperature = 1.0f;
    float masked[201];
    memcpy(masked, v, sizeof v);
    masked[n] = -1e30f;
    masked[n - 1] = -1e30f;
    double pm[201], pv[201];
    exact_dist(masked, n + 1, &sp, pm);
    exact_dist(v, n, &sp, pv);
    for (int32_t i = 0; i < n + 1; i++) {
        const float got = qwasar_sample_prob(masked, n + 1, &sp, i);
        CHECK(fabs((double)got - pm[i]) < 1e-5, "masked prob(%d): %g vs %g", i, (double)got, pm[i]);
        CHECK((got > 0.0f) == (i < n - 1 && pv[i] > 0.0),
              "masking changed whether id %d survives", i);
    }

    /* Draws come only from the support, in its proportions. */
    sp.temperature = 1.5f;
    double p[201];
    exact_dist(v, n, &sp, p);
    uint64_t rng = 31337;
    const int32_t N = 200000;
    int32_t counts[200] = {0};
    for (int32_t i = 0; i < N; i++) counts[qwasar_sample(v, n, &sp, &rng)]++;
    double tv = 0.0;
    for (int32_t i = 0; i < n; i++) tv += fabs((double)counts[i] / N - p[i]);
    CHECK(0.5 * tv < 0.005, "top_n_sigma draws: total variation %g", 0.5 * tv);

    printf("  top_n_sigma=1           keeps 7, 3, 9 at T=0.3, 1 and 4; "
           "min-p goes %d -> %d\n", cold, hot);
}

/* The property the sampled verify stands on: accept a point-mass proposal
 * with the probability the filtered distribution gives it, resample from the
 * residual on rejection, and what comes out is that distribution exactly.
 * This is the acceptance rule qw_verify runs per drafted position, exercised
 * here without a model and checked against brute force in total variation. */
static void test_rejection_law(void) {
    const int32_t n = 24;
    float v[24];
    for (int32_t i = 0; i < n; i++) v[i] = -0.35f * (float)i;   /* distinct */
    v[7] = 1.6f; v[3] = 1.1f; v[9] = 0.4f;

    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);     /* temp 1, top_k 20, top_p 0.95 */

    double p[24];
    exact_dist(v, n, &sp, p);

    /* qwasar_sample_prob must agree with brute force everywhere, including
     * the zeros the filters cut. */
    for (int32_t i = 0; i < n; i++)
        CHECK(fabs((double)qwasar_sample_prob(v, n, &sp, i) - p[i]) < 1e-5,
              "prob(%d): %g vs %g", i, (double)qwasar_sample_prob(v, n, &sp, i), p[i]);

    /* The draft proposes the mode, as a greedy head does. */
    int32_t draft = 7;
    const int32_t N = 400000;
    int32_t counts[24] = {0};
    uint64_t rng = 20260823;
    int32_t accepted = 0;
    for (int32_t t = 0; t < N; t++) {
        int32_t emitted;
        if (qwasar_rng_uniform(&rng) < qwasar_sample_prob(v, n, &sp, draft)) {
            emitted = draft;
            accepted++;
        } else {
            emitted = qwasar_sample_excluding(v, n, &sp, &rng, draft);
            CHECK(emitted != draft, "excluding returned the banned token");
        }
        counts[emitted]++;
    }

    double tv = 0.0;
    for (int32_t i = 0; i < n; i++)
        tv += fabs((double)counts[i] / N - p[i]);
    tv *= 0.5;
    CHECK(tv < 0.005, "total variation %g exceeds 0.005", tv);
    CHECK(fabs((double)accepted / N - p[draft]) < 0.005,
          "acceptance rate %g vs p(draft) %g", (double)accepted / N, p[draft]);

    /* A proposal the filters cut must never be accepted, and the law must
     * still come out right. */
    draft = n - 1;                     /* below the top-k cut */
    CHECK(qwasar_sample_prob(v, n, &sp, draft) == 0.0f,
          "a token outside the filtered support must have probability 0");
    memset(counts, 0, sizeof counts);
    for (int32_t t = 0; t < N / 4; t++)
        counts[qwasar_sample_excluding(v, n, &sp, &rng, draft)]++;
    tv = 0.0;
    for (int32_t i = 0; i < n; i++)
        tv += fabs((double)counts[i] / (N / 4) - p[i]);
    CHECK(0.5 * tv < 0.01, "residual after a zero-mass ban must be the "
                           "distribution itself (tv %g)", 0.5 * tv);

    printf("  rejection law           point-mass accept/resample emits the "
           "filtered distribution\n");
}

/* The presence penalty: each distinct token once, however often it was seen,
 * and a zero penalty that touches nothing and allocates nothing. */
static void test_presence(void) {
    const int32_t n = 5000;
    float *v = malloc((size_t)n * sizeof *v);
    make_logits(v, n);

    qwasar_presence p;
    CHECK(qwasar_presence_init(&p, n, 0.0f), "a zero penalty must init");
    CHECK(!p.seen && !p.ids, "a zero penalty allocates nothing");
    qwasar_presence_add(&p, 7);
    qwasar_presence_apply(&p, v);
    CHECK(v[7] == 5.0f, "a zero penalty leaves the logits alone");
    qwasar_presence_free(&p);

    CHECK(qwasar_presence_init(&p, n, 2.5f), "init");
    qwasar_presence_add(&p, 7);
    qwasar_presence_add(&p, 7);
    qwasar_presence_add(&p, 3);
    qwasar_presence_add(&p, -1);
    qwasar_presence_add(&p, n);
    CHECK(p.n == 2, "two distinct tokens, out-of-range ignored (n=%d)", p.n);
    qwasar_presence_apply(&p, v);
    CHECK(fabsf(v[7] - 2.5f) < 1e-6f, "seen twice, penalised once (%g)", v[7]);
    CHECK(fabsf(v[3] - 1.5f) < 1e-6f, "seen once, penalised once (%g)", v[3]);
    CHECK(v[9] == 3.0f, "unseen tokens untouched");

    /* The point of it: greedy no longer repeats the mode. */
    qwasar_sampling sp;
    qwasar_sampling_defaults(&sp);
    CHECK(sp.presence_penalty < 0.0f, "default defers to the model");
    sp.temperature = 0.0f;
    uint64_t rng = 1;
    CHECK(qwasar_sample(v, n, &sp, &rng) == 9, "greedy moves off the penalised mode");
    qwasar_presence_free(&p);
    free(v);
    printf("  presence penalty        once per distinct token, zero is a no-op\n");
}

static void test_toklog(void) {
    /* A cycle drawn from four tokens. */
    static const int32_t cyc[4] = { 100, 101, 102, 103 };
    qwasar_toklog l;
    memset(&l, 0, sizeof l);

    /* Too little history to judge: not even a perfect cycle shorter than the
     * window trips it -- a short reply is not punished for being short. */
    for (int32_t i = 0; i < 7; i++) qwasar_toklog_add(&l, cyc[i & 3]);   /* 28 < QW_LOCK_WINDOW */
    CHECK(l.n < QW_LOCK_WINDOW && !qwasar_toklog_locked(&l), "a short reply is judged on nothing");

    /* That same cycle, carried well past the window and drawing only from those
     * four tokens: stuck. */
    while (l.n < 3 * QW_LOCK_WINDOW) qwasar_toklog_add(&l, cyc[l.n & 3]);
    CHECK(qwasar_toklog_locked(&l), "a cycle that fills the window is locked");

    /* The same burst of four, then a long run of genuinely new tokens: the model
     * abandoned the pattern, so the window is mostly fresh and it is not locked.
     * This is what a rule of dashes or a table header looks like to the detector. */
    qwasar_toklog_free(&l);
    memset(&l, 0, sizeof l);
    for (int32_t i = 0; i < 2 * QW_LOCK_WINDOW; i++) qwasar_toklog_add(&l, cyc[i & 3]);  /* the burst */
    for (int32_t i = 0; i < 2 * QW_LOCK_WINDOW; i++) qwasar_toklog_add(&l, 1000 + i);    /* then novel */
    CHECK(!qwasar_toklog_locked(&l), "a burst the model abandons does not stick");

    qwasar_toklog_free(&l);
    printf("  repetition lock         windowed distinctness, not the tail alone\n");
}

/* A stand-in for a model with a habit, decoded greedily the way the
 * generation loop does it: escalate, take the argmax, log it.  `pull` is the
 * logit of the token the habit wants next -- the next of four in turn, for
 * the first `habit` tokens -- and every other token sits at 0, save a moving
 * preference for a fresh one that stands for whatever else the model had to
 * say.  The habit ignores what has been written, which no model does: it
 * comes back the moment it is allowed, so this is the worst case.  Returns
 * how many of `n` tokens were not the one the model would have picked left
 * alone; *escalated counts the tokens drawn under the escalated penalty. */
static int32_t run_habit(float pull, int32_t habit, int32_t n, int32_t *escalated) {
    enum { V = 4096 };
    static const int32_t cyc[4] = { 100, 101, 102, 103 };
    static float v[V];
    qwasar_toklog l;
    memset(&l, 0, sizeof l);
    int32_t steered = 0;
    *escalated = 0;
    for (int32_t i = 0; i < n; i++) {
        memset(v, 0, sizeof v);
        v[1000 + i] = 1.0f;
        if (i < habit) v[cyc[i & 3]] = pull;
        const int32_t wanted = i < habit ? cyc[i & 3] : 1000 + i;
        if (qwasar_toklog_escalating(&l)) (*escalated)++;
        qwasar_toklog_escalate(&l, v, V);
        int32_t next = 0;
        for (int32_t t = 1; t < V; t++) if (v[t] > v[next]) next = t;
        qwasar_toklog_add(&l, next);
        if (next != wanted) steered++;
    }
    qwasar_toklog_free(&l);
    return steered;
}

static void test_escalation(void) {
    enum { V = 512 };
    float v[V];
    qwasar_toklog l;
    memset(&l, 0, sizeof l);

    /* The arithmetic.  Token 7 five times early in the reply, then a window of
     * 62 fives and two more sevens: each is marked down by its count over the
     * whole reply, not the window's -- and a token that has left the window
     * is left alone however often the reply used it. */
    for (int32_t i = 0; i < 5; i++) qwasar_toklog_add(&l, 7);
    for (int32_t i = 0; i < 20; i++) qwasar_toklog_add(&l, 9);
    for (int32_t i = 0; i < 200; i++) qwasar_toklog_add(&l, 200 + i);
    memset(v, 0, sizeof v);
    qwasar_toklog_escalate(&l, v, V);
    CHECK(!qwasar_toklog_escalating(&l) && v[7] == 0.0f && v[9] == 0.0f,
          "nothing is marked down before a lock, however frequent");
    for (int32_t i = 0; i < QW_LOCK_WINDOW - 2; i++) qwasar_toklog_add(&l, 5);
    qwasar_toklog_add(&l, 7);
    qwasar_toklog_add(&l, 7);
    CHECK(qwasar_toklog_locked(&l) && qwasar_toklog_escalating(&l), "two tokens fill the window");
    qwasar_toklog_escalate(&l, v, V);
    CHECK(fabsf(v[5] + QW_LOCK_PENALTY * (QW_LOCK_WINDOW - 2)) < 1e-3f, "once per recurrence (%g)", v[5]);
    CHECK(fabsf(v[7] + QW_LOCK_PENALTY * 7) < 1e-3f, "counted over the whole reply (%g)", v[7]);
    CHECK(v[9] == 0.0f, "a frequent token outside the window is untouched (%g)", v[9]);
    CHECK(v[200] == 0.0f && v[6] == 0.0f, "as are the rest");

    /* The reply moves on: the lock lifts once the window has widened past the
     * budget, and the cycle's tokens -- those two, no others -- are held down
     * for a window more. */
    for (int32_t i = 0; i < QW_LOCK_BUDGET; i++) qwasar_toklog_add(&l, 300 + i);
    CHECK(!qwasar_toklog_locked(&l) && qwasar_toklog_escalating(&l), "the lock lifts, the hold does not");
    memset(v, 0, sizeof v);
    qwasar_toklog_escalate(&l, v, V);
    CHECK(v[5] < 0.0f && v[7] < 0.0f && v[300] == 0.0f, "the hold is on the cycle's tokens only");
    for (int32_t i = 0; i < QW_LOCK_WINDOW; i++) qwasar_toklog_add(&l, 400 + i);
    memset(v, 0, sizeof v);
    qwasar_toklog_escalate(&l, v, V);
    CHECK(!qwasar_toklog_escalating(&l) && v[5] == 0.0f && v[7] == 0.0f, "and runs out a window later");

    /* One lock so far, however long it lasted.  The same cycle again, now
     * the hold has run out, is a second -- the relapse a reasoning block is
     * closed for -- and it is held for two windows, not one. */
    CHECK(l.locks == 1, "a lock is counted once (%d)", l.locks);
    for (int32_t i = 0; i < QW_LOCK_WINDOW; i++) qwasar_toklog_add(&l, i & 1 ? 5 : 7);
    CHECK(l.locks == 2 && l.locks >= QW_LOCK_RELAPSES, "going back is a relapse (%d)", l.locks);
    CHECK(l.until - l.n == 2 * QW_LOCK_WINDOW, "held longer the second time (%d)", l.until - l.n);
    qwasar_toklog_free(&l);

    /* The discrimination.  A habit 20 logits strong -- far more than a flat
     * 1.5 could ever cost it -- that never lets up: left alone it is all 600
     * tokens.  It locks at the window's end and is put down on the spot;
     * each time its hold runs out it comes back, takes most of a window to
     * be caught again, and is held longer.  So most of the reply is something
     * else. */
    int32_t esc = 0;
    int32_t steered = run_habit(20.0f, 600, 600, &esc);
    CHECK(esc > 0, "a sustained cycle escalates");
    CHECK(steered > 400, "and is broken (%d of 600 tokens off the cycle)", steered);

    /* The same pattern as a burst: 48 tokens of it -- twelve rounds, a rule
     * of dashes -- and then the model moves on.  The window never fills, so
     * nothing is escalated and every token is the one the model wanted. */
    steered = run_habit(20.0f, 48, 600, &esc);
    CHECK(esc == 0 && steered == 0,
          "a brief burst followed by diverse text is untouched (%d escalated, %d steered)", esc, steered);

    /* A burst long enough to lock is steered while it lasts, and what
     * follows it is not: the hold touches only the cycle's tokens, which the
     * model has finished with. */
    steered = run_habit(20.0f, QW_LOCK_WINDOW + 16, 600, &esc);
    CHECK(steered == 16, "only the cycle is steered, not the text after it (%d)", steered);
    CHECK(esc > 16 && esc < 3 * QW_LOCK_WINDOW, "and the hold ends (%d escalated)", esc);

    printf("  lock escalation         per recurrence on the cycle's tokens, held a window past the lock\n");
}

int main(void) {
    test_greedy();
    test_top_k();
    test_top_p();
    test_min_p();
    test_unfiltered_is_still_the_right_law();
    test_seed_reproducibility();
    test_edges();
    test_rejection_law();
    test_top_n_sigma();
    test_presence();
    test_toklog();
    test_escalation();
    if (fails) { fprintf(stderr, "%d check(s) failed\n", fails); return 1; }
    printf("ok: sample\n");
    return 0;
}
