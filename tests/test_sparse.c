/* Flash-Next's kernels (metal/sparse.metal) against scalar twins.
 *
 * Each op on random inputs -- and on the toy checkpoint's real tensors where
 * a weight layout is the thing to get wrong (expert banks, norm weights) --
 * compared to a scalar reimplementation of the same semantics as
 * qwasar_flash_cpu.c.  tests/test_flashnext holds the whole forward to the
 * oracle; this is where a kernel that is slightly wrong gets named. */

#include "qwasar.h"
#include "qwasar_gpu.h"
#include "qwasar_model.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                   fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fails++; } \
} while (0)

static void fill_random(float *v, size_t n, uint32_t seed) {
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        v[i] = (float)((int32_t)(s >> 8) - 8388608) / 8388608.0f;
    }
}

static double rel_l2(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static float silu(float x) { return x * sigm(x); }
static uint16_t f2bf(float f) { union { float f; uint32_t u; } c = { f }; return (uint16_t)((c.u + 0x7FFF + ((c.u >> 16) & 1)) >> 16); }

static qw_buf mkbuf(size_t bytes) { qw_buf b = qw_buf_alloc(bytes); memset(qw_buf_contents(b), 0, bytes); return b; }

static void run(qw_cmd c, const char *label) {
    qw_cmd_wait(c);
    CHECK(qw_cmd_error(c) == NULL, "%s: %s", label, qw_cmd_error(c));
    qw_cmd_free(c);
}

static void report(const char *label, const float *got, const float *ref, size_t n, double tol) {
    double e = rel_l2(got, ref, n);
    printf("  %-28s rel L2 %.2e\n", label, e);
    CHECK(e < tol, "%s: rel L2 %.3g exceeds %.1g", label, e, tol);
}

/* ---- hyper-connections ---------------------------------------------------- */

static void test_hc(void) {
    const int32_t rows = 5, H = 64, S = 4, HH = S * H, R = 64;
    qw_buf h4 = mkbuf((size_t)rows * HH * 4), n4 = mkbuf((size_t)rows * HH * 4), x = mkbuf((size_t)rows * H * 4);
    qw_buf w = mkbuf((size_t)HH * 2), m = mkbuf((size_t)rows * HH * 4), inj = mkbuf((size_t)rows * S * 4);
    qw_buf out = mkbuf((size_t)rows * H * 4), d = mkbuf((size_t)rows * R * 4);
    float *h4p = qw_buf_contents(h4), *mp = qw_buf_contents(m), *injp = qw_buf_contents(inj);
    float *outp = qw_buf_contents(out), *dp = qw_buf_contents(d), *xp = qw_buf_contents(x);
    uint16_t *wp = qw_buf_contents(w);
    fill_random(h4p, (size_t)rows * HH, 11); fill_random(mp, (size_t)rows * HH, 12);
    fill_random(injp, (size_t)rows * S, 13); fill_random(outp, (size_t)rows * H, 14);
    fill_random(dp, (size_t)rows * R, 15); fill_random(xp, (size_t)rows * H, 16);
    for (int32_t i = 0; i < HH; i++) { float t; fill_random(&t, 1, 100 + i); wp[i] = f2bf(1.0f + 0.1f * t); }

    /* repeat_cols */
    qw_buf rep = mkbuf((size_t)rows * HH * 4);
    qw_cmd c = qw_cmd_begin();
    qw_op_repeat_cols(c, qw_ref_at(rep, 0), qw_ref_at(x, 0), rows, H, S);
    run(c, "repeat_cols");
    float *ref = malloc((size_t)rows * HH * 4);
    for (int32_t r = 0; r < rows; r++) for (int32_t s = 0; s < S; s++) for (int32_t i = 0; i < H; i++)
        ref[(size_t)r * HH + s * H + i] = xp[(size_t)r * H + i];
    report("repeat_cols", qw_buf_contents(rep), ref, (size_t)rows * HH, 1e-6);

    /* grouped norm */
    c = qw_cmd_begin();
    qw_op_rms_norm_grouped(c, qw_ref_at(n4, 0), qw_ref_at(h4, 0), qw_ref_at(w, 0), H, S, rows, 1e-6f);
    run(c, "rms_norm_grouped");
    for (int32_t r = 0; r < rows; r++) for (int32_t s = 0; s < S; s++) {
        const float *xg = h4p + (size_t)r * HH + s * H;
        float ss = 0.0f; for (int32_t i = 0; i < H; i++) ss += xg[i] * xg[i];
        const float inv = 1.0f / sqrtf(ss / H + 1e-6f);
        for (int32_t i = 0; i < H; i++) ref[(size_t)r * HH + s * H + i] = xg[i] * inv * qw_bf16_to_f32_c(wp[s * H + i]);
    }
    report("rms_norm_grouped", qw_buf_contents(n4), ref, (size_t)rows * HH, 1e-5);

    /* silu_scale */
    float *dref = malloc((size_t)rows * R * 4);
    for (size_t i = 0; i < (size_t)rows * R; i++) dref[i] = silu(dp[i] * 0.25f);
    c = qw_cmd_begin();
    qw_op_silu_scale(c, qw_ref_at(d, 0), rows * R, 0.25f);
    run(c, "silu_scale");
    report("silu_scale", dp, dref, (size_t)rows * R, 1e-6);

    /* hc_mix: x = mean_s sigmoid(m) * n4 */
    qw_buf mix = mkbuf((size_t)rows * H * 4);
    c = qw_cmd_begin();
    qw_op_hc_mix(c, qw_ref_at(mix, 0), qw_ref_at(n4, 0), qw_ref_at(m, 0), rows, H, S);
    run(c, "hc_mix");
    const float *n4p = qw_buf_contents(n4);
    float *mref = malloc((size_t)rows * H * 4);
    for (int32_t r = 0; r < rows; r++) for (int32_t i = 0; i < H; i++) {
        float acc = 0.0f;
        for (int32_t s = 0; s < S; s++) acc += sigm(mp[(size_t)r * HH + s * H + i]) * n4p[(size_t)r * HH + s * H + i];
        mref[(size_t)r * H + i] = acc / S;
    }
    report("hc_mix", qw_buf_contents(mix), mref, (size_t)rows * H, 1e-5);

    /* hc_inject */
    for (size_t i = 0; i < (size_t)rows * HH; i++) ref[i] = h4p[i];
    for (int32_t r = 0; r < rows; r++) for (int32_t s = 0; s < S; s++) {
        const float wgt = 2.0f * sigm(injp[(size_t)r * S + s] / S);
        for (int32_t i = 0; i < H; i++) ref[(size_t)r * HH + s * H + i] += outp[(size_t)r * H + i] * wgt;
    }
    c = qw_cmd_begin();
    qw_op_hc_inject(c, qw_ref_at(h4, 0), qw_ref_at(out, 0), qw_ref_at(inj, 0), rows, H, S);
    run(c, "hc_inject");
    report("hc_inject", h4p, ref, (size_t)rows * HH, 1e-5);

    /* ple_gate: per stream, sigmoid(sign-sqrt(key.q / sqrt(H))) * value */
    qw_buf gv = mkbuf((size_t)rows * HH * 4);
    c = qw_cmd_begin();
    qw_op_ple_gate(c, qw_ref_at(gv, 0), qw_ref_at(n4, 0), qw_ref_at(m, 0), qw_ref_at(x, 0), rows, H, S);
    run(c, "ple_gate");
    for (int32_t r = 0; r < rows; r++) for (int32_t s = 0; s < S; s++) {
        float g = 0.0f;
        for (int32_t i = 0; i < H; i++) g += n4p[(size_t)r * HH + s * H + i] * mp[(size_t)r * HH + s * H + i];
        g /= sqrtf((float)H);
        float mag = fabsf(g); if (mag < 1e-6f) mag = 1e-6f;
        g = (g < 0 ? -1.0f : 1.0f) * sqrtf(mag);
        for (int32_t i = 0; i < H; i++) ref[(size_t)r * HH + s * H + i] = sigm(g) * xp[(size_t)r * H + i];
    }
    report("ple_gate", qw_buf_contents(gv), ref, (size_t)rows * HH, 1e-5);

    free(ref); free(dref); free(mref);
    qw_buf_free(h4); qw_buf_free(n4); qw_buf_free(x); qw_buf_free(w); qw_buf_free(m); qw_buf_free(inj);
    qw_buf_free(out); qw_buf_free(d); qw_buf_free(rep); qw_buf_free(mix); qw_buf_free(gv);
}

/* The position list qw_qsa_select writes beside its mask must be exactly the
 * mask's visible positions, ascending, with their count first. */
static int32_t list_vs_mask(const uint32_t *list, const uint8_t *mask, int32_t rows, int32_t base_pos,
                            int32_t max_ctx, int32_t cap) {
    int32_t bad = 0;
    for (int32_t r = 0; r < rows; r++) {
        const uint32_t *lr = list + (size_t)r * (1 + cap);
        const uint8_t *mr = mask + (size_t)r * max_ctx;
        uint32_t j = 0;
        for (int32_t t = 0; t < base_pos + r + 1; t++) {
            if (!mr[t]) continue;
            if (j >= lr[0] || lr[1 + j] != (uint32_t)t) bad++;
            j++;
        }
        if (j != lr[0]) bad++;
    }
    return bad;
}

/* ---- MoE -------------------------------------------------------------------- */

static void test_moe(qwasar_engine *e) {
    const qw_config *cfg = qwasar_engine_config(e);
    const qw_moe *M = &qwasar_engine_layer(e, 0)->moe;
    const int32_t rows = 7, E = M->n_experts, K = cfg->num_experts_per_tok, H = cfg->hidden_size;
    const int32_t I = cfg->moe_intermediate_size, pairs = rows * K;

    /* routing on random logits with a clear margin */
    qw_buf lg = mkbuf((size_t)rows * E * 4), idx = mkbuf((size_t)pairs * 4), w = mkbuf((size_t)pairs * 4);
    float *lgp = qw_buf_contents(lg);
    fill_random(lgp, (size_t)rows * E, 21);
    for (size_t i = 0; i < (size_t)rows * E; i++) lgp[i] *= 4.0f;
    qw_cmd c = qw_cmd_begin();
    qw_op_moe_route(c, qw_ref_at(idx, 0), qw_ref_at(w, 0), qw_ref_at(lg, 0), rows, E, K, true);
    run(c, "moe_route");
    const int32_t *idxp = qw_buf_contents(idx);
    const float *wp = qw_buf_contents(w);
    int32_t route_bad = 0;
    float *wref = malloc((size_t)pairs * 4);
    for (int32_t r = 0; r < rows; r++) {
        float m = -FLT_MAX, sum = 0.0f;
        for (int32_t k = 0; k < E; k++) if (lgp[r * E + k] > m) m = lgp[r * E + k];
        for (int32_t k = 0; k < E; k++) sum += expf(lgp[r * E + k] - m);
        float *p = malloc((size_t)E * 4);
        for (int32_t k = 0; k < E; k++) p[k] = expf(lgp[r * E + k] - m) / sum;
        float ws = 0.0f;
        for (int32_t n = 0; n < K; n++) {
            int32_t best = -1;
            for (int32_t k = 0; k < E; k++) if (p[k] >= 0 && (best < 0 || p[k] > p[best])) best = k;
            if (idxp[r * K + n] != best) route_bad++;
            wref[r * K + n] = p[best]; ws += p[best];
            p[best] = -1.0f;
        }
        for (int32_t n = 0; n < K; n++) wref[r * K + n] /= ws;
        free(p);
    }
    CHECK(route_bad == 0, "moe_route: %d index mismatches", route_bad);
    printf("  %-28s index mismatches %d\n", "moe_route (idx)", route_bad);
    report("moe_route (weights)", wp, wref, (size_t)pairs, 1e-5);

    /* the gate|up bank, then swiglu_split, then the down bank, then combine */
    qw_buf x = mkbuf((size_t)rows * H * 4), gu = mkbuf((size_t)pairs * 2 * I * 4);
    qw_buf act = mkbuf((size_t)pairs * I * 4), y = mkbuf((size_t)pairs * H * 4), out = mkbuf((size_t)rows * H * 4);
    float *xp = qw_buf_contents(x);
    fill_random(xp, (size_t)rows * H, 22);
    c = qw_cmd_begin();
    qw_op_qmv_q4_bank(c, qw_ref_at(gu, 0), qw_ref_at(x, 0), qw_ref_at(idx, 0),
                      qw_tensor_ref(M->gate_up.weight), qw_tensor_ref(M->gate_up.scales),
                      qw_tensor_ref(M->gate_up.biases), H, 2 * I, pairs, K, false, M->gate_up.group_size);
    run(c, "qmv_q4_bank (gate_up)");
    float *guref = malloc((size_t)pairs * 2 * I * 4);
    const uint32_t *bw = qw_tensor_data(M->gate_up.weight);
    const uint16_t *bs = qw_tensor_data(M->gate_up.scales), *bb = qw_tensor_data(M->gate_up.biases);
    for (int32_t p = 0; p < pairs; p++) {
        const int32_t ex = idxp[p];
        qw_cpu_qmv_q4(guref + (size_t)p * 2 * I, xp + (size_t)(p / K) * H,
                      bw + (size_t)ex * 2 * I * (H / 8), bs + (size_t)ex * 2 * I * (H / 64),
                      bb + (size_t)ex * 2 * I * (H / 64), H, 2 * I, 1, 64);
    }
    report("qmv_q4_bank (gate_up)", qw_buf_contents(gu), guref, (size_t)pairs * 2 * I, 1e-4);

    c = qw_cmd_begin();
    qw_op_swiglu_split(c, qw_ref_at(act, 0), qw_ref_at(gu, 0), pairs, I);
    run(c, "swiglu_split");
    const float *gup = qw_buf_contents(gu);
    float *actref = malloc((size_t)pairs * I * 4);
    for (int32_t p = 0; p < pairs; p++) for (int32_t i = 0; i < I; i++)
        actref[(size_t)p * I + i] = silu(gup[(size_t)p * 2 * I + i]) * gup[(size_t)p * 2 * I + I + i];
    report("swiglu_split", qw_buf_contents(act), actref, (size_t)pairs * I, 1e-5);

    c = qw_cmd_begin();
    qw_op_qmv_q4_bank(c, qw_ref_at(y, 0), qw_ref_at(act, 0), qw_ref_at(idx, 0),
                      qw_tensor_ref(M->down.weight), qw_tensor_ref(M->down.scales),
                      qw_tensor_ref(M->down.biases), I, H, pairs, K, true, M->down.group_size);
    run(c, "qmv_q4_bank (down)");
    const float *actp = qw_buf_contents(act);
    float *yref = malloc((size_t)pairs * H * 4);
    const uint32_t *dw = qw_tensor_data(M->down.weight);
    const uint16_t *ds = qw_tensor_data(M->down.scales), *db = qw_tensor_data(M->down.biases);
    for (int32_t p = 0; p < pairs; p++) {
        const int32_t ex = idxp[p];
        qw_cpu_qmv_q4(yref + (size_t)p * H, actp + (size_t)p * I,
                      dw + (size_t)ex * H * (I / 8), ds + (size_t)ex * H * (I / 64),
                      db + (size_t)ex * H * (I / 64), I, H, 1, 64);
    }
    report("qmv_q4_bank (down)", qw_buf_contents(y), yref, (size_t)pairs * H, 1e-4);

    c = qw_cmd_begin();
    qw_op_moe_combine(c, qw_ref_at(out, 0), qw_ref_at(y, 0), qw_ref_at(w, 0), rows, K, H);
    run(c, "moe_combine");
    const float *yp = qw_buf_contents(y);
    float *oref = malloc((size_t)rows * H * 4);
    for (int32_t r = 0; r < rows; r++) for (int32_t i = 0; i < H; i++) {
        float acc = 0.0f;
        for (int32_t k = 0; k < K; k++) acc += wp[r * K + k] * yp[((size_t)r * K + k) * H + i];
        oref[(size_t)r * H + i] = acc;
    }
    report("moe_combine", qw_buf_contents(out), oref, (size_t)rows * H, 1e-5);

    /* scale_rows_sigmoid */
    qw_buf g = mkbuf((size_t)rows * 4);
    float *gp = qw_buf_contents(g);
    fill_random(gp, rows, 23);
    float *sref = malloc((size_t)rows * H * 4);
    const float *op = qw_buf_contents(out);
    for (int32_t r = 0; r < rows; r++) for (int32_t i = 0; i < H; i++) sref[(size_t)r * H + i] = op[(size_t)r * H + i] * sigm(gp[r]);
    c = qw_cmd_begin();
    qw_op_scale_rows_sigmoid(c, qw_ref_at(out, 0), qw_ref_at(g, 0), rows, H);
    run(c, "scale_rows_sigmoid");
    report("scale_rows_sigmoid", qw_buf_contents(out), sref, (size_t)rows * H, 1e-5);

    free(wref); free(guref); free(actref); free(yref); free(oref); free(sref);
    qw_buf_free(lg); qw_buf_free(idx); qw_buf_free(w); qw_buf_free(x); qw_buf_free(gu);
    qw_buf_free(act); qw_buf_free(y); qw_buf_free(out); qw_buf_free(g);
}

/* ---- the sigmoid-gated norm, and the dilated conv ---------------------------- */

static void test_gated_and_conv(void) {
    const int32_t rows = 6, dim = 128;
    qw_buf x = mkbuf((size_t)rows * dim * 4), gate = mkbuf((size_t)rows * dim * 4), y = mkbuf((size_t)rows * dim * 4);
    qw_buf w = mkbuf((size_t)dim * 2);
    float *xp = qw_buf_contents(x), *gp = qw_buf_contents(gate);
    uint16_t *wp = qw_buf_contents(w);
    fill_random(xp, (size_t)rows * dim, 31); fill_random(gp, (size_t)rows * dim, 32);
    for (int32_t i = 0; i < dim; i++) { float t; fill_random(&t, 1, 300 + i); wp[i] = f2bf(1.0f + 0.2f * t); }
    qw_cmd c = qw_cmd_begin();
    qw_op_rms_norm_gated_sigmoid(c, qw_ref_at(y, 0), qw_ref_at(x, 0), qw_ref_at(w, 0), qw_ref_at(gate, 0),
                                 dim, rows, 1e-6f, 1.0f);
    run(c, "rms_norm_gated_sigmoid");
    float *ref = malloc((size_t)rows * dim * 4);
    for (int32_t r = 0; r < rows; r++) {
        float ss = 0.0f; for (int32_t i = 0; i < dim; i++) ss += xp[(size_t)r * dim + i] * xp[(size_t)r * dim + i];
        const float inv = 1.0f / sqrtf(ss / dim + 1e-6f);
        for (int32_t i = 0; i < dim; i++)
            ref[(size_t)r * dim + i] = xp[(size_t)r * dim + i] * inv * qw_bf16_to_f32_c(wp[i]) * sigm(gp[(size_t)r * dim + i]);
    }
    report("rms_norm_gated_sigmoid", qw_buf_contents(y), ref, (size_t)rows * dim, 1e-5);
    free(ref);
    qw_buf_free(x); qw_buf_free(gate); qw_buf_free(y); qw_buf_free(w);

    /* dilated conv: channels C, two calls of rows each, state carried */
    const int32_t C = 96, K = 4, DIL = 3, SL = (K - 1) * DIL;
    qw_buf xin = mkbuf((size_t)2 * rows * C * 4), st = mkbuf((size_t)SL * C * 4), cw = mkbuf((size_t)C * K * 2);
    qw_buf yo = mkbuf((size_t)2 * rows * C * 4);
    float *xi = qw_buf_contents(xin);
    uint16_t *cwp = qw_buf_contents(cw);
    fill_random(xi, (size_t)2 * rows * C, 41);
    for (int32_t i = 0; i < C * K; i++) { float t; fill_random(&t, 1, 500 + i); cwp[i] = f2bf(t); }
    c = qw_cmd_begin();
    qw_op_conv1d_dilated_silu(c, qw_ref_at(yo, 0), qw_ref_at(xin, 0), qw_ref_at(st, 0), qw_ref_at(cw, 0), C, rows, K, DIL);
    run(c, "conv1d_dilated_silu (1)");
    c = qw_cmd_begin();
    qw_op_conv1d_dilated_silu(c, qw_ref_offset(qw_ref_at(yo, 0), (size_t)rows * C * 4),
                              qw_ref_offset(qw_ref_at(xin, 0), (size_t)rows * C * 4), qw_ref_at(st, 0), qw_ref_at(cw, 0),
                              C, rows, K, DIL);
    run(c, "conv1d_dilated_silu (2)");
    /* reference over the whole 2*rows sequence with zero history */
    float *cref = malloc((size_t)2 * rows * C * 4);
    for (int32_t ch = 0; ch < C; ch++)
        for (int32_t t = 0; t < 2 * rows; t++) {
            float acc = 0.0f;
            for (int32_t j = 0; j < K; j++) {
                const int32_t back = (K - 1 - j) * DIL;
                const float in = t - back >= 0 ? xi[(size_t)(t - back) * C + ch] : 0.0f;
                acc += in * qw_bf16_to_f32_c(cwp[ch * K + j]);
            }
            cref[(size_t)t * C + ch] = silu(acc);
        }
    report("conv1d_dilated_silu", qw_buf_contents(yo), cref, (size_t)2 * rows * C, 1e-5);
    free(cref);
    qw_buf_free(xin); qw_buf_free(st); qw_buf_free(cw); qw_buf_free(yo);
}

/* ---- QSA ---------------------------------------------------------------------- */

static void test_qsa(qwasar_engine *e) {
    const qw_config *cfg = qwasar_engine_config(e);
    const qw_layer *L = qwasar_engine_layer(e, 3);
    const int32_t nq = cfg->indexer_n_heads, d = cfg->indexer_head_dim, ratio = cfg->indexer_compress_ratio;
    const int32_t rows = 5, base_pos = 13, max_ctx = 64, max_blocks = max_ctx / ratio;
    const int32_t rd = cfg->rotary_dim;

    /* scores */
    qw_buf qn = mkbuf((size_t)rows * nq * d * 4), ik = mkbuf((size_t)max_ctx * d * 4);
    qw_buf sc = mkbuf((size_t)rows * max_blocks * 4), invf = mkbuf((size_t)(rd / 2) * 4);
    float *qp = qw_buf_contents(qn), *kp = qw_buf_contents(ik);
    fill_random(qp, (size_t)rows * nq * d, 51); fill_random(kp, (size_t)max_ctx * d, 52);
    uint8_t axis[64];
    qw_rope_tables(axis, qw_buf_contents(invf), rd, cfg->rope_theta, cfg->mrope_section);
    const float *inv_freq = qw_buf_contents(invf);
    qw_cmd c = qw_cmd_begin();
    qw_op_qsa_scores(c, qw_ref_at(sc, 0), qw_ref_at(qn, 0), qw_ref_at(ik, 0), qw_tensor_ref(L->indexer.k_norm),
                     qw_ref_at(invf, 0), rows, nq, d, ratio, base_pos, rd, max_blocks, cfg->rms_norm_eps);
    run(c, "qsa_scores");

    /* The same scores from block keys stored as blocks complete -- pooled in
     * two stretches, as a prefill chunk then decode steps would -- must be
     * identical, not merely close: the same arithmetic, done earlier. */
    {
        qw_buf pool = mkbuf((size_t)max_blocks * d * 4), sc2 = mkbuf((size_t)rows * max_blocks * 4);
        const int32_t all = (base_pos + rows) / ratio;
        c = qw_cmd_begin();
        qw_op_qsa_pool(c, qw_ref_at(pool, 0), qw_ref_at(ik, 0), qw_tensor_ref(L->indexer.k_norm),
                       qw_ref_at(invf, 0), d, ratio, 0, all / 2, rd, cfg->rms_norm_eps);
        qw_op_qsa_pool(c, qw_ref_at(pool, 0), qw_ref_at(ik, 0), qw_tensor_ref(L->indexer.k_norm),
                       qw_ref_at(invf, 0), d, ratio, all / 2, all, rd, cfg->rms_norm_eps);
        qw_op_qsa_scores_pooled(c, qw_ref_at(sc2, 0), qw_ref_at(qn, 0), qw_ref_at(pool, 0), rows, nq, d,
                                ratio, base_pos, max_blocks);
        run(c, "qsa_scores_pooled");
        const float *a1 = qw_buf_contents(sc), *a2 = qw_buf_contents(sc2);
        int32_t differ = 0;
        for (int32_t r = 0; r < rows; r++)
            for (int32_t b = 0; b < (base_pos + r + 1) / ratio; b++)
                differ += a1[(size_t)r * max_blocks + b] != a2[(size_t)r * max_blocks + b];
        printf("  %-28s %d of the scores differ\n", "qsa_scores from stored keys", differ);
        CHECK(differ == 0, "qsa_scores_pooled: %d scores differ from qsa_scores", differ);
        qw_buf_free(pool); qw_buf_free(sc2);
    }
    const uint16_t *kw = qw_tensor_data(L->indexer.k_norm);
    float *sref = calloc((size_t)rows * max_blocks, 4);
    const float *scp = qw_buf_contents(sc);
    double worst = 0.0;
    int32_t compared = 0;
    for (int32_t r = 0; r < rows; r++) {
        const int32_t n_blocks = (base_pos + r + 1) / ratio;
        for (int32_t b = 0; b < n_blocks; b++) {
            float pooled[256], kn[256];
            for (int32_t i = 0; i < d; i++) {
                float acc = 0.0f;
                for (int32_t t = 0; t < ratio; t++) acc += kp[(size_t)(b * ratio + t) * d + i];
                pooled[i] = acc / ratio;
            }
            qw_cpu_rms_norm(kn, pooled, kw, d, 1, cfg->rms_norm_eps, 1.0f);
            int32_t bp[3] = { b * ratio, b * ratio, b * ratio };
            qw_cpu_rope_partial(kn, bp, axis, inv_freq, 1, 1, d, rd, 1.0f);
            float s = 0.0f;
            for (int32_t h = 0; h < nq; h++) {
                float dot = 0.0f;
                for (int32_t i = 0; i < d; i++) dot += qp[((size_t)r * nq + h) * d + i] * kn[i];
                if (dot > 0) s += dot;
            }
            sref[(size_t)r * max_blocks + b] = s / sqrtf((float)d);
            const double err = fabs(scp[(size_t)r * max_blocks + b] - sref[(size_t)r * max_blocks + b]);
            if (err > worst) worst = err;
            compared++;
        }
    }
    printf("  %-28s max |diff| %.2e over %d (row, block) scores\n", "qsa_scores", worst, compared);
    CHECK(worst < 1e-4, "qsa_scores: max |diff| %.3g", worst);

    /* select on random distinct scores: top-k blocks plus the tail */
    qw_buf mask = mkbuf((size_t)rows * max_ctx);
    qw_buf qlist = mkbuf((size_t)rows * (1 + qw_qsa_list_cap(2, ratio)) * 4);
    float *scr = qw_buf_contents(sc);
    fill_random(scr, (size_t)rows * max_blocks, 53);
    float *keep = malloc((size_t)rows * max_blocks * 4);
    memcpy(keep, scr, (size_t)rows * max_blocks * 4);
    const int32_t block_topk = 2;
    c = qw_cmd_begin();
    qw_op_qsa_select(c, qw_ref_at(mask, 0), qw_ref_at(qlist, 0), qw_ref_at(sc, 0), rows, ratio, base_pos,
                     block_topk, max_ctx, max_blocks);
    run(c, "qsa_select");
    const uint8_t *mp = qw_buf_contents(mask);
    int32_t mask_bad = 0;
    for (int32_t r = 0; r < rows; r++) {
        const int32_t n_keys = base_pos + r + 1, n_blocks = n_keys / ratio;
        uint8_t ref[64] = { 0 };
        for (int32_t t = n_blocks * ratio; t < n_keys; t++) ref[t] = 1;
        float *s = malloc((size_t)n_blocks * 4);
        memcpy(s, keep + (size_t)r * max_blocks, (size_t)n_blocks * 4);
        const int32_t take = block_topk < n_blocks ? block_topk : n_blocks;
        for (int32_t n = 0; n < take; n++) {
            int32_t best = -1;
            for (int32_t b = 0; b < n_blocks; b++) if (s[b] > -FLT_MAX && (best < 0 || s[b] > s[best])) best = b;
            for (int32_t t = 0; t < ratio; t++) ref[best * ratio + t] = 1;
            s[best] = -FLT_MAX;
        }
        for (int32_t t = 0; t < n_keys; t++) if ((mp[(size_t)r * max_ctx + t] != 0) != (ref[t] != 0)) mask_bad++;
        free(s);
    }
    printf("  %-28s mismatches %d\n", "qsa_select", mask_bad);
    CHECK(mask_bad == 0, "qsa_select: %d mask entries differ", mask_bad);
    const int32_t list_bad = list_vs_mask(qw_buf_contents(qlist), mp, rows, base_pos, max_ctx,
                                          qw_qsa_list_cap(block_topk, ratio));
    printf("  %-28s mismatches %d\n", "qsa_select position list", list_bad);
    CHECK(list_bad == 0, "qsa_select: the position list disagrees with the mask in %d places", list_bad);

    /* masked attention against a scalar softmax over fp16-rounded K/V */
    const int32_t QH = cfg->num_attention_heads, KVH = cfg->num_key_value_heads, D = cfg->head_dim;
    const int32_t n_keys_max = base_pos + rows;
    qw_buf q = mkbuf((size_t)rows * QH * D * 4), k = mkbuf((size_t)n_keys_max * KVH * D * 4), v = mkbuf((size_t)n_keys_max * KVH * D * 4);
    qw_buf kc = mkbuf((size_t)KVH * max_ctx * D * 2), vc = mkbuf((size_t)KVH * max_ctx * D * 2), out = mkbuf((size_t)rows * QH * D * 4);
    float *qq = qw_buf_contents(q), *kk = qw_buf_contents(k), *vv = qw_buf_contents(v);
    fill_random(qq, (size_t)rows * QH * D, 61); fill_random(kk, (size_t)n_keys_max * KVH * D, 62); fill_random(vv, (size_t)n_keys_max * KVH * D, 63);
    qw_cpu_kv_write(qw_buf_contents(kc), qw_buf_contents(vc), kk, vv, n_keys_max, KVH, D, max_ctx, 0);
    const float scale = 1.0f / sqrtf((float)D);
    c = qw_cmd_begin();
    qw_op_attn_masked(c, qw_ref_at(out, 0), qw_ref_at(q, 0), qw_ref_at(kc, 0), qw_ref_at(vc, 0), qw_ref_at(qlist, 0),
                      rows, QH, KVH, D, max_ctx, base_pos, scale, block_topk, ratio);
    run(c, "attn_masked");
    float *aref = calloc((size_t)rows * QH * D, 4);
    const uint16_t *kcp = qw_buf_contents(kc), *vcp = qw_buf_contents(vc);
    float probs[64];
    for (int32_t r = 0; r < rows; r++) for (int32_t h = 0; h < QH; h++) {
        const int32_t kvh = h / (QH / KVH), n_keys = base_pos + r + 1;
        const float *qv = qq + ((size_t)r * QH + h) * D;
        float m = -FLT_MAX;
        for (int32_t t = 0; t < n_keys; t++) {
            if (!mp[(size_t)r * max_ctx + t]) { probs[t] = -FLT_MAX; continue; }
            float sdot = 0.0f;
            for (int32_t i = 0; i < D; i++) sdot += qv[i] * scale * qw_f16_to_f32_c(kcp[((size_t)kvh * max_ctx + t) * D + i]);
            probs[t] = sdot; if (sdot > m) m = sdot;
        }
        float sum = 0.0f;
        for (int32_t t = 0; t < n_keys; t++) { probs[t] = mp[(size_t)r * max_ctx + t] ? expf(probs[t] - m) : 0.0f; sum += probs[t]; }
        float *o = aref + ((size_t)r * QH + h) * D;
        for (int32_t t = 0; t < n_keys; t++) {
            if (!mp[(size_t)r * max_ctx + t]) continue;
            for (int32_t i = 0; i < D; i++) o[i] += probs[t] / sum * qw_f16_to_f32_c(vcp[((size_t)kvh * max_ctx + t) * D + i]);
        }
    }
    report("attn_masked", qw_buf_contents(out), aref, (size_t)rows * QH * D, 1e-4);

    free(sref); free(keep); free(aref);
    qw_buf_free(qn); qw_buf_free(ik); qw_buf_free(sc); qw_buf_free(invf); qw_buf_free(mask); qw_buf_free(qlist);
    qw_buf_free(q); qw_buf_free(k); qw_buf_free(v); qw_buf_free(kc); qw_buf_free(vc); qw_buf_free(out);
}

/* ---- the reused ops, at this family's shapes ---------------------------------
 *
 * The dense bf16 matvec served only the draft head before, at a width of
 * thousands; the mixers call it with n = 4 and the shared-expert gate with
 * n = 1.  The quantised matmul is called at the mixer's narrow shapes. */
static void test_reused(qwasar_engine *e) {
    static const struct { int32_t k, n, rows; } shapes[] = {
        { 64, 1, 1 }, { 64, 8, 1 }, { 256, 4, 1 }, { 256, 4, 5 }, { 64, 8, 7 }, { 2560, 512, 3 },
        /* the real model's block-inject and shared-expert gate: the small-n kernel */
        { 10240, 4, 1 }, { 10240, 4, 256 }, { 2560, 1, 5 },
    };
    for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
        const int32_t k = shapes[i].k, n = shapes[i].n, rows = shapes[i].rows;
        qw_buf x = mkbuf((size_t)rows * k * 4), w = mkbuf((size_t)n * k * 2), y = mkbuf((size_t)rows * n * 4);
        float *xp = qw_buf_contents(x);
        uint16_t *wp = qw_buf_contents(w);
        fill_random(xp, (size_t)rows * k, 71 + (uint32_t)i);
        for (int32_t j = 0; j < n * k; j++) { float t; fill_random(&t, 1, 900 + (uint32_t)j + 7 * (uint32_t)i); wp[j] = f2bf(t); }
        qw_cmd c = qw_cmd_begin();
        qw_op_dmat_bf16(c, qw_ref_at(y, 0), qw_ref_at(x, 0), qw_ref_at(w, 0), k, n, rows);
        run(c, "dmat_bf16");
        float *ref = malloc((size_t)rows * n * 4);
        qw_cpu_dmv_bf16(ref, xp, wp, k, n, rows);
        char label[64];
        snprintf(label, sizeof label, "dmat_bf16 k=%d n=%d rows=%d", k, n, rows);
        report(label, qw_buf_contents(y), ref, (size_t)rows * n, 1e-4);
        free(ref);
        qw_buf_free(x); qw_buf_free(w); qw_buf_free(y);
    }

    const qw_layer *L = qwasar_engine_layer(e, 0);
    const qw_qlinear *qs[] = { &L->attn_hc.mix_down, &L->attn_hc.mix_up, &L->in_proj_qkv, &L->moe.sh_gate };
    const char *names[] = { "mix_down", "mix_up", "in_proj_qkv", "sh_gate" };
    static const int32_t rowsets[] = { 1, 5, 32 };
    for (size_t i = 0; i < 4; i++)
        for (size_t ri = 0; ri < 3; ri++) {
            const qw_qlinear *q = qs[i];
            const int32_t rows = rowsets[ri], k = q->in_features, n = q->out_features;
            qw_buf x = mkbuf((size_t)rows * k * 4), y = mkbuf((size_t)rows * n * 4);
            float *xp = qw_buf_contents(x);
            fill_random(xp, (size_t)rows * k, 81 + (uint32_t)i);
            qw_cmd c = qw_cmd_begin();
            qw_op_qmat_q4(c, qw_ref_at(y, 0), qw_ref_at(x, 0), qw_tensor_ref(q->weight), qw_tensor_ref(q->scales),
                          qw_tensor_ref(q->biases), k, n, rows, q->group_size);
            run(c, "qmat_q4");
            float *ref = malloc((size_t)rows * n * 4);
            qw_cpu_qmv_q4(ref, xp, qw_tensor_data(q->weight), qw_tensor_data(q->scales), qw_tensor_data(q->biases), k, n, rows, q->group_size);
            char label[64];
            snprintf(label, sizeof label, "qmat_q4 %s rows=%d", names[i], rows);
            /* From QW_QMM_MIN_ROWS the tiled matmul runs, with fp16 operand
             * tiles by design (metal/qmm.metal): ~2e-4, not 1e-7. */
            report(label, qw_buf_contents(y), ref, (size_t)rows * n, rows >= QW_QMM_MIN_ROWS ? 1e-3 : 1e-4);
            free(ref);
            qw_buf_free(x); qw_buf_free(y);
        }
}

/* Block selection at the real model's scale: thousands of blocks, a budget
 * of 512, and scores rounded coarsely so that many tie at the cut -- where a
 * selection is most likely to be subtly wrong.  Held to a plain sort: score
 * descending, index ascending. */
static int cmp_desc_then_index(const void *pa, const void *pb, void *ctx) {
    const float *sc = ctx;
    const int a = *(const int *)pa, b = *(const int *)pb;
    if (sc[a] != sc[b]) return sc[a] > sc[b] ? -1 : 1;
    return a - b;
}

static void test_select_scale(void) {
    const int32_t ratio = 4, topk = 512;
    static const int32_t ctxs[] = { 2047, 2051, 2052, 4164, 9000, 40001 };
    for (size_t ci = 0; ci < sizeof ctxs / sizeof *ctxs; ci++) {
        const int32_t rows = 3, base = ctxs[ci], max_ctx = base + rows + 8;
        const int32_t max_blocks = max_ctx / ratio;
        qw_buf sb = mkbuf((size_t)rows * max_blocks * 4), mb = mkbuf((size_t)rows * max_ctx);
        float *sc = qw_buf_contents(sb);
        uint32_t st = 1234567u + (uint32_t)ci;
        for (int32_t i = 0; i < rows * max_blocks; i++) {
            st = st * 1664525u + 1013904223u;
            sc[i] = (float)((st >> 8) % 97) * 0.25f;     /* 97 levels: ties everywhere */
        }
        float *copy = malloc((size_t)rows * max_blocks * 4);
        memcpy(copy, sc, (size_t)rows * max_blocks * 4);
        qw_cmd c = qw_cmd_begin();
        qw_buf lb = mkbuf((size_t)rows * (1 + qw_qsa_list_cap(topk, ratio)) * 4);
        qw_op_qsa_select(c, qw_ref_at(mb, 0), qw_ref_at(lb, 0), qw_ref_at(sb, 0), rows, ratio, base, topk,
                         max_ctx, max_blocks);
        run(c, "qsa_select at scale");
        const uint8_t *m = qw_buf_contents(mb);
        const int32_t lbad = list_vs_mask(qw_buf_contents(lb), m, rows, base, max_ctx,
                                          qw_qsa_list_cap(topk, ratio));
        CHECK(lbad == 0, "qsa_select at scale: the position list disagrees with the mask in %d places", lbad);
        qw_buf_free(lb);
        int32_t bad = 0;
        int *order = malloc((size_t)max_blocks * sizeof *order);
        uint8_t *want = malloc((size_t)max_ctx);
        for (int32_t r = 0; r < rows; r++) {
            const int32_t n_keys = base + r + 1, n_blocks = n_keys / ratio;
            const float *row = copy + (size_t)r * max_blocks;
            for (int32_t b = 0; b < n_blocks; b++) order[b] = b;
            /* insertion sort: qsort_r's argument order differs by platform */
            for (int32_t i = 1; i < n_blocks; i++) {
                const int v = order[i];
                int32_t j = i - 1;
                while (j >= 0 && cmp_desc_then_index(&order[j], &v, (void *)row) > 0) { order[j + 1] = order[j]; j--; }
                order[j + 1] = v;
            }
            memset(want, 0, (size_t)n_keys);
            for (int32_t t = n_blocks * ratio; t < n_keys; t++) want[t] = 1;
            const int32_t take = n_blocks < topk ? n_blocks : topk;
            for (int32_t i = 0; i < take; i++)
                for (int32_t t = 0; t < ratio; t++) want[order[i] * ratio + t] = 1;
            for (int32_t t = 0; t < n_keys; t++)
                if ((m[(size_t)r * max_ctx + t] != 0) != (want[t] != 0)) bad++;
        }
        char label[64];
        snprintf(label, sizeof label, "qsa_select %d keys", base + rows);
        printf("  %-28s mismatches %d\n", label, bad);
        CHECK(bad == 0, "%s: %d mask entries differ from a sort", label, bad);
        free(order); free(want); free(copy);
        qw_buf_free(sb); qw_buf_free(mb);
    }
}

/* One token's matvec at the real model's few-output shapes, where it splits
 * K across a threadgroup (metal/qmv.metal), against scalar code. */
static void test_splitk(void) {
    static const struct { int32_t n, k; } shapes[] = { { 320, 10240 }, { 48, 2560 }, { 2560, 6144 },
                                                       { 640, 2560 }, { 4096, 2048 }, { 7, 4096 } };
    for (int gi = 0; gi < 2; gi++)
        for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
            const int32_t n = shapes[i].n, k = shapes[i].k, G = gi ? 32 : 64, groups = k / G;
            qw_buf wb = mkbuf((size_t)n * k / 2), sb = mkbuf((size_t)n * groups * 2),
                   bb = mkbuf((size_t)n * groups * 2), xb = mkbuf((size_t)k * 4), yb = mkbuf((size_t)n * 4);
            uint32_t *wp = qw_buf_contents(wb);
            uint16_t *sp = qw_buf_contents(sb), *bp = qw_buf_contents(bb);
            uint32_t st = 7u + (uint32_t)i * 31u + (uint32_t)gi;
            for (size_t j = 0; j < (size_t)n * k / 8; j++) { st = st * 1664525u + 1013904223u; wp[j] = st; }
            for (size_t j = 0; j < (size_t)n * groups; j++) {
                st = st * 1664525u + 1013904223u;
                sp[j] = f2bf(0.01f + (float)(st >> 24) * 1e-4f);
                bp[j] = f2bf(-0.05f + (float)((st >> 8) & 255) * 4e-4f);
            }
            float *xp = qw_buf_contents(xb);
            fill_random(xp, (size_t)k, 41 + (uint32_t)i);
            qw_cmd c = qw_cmd_begin();
            qw_op_qmat_q4(c, qw_ref_at(yb, 0), qw_ref_at(xb, 0), qw_ref_at(wb, 0), qw_ref_at(sb, 0),
                          qw_ref_at(bb, 0), k, n, 1, G);
            run(c, "split-k matvec");
            float *ref = malloc((size_t)n * 4);
            qw_cpu_qmv_q4(ref, xp, wp, sp, bp, k, n, 1, G);
            char label[64];
            snprintf(label, sizeof label, "matvec %dx%d g%d", n, k, G);
            report(label, qw_buf_contents(yb), ref, (size_t)n, 1e-5);
            free(ref);
            qw_buf_free(wb); qw_buf_free(sb); qw_buf_free(bb); qw_buf_free(xb); qw_buf_free(yb);
        }
}

/* Same-input matvecs in one dispatch (qw_op_qmv_q4_multi): wide parts
 * (> 4096 rows, whole rows per simdgroup) beside narrow split ones, and
 * part sizes that leave a threadgroup's rows partly empty. */
static void test_multi(void) {
    static const int32_t sets[][4] = { { 10240, 6144, 48, 48 }, { 4100, 512, 7, 0 }, { 640, 640, 0, 0 } };
    const int32_t k = 2560;
    for (int gi = 0; gi < 2; gi++)
        for (size_t si = 0; si < sizeof sets / sizeof *sets; si++) {
            const int32_t G = gi ? 32 : 64, groups = k / G;
            int32_t count = 0;
            while (count < 4 && sets[si][count]) count++;
            qw_buf wb[4], sb[4], bb[4], yb[4], xb = mkbuf((size_t)k * 4);
            qw_qmv_part parts[4];
            uint32_t st = 5u + (uint32_t)si * 13u + (uint32_t)gi;
            for (int32_t i = 0; i < count; i++) {
                const int32_t n = sets[si][i];
                wb[i] = mkbuf((size_t)n * k / 2); sb[i] = mkbuf((size_t)n * groups * 2);
                bb[i] = mkbuf((size_t)n * groups * 2); yb[i] = mkbuf((size_t)n * 4);
                uint32_t *wp = qw_buf_contents(wb[i]);
                uint16_t *sp = qw_buf_contents(sb[i]), *bp = qw_buf_contents(bb[i]);
                for (size_t j = 0; j < (size_t)n * k / 8; j++) { st = st * 1664525u + 1013904223u; wp[j] = st; }
                for (size_t j = 0; j < (size_t)n * groups; j++) {
                    st = st * 1664525u + 1013904223u;
                    sp[j] = f2bf(0.01f + (float)(st >> 24) * 1e-4f);
                    bp[j] = f2bf(-0.05f + (float)((st >> 8) & 255) * 4e-4f);
                }
                parts[i] = (qw_qmv_part){ qw_ref_at(yb[i], 0), qw_ref_at(wb[i], 0), qw_ref_at(sb[i], 0),
                                          qw_ref_at(bb[i], 0), n };
            }
            float *xp = qw_buf_contents(xb);
            fill_random(xp, (size_t)k, 91 + (uint32_t)si);
            qw_cmd c = qw_cmd_begin();
            CHECK(qw_op_qmv_q4_multi(c, qw_ref_at(xb, 0), k, G, count, parts), "multi not encoded");
            run(c, "multi matvec");
            for (int32_t i = 0; i < count; i++) {
                const int32_t n = sets[si][i];
                float *ref = malloc((size_t)n * 4);
                qw_cpu_qmv_q4(ref, xp, qw_buf_contents(wb[i]), qw_buf_contents(sb[i]),
                              qw_buf_contents(bb[i]), k, n, 1, G);
                char label[64];
                snprintf(label, sizeof label, "multi %d/%d %dx%d g%d", i + 1, count, n, k, G);
                report(label, qw_buf_contents(yb[i]), ref, (size_t)n, 1e-5);
                free(ref);
                qw_buf_free(wb[i]); qw_buf_free(sb[i]); qw_buf_free(bb[i]); qw_buf_free(yb[i]);
            }
            qw_buf_free(xb);
        }
}

/* ---- fused decode kernels, against the ops they replace ------------------- */



/* Random 4-bit weights, n rows of k, as the generators above. */
static void mkq4(int32_t n, int32_t k, int32_t G, uint32_t st, qw_buf *w, qw_buf *sc, qw_buf *bi) {
    const size_t groups = (size_t)k / G;
    *w = mkbuf((size_t)n * k / 2); *sc = mkbuf((size_t)n * groups * 2); *bi = mkbuf((size_t)n * groups * 2);
    uint32_t *wp = qw_buf_contents(*w);
    uint16_t *sp = qw_buf_contents(*sc), *bp = qw_buf_contents(*bi);
    for (size_t j = 0; j < (size_t)n * k / 8; j++) { st = st * 1664525u + 1013904223u; wp[j] = st; }
    for (size_t j = 0; j < (size_t)n * groups; j++) {
        st = st * 1664525u + 1013904223u;
        sp[j] = f2bf(0.01f + (float)(st >> 24) * 1e-4f);
        bp[j] = f2bf(-0.05f + (float)((st >> 8) & 255) * 4e-4f);
    }
}

static qw_ref qw_off(qw_buf b, size_t elems) { return qw_ref_at(b, elems * 4); }

static qw_buf copybuf(qw_buf b, size_t bytes) {
    qw_buf c = mkbuf(bytes);
    memcpy(qw_buf_contents(c), qw_buf_contents(b), bytes);
    return c;
}

/* Prefill matmuls too narrow to fill the GPU with tiles split K across
 * threadgroups and sum the slices (qw_qmm_q4_splitk): the mixer's down
 * projection and the delta layer's 48-row gate projections, at a chunk's
 * worth of rows, against the cpu.  Operands are staged in half, as in every
 * matmul tile, hence the tolerance. */
static void test_qmm_splitk(void) {
    static const struct { int32_t n, k, rows; } shapes[] = { { 320, 10240, 256 }, { 48, 2560, 1024 }, { 48, 2560, 100 } };
    for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
        const int32_t n = shapes[i].n, k = shapes[i].k, rows = shapes[i].rows, G = 32;
        qw_buf w, sc, bi;
        mkq4(n, k, G, 51 + (uint32_t)i, &w, &sc, &bi);
        qw_buf xb = mkbuf((size_t)rows * k * 4), yb = mkbuf((size_t)rows * n * 4);
        float *xp = qw_buf_contents(xb);
        fill_random(xp, (size_t)rows * k, 61 + (uint32_t)i);
        qw_cmd c = qw_cmd_begin();
        qw_op_qmat_q4(c, qw_ref_at(yb, 0), qw_ref_at(xb, 0), qw_ref_at(w, 0), qw_ref_at(sc, 0),
                      qw_ref_at(bi, 0), k, n, rows, G);
        run(c, "split-k matmul");
        float *ref = malloc((size_t)rows * n * 4);
        qw_cpu_qmv_q4(ref, xp, qw_buf_contents(w), qw_buf_contents(sc), qw_buf_contents(bi), k, n, rows, G);
        char label[64];
        snprintf(label, sizeof label, "matmul %dx%d, %d rows", n, k, rows);
        report(label, qw_buf_contents(yb), ref, (size_t)rows * n, 5e-4);
        free(ref);
        qw_buf_free(w); qw_buf_free(sc); qw_buf_free(bi); qw_buf_free(xb); qw_buf_free(yb);
    }
}

static void test_fused(void) {
    const int32_t G = 32;
    char label[64];

    /* down projection of swiglu(gate, up): one matrix, and a bank in both
     * gate/up layouts (split halves; interleaved per pair) */
    {
        const int32_t k = 640, n = 2560, rows = 3, E = 16, K = 10, pairs = 10;
        qw_buf w, sc, bi, wb, sb, bb;
        mkq4(n, k, G, 11, &w, &sc, &bi);
        mkq4(E * n, k, G, 12, &wb, &sb, &bb);
        qw_buf gu = mkbuf((size_t)2 * pairs * k * 4), act = mkbuf((size_t)pairs * k * 4);
        qw_buf y1 = mkbuf((size_t)pairs * n * 4), y2 = mkbuf((size_t)pairs * n * 4);
        qw_buf idx = mkbuf((size_t)pairs * 4);
        fill_random(qw_buf_contents(gu), (size_t)2 * pairs * k, 13);
        int32_t *ip = qw_buf_contents(idx);
        for (int32_t p = 0; p < pairs; p++) ip[p] = (p * 5 + 2) % E;
        const qw_ref g = qw_ref_at(gu, 0);

        qw_cmd c = qw_cmd_begin();
        qw_op_swiglu(c, qw_ref_at(act, 0), g, qw_off(gu, (size_t)rows * k), rows * k);
        qw_op_qmat_q4(c, qw_ref_at(y1, 0), qw_ref_at(act, 0), qw_ref_at(w, 0), qw_ref_at(sc, 0),
                      qw_ref_at(bi, 0), k, n, rows, G);
        qw_op_qmv_q4_swiglu(c, qw_ref_at(y2, 0), g, qw_off(gu, (size_t)rows * k), k, qw_ref_at(NULL, 0),
                            qw_ref_at(w, 0), qw_ref_at(sc, 0), qw_ref_at(bi, 0), k, n, rows, G);
        run(c, "swiglu matvec");
        report("swiglu . matvec", qw_buf_contents(y2), qw_buf_contents(y1), (size_t)rows * n, 1e-5);

        for (int layout = 0; layout < 2; layout++) {
            c = qw_cmd_begin();
            const qw_ref u = layout ? qw_off(gu, (size_t)k) : qw_off(gu, (size_t)pairs * k);
            const int32_t stride = layout ? 2 * k : k;
            if (layout) qw_op_swiglu_split(c, qw_ref_at(act, 0), g, pairs, k);
            else qw_op_swiglu(c, qw_ref_at(act, 0), g, u, pairs * k);
            qw_op_qmv_q4_bank(c, qw_ref_at(y1, 0), qw_ref_at(act, 0), qw_ref_at(idx, 0), qw_ref_at(wb, 0),
                              qw_ref_at(sb, 0), qw_ref_at(bb, 0), k, n, pairs, K, true, G);
            qw_op_qmv_q4_swiglu(c, qw_ref_at(y2, 0), g, u, stride, qw_ref_at(idx, 0), qw_ref_at(wb, 0),
                                qw_ref_at(sb, 0), qw_ref_at(bb, 0), k, n, pairs, G);
            run(c, "swiglu bank");
            snprintf(label, sizeof label, "swiglu . bank (%s)", layout ? "interleaved" : "split");
            report(label, qw_buf_contents(y2), qw_buf_contents(y1), (size_t)pairs * n, 1e-5);
        }
        qw_buf_free(w); qw_buf_free(sc); qw_buf_free(bi); qw_buf_free(wb); qw_buf_free(sb); qw_buf_free(bb);
        qw_buf_free(gu); qw_buf_free(act); qw_buf_free(y1); qw_buf_free(y2); qw_buf_free(idx);
    }

    /* combine + the shared expert's sigmoid gate + the add */
    {
        const int32_t rows = 3, K = 10, H = 2560;
        qw_buf y = mkbuf((size_t)rows * K * H * 4), w = mkbuf((size_t)rows * K * 4);
        qw_buf sh = mkbuf((size_t)rows * H * 4), g = mkbuf((size_t)rows * 4);
        qw_buf o1 = mkbuf((size_t)rows * H * 4), o2 = mkbuf((size_t)rows * H * 4);
        fill_random(qw_buf_contents(y), (size_t)rows * K * H, 21);
        fill_random(qw_buf_contents(w), (size_t)rows * K, 22);
        fill_random(qw_buf_contents(sh), (size_t)rows * H, 23);
        fill_random(qw_buf_contents(g), (size_t)rows, 24);
        qw_buf sh1 = copybuf(sh, (size_t)rows * H * 4);
        qw_cmd c = qw_cmd_begin();
        qw_op_moe_combine_shared(c, qw_ref_at(o2, 0), qw_ref_at(y, 0), qw_ref_at(w, 0), qw_ref_at(sh, 0),
                                 qw_ref_at(g, 0), rows, K, H);
        qw_op_moe_combine(c, qw_ref_at(o1, 0), qw_ref_at(y, 0), qw_ref_at(w, 0), rows, K, H);
        qw_op_scale_rows_sigmoid(c, qw_ref_at(sh1, 0), qw_ref_at(g, 0), rows, H);
        qw_op_add_inplace(c, qw_ref_at(o1, 0), qw_ref_at(sh1, 0), rows * H);
        run(c, "combine shared");
        report("combine + shared gate", qw_buf_contents(o2), qw_buf_contents(o1), (size_t)rows * H, 1e-6);
        qw_buf_free(y); qw_buf_free(w); qw_buf_free(sh); qw_buf_free(g); qw_buf_free(o1);
        qw_buf_free(o2); qw_buf_free(sh1);
    }

    /* hyper-connections: inject then norm; up-projection, silu and mix */
    {
        const int32_t rows = 3, H = 2560, S = 4, HH = S * H, R = 320;
        qw_buf h4 = mkbuf((size_t)rows * HH * 4), out = mkbuf((size_t)rows * H * 4);
        qw_buf inj = mkbuf((size_t)rows * S * 4), nw = mkbuf((size_t)HH * 2);
        fill_random(qw_buf_contents(h4), (size_t)rows * HH, 31);
        fill_random(qw_buf_contents(out), (size_t)rows * H, 32);
        fill_random(qw_buf_contents(inj), (size_t)rows * S, 33);
        uint16_t *nwp = qw_buf_contents(nw);
        for (int32_t i = 0; i < HH; i++) { float t; fill_random(&t, 1, 300 + i); nwp[i] = f2bf(1.0f + 0.1f * t); }
        qw_buf h4b = copybuf(h4, (size_t)rows * HH * 4);
        qw_buf n1 = mkbuf((size_t)rows * HH * 4), n2 = mkbuf((size_t)rows * HH * 4);
        qw_cmd c = qw_cmd_begin();
        qw_op_hc_inject(c, qw_ref_at(h4, 0), qw_ref_at(out, 0), qw_ref_at(inj, 0), rows, H, S);
        qw_op_rms_norm_grouped(c, qw_ref_at(n1, 0), qw_ref_at(h4, 0), qw_ref_at(nw, 0), H, S, rows, 1e-6f);
        qw_op_hc_inject_norm(c, qw_ref_at(h4b, 0), qw_ref_at(out, 0), qw_ref_at(inj, 0), qw_ref_at(nw, 0),
                             qw_ref_at(n2, 0), rows, H, S, 1e-6f);
        run(c, "inject norm");
        report("hc inject + norm: streams", qw_buf_contents(h4b), qw_buf_contents(h4), (size_t)rows * HH, 1e-6);
        report("hc inject + norm: normed", qw_buf_contents(n2), qw_buf_contents(n1), (size_t)rows * HH, 1e-5);

        qw_buf w, sc, bi;
        mkq4(HH, R, G, 34, &w, &sc, &bi);
        qw_buf d = mkbuf((size_t)rows * R * 4), m = mkbuf((size_t)rows * HH * 4);
        qw_buf x1 = mkbuf((size_t)rows * H * 4), x2 = mkbuf((size_t)rows * H * 4);
        fill_random(qw_buf_contents(d), (size_t)rows * R, 35);
        qw_buf d1 = copybuf(d, (size_t)rows * R * 4);
        for (int32_t r = 1; r <= rows; r += rows - 1) {
            c = qw_cmd_begin();
            memcpy(qw_buf_contents(d1), qw_buf_contents(d), (size_t)rows * R * 4);
            qw_op_silu_scale(c, qw_ref_at(d1, 0), r * R, 0.25f);
            qw_op_qmat_q4(c, qw_ref_at(m, 0), qw_ref_at(d1, 0), qw_ref_at(w, 0), qw_ref_at(sc, 0),
                          qw_ref_at(bi, 0), R, HH, r, G);
            qw_op_hc_mix(c, qw_ref_at(x1, 0), qw_ref_at(n1, 0), qw_ref_at(m, 0), r, H, S);
            CHECK(qw_op_hc_mix_up(c, qw_ref_at(x2, 0), qw_ref_at(d, 0), qw_ref_at(n1, 0), qw_ref_at(w, 0),
                                  qw_ref_at(sc, 0), qw_ref_at(bi, 0), R, H, S, r, 0.25f, G),
                  "hc mix up not encoded");
            run(c, "mix up");
            snprintf(label, sizeof label, "hc up . silu . mix, %d row%s", r, r > 1 ? "s" : "");
            report(label, qw_buf_contents(x2), qw_buf_contents(x1), (size_t)r * H, 1e-5);
        }
        qw_buf_free(h4); qw_buf_free(out); qw_buf_free(inj); qw_buf_free(nw); qw_buf_free(h4b);
        qw_buf_free(n1); qw_buf_free(n2); qw_buf_free(w); qw_buf_free(sc); qw_buf_free(bi);
        qw_buf_free(d); qw_buf_free(m); qw_buf_free(x1); qw_buf_free(x2); qw_buf_free(d1);
    }

    /* the delta recurrence normalising q, k and computing its gates itself */
    {
        const int32_t hk = 2, hv = 4, dk = 128, dv = 128, rows = 3;
        const size_t qn = (size_t)rows * hk * dk, vn = (size_t)rows * hv * dv, sn = (size_t)hv * dv * dk;
        qw_buf q = mkbuf(qn * 4), k = mkbuf(qn * 4), v = mkbuf(vn * 4);
        qw_buf a = mkbuf((size_t)rows * hv * 4), b = mkbuf((size_t)rows * hv * 4);
        qw_buf Al = mkbuf((size_t)hv * 2), dt = mkbuf((size_t)hv * 2);
        qw_buf st1 = mkbuf(sn * 4), g = mkbuf((size_t)rows * hv * 4), beta = mkbuf((size_t)rows * hv * 4);
        qw_buf y1 = mkbuf(vn * 4), y2 = mkbuf(vn * 4);
        fill_random(qw_buf_contents(q), qn, 41); fill_random(qw_buf_contents(k), qn, 42);
        fill_random(qw_buf_contents(v), vn, 43); fill_random(qw_buf_contents(a), (size_t)rows * hv, 44);
        fill_random(qw_buf_contents(b), (size_t)rows * hv, 45);
        fill_random(qw_buf_contents(st1), sn, 46);
        uint16_t *alp = qw_buf_contents(Al), *dtp = qw_buf_contents(dt);
        for (int32_t h = 0; h < hv; h++) { alp[h] = f2bf(-0.5f + 0.3f * h); dtp[h] = f2bf(0.1f * h - 0.2f); }
        qw_buf st2 = copybuf(st1, sn * 4), q1 = copybuf(q, qn * 4), k1 = copybuf(k, qn * 4);
        const float eps = 1e-6f / dk;
        qw_cmd c = qw_cmd_begin();
        qw_op_rms_norm(c, qw_ref_at(q1, 0), qw_ref_at(q1, 0), qw_ref_at(NULL, 0), dk, rows * hk, eps, 1.0f / dk);
        qw_op_rms_norm(c, qw_ref_at(k1, 0), qw_ref_at(k1, 0), qw_ref_at(NULL, 0), dk, rows * hk, eps,
                       1.0f / sqrtf((float)dk));
        qw_op_gdn_gates(c, qw_ref_at(g, 0), qw_ref_at(beta, 0), qw_ref_at(a, 0), qw_ref_at(b, 0),
                        qw_ref_at(Al, 0), qw_ref_at(dt, 0), hv, rows);
        qw_op_gated_delta(c, qw_ref_at(y1, 0), qw_ref_at(q1, 0), qw_ref_at(k1, 0), qw_ref_at(v, 0),
                          qw_ref_at(g, 0), qw_ref_at(beta, 0), qw_ref_at(st1, 0), hk, hv, dk, dv, rows,
                          qw_ref_at(NULL, 0), 0, 0);
        const qw_gdn_prep prep = { qw_ref_at(a, 0), qw_ref_at(b, 0), qw_ref_at(Al, 0), qw_ref_at(dt, 0),
                                   eps, 1.0f / dk, 1.0f / sqrtf((float)dk) };
        qw_op_gated_delta_prep(c, qw_ref_at(y2, 0), qw_ref_at(q, 0), qw_ref_at(k, 0), qw_ref_at(v, 0), &prep,
                               qw_ref_at(st2, 0), hk, hv, dk, dv, rows, qw_ref_at(NULL, 0), 0, 0);
        run(c, "gated delta prep");
        report("delta, norms and gates inside: y", qw_buf_contents(y2), qw_buf_contents(y1), vn, 1e-5);
        report("delta, norms and gates inside: state", qw_buf_contents(st2), qw_buf_contents(st1), sn, 1e-5);
        qw_buf bufs[] = { q, k, v, a, b, Al, dt, st1, g, beta, y1, y2, st2, q1, k1 };
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) qw_buf_free(bufs[i]);
    }
}

/* The decode banks with the input split across a threadgroup (k >= 2048),
 * one bank and two at once (gate and up), against the cpu matvec on each
 * pair's expert.  Two tokens, so p / K picks the input. */
static void test_bank_splitk(void) {
    const int32_t E = 16, k = 2560, n = 640, K = 10, rows = 2, pairs = rows * K;
    for (int gi = 0; gi < 2; gi++) {
        const int32_t G = gi ? 32 : 64, words = k / 8, groups = k / G;
        qw_buf wb[2], sb[2], bb[2];
        uint32_t st = 17u + (uint32_t)gi;
        for (int b = 0; b < 2; b++) {
            wb[b] = mkbuf((size_t)E * n * words * 4);
            sb[b] = mkbuf((size_t)E * n * groups * 2);
            bb[b] = mkbuf((size_t)E * n * groups * 2);
            uint32_t *wp = qw_buf_contents(wb[b]);
            uint16_t *sp = qw_buf_contents(sb[b]), *bp = qw_buf_contents(bb[b]);
            for (size_t i = 0; i < (size_t)E * n * words; i++) { st = st * 1664525u + 1013904223u; wp[i] = st; }
            for (size_t i = 0; i < (size_t)E * n * groups; i++) {
                st = st * 1664525u + 1013904223u;
                sp[i] = f2bf(0.01f + (float)(st >> 24) * 1e-4f);
                bp[i] = f2bf(-0.05f + (float)((st >> 8) & 255) * 4e-4f);
            }
        }
        qw_buf xb = mkbuf((size_t)rows * k * 4), ib = mkbuf((size_t)pairs * 4);
        qw_buf y1 = mkbuf((size_t)pairs * n * 4), y2 = mkbuf((size_t)2 * pairs * n * 4);
        float *xp = qw_buf_contents(xb);
        int32_t *ip = qw_buf_contents(ib);
        fill_random(xp, (size_t)rows * k, 71 + (uint32_t)gi);
        for (int32_t p = 0; p < pairs; p++) ip[p] = (p * 7 + 3) % E;
        qw_cmd c = qw_cmd_begin();
        qw_op_qmv_q4_bank(c, qw_ref_at(y1, 0), qw_ref_at(xb, 0), qw_ref_at(ib, 0), qw_ref_at(wb[0], 0),
                          qw_ref_at(sb[0], 0), qw_ref_at(bb[0], 0), k, n, pairs, K, false, G);
        CHECK(qw_op_qmv_q4_bank2(c, qw_ref_at(y2, 0), qw_ref_at(xb, 0), qw_ref_at(ib, 0),
                                 qw_ref_at(wb[0], 0), qw_ref_at(sb[0], 0), qw_ref_at(bb[0], 0),
                                 qw_ref_at(wb[1], 0), qw_ref_at(sb[1], 0), qw_ref_at(bb[1], 0),
                                 k, n, pairs, K, G), "two banks at k %d not encoded", k);
        run(c, "split-k banks");
        float *ref = malloc((size_t)2 * pairs * n * 4);
        for (int b = 0; b < 2; b++) {
            const uint32_t *wp = qw_buf_contents(wb[b]);
            const uint16_t *sp = qw_buf_contents(sb[b]), *bp = qw_buf_contents(bb[b]);
            for (int32_t p = 0; p < pairs; p++) {
                const size_t e = (size_t)ip[p];
                qw_cpu_qmv_q4(ref + ((size_t)b * pairs + p) * n, xp + (size_t)(p / K) * k,
                              wp + e * n * words, sp + e * n * groups, bp + e * n * groups, k, n, 1, G);
            }
        }
        char label[64];
        snprintf(label, sizeof label, "bank split-k g%d", G);
        report(label, qw_buf_contents(y1), ref, (size_t)pairs * n, 1e-5);
        snprintf(label, sizeof label, "two banks split-k g%d", G);
        report(label, qw_buf_contents(y2), ref, (size_t)2 * pairs * n, 1e-5);
        free(ref);
        for (int b = 0; b < 2; b++) { qw_buf_free(wb[b]); qw_buf_free(sb[b]); qw_buf_free(bb[b]); }
        qw_buf_free(xb); qw_buf_free(ib); qw_buf_free(y1); qw_buf_free(y2);
    }
}

/* Grouped experts (prefill) against the per-pair matvec (decode) on the same
 * bank: every output of every pair.  A skewed routing -- one expert takes
 * over a thousand pairs, many get a few, some none -- so tiles are full,
 * partial and absent. */
static void test_grouped_experts(void) {
    const int32_t E = 64, k = 2560, n = 640, rows = 256, K = 10, pairs = rows * K;
    for (int gi = 0; gi < 2; gi++) {
        const int32_t G = gi ? 32 : 64, words = k / 8, groups = k / G;
        qw_buf wb = mkbuf((size_t)E * n * words * 4), sb = mkbuf((size_t)E * n * groups * 2),
               bb = mkbuf((size_t)E * n * groups * 2);
        uint32_t *wp = qw_buf_contents(wb);
        uint16_t *sp = qw_buf_contents(sb), *bp = qw_buf_contents(bb);
        uint32_t st = 99u + (uint32_t)gi;
        for (size_t i = 0; i < (size_t)E * n * words; i++) { st = st * 1664525u + 1013904223u; wp[i] = st; }
        for (size_t i = 0; i < (size_t)E * n * groups; i++) {
            st = st * 1664525u + 1013904223u;
            sp[i] = f2bf(0.01f + (float)(st >> 24) * 1e-4f);
            bp[i] = f2bf(-0.05f + (float)((st >> 8) & 255) * 4e-4f);
        }
        qw_buf xb = mkbuf((size_t)pairs * k * 4), ib = mkbuf((size_t)pairs * 4);
        float *xp = qw_buf_contents(xb);
        int32_t *ip = qw_buf_contents(ib);
        fill_random(xp, (size_t)pairs * k, 5 + (uint32_t)gi);
        for (int32_t p = 0; p < pairs; p++) {
            st = st * 1664525u + 1013904223u;
            ip[p] = (st >> 16) % 5 < 2 ? 0 : (int32_t)((st >> 8) % (uint32_t)(E - 16));
        }
        qw_buf perm = mkbuf((size_t)pairs * 4), tiles = mkbuf((size_t)(1 + 3 * qw_moe_max_tiles(pairs, E)) * 4),
               cur = mkbuf((size_t)E * 4), yg = mkbuf((size_t)pairs * n * 4), yr = mkbuf((size_t)pairs * n * 4);
        for (int by_pair = 0; by_pair < 2; by_pair++) {
            qw_cmd c = qw_cmd_begin();
            qw_op_moe_group(c, qw_ref_at(perm, 0), qw_ref_at(tiles, 0), qw_ref_at(cur, 0),
                            qw_ref_at(ib, 0), pairs, E);
            qw_op_qmm_q4_gather(c, qw_ref_at(yg, 0), qw_ref_at(xb, 0), qw_ref_at(perm, 0),
                                qw_ref_at(tiles, 0), qw_ref_at(wb, 0), qw_ref_at(sb, 0), qw_ref_at(bb, 0),
                                k, n, pairs, E, K, by_pair != 0, G);
            qw_op_qmv_q4_bank(c, qw_ref_at(yr, 0), qw_ref_at(xb, 0), qw_ref_at(ib, 0),
                              qw_ref_at(wb, 0), qw_ref_at(sb, 0), qw_ref_at(bb, 0),
                              k, n, pairs, K, by_pair != 0, G);
            run(c, "grouped experts");
            char label[64];
            snprintf(label, sizeof label, "grouped vs per-pair g%d %s", G, by_pair ? "by pair" : "by token");
            /* fp16 operand tiles in the grouped matmul, as in qmm: ~2e-4 */
            report(label, qw_buf_contents(yg), qw_buf_contents(yr), (size_t)pairs * n, 1e-3);
        }
        const int32_t *tp = qw_buf_contents(tiles);
        int32_t big = 0;
        for (int32_t t = 0; t < tp[0]; t++) if (tp[1 + 3 * t] == 0) big++;
        CHECK(big > 10, "expert 0 should span many tiles, got %d", big);
        qw_buf_free(wb); qw_buf_free(sb); qw_buf_free(bb); qw_buf_free(xb); qw_buf_free(ib);
        qw_buf_free(perm); qw_buf_free(tiles); qw_buf_free(cur); qw_buf_free(yg); qw_buf_free(yr);
    }
}

/* Prefill's sparse attention at Flash-Next's shape -- 24 query heads on 2 kv
 * heads, 256 wide -- over ragged lists of ~2,000 selected positions, as a
 * chunk past the budget sees them, and a few short ones.  64 rows takes the
 * tensor-op kernel where there is one (qw_attn_masked_tensor, from
 * QW_AM_MIN_ROWS rows); the same rows one at a time take decode's path, on an
 * M5 the tensor-op split kernel (qw_attn_masked_split_tensor), elsewhere the
 * simdgroup kernel.  Both against a double
 * softmax over the fp16 cache, and each other.  The list's last entries are
 * poisoned past its count, so a kernel that reads them fails. */
static void test_masked_shape(void) {
    const int32_t rows = 64, QH = 24, KVH = 2, D = 256, base = 6000, max_ctx = base + rows + 8;
    const int32_t topk = 576, cap = qw_qsa_list_cap(topk, 4);   /* the list's stride */
    qw_buf q = mkbuf((size_t)rows * QH * D * 4), kc = mkbuf((size_t)KVH * max_ctx * D * 2),
           vc = mkbuf((size_t)KVH * max_ctx * D * 2), lb = mkbuf((size_t)rows * (1 + cap) * 4),
           ot = mkbuf((size_t)rows * QH * D * 4), os = mkbuf((size_t)rows * QH * D * 4);
    const size_t nkv = (size_t)(base + rows) * KVH * D;
    float *qq = qw_buf_contents(q), *kk = malloc(nkv * 4), *vv = malloc(nkv * 4);
    fill_random(qq, (size_t)rows * QH * D, 71); fill_random(kk, nkv, 72); fill_random(vv, nkv, 73);
    for (size_t i = 0; i < (size_t)rows * QH * D; i++) qq[i] *= 3.0f;   /* sharper softmax */
    qw_cpu_kv_write(qw_buf_contents(kc), qw_buf_contents(vc), kk, vv, base + rows, KVH, D, max_ctx, 0);
    uint32_t *lp = qw_buf_contents(lb);
    uint32_t st = 5;
    for (int32_t r = 0; r < rows; r++) {
        uint32_t *l = lp + (size_t)r * (1 + cap);
        const int32_t n_keys = base + r + 1;
        int32_t n = 0;
        /* about a third of the positions, ascending, then the newest few */
        /* every 16th row only a handful: most decode slices then see none */
        const int32_t want = r % 16 == 3 ? 3 : cap - 8 - (r % 5) * 37;
        for (int32_t t = 0; t < n_keys - 4 && n < want; t++) {
            st = st * 1664525u + 1013904223u;
            if ((st >> 16) % 3 == 0) l[1 + n++] = (uint32_t)t;
        }
        for (int32_t t = n_keys - 4; t < n_keys; t++) l[1 + n++] = (uint32_t)t;
        l[0] = (uint32_t)n;
        for (int32_t j = n; j < cap; j++) l[1 + j] = 0xFFFFFFF0u;
    }
    const float scale = 1.0f / sqrtf((float)D);
    qw_cmd c = qw_cmd_begin();
    qw_op_attn_masked(c, qw_ref_at(ot, 0), qw_ref_at(q, 0), qw_ref_at(kc, 0), qw_ref_at(vc, 0), qw_ref_at(lb, 0),
                      rows, QH, KVH, D, max_ctx, base, scale, topk, 4);
    run(c, "attn_masked, a chunk");
    c = qw_cmd_begin();
    for (int32_t r = 0; r < rows; r++)
        qw_op_attn_masked(c, qw_ref_at(os, (size_t)r * QH * D * 4), qw_ref_at(q, (size_t)r * QH * D * 4),
                          qw_ref_at(kc, 0), qw_ref_at(vc, 0), qw_ref_at(lb, (size_t)r * (1 + cap) * 4),
                          1, QH, KVH, D, max_ctx, base + r, scale, topk, 4);
    run(c, "attn_masked, a row at a time");
    /* Gated, both ways: the output times sigmoid(gate). */
    qw_buf gb = mkbuf((size_t)rows * QH * D * 4), gt = mkbuf((size_t)rows * QH * D * 4),
           gs = mkbuf((size_t)rows * QH * D * 4);
    fill_random(qw_buf_contents(gb), (size_t)rows * QH * D, 74);
    c = qw_cmd_begin();
    qw_op_attn_masked_gated(c, qw_ref_at(gt, 0), qw_ref_at(gb, 0), qw_ref_at(q, 0), qw_ref_at(kc, 0),
                            qw_ref_at(vc, 0), qw_ref_at(lb, 0), rows, QH, KVH, D, max_ctx, base, scale, topk, 4);
    for (int32_t r = 0; r < rows; r++) {
        const size_t o = (size_t)r * QH * D * 4;
        qw_op_attn_masked_gated(c, qw_ref_at(gs, o), qw_ref_at(gb, o), qw_ref_at(q, o), qw_ref_at(kc, 0),
                                qw_ref_at(vc, 0), qw_ref_at(lb, (size_t)r * (1 + cap) * 4),
                                1, QH, KVH, D, max_ctx, base + r, scale, topk, 4);
    }
    run(c, "attn_masked gated");
    float *ref = calloc((size_t)rows * QH * D, 4);
    const uint16_t *kcp = qw_buf_contents(kc), *vcp = qw_buf_contents(vc);
    double *sc = malloc((size_t)cap * sizeof *sc), *o = malloc((size_t)D * sizeof *o);
    for (int32_t r = 0; r < rows; r++) for (int32_t h = 0; h < QH; h++) {
        const uint32_t *l = lp + (size_t)r * (1 + cap);
        const int32_t n = (int32_t)l[0], kvh = h / (QH / KVH);
        const float *qv = qq + ((size_t)r * QH + h) * D;
        double m = -1e300, sum = 0.0;
        for (int32_t j = 0; j < n; j++) {
            const uint16_t *kr = kcp + ((size_t)kvh * max_ctx + l[1 + j]) * D;
            double d = 0.0;
            for (int32_t i = 0; i < D; i++) d += (double)qv[i] * qw_f16_to_f32_c(kr[i]);
            sc[j] = d * scale; if (sc[j] > m) m = sc[j];
        }
        for (int32_t i = 0; i < D; i++) o[i] = 0.0;
        for (int32_t j = 0; j < n; j++) {
            const double p = exp(sc[j] - m);
            sum += p;
            const uint16_t *vr = vcp + ((size_t)kvh * max_ctx + l[1 + j]) * D;
            for (int32_t i = 0; i < D; i++) o[i] += p * qw_f16_to_f32_c(vr[i]);
        }
        for (int32_t i = 0; i < D; i++) ref[((size_t)r * QH + h) * D + i] = (float)(o[i] / sum);
    }
    /* The tensor kernel rounds the scaled query and the weights to half. */
    report("attn_masked, a chunk", qw_buf_contents(ot), ref, (size_t)rows * QH * D, 1e-3);
    report("attn_masked, a row at a time", qw_buf_contents(os), ref, (size_t)rows * QH * D, 1e-4);
    const float *gp = qw_buf_contents(gb);
    for (size_t i = 0; i < (size_t)rows * QH * D; i++) ref[i] *= 1.0f / (1.0f + expf(-gp[i]));
    report("attn_masked gated, a chunk", qw_buf_contents(gt), ref, (size_t)rows * QH * D, 1e-3);
    report("attn_masked gated, a row", qw_buf_contents(gs), ref, (size_t)rows * QH * D, 1e-4);
    qw_buf_free(gb); qw_buf_free(gt); qw_buf_free(gs);
    free(kk); free(vv); free(ref); free(sc); free(o);
    qw_buf_free(q); qw_buf_free(kc); qw_buf_free(vc); qw_buf_free(lb); qw_buf_free(ot); qw_buf_free(os);
}

/* MLX's layout: split gate and up banks and a group-32 embedding, each
 * against scalar code over the same bound tensors. */
static void test_mlx_layout(qwasar_engine *e) {
    const qw_config *cfg = qwasar_engine_config(e);
    const qw_moe *M = &qwasar_engine_layer(e, 0)->moe;
    CHECK(M->split, "the MLX fixture's experts are split");
    const int32_t H = cfg->hidden_size, I = cfg->moe_intermediate_size, K = cfg->num_experts_per_tok;
    const int32_t rows = 3, pairs = rows * K;
    qw_buf x = mkbuf((size_t)rows * H * 4), idx = mkbuf((size_t)pairs * 4), y = mkbuf((size_t)pairs * I * 4);
    float *xp = qw_buf_contents(x);
    int32_t *ip = qw_buf_contents(idx);
    fill_random(xp, (size_t)rows * H, 5);
    for (int32_t p = 0; p < pairs; p++) ip[p] = (p * 5 + 3) % M->n_experts;
    const qw_qlinear *banks[2] = { &M->gate, &M->up };
    const char *names[2] = { "qmv_q4_bank g32 (gate)", "qmv_q4_bank g32 (up)" };
    for (int b = 0; b < 2; b++) {
        const qw_qlinear *q = banks[b];
        qw_cmd c = qw_cmd_begin();
        qw_op_qmv_q4_bank(c, qw_ref_at(y, 0), qw_ref_at(x, 0), qw_ref_at(idx, 0),
                          qw_tensor_ref(q->weight), qw_tensor_ref(q->scales), qw_tensor_ref(q->biases),
                          H, I, pairs, K, false, q->group_size);
        run(c, names[b]);
        float *ref = malloc((size_t)pairs * I * 4);
        const uint32_t *bw = qw_tensor_data(q->weight);
        const uint16_t *bs = qw_tensor_data(q->scales), *bb = qw_tensor_data(q->biases);
        const int32_t G = H / q->group_size;
        for (int32_t p = 0; p < pairs; p++)
            qw_cpu_qmv_q4(ref + (size_t)p * I, xp + (size_t)(p / K) * H,
                          bw + (size_t)ip[p] * I * (H / 8), bs + (size_t)ip[p] * I * G,
                          bb + (size_t)ip[p] * I * G, H, I, 1, q->group_size);
        report(names[b], qw_buf_contents(y), ref, (size_t)pairs * I, 1e-4);
        free(ref);
    }
    qw_buf_free(x); qw_buf_free(idx); qw_buf_free(y);

    const qw_qlinear *emb = qwasar_engine_embed(e);
    CHECK(emb->group_size == 32, "embedding group %d", emb->group_size);
    const int32_t n_tok = 4;
    qw_buf tb = mkbuf(n_tok * 4), yb = mkbuf((size_t)n_tok * H * 4);
    int32_t *tp = qw_buf_contents(tb);
    for (int32_t t = 0; t < n_tok; t++) tp[t] = (t * 37 + 11) % cfg->vocab_size;
    qw_cmd c = qw_cmd_begin();
    qw_op_embed_q4(c, qw_ref_at(yb, 0), qw_ref_at(tb, 0), qw_tensor_ref(emb->weight),
                   qw_tensor_ref(emb->scales), qw_tensor_ref(emb->biases), H, n_tok, emb->group_size);
    run(c, "embed_q4 g32");
    float *ref = malloc((size_t)n_tok * H * 4);
    qw_cpu_embed_q4(ref, tp, qw_tensor_data(emb->weight), qw_tensor_data(emb->scales),
                    qw_tensor_data(emb->biases), H, n_tok, emb->group_size);
    report("embed_q4 g32", qw_buf_contents(yb), ref, (size_t)n_tok * H, 1e-6);
    free(ref);
    qw_buf_free(tb); qw_buf_free(yb);
}

int main(void) {
    char err[512] = "";
    qwasar_options o = { .model_path = "tests/fixtures/flashnext-tiny-q4", .context_size = 256 };
    qwasar_engine *e = qwasar_engine_load(&o, err, sizeof err);
    if (!e) { fprintf(stderr, "cannot load the toy checkpoint: %s\n", err); return 1; }

    printf("== hyper-connections\n"); test_hc();
    printf("== moe\n");               test_moe(e);
    printf("== norm, conv\n");        test_gated_and_conv();
    printf("== qsa\n");               test_qsa(e);
    printf("== qsa selection at scale\n"); test_select_scale();
    printf("== grouped experts\n");  test_grouped_experts();
    printf("== sparse attention at the model's shape\n"); test_masked_shape();
    printf("== one-token matvec, few outputs\n"); test_splitk();
    printf("== decode banks, split\n"); test_bank_splitk();
    printf("== same-input matvecs, fused\n"); test_multi();
    printf("== fused decode kernels\n"); test_fused();
    printf("== narrow prefill matmuls, split\n"); test_qmm_splitk();
    printf("== reused ops\n");        test_reused(e);

    qwasar_engine_free(e);

    qwasar_options om = { .model_path = "tests/fixtures/flashnext-tiny-mlx", .context_size = 256 };
    e = qwasar_engine_load(&om, err, sizeof err);
    if (!e) { fprintf(stderr, "cannot load the MLX toy checkpoint: %s\n", err); return 1; }
    printf("== MLX layout\n");        test_mlx_layout(e);
    printf("== reused ops, group 32\n"); test_reused(e);
    qwasar_engine_free(e);

    if (fails) { fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    printf("sparse: all checks pass\n");
    return 0;
}
