#ifndef QWASAR_GPU_H
#define QWASAR_GPU_H

#include <stdbool.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

/* GPU boundary used by qwasar.c.  The Metal implementation lives in
 * qwasar_metal.m; this header stays free of Objective-C so the engine
 * translation unit remains plain C99. */

/* Opaque handle to a device buffer.  Weight buffers wrap an mmap of a
 * safetensors shard with no copy, so a "buffer" is often 5 GB of file-backed
 * pages that the kernel faults in on first touch. */
typedef struct qw_buf_s *qw_buf;

/* Brings up the device, command queue, and shader library.  The library is
 * compiled from source embedded in the binary (see tools/bin2c.c) and cached
 * on disk keyed by a hash of that source, so only the first run pays.
 * Returns false and fills `err` on failure. */
bool qw_gpu_init(char *err, size_t errcap);
void qw_gpu_shutdown(void);

/* Device properties, for budgeting and for --info. */
const char *qw_gpu_name(void);
uint64_t    qw_gpu_working_set_limit(void);  /* recommendedMaxWorkingSetSize */
uint64_t    qw_gpu_max_buffer_length(void);

/* Wraps host memory without copying.  `ptr` must be page-aligned and stay
 * valid for the buffer's lifetime -- this is the mmap path. */
qw_buf qw_buf_wrap(void *ptr, size_t len);
/* Allocates shared (CPU+GPU visible) device memory. */
qw_buf qw_buf_alloc(size_t len);
void   qw_buf_free(qw_buf b);
void  *qw_buf_contents(qw_buf b);
size_t qw_buf_length(qw_buf b);

/* ---- dispatch -------------------------------------------------------------
 *
 * A qw_cmd is one command buffer under construction.  Ops append to it; nothing
 * runs until commit.  The graph encodes a whole forward pass into one command
 * buffer so a step costs a single CPU->GPU handoff. */

/* A tensor argument: a buffer plus a byte offset into it.  Weight buffers hold
 * an entire safetensors shard, so almost every argument is an interior view. */
typedef struct { qw_buf buf; size_t off; } qw_ref;

static inline qw_ref qw_ref_at(qw_buf b, size_t off) { qw_ref r = { b, off }; return r; }

/* A view further into an existing view; for walking blocks of a tensor. */
static inline qw_ref qw_ref_offset(qw_ref r, size_t off) { r.off += off; return r; }

typedef struct qw_cmd_s *qw_cmd;

qw_cmd qw_cmd_begin(void);
void   qw_cmd_commit(qw_cmd c);   /* submit, return immediately */
void   qw_cmd_wait(qw_cmd c);     /* submit and block until done */
/* Submit what is encoded so far and carry on in a fresh buffer: the GPU
 * starts on it while the CPU encodes the rest.  qw_cmd_wait waits for all of
 * it and reports the first error of any. */
void   qw_cmd_flush(qw_cmd c);
/* Submits the work encoded so far, blocks until it is done, and leaves the
 * command open for more.  The CPU may then read and write the buffers. */
void   qw_cmd_sync(qw_cmd c);
/* Between qw_cmd_parallel(c, true) and (c, false) the dispatches encoded may
 * run at the same time: the caller vouches that none reads what another
 * writes.  Outside, each dispatch sees everything before it.  Nests. */
void   qw_cmd_parallel(qw_cmd c, bool on);
void   qw_cmd_free(qw_cmd c);
/* Error string from the last completed command buffer, or NULL. */
const char *qw_cmd_error(qw_cmd c);

/* Keeps `bufs` resident until freed: the model's weights, so an idle model
 * is not compressed or swapped out.  NULL where unsupported (before macOS 15). */
typedef void *qw_residency;
qw_residency qw_residency_new(qw_buf *bufs, int32_t n);
void         qw_residency_free(qw_residency r);

/* Profiling (QWASAR_PROFILE=1): qw_cmd_mark ends and times the work since the
 * last mark under `label` (a string literal); no-ops when profiling is off. */
bool qw_prof_enabled(void);
void qw_cmd_mark(qw_cmd c, const char *label);
void qw_prof_report(FILE *out, long tokens);
void qw_prof_reset(void);

/* y[r][n] = sum_k dequant(w)[n][k] * x[r][k]
 *
 *   w       U32  [n, k/8]     MLX affine 4-bit, group 64
 *   scales  BF16 [n, k/64]
 *   biases  BF16 [n, k/64]
 *   x       F32  [rows, k]
 *   y       F32  [rows, n]
 *
 * `rows` is the token count: 1 while decoding, the chunk size while prefilling.
 *
 * qw_op_qmat_q4 is what the graph calls; it picks among the three
 * implementations by shape.  The matvec reads every weight once per token,
 * which is optimal at rows = 1 and linearly wasteful beyond it; the matmul
 * tiles over tokens so a weight block is read and dequantised once for the
 * whole tile, but pads its token tile to 64 and so wastes work on small counts;
 * the batched matvec covers the gap between them, reading the weights once for
 * a block of up to QW_QMVB_B tokens.  The others are exposed for tests and
 * benchmarks. */
void qw_op_qmat_q4(qw_cmd c, qw_ref y, qw_ref x,
                   qw_ref w, qw_ref scales, qw_ref biases,
                   int32_t k, int32_t n, int32_t rows, int32_t group);

/* The same, given x's half twin xh as well ([rows, k] fp16, x rounded):
 * where the product runs on pipe it reads xh, which costs it half the
 * bytes and no conversion; every other path reads x.  y is the same either
 * way.  xh may be qw_ref_at(NULL, 0). */
void qw_op_qmat_q4_xh(qw_cmd c, qw_ref y, qw_ref x, qw_ref xh,
                      qw_ref w, qw_ref scales, qw_ref biases,
                      int32_t k, int32_t n, int32_t rows, int32_t group);

/* Whether prefill's matmuls run on pipe here (an M5, QWASAR_TMM unset or
 * "pipe"): where they do, a half twin of their input is worth writing. */
bool qw_tmm_pipe_default(void);

/* Any tensor-op kernel by name, its buffers at 0..nbufs-1 and args after:
 * for the bench tools, which try kernels the engine does not call. */
bool qw_op_tmm_raw(qw_cmd c, const char *name, const qw_ref *bufs, int nbufs,
                   const void *args, size_t argn, uint32_t gx, uint32_t gy, uint32_t threads);

/* Several one-token matvecs sharing their input x [1, k] and group size, in
 * one dispatch (at most 4; k >= 2048, else false and nothing encoded). */
typedef struct { qw_ref y, w, scales, biases; int32_t n; } qw_qmv_part;
bool qw_op_qmv_q4_multi(qw_cmd c, qw_ref x, int32_t k, int32_t group,
                        int32_t count, const qw_qmv_part *parts);

void qw_op_qmv_q4(qw_cmd c, qw_ref y, qw_ref x,
                  qw_ref w, qw_ref scales, qw_ref biases,
                  int32_t k, int32_t n, int32_t rows, int32_t group);

void qw_op_qmm_q4(qw_cmd c, qw_ref y, qw_ref x,
                  qw_ref w, qw_ref scales, qw_ref biases,
                  int32_t k, int32_t n, int32_t rows, int32_t group);

/* The same product on Metal 4 tensor ops (metal4/qmm_tensor.metal), in three
 * forms:
 *
 *   QW_TMM_DEQUANT  weight tiles unpacked to half in threadgroup memory
 *   QW_TMM_PIPE     the same with x staged as half and the next K step's
 *                   loads in flight during this step's matmul
 *   QW_TMM_INT4     packed nibbles fed to the op as uint4b_format, one
 *                   matmul per quantisation group, scale and bias after
 *
 * qw_op_qmm_q4 runs pipe by default on an M5 (Apple10, whose GPU has matrix
 * units only tensor ops reach) and dequant on earlier GPUs, where it beat qmm
 * by 1.5x; QWASAR_TMM (qmm, dequant, pipe, int4) overrides -- see
 * qw_tmm_choose in qwasar_metal.m.  Returns false, encoding nothing, where
 * tensor ops are unavailable or the shape is unsupported (group 32 or 64; k a
 * multiple of the form's BK). */
typedef enum { QW_TMM_DEQUANT = 1, QW_TMM_INT4 = 2, QW_TMM_PIPE = 3 } qw_tmm_kind;

bool qw_tmm_available(void);
/* An M5 or later, whose GPU has matrix units (MTLGPUFamilyApple10). */
bool qw_gpu_has_matrix_units(void);
bool qw_op_tmm_q4(qw_cmd c, qw_tmm_kind kind, qw_ref y, qw_ref x,
                  qw_ref w, qw_ref scales, qw_ref biases,
                  int32_t k, int32_t n, int32_t rows, int32_t group);

/* pipe over x that is already half ([rows, k] fp16): the same y, bit for
 * bit, as qw_op_tmm_q4's pipe over the float x it was rounded from.
 * Returns false, encoding nothing, where pipe would decline. */
bool qw_op_tmm_q4_xh(qw_cmd c, qw_ref y, qw_ref xh, qw_ref w, qw_ref scales, qw_ref biases,
                     int32_t k, int32_t n, int32_t rows, int32_t group);

/* dst[i] = (half)src[i], n a multiple of 4.  Tensor-op library; false
 * where it is unavailable. */
bool qw_op_f32_to_f16(qw_cmd c, qw_ref dst, qw_ref src, size_t n);

/* Tiling for the tensor-op matmuls, injected into their compile like the
 * qmm constants below: BM tokens by BN weight rows per threadgroup, K in
 * steps of BK (the int4 form steps by the group), SG simdgroups sharing each
 * op.  QW_TMM_* is the dequant and int4 forms', tuned on an M4.  QW_TMP_* is
 * pipe's, swept on the M5 Max (tests/test_tmm --bench, the 27B's MLP and
 * Flash-Next's in_proj_qkv at 256-1024 rows): 64x128x32 with 8 simdgroups
 * runs 35-40 TFLOP/s.  64x64x64/4 26, 128x64x32/8 32-40, 64x128x64/8 32-35,
 * 128x128x32/16 30-34; 4 simdgroups at BN 128 fell to 12, and BM 128 with BN
 * 128 to 12-17 at 8.  The dequant form on the same machine: 13-14.
 *
 * Then two steps in flight and double-buffered tiles, one barrier a step:
 * gate_proj at 256 / 1024 rows 34.0 / 39.3 -> 36.7-37.2 / 41.8, down_proj
 * 37.4 -> 42.2, Flash-Next's in_proj_qkv 35.3 -> 37.3.  With the loads and
 * unpacking compiled out the op ran 55-57 -- each alone cost 8-14%, both
 * 40%, so it was their latency, not their bandwidth or the arithmetic: a
 * half2 dequant (two nibbles a half2 fma) was level, and x read by the op
 * from device memory as half slower (31.8 for down_proj).  Re-swept with
 * the new loop, 64x128x32/8 stays best: 128x64/8 33-35, 128x128/16 31-36,
 * 64x64/4 26-32, 32x128/4 19-22; issuing the next loads before the barrier
 * rather than after cost 2-4%. */
#ifndef QW_TMM_BM
#define QW_TMM_BM 64
#define QW_TMM_BN 64
#define QW_TMM_BK 64
#define QW_TMM_SG 4
#endif
/* The grouped experts' tensor-op matmul (qw_tmm_q4_gather): pipe's loop over
 * one expert's tile of up to BM pairs.  Swept on the M5 Max with
 * tools/bench/gmmbench (one Flash-Next layer's three expert matmuls, 256 /
 * 1024 / 2048-token chunks): 32x128x32 with 4 simdgroups 5.0 / 5.8 / 10.1 ms
 * against the simdgroup kernel's 9.7 / 19.3 / 32.6.  64-row tiles win only
 * at 2048 (9.2-9.3), 16-row ones only at 256 (4.8), 8 simdgroups lose at
 * every size, and an accumulator over 32 floats a thread (BM * BN / SG >
 * 1024) spills: 64x128/4 and 32x256/4 ran 26-33 ms. */
#ifndef QW_TGM_BM
#define QW_TGM_BM 32
#define QW_TGM_BN 128
#define QW_TGM_BK 32
#define QW_TGM_SG 4
#endif
#ifndef QW_TMP_BM
#define QW_TMP_BM 64
#define QW_TMP_BN 128
#define QW_TMP_BK 32
#define QW_TMP_SG 8
#endif

/* y = x * w^T for an unquantised bf16 weight, blocked like qw_op_qmvb_q4.
 * Only the MTP draft head is dense. */
void qw_op_dmat_bf16(qw_cmd c, qw_ref y, qw_ref x, qw_ref w,
                     int32_t k, int32_t n, int32_t rows);

/* Dense bf16, tiled over tokens: the vision tower's shape.  Falls back to the
 * blocked matvec below the matmul's crossover. */
void qw_op_dmm_bf16(qw_cmd c, qw_ref y, qw_ref x, qw_ref w,
                    int32_t k, int32_t n, int32_t rows);

/* Evaluates `rows` tokens in ceil(rows / QW_QMVB_B) passes over the weights.
 * Correct for any row count; only worth calling below QW_QMM_MIN_ROWS. */
void qw_op_qmvb_q4(qw_cmd c, qw_ref y, qw_ref x,
                   qw_ref w, qw_ref scales, qw_ref biases,
                   int32_t k, int32_t n, int32_t rows, int32_t group);

/* Token count at or above which qw_op_qmat_q4 switches to the tiled matmul.
 *
 * The matmul pads its token tile to QW_QMM_BM and so costs the same for 1 token
 * as for 64; the batched matvec costs one flat block per QW_QMVB_B tokens.  On
 * gate_proj that is 4.7 ms against 0.85 ms per block, so the matmul wins from
 * the sixth block on.  down_proj crosses in the same place, which is why one
 * constant is enough.
 *
 * This was 16 when the choice was between the matmul and the single-token
 * matvec.  The batched matvec pushed it out to 21 by being faster than both
 * everywhere in between. */
#define QW_QMM_MIN_ROWS 21

/* Blocking for qw_qmvb_q4_g64, injected into the Metal compile alongside the
 * matmul's.  B is the token block: a whole block is evaluated against one pass
 * over the weights, so a speculative verify costs one flat block rather than
 * one decode step per token.
 *
 * Both numbers are measured, and the sweep is worth recording because the
 * plausible reasoning was wrong.  Arithmetic intensity here is 4B FLOP per
 * weight byte against a machine ratio of 37, which says B = 8 should still be
 * bandwidth-bound.  It was not, and the reason was that half the ALU went on
 * unpacking nibbles rather than on the dot product.  Measured cost per block of
 * B tokens on gate_proj, best of three, against 0.53 ms for one pass over its
 * weights:
 *
 *   B=4 ROWS=4  0.85 ms   <- shipped
 *   B=4 ROWS=2  1.13 ms
 *   B=5 ROWS=4  1.28 ms
 *   B=8 ROWS=4  1.78 ms
 *   B=4 ROWS=8  1.99 ms
 *
 * Those are from before qw_unpack8_affine cut the unpacking to a seventh of
 * what it was (metal/common.metal).  B = 4 now costs 0.61 ms, or 82 GB/s
 * against the single-token kernel's 94 -- close enough to bandwidth that the
 * shape of the sweep is unlikely to have changed, though only the winner was
 * re-measured.
 *
 * ROWS is output rows per simdgroup; ROWS * B accumulators have to stay in
 * registers, which is what caps both.  The tiled matmul was tried here too and
 * loses: at BM = 8 it costs 1.14 ms for the same work, because a narrow token
 * tile cannot amortise its threadgroup staging. */
#define QW_QMVB_B    4
#define QW_QMVB_ROWS 4

/* Tiling for qw_qmm_q4_g64.  These are the single source of truth: the host
 * derives its dispatch geometry from them and injects them into the Metal
 * compile as preprocessor macros, so the kernel and the launch cannot disagree.
 *
 * The output tile is BM tokens by BN weight rows, walked over K in steps of BK.
 * It is divided among an SG_M x SG_N grid of simdgroups, each of which owns a
 * (BM/SG_M) x (BN/SG_N) region and accumulates it in 8x8 matrix fragments.
 *
 *   threads per threadgroup = SG_M * SG_N * 32
 *   threadgroup memory      = max(BK * (BM + BN), BM * BN) * 4 bytes, under 32 KB
 *
 * BK must be a multiple of 8 and divide 64, so a fragment step stays inside one
 * quantisation group and a packed word never spans two. */
/* The grouped (per-expert) matmul's tiles: metal/sparse.metal. */
#define QW_GMM_BM   16
#define QW_GMM_BN   64
#define QW_GMM_BK   32
#define QW_GMM_SG_M 1
#define QW_GMM_SG_N 4
#define QW_GMM_THREADS (QW_GMM_SG_M * QW_GMM_SG_N * 32)

#define QW_QMM_BM 64
#define QW_QMM_BN 64
#define QW_QMM_BK 32
#define QW_QMM_SG_M 2
#define QW_QMM_SG_N 4
#define QW_QMM_THREADS (QW_QMM_SG_M * QW_QMM_SG_N * 32)

/* RMS norm over the last axis of an [rows, dim] fp32 buffer.
 *
 * `weight` may be a null ref, which is how the gated-delta path expresses an
 * unweighted normalisation.  `out_scale` is applied after normalising and
 * before the weight; it turns an RMS norm into the scaled L2 norm that path
 * wants (see metal/norm.metal). */
void qw_op_rms_norm(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight,
                    int32_t dim, int32_t rows, float eps, float out_scale);
/* The same, also writing y as half into yh where yh.buf is set: the twin a
 * prefill matmul reads (qw_op_qmat_q4_xh).  So for the _h forms below. */
void qw_op_rms_norm_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref x, qw_ref weight,
                      int32_t dim, int32_t rows, float eps, float out_scale);

/* Two RMS norms into one [rows, 2 * dim] buffer: norm_e(e) then norm_h(h).
 * The MTP head's fusion step; the concatenation order is the head's. */
void qw_op_rms_norm_concat(qw_cmd c, qw_ref y, qw_ref e, qw_ref we,
                           qw_ref h, qw_ref wh, int32_t dim, int32_t rows,
                           float eps);

/* ---- vision tower ----------------------------------------------------------
 *
 * A second set of primitives: the tower is bf16 with biases and LayerNorm
 * throughout, where the text model is 4-bit, bias-free and RMSNorm. */

/* LayerNorm -- mean subtracted as well as scaled, unlike RMSNorm. */
void qw_op_layer_norm(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight, qw_ref bias,
                      int32_t dim, int32_t rows, float eps);

/* GELU, tanh approximation, in place.  The definition this model trained on. */
void qw_op_gelu_tanh(qw_cmd c, qw_ref y, int32_t n);

/* Adds a bf16 bias to every row of a [rows, dim] buffer. */
void qw_op_add_bias(qw_cmd c, qw_ref y, qw_ref bias, int32_t dim, int32_t rows);

/* 2D rotary embedding over [tokens, heads, dim], half-split.  `angles` is
 * [tokens, dim/2]: a patch's row frequencies followed by its column's.  Shares
 * nothing with qw_op_rope_partial but the idea. */
void qw_op_rope_2d(qw_cmd c, qw_ref x, qw_ref angles,
                   int32_t tokens, int32_t heads, int32_t dim, int32_t stride);

/* Bidirectional attention over the patches of one frame.  `qkv` is
 * [tokens, 3, heads, dim] as the fused projection leaves it.  `segment` is how
 * many tokens a frame has: a patch never attends outside its own frame, and an
 * image is simply the one-segment case. */
void qw_op_vision_attn(qw_cmd c, qw_ref out, qw_ref qkv, int32_t tokens,
                       int32_t heads, int32_t dim, int32_t segment, float scale);

/* rms_norm(x, weight) * silu(gate) -- the gated-delta output norm. */
void qw_op_rms_norm_gated(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight, qw_ref gate,
                          int32_t dim, int32_t rows, float eps, float out_scale);
void qw_op_rms_norm_gated_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref x, qw_ref weight, qw_ref gate,
                            int32_t dim, int32_t rows, float eps, float out_scale);

/* y = silu(gate) * up, elementwise over n values. */
void qw_op_swiglu(qw_cmd c, qw_ref y, qw_ref gate, qw_ref up, int32_t n);
void qw_op_swiglu_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref gate, qw_ref up, int32_t n);

/* ---- gated delta ----------------------------------------------------------
 *
 * These carry recurrent state across calls, which is the structural difference
 * from every other op here: `state` is read and written in place, and a session
 * therefore cannot rewind its history the way a KV cache can. */

/* Causal depthwise conv over [rows, channels], with silu fused.
 * `state` is [ksize-1, channels] fp32, updated in place to the new tail. */
/* `snap` receives the state as it stood after each of the first `n_snap`
 * rows, `snap_stride` floats apart, so a speculative verify can be rewound to
 * any accepted prefix.  Pass n_snap = 0 to skip it. */
void qw_op_conv1d_causal_silu(qw_cmd c, qw_ref y, qw_ref x, qw_ref state,
                              qw_ref weight, int32_t channels, int32_t rows,
                              int32_t ksize, qw_ref snap, int32_t n_snap,
                              int32_t snap_stride);

/* g = exp(-exp(A_log) * softplus(a + dt_bias)),  beta = sigmoid(b). */
void qw_op_gdn_gates(qw_cmd c, qw_ref g, qw_ref beta, qw_ref a, qw_ref b,
                     qw_ref A_log, qw_ref dt_bias, int32_t n_v_heads, int32_t rows);

/* The delta-rule recurrence.  `state` is [hv, dv, dk] fp32, in and out.
 * q and k must already be l2-normalised. */
/* `snap` as above: the recurrent state after each of the first `n_snap`
 * timesteps.  The delta rule cannot be run backwards, so keeping the state on
 * the way past is the only way to undo a rejected draft. */
void qw_op_gated_delta(qw_cmd c, qw_ref y, qw_ref q, qw_ref k, qw_ref v,
                       qw_ref g, qw_ref beta, qw_ref state,
                       int32_t hk, int32_t hv, int32_t dk, int32_t dv, int32_t rows,
                       qw_ref snap, int32_t n_snap, int32_t snap_stride);
/* The same recurrence with its inputs' preparation folded in: q and k raw,
 * l2-normed in the kernel -- x * rsqrt(mean x^2 + l2eps) * q_scale or k_scale,
 * as qw_op_rms_norm -- and the decay and write strength computed from a, b,
 * A_log and dt_bias, as qw_op_gdn_gates. */
typedef struct {
    qw_ref a, b, A_log, dt_bias;
    float l2eps, q_scale, k_scale;
} qw_gdn_prep;
void qw_op_gated_delta_prep(qw_cmd c, qw_ref y, qw_ref q, qw_ref k, qw_ref v,
                            const qw_gdn_prep *prep, qw_ref state,
                            int32_t hk, int32_t hv, int32_t dk, int32_t dv, int32_t rows,
                            qw_ref snap, int32_t n_snap, int32_t snap_stride);

/* ---- rope, embedding, plumbing -------------------------------------------- */

/* Dequantises one embedding row per token into y[n_tokens, hidden]. */
void qw_op_embed_q4(qw_cmd c, qw_ref y, qw_ref tokens,
                    qw_ref w, qw_ref scales, qw_ref biases,
                    int32_t hidden, int32_t n_tokens, int32_t group);

/* Partial multimodal RoPE, applied in place to [rows, heads, head_dim].
 *
 *   pos       int32 [3, rows]            positions along t, h, w
 *   axis      uint8 [rotary_dim/2]       which axis each frequency reads
 *   inv_freq  f32   [rotary_dim/2]
 *
 * Build the last two with qw_rope_tables(); for text-only input all three
 * position rows are identical and the axis selection is a no-op. */
void qw_op_rope_partial(qw_cmd c, qw_ref x, qw_ref pos, qw_ref axis, qw_ref inv_freq,
                        int32_t rows, int32_t heads, int32_t head_dim, int32_t rotary_dim,
                        float mscale);

/* Fills the interleaved-MRoPE axis selector and the inverse frequencies.
 * Both arrays are rotary_dim/2 long. */
void qw_rope_tables(uint8_t *axis, float *inv_freq, int32_t rotary_dim,
                    float theta, const int32_t mrope_section[3]);

/* YaRN: re-spaces the inv_freq qw_rope_tables built for a window `factor`
 * times the trained one; the rotated dims then take qw_yarn_mscale(factor)
 * as qw_op_rope_partial's mscale. */
void  qw_rope_yarn(float *inv_freq, int32_t rotary_dim, float theta, float factor,
                   int32_t original, float beta_fast, float beta_slow);
float qw_yarn_mscale(float factor);

void qw_op_add_inplace(qw_cmd c, qw_ref y, qw_ref x, int32_t n);
void qw_op_mul_sigmoid(qw_cmd c, qw_ref y, qw_ref gate, int32_t n);
void qw_op_mul_sigmoid_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref gate, int32_t n);

/* dst[r, 0:len] = src[r, offset:offset+len] -- de-strides a column range. */
void qw_op_slice_rows(qw_cmd c, qw_ref dst, qw_ref src,
                      int32_t rows, int32_t src_stride, int32_t offset, int32_t len);

/* Splits [rows, heads, 2*dim] into two contiguous [rows, heads, dim]. */
void qw_op_split_heads2(qw_cmd c, qw_ref a, qw_ref b, qw_ref src,
                        int32_t rows, int32_t heads, int32_t dim);

/* ---- full attention -------------------------------------------------------
 *
 * The KV cache is fp16 and head-major: [kv_heads, max_ctx, head_dim].  Because
 * the layout is head-major it must be allocated at its final context size up
 * front, which is free in practice -- a shared buffer only commits the pages
 * that are actually written. */

/* Appends `rows` tokens of K and V at cache position base_pos, converting to
 * fp16.  k and v are fp32 [rows, kv_heads, head_dim]. */
void qw_op_kv_write(qw_cmd c, qw_ref kcache, qw_ref vcache, qw_ref k, qw_ref v,
                    int32_t rows, int32_t kv_heads, int32_t head_dim,
                    int32_t max_ctx, int32_t base_pos);

/* Causal attention of `rows` queries against the cache.  Row r attends to cache
 * positions [0, base_pos + r].  q and out are fp32 [rows, q_heads, head_dim]. */
void qw_op_attn_decode(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                       int32_t rows, int32_t q_heads, int32_t kv_heads,
                       int32_t head_dim, int32_t max_ctx, int32_t base_pos,
                       float scale);

/* The same, tiled for many query rows (metal4/attn_tensor.metal): each K and
 * V block is read once for QW_FA_BQ queries rather than once per query.
 * Returns false, encoding nothing, where tensor ops are unavailable or the
 * head is not 256 wide. */
bool qw_op_attn_prefill(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                        int32_t rows, int32_t q_heads, int32_t kv_heads,
                        int32_t head_dim, int32_t max_ctx, int32_t base_pos,
                        float scale);

/* One form or the other, whatever the machine: half_form stages Q and the
 * weights as half (an M5's default), otherwise they stay float. */
bool qw_op_attn_prefill_as(qw_cmd c, bool half_form, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                           int32_t rows, int32_t q_heads, int32_t kv_heads,
                           int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale);

/* Few query rows at depth (metal/attn.metal, qw_attn_decode_gqa): each
 * threadgroup reads a slice of one KV head's keys once for all
 * QW_ATTN_GQA query heads that share it, and a second pass merges the
 * slices.  Returns false where the shape is not the 27B's 6:1 grouping or the
 * scratch cannot be had. */
bool qw_op_attn_decode_split(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                             int32_t rows, int32_t q_heads, int32_t kv_heads,
                             int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale);

/* What the graph calls: the tiled kernel from QW_FA_MIN_ROWS query rows; below
 * that, the split one from QW_ATTN_SPLIT_MIN_KEYS keys -- on an M5 the
 * tensor-op split one from QW_ATTN_TENSOR_MIN_KEYS -- and the per-query one
 * under it; and the per-query one wherever another declines.
 * QWASAR_ATTN=decode keeps the per-query kernel throughout. */
void qw_op_attn(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                int32_t rows, int32_t q_heads, int32_t kv_heads,
                int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale);

/* Tiling for qw_attn_prefill_tensor, injected into its compile: BQ query rows
 * by BK keys per step, SG simdgroups sharing each op.  Measured on an M4, a
 * 256-row chunk 32K deep, 16 layers: BK 32 -> 64 -> 128 took it 1.66 -> 1.57
 * -> 1.35 s, and spreading the softmax over every thread rather than one a
 * row to 1.17 s (2.8 TFLOP/s).  BQ 64 was slower at every BK (1.95-2.23 s),
 * BQ 16 worse with depth, and 8 simdgroups no different from 4.  BK 256 does
 * not fit: the score tile alone would be 32 KB. */
#ifndef QW_FA_BQ
#define QW_FA_BQ 32
#define QW_FA_BK 128
#define QW_FA_SG 4
#endif
/* The half form's tile, an M5's (qw_attn_prefill_tensor_half): Q and the
 * weights staged as half beside S leave room for 16 rows.  On the M5 Max a
 * 256-row chunk 32K deep over 16 layers (tools/bench/fabench): 108 ms, 30.6
 * TFLOP/s, against the float form's 275 ms (12.0) -- whose own best tiling
 * there, 16 x 256, reached only 13.4.  The half form at 16 x 128 with 8
 * simdgroups: 22-26.  Its softmax, reading S once and rescaling only when a
 * row's max moves by more than QW_FA_SLACK, took 4K / 32K / 128K / 256K
 * deep from 31.0 / 30.7 / 29.5 / 28.5 to 37.8 / 36.1 / 35.4 / 30.9-34.6.
 * The ceiling without any softmax is ~40: 32 rows were slower than 16 even
 * so (29.8 against 34.2 at 64-key blocks), padding threadgroup memory to
 * 32 KB changed nothing, and one kv head for all 24 query heads -- perfect
 * K/V sharing -- gained only 9-13% over four. */
#define QW_FAH_BQ 16
#define QW_FA_MIN_ROWS 16
#define QW_ATTN_GQA 6
#define QW_ATTN_GS 8
/* The split kernel's crossover on an M4: per-query 22.8 ms against split
 * 22.7 at 20K keys (16 layers); 17.7 against 18.9 at 16K, 27.8 against 26.4
 * at 24K. */
#define QW_ATTN_SPLIT_MIN_KEYS 20480

/* Tiling for qw_attn_masked_tensor (prefill's sparse attention on an M5): a
 * BQ-row Q tile of one kv head's query heads (gqa <= BQ), BK selected keys a
 * step, SG simdgroups; used from QW_AM_MIN_ROWS rows a step. */
#ifndef QW_AM_BQ
#define QW_AM_BQ 16
#define QW_AM_BK 32
#define QW_AM_SG 8
#endif
#define QW_AM_MIN_ROWS 16
/* Keys a slice in decode's tensor-op split over the selection list
 * (qw_attn_masked_split_tensor).  Flash-Next's 2,052 keys, 12 layers a token,
 * 20 tokens a command buffer (tools/bench/qsabench), the gated merge
 * included: 32 or 64 keys 0.305 ms a token, 96 0.37, 128 0.40; the
 * simdgroup kernel and its gate 0.455.  A layer is ~4 MB of keys and values,
 * so this is dispatch latency, not bandwidth: the split kernel alone is
 * 0.24, and the merge was 0.107 before it stopped walking the parts in
 * series. */
#ifndef QW_AMS_PER
#define QW_AMS_PER 64
#endif
/* Decode's tensor-op split kernel, on an M5: 64 keys a step, 4 simdgroups,
 * about 256 threadgroups.  Against the per-query kernel on the M5 Max, 16 of
 * the 27B's layers (tools/bench/attnbench): even at 2K keys, 1.1 -> 0.9 ms at
 * 4K, 2.0 -> 1.3 at 8K, 8.4 -> 5.1 at 32K, 16.5 -> 9.5 at 64K, 65.5 -> 35.7
 * at 256K -- 445-480 GB/s from 64K.  Below 2K the per-query kernel's lighter
 * step wins (0.42 against 0.68 ms at 1K).  The simdgroup split kernel lost to
 * the per-query one at every depth there, 18.8 against 16.5 ms at 64K. */
#ifndef QW_DS_BK
#define QW_DS_BK 64
#define QW_DS_SG 4
#endif
#define QW_DS_TGS 256
#define QW_ATTN_TENSOR_MIN_KEYS 2048

/* Decode on tensor ops (metal4/attn_tensor.metal, qw_attn_split_tensor): a
 * threadgroup per (key slice, kv head), its query heads as the rows of one
 * tile, the slices merged by qw_attn_merge.  Returns false where the shape
 * does not fit (head 256 wide, gqa <= QW_AM_BQ) or tensor ops are absent. */
bool qw_op_attn_decode_tensor(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache,
                              int32_t rows, int32_t q_heads, int32_t kv_heads,
                              int32_t head_dim, int32_t max_ctx, int32_t base_pos, float scale);

/* ---- token selection ------------------------------------------------------
 *
 * Argmax and runner-up per row of a logits block, on the GPU.  This replaces a
 * host scan of the whole vocabulary that ran after a full sync, once per draft
 * token; see metal/select.metal for why it is exactly equal to that scan.
 *
 * The result is small enough to read straight off the shared buffer once the
 * command buffer the op was encoded into has completed. */

/* Threadgroups the partial pass splits each row across.  Only needed here to
 * size the scratch buffer. */
#define QW_SEL_TILES 32

/* One row's answer.  `index` is the argmax; `best - second` is the margin to
 * the runner-up, which is what says whether the model was nearly undecided. */
typedef struct { float best, second; uint32_t index, pad; } qw_cand;

/* `logits` is fp32 [rows, n]; `out` is [rows] qw_cand; `scratch` is
 * [rows * QW_SEL_TILES] qw_cand of workspace.
 *
 * `token_out`, when it names a buffer, also receives the winning ids as int32
 * [rows].  Pointing it at the token buffer a later dispatch reads is what lets
 * a chain of dependent steps go into one command buffer without the host in
 * between; pass an empty ref when nothing needs that.
 *
 * `prefix` and `tail_base` map row indices back to token ids for a head that
 * scored only part of the vocabulary: rows below `prefix` are tokens 0..prefix,
 * and the rest are the run starting at `tail_base`.  Pass 0 for both when the
 * head scored everything -- that is the identity, not a special case. */
void qw_op_argmax_top2(qw_cmd c, qw_ref out, qw_ref scratch, qw_ref logits,
                       int32_t n, int32_t rows, qw_ref token_out,
                       int32_t prefix, int32_t tail_base);
/* h4 += out (x) 2*sigmoid(inj / S) per stream, then n4 = the streams normed
 * with gains w (qw_op_hc_inject, qw_op_rms_norm_grouped): one pass. */
void qw_op_hc_inject_norm(qw_cmd c, qw_ref h4, qw_ref out, qw_ref inj, qw_ref w, qw_ref n4,
                          int32_t rows, int32_t H, int32_t S, float eps);
/* x = mean_s sigmoid(W_s . silu(scale * d)) * n4_s, W_s the up-projection's
 * rows s*H.. -- the mixer's up-projection, its silu and qw_op_hc_mix in one
 * pass, a row at a time (for few rows).  False, nothing encoded, if S > 4. */
bool qw_op_hc_mix_up(qw_cmd c, qw_ref x, qw_ref d, qw_ref n4, qw_ref w, qw_ref scales, qw_ref biases,
                     int32_t k, int32_t H, int32_t S, int32_t rows, float scale, int32_t group);

/* ---- Flash-Next (qwen4_exp) -- metal/sparse.metal ---------------------------
 *
 * The family's own kernels; each is a transcription of qwasar_flash_cpu.c and
 * is held to it by tests/test_flashnext.  Shapes follow PLAN-flash-next.md. */
/* out[r] = sum_k w[r,k] y[r*K+k] + sigmoid(g[r]) sh[r]: the MoE block's
 * output, routed and shared, in one pass. */
void qw_op_moe_combine_shared(qw_cmd c, qw_ref out, qw_ref y, qw_ref w, qw_ref sh, qw_ref g,
                              int32_t rows, int32_t K, int32_t H);

/* h4[r, s*H+i] = x[r, i]: the embedding repeated into every stream. */
void qw_op_repeat_cols(qw_cmd c, qw_ref h4, qw_ref x, int32_t rows, int32_t H, int32_t S);
/* Grouped RMS norm: `groups` streams of `dim` per row, weight [groups*dim]. */
void qw_op_rms_norm_grouped(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight,
                            int32_t dim, int32_t groups, int32_t rows, float eps);
/* y = silu(y * scale) in place. */
void qw_op_silu_scale(qw_cmd c, qw_ref y, int32_t n, float scale);
/* x[r] = mean over streams of sigmoid(m) * n. */
void qw_op_hc_mix(qw_cmd c, qw_ref x, qw_ref n, qw_ref m, int32_t rows, int32_t H, int32_t S);
/* h4 += out (x) 2*sigmoid(inj / S), per stream. */
void qw_op_hc_inject(qw_cmd c, qw_ref h4, qw_ref out, qw_ref inj, int32_t rows, int32_t H, int32_t S);
/* Softmax over E router logits in fp32, top-K, renormalised when `norm`. */
void qw_op_moe_route(qw_cmd c, qw_ref idx, qw_ref w, qw_ref logits,
                     int32_t rows, int32_t E, int32_t K, bool norm);
/* y[p] = bank[idx[p]] . x[x_by_pair ? p : p / K] for `pairs` (token, slot) pairs. */
void qw_op_qmv_q4_bank(qw_cmd c, qw_ref y, qw_ref x, qw_ref idx,
                       qw_ref w, qw_ref scales, qw_ref biases,
                       int32_t k, int32_t n, int32_t pairs, int32_t K, bool x_by_pair,
                       int32_t group);
/* Two banks of one shape, same input (x per token, p / K), in one dispatch:
 * y is [2, pairs, n], the second bank's after the first's.  Only for inputs
 * long enough to split (k >= 2048); returns false, encoding nothing, else. */
bool qw_op_qmv_q4_bank2(qw_cmd c, qw_ref y, qw_ref x, qw_ref idx,
                        qw_ref w, qw_ref scales, qw_ref biases,
                        qw_ref w2, qw_ref scales2, qw_ref biases2,
                        int32_t k, int32_t n, int32_t pairs, int32_t K, int32_t group);
/* y[p] = W . (silu(gate[p]) * up[p]), rows p at p * stride in gate and up:
 * the activation computed as the input loads.  W is expert idx[p] of a bank
 * when idx is given (qw_ref_at(NULL, 0) for one matrix). */
void qw_op_qmv_q4_swiglu(qw_cmd c, qw_ref y, qw_ref gate, qw_ref up, int32_t stride, qw_ref idx,
                         qw_ref w, qw_ref scales, qw_ref biases,
                         int32_t k, int32_t n, int32_t rows, int32_t group);
/* act[p, i] = silu(gu[p, i]) * gu[p, I+i]. */
/* Prefill's experts, grouped: pairs sorted by expert into up-to-QW_GMM_BM
 * tiles (qw_op_moe_group), then one tiled matmul per tile against its
 * expert's slice of the bank (qw_op_qmm_q4_gather).  perm is [pairs] ints,
 * tiles [1 + 3 * qw_moe_max_tiles] ints, cursor [E] ints of scratch. */
int32_t qw_moe_max_tiles(int32_t pairs, int32_t E);
void qw_op_moe_group(qw_cmd c, qw_ref perm, qw_ref tiles, qw_ref cursor, qw_ref idx,
                     int32_t pairs, int32_t E);
void qw_op_qmm_q4_gather(qw_cmd c, qw_ref y, qw_ref x, qw_ref perm, qw_ref tiles,
                         qw_ref w, qw_ref scales, qw_ref biases,
                         int32_t k, int32_t n, int32_t pairs, int32_t E, int32_t K,
                         bool x_by_pair, int32_t group);
void qw_op_swiglu_split(qw_cmd c, qw_ref act, qw_ref gu, int32_t pairs, int32_t I);
/* out[r] = sum_k w[r, k] * y[r*K + k]. */
void qw_op_moe_combine(qw_cmd c, qw_ref out, qw_ref y, qw_ref w, int32_t rows, int32_t K, int32_t H);
/* y[r, :] *= sigmoid(g[r]). */
void qw_op_scale_rows_sigmoid(qw_cmd c, qw_ref y, qw_ref g, int32_t rows, int32_t dim);
/* rms_norm(x, weight) * sigmoid(gate): the family's delta-net output gate. */
void qw_op_rms_norm_gated_sigmoid(qw_cmd c, qw_ref y, qw_ref x, qw_ref weight, qw_ref gate,
                                  int32_t dim, int32_t rows, float eps, float out_scale);
void qw_op_rms_norm_gated_sigmoid_h(qw_cmd c, qw_ref y, qw_ref yh, qw_ref x, qw_ref weight, qw_ref gate,
                                    int32_t dim, int32_t rows, float eps, float out_scale);
/* QSA: block scores for `rows` queries against a layer's raw index-key
 * cache; then the top-k blocks (plus the tail) into a byte mask over cache
 * positions; then attention that sees only masked-in positions. */
void qw_op_qsa_scores(qw_cmd c, qw_ref scores, qw_ref qn, qw_ref ikeys, qw_ref k_norm,
                      qw_ref inv_freq, int32_t rows, int32_t nq, int32_t d, int32_t ratio,
                      int32_t base_pos, int32_t rotary_dim, int32_t max_blocks, float eps);
/* The indexer's block keys, stored as blocks complete: blocks [b0, b1) of
 * a layer's raw keys, mean-pooled, normed and rotated exactly as
 * qw_op_qsa_scores does on every call, into pool [max_blocks, d] fp32.
 * qw_op_qsa_scores_pooled then scores from them; the scores are identical. */
void qw_op_qsa_pool(qw_cmd c, qw_ref pool, qw_ref ikeys, qw_ref k_norm, qw_ref inv_freq,
                    int32_t d, int32_t ratio, int32_t b0, int32_t b1, int32_t rotary_dim, float eps);
void qw_op_qsa_scores_pooled(qw_cmd c, qw_ref scores, qw_ref qn, qw_ref pool, int32_t rows,
                             int32_t nq, int32_t d, int32_t ratio, int32_t base_pos, int32_t max_blocks);
/* Selection writes the byte mask and, per query, the visible positions as a
 * list -- [rows, 1 + qw_qsa_list_cap] uint32: a count, then positions
 * ascending -- which masked attention walks instead of the whole context. */
static inline int32_t qw_qsa_list_cap(int32_t block_topk, int32_t ratio) {
    return block_topk * ratio + ratio;
}
void qw_op_qsa_select(qw_cmd c, qw_ref mask, qw_ref list, qw_ref scores, int32_t rows, int32_t ratio,
                      int32_t base_pos, int32_t block_topk, int32_t max_ctx, int32_t max_blocks);
void qw_op_attn_masked(qw_cmd c, qw_ref out, qw_ref q, qw_ref kcache, qw_ref vcache, qw_ref list,
                       int32_t rows, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
                       int32_t max_ctx, int32_t base_pos, float scale, int32_t block_topk, int32_t ratio);
/* The same, then out *= sigmoid(gate) ([rows, q_heads, head_dim]), as the
 * layer's output gate does.  For a token's step on an M5 the gate is applied
 * in the slices' merge (qw_attn_merge_gated), so the step is two dispatches;
 * elsewhere it is qw_op_mul_sigmoid after. */
void qw_op_attn_masked_gated(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                             qw_ref list, int32_t rows, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
                             int32_t max_ctx, int32_t base_pos, float scale, int32_t block_topk, int32_t ratio);
/* The same for rows of a step of `step_rows` dispatched in parts: the kernel
 * is the one the whole step takes, so the parts give its output bit for bit
 * (the host cache mode's groups). */
void qw_op_attn_masked_gated_part(qw_cmd c, qw_ref out, qw_ref gate, qw_ref q, qw_ref kcache, qw_ref vcache,
                                  qw_ref list, int32_t rows, int32_t step_rows, int32_t q_heads,
                                  int32_t kv_heads, int32_t head_dim, int32_t max_ctx, int32_t base_pos,
                                  float scale, int32_t block_topk, int32_t ratio);
/* PLE: the per-stream gate, and the dilated depthwise conv (kernel 4, dilation 3). */
void qw_op_ple_gate(qw_cmd c, qw_ref gv, qw_ref keyn, qw_ref qn, qw_ref value,
                    int32_t rows, int32_t H, int32_t S);
void qw_op_conv1d_dilated_silu(qw_cmd c, qw_ref y, qw_ref x, qw_ref state, qw_ref weight,
                               int32_t channels, int32_t rows, int32_t ksize, int32_t dilation);

#endif /* QWASAR_GPU_H */
