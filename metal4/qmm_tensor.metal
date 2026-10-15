/* Quantised matmul on Metal 4 tensor ops: replacements for qw_qmm_q4_g64 on
 * prefill.  An M5's GPU cores have matrix units ("neural accelerators") that
 * only mpp::tensor_ops reaches; PLAN-flash-next.md measured 52.5 TFLOP/s
 * through them on a dense half matmul of a delta projection's shape, against
 * the ~11.4 ceiling of the 8x8 simdgroup_matrix tile qw_qmm_q4_g64 is built
 * on.  The pipe form below reaches 35-40 of it on the 27B's MLP shapes.
 *
 * The same source runs on M1-M4, where the compiler lowers the ops onto the
 * ordinary simdgroup matrix path, and there the dequant form is the one that
 * wins (qwasar_metal.m, qw_tmm_choose).  Correctness is testable anywhere
 * (tests/test_tmm).
 *
 * This file is its own library, compiled at Metal 4 (qwasar_metal.m,
 * qw_tmm_library) only when something asks for it, so a macOS or device
 * without tensor ops loses these kernels and nothing else.  It shares no
 * helpers with metal/: it does not see common.metal.
 *
 * All three compute y[r][n] = sum_k dequant(w)[n][k] * x[r][k] over a BM x BN
 * output tile per threadgroup -- BM tokens by BN weight rows -- with the
 * product held in a cooperative tensor across the whole K walk.  They differ
 * in where the 4-bit weights become numbers:
 *
 *   dequant  Unpacks a BN x BK weight tile to half in threadgroup memory
 *            (scale and bias applied), then one matmul2d per K step with x
 *            read straight from device memory as float.  The shape of
 *            qw_qmm_q4_g64 with the inner product swapped out; its risk is
 *            that the unpacking, hidden today behind a slow multiply, is what
 *            remains once the multiply is several times faster.
 *
 *   pipe     The dequant form rebuilt for the M5's matrix units, where the
 *            multiply stopped hiding anything: x is staged as half beside the
 *            weights, and the next two K steps' words, scales and x are in
 *            registers or in flight while this step's matmul runs, into
 *            double-buffered tiles, so the loads overlap the op.  Its own
 *            tiling, QW_TMP_*.
 *
 *   int4     Hands the packed nibbles to matmul2d as uint4b_format, read
 *            straight from the mmap'd weights with no staging at all.  The op
 *            has no notion of MLX's per-group scale and bias, so it runs once
 *            per quantisation group and the affine part is applied after:
 *
 *              y = sum_g  s[n][g] * (x_g . q_g)  +  b[n][g] * sum(x_g)
 *
 *            Nothing to unpack, but a matmul2d of K = G (32 or 64) per group,
 *            and a pass over the tile's accumulators per group to rescale.
 *            The row sums are taken over the same half values the op
 *            multiplies, so the bias term sees the operand the product saw.
 *
 * uint4b_format packs element 2i in the low nibble of byte i, which is MLX's
 * order (element i at bit 4*(i%8) of little-endian word i/8); tests/test_tmm
 * is what holds that, since nothing in the header says so. */

/* Injected from qwasar_gpu.h by the runtime compile; these serve only an
 * offline syntax check. */
#ifndef QW_TMM_BM
#define QW_TMM_BM 64
#define QW_TMM_BN 64
#define QW_TMM_BK 64
#define QW_TMM_SG 4
#define QW_TMP_BM 64
#define QW_TMP_BN 128
#define QW_TMP_BK 32
#define QW_TMP_SG 8
#endif

struct qw_tmm_args {
    uint k;      /* input features  */
    uint n;      /* output features */
    uint rows;   /* tokens */
};

typedef tensor<device float, dextents<int32_t, 2>, tensor_inline> qw_tmm_dev_f32;

inline float qw_tmm_bf16(ushort v) { return as_type<float>(uint(v) << 16); }

/* ---- dequant -------------------------------------------------------------- */

template <uint G>
kernel void qw_tmm_q4_dequant(
    device const uint   *w      [[buffer(0)]],   /* [n, k/8] */
    device const ushort *scales [[buffer(1)]],   /* [n, k/G] bf16 */
    device const ushort *biases [[buffer(2)]],   /* [n, k/G] bf16 */
    device       float  *x      [[buffer(3)]],   /* [rows, k] */
    device       float  *y      [[buffer(4)]],   /* [rows, n] */
    constant qw_tmm_args &a     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup half Ws[QW_TMM_BN * QW_TMM_BK];   /* [BN][BK], K contiguous */

    const uint row0 = tgid.y * QW_TMM_BM, col0 = tgid.x * QW_TMM_BN;
    const uint words = a.k / 8, groups = a.k / G;

    /* Extents run innermost first: x is [rows][k], so (k, rows). */
    qw_tmm_dev_f32 X(x, dextents<int32_t, 2>(a.k, a.rows));
    qw_tmm_dev_f32 Y(y, dextents<int32_t, 2>(a.n, a.rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>
        Wt(Ws, dextents<int32_t, 2>(QW_TMM_BK, QW_TMM_BN));

    /* x [BM x BK] times the tile transposed: the tile is [BN][BK], which is
     * B^T, so transpose_right and no copy. */
    constexpr auto desc = matmul2d_descriptor(QW_TMM_BM, QW_TMM_BN, QW_TMM_BK,
                                              false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<QW_TMM_SG>> op;

    auto x0 = X.slice(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(Wt), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint k0 = 0; k0 < a.k; k0 += QW_TMM_BK) {
        /* One packed word -- eight weights -- per step.  Consecutive threads
         * take consecutive words of one row, so the reads coalesce. */
        for (uint idx = tid; idx < QW_TMM_BN * QW_TMM_BK / 8; idx += QW_TMM_SG * 32) {
            const uint nn = idx / (QW_TMM_BK / 8), wi = idx % (QW_TMM_BK / 8);
            const uint gn = col0 + nn, kw = k0 / 8 + wi;
            threadgroup half *dst = Ws + nn * QW_TMM_BK + wi * 8;
            if (gn < a.n) {
                const uint word = w[(ulong)gn * words + kw];
                const uint g = kw * 8 / G;
                const float s = qw_tmm_bf16(scales[(ulong)gn * groups + g]);
                const float b = qw_tmm_bf16(biases[(ulong)gn * groups + g]);
#pragma unroll
                for (uint j = 0; j < 8; ++j)
                    dst[j] = half(fma(s, float((word >> (4 * j)) & 0xF), b));
            } else {
#pragma unroll
                for (uint j = 0; j < 8; ++j) dst[j] = half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xs = X.slice(k0, row0);
        op.run(xs, Wt, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* The store clips to Y's extents, so ragged edges need nothing here. */
    auto ys = Y.slice(col0, row0);
    acc.store(ys);
}

/* ---- pipe ----------------------------------------------------------------- */

/* X is x's element type: float as the engine's activations are, or half
 * where they arrive already rounded -- the same rounding pipe applies to
 * float x as it stages it, so the two give bit-identical y. */
template <uint G, typename X = float>
kernel void qw_tmm_q4_pipe(
    device const uint   *w      [[buffer(0)]],
    device const ushort *scales [[buffer(1)]],
    device const ushort *biases [[buffer(2)]],
    device       X      *x      [[buffer(3)]],
    device       float  *y      [[buffer(4)]],
    constant qw_tmm_args &a     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr uint T  = QW_TMP_SG * 32;
    constexpr uint NW = QW_TMP_BN * QW_TMP_BK / 8 / T;   /* packed words a thread loads per step */
    constexpr uint NX = QW_TMP_BM * QW_TMP_BK / 4 / T;   /* float4s of x a thread loads per step */
    static_assert(NW * T * 8 == QW_TMP_BN * QW_TMP_BK, "the weight tile must split evenly");
    static_assert(NX * T * 4 == QW_TMP_BM * QW_TMP_BK, "the x tile must split evenly");
    constexpr uint WT = QW_TMP_BN * QW_TMP_BK, XT = QW_TMP_BM * QW_TMP_BK;
    threadgroup half Ws[2 * WT];   /* two of [BN][BK], K contiguous */
    threadgroup half Xs[2 * XT];   /* two of [BM][BK] */

    const uint row0 = tgid.y * QW_TMP_BM, col0 = tgid.x * QW_TMP_BN;
    const uint words = a.k / 8, groups = a.k / G;

    qw_tmm_dev_f32 Y(y, dextents<int32_t, 2>(a.n, a.rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>
        Wt0(Ws, dextents<int32_t, 2>(QW_TMP_BK, QW_TMP_BN)), Wt1(Ws + WT, dextents<int32_t, 2>(QW_TMP_BK, QW_TMP_BN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>
        Xt0(Xs, dextents<int32_t, 2>(QW_TMP_BK, QW_TMP_BM)), Xt1(Xs + XT, dextents<int32_t, 2>(QW_TMP_BK, QW_TMP_BM));
    constexpr auto desc = matmul2d_descriptor(QW_TMP_BM, QW_TMP_BN, QW_TMP_BK,
                                              false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<QW_TMP_SG>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(Xt0), decltype(Wt0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    /* A K step's words, scales and x in registers.  Consecutive threads take
     * consecutive words of a weight row and consecutive float4s of an x row,
     * so both reads coalesce; a word never spans two groups (8 divides G).
     * Steps past K load zeros. */
    using X4 = vec<X, 4>;
    struct regs { uint w[NW]; ushort s[NW], b[NW]; X4 x[NX]; };
    auto load = [&](thread regs &r, uint k0) {
#pragma unroll
        for (uint i = 0; i < NW; ++i) {
            const uint idx = tid + i * T;
            const uint gn = col0 + idx / (QW_TMP_BK / 8), kw = k0 / 8 + idx % (QW_TMP_BK / 8);
            const bool in = gn < a.n && k0 < a.k;
            r.w[i] = in ? w[(ulong)gn * words + kw] : 0u;
            r.s[i] = in ? scales[(ulong)gn * groups + kw * 8 / G] : ushort(0);
            r.b[i] = in ? biases[(ulong)gn * groups + kw * 8 / G] : ushort(0);
        }
#pragma unroll
        for (uint i = 0; i < NX; ++i) {
            const uint idx = tid + i * T;
            const uint gm = row0 + idx / (QW_TMP_BK / 4), kq = idx % (QW_TMP_BK / 4);
            r.x[i] = gm < a.rows && k0 < a.k ? *(device const X4 *)(x + (ulong)gm * a.k + k0 + kq * 4)
                                             : X4(0);
        }
    };
    auto stage = [&](thread const regs &r, threadgroup half *ws, threadgroup half *xs) {
#pragma unroll
        for (uint i = 0; i < NW; ++i) {
            const uint idx = tid + i * T;
            const float s = qw_tmm_bf16(r.s[i]), b = qw_tmm_bf16(r.b[i]);
            half4 lo, hi;
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                lo[j] = half(fma(s, float((r.w[i] >> (4 * j)) & 0xF), b));
                hi[j] = half(fma(s, float((r.w[i] >> (4 * j + 16)) & 0xF), b));
            }
            threadgroup half4 *dst = (threadgroup half4 *)(ws + (idx / (QW_TMP_BK / 8)) * QW_TMP_BK
                                                              + (idx % (QW_TMP_BK / 8)) * 8);
            dst[0] = lo;
            dst[1] = hi;
        }
#pragma unroll
        for (uint i = 0; i < NX; ++i) {
            const uint idx = tid + i * T;
            *(threadgroup half4 *)(xs + (idx / (QW_TMP_BK / 4)) * QW_TMP_BK + (idx % (QW_TMP_BK / 4)) * 4)
                = half4(r.x[i]);
        }
    };

    /* Two steps in flight: while step k's tile is multiplied, k+1's is in
     * registers and k+2's loads are issued -- one op's time was not enough
     * to cover them.  And two tiles: a buffer is rewritten one step after
     * the op that read it, and every thread passed that op before the
     * barrier between, so one barrier a step, not two. */
    regs A, B;
    load(A, 0);
    load(B, QW_TMP_BK);
    for (uint k0 = 0; k0 < a.k; k0 += 2 * QW_TMP_BK) {
        stage(A, Ws, Xs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load(A, k0 + 2 * QW_TMP_BK);
        op.run(Xt0, Wt0, acc);
        if (k0 + QW_TMP_BK >= a.k) break;
        stage(B, Ws + WT, Xs + XT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load(B, k0 + 3 * QW_TMP_BK);
        op.run(Xt1, Wt1, acc);
    }

    auto ys = Y.slice(col0, row0);
    acc.store(ys);
}

/* ---- gather ---------------------------------------------------------------
 *
 * pipe over prefill's grouped experts: the tensor-op twin of metal/sparse.metal's
 * qw_qmm_q4_gather, and the same contract.  qw_moe_group has sorted the
 * chunk's (token, expert) pairs by expert and cut each expert's run into tiles
 * of up to QW_TGM_BM; a threadgroup takes one tile and BN rows of its expert's
 * slice of the bank.  x's rows are gathered through perm as they are loaded,
 * and each result is written straight from the cooperative tensor to its
 * pair's row of y. */

#ifndef QW_TGM_BM
#define QW_TGM_BM 32
#define QW_TGM_BN 128
#define QW_TGM_BK 32
#define QW_TGM_SG 4
#endif

struct qw_tgm_args { uint k, n, K, x_by_pair; };

template <uint G>
kernel void qw_tmm_q4_gather(
    device const uint    *wb     [[buffer(0)]],   /* bank [E, n, k/8] */
    device const ushort  *sb     [[buffer(1)]],   /* bank [E, n, k/G] bf16 */
    device const ushort  *bb     [[buffer(2)]],
    device const float   *x      [[buffer(3)]],   /* [rows or pairs, k] */
    device       float   *y      [[buffer(4)]],   /* [pairs, n] */
    constant qw_tgm_args &a      [[buffer(5)]],
    device const int     *perm   [[buffer(6)]],   /* [pairs], sorted by expert */
    device const int     *tiles  [[buffer(7)]],   /* [0] = count; then (expert, start, len) */
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr uint T  = QW_TGM_SG * 32;
    constexpr uint NW = QW_TGM_BN * QW_TGM_BK / 8 / T;
    constexpr uint NX = QW_TGM_BM * QW_TGM_BK / 4 / T;
    static_assert(NW * T * 8 == QW_TGM_BN * QW_TGM_BK, "the weight tile must split evenly");
    static_assert(NX * T * 4 == QW_TGM_BM * QW_TGM_BK, "the x tile must split evenly");
    threadgroup half Ws[QW_TGM_BN * QW_TGM_BK];
    threadgroup half Xs[QW_TGM_BM * QW_TGM_BK];

    if ((int)tgid.y >= tiles[0]) return;
    device const int *tl = tiles + 1 + tgid.y * 3;
    const uint expert = (uint)tl[0], first = (uint)tl[1], len = (uint)tl[2];
    const uint col0 = tgid.x * QW_TGM_BN;
    const uint words = a.k / 8, groups = a.k / G;
    device const uint   *w      = wb + (ulong)expert * a.n * words;
    device const ushort *scales = sb + (ulong)expert * a.n * groups;
    device const ushort *biases = bb + (ulong)expert * a.n * groups;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>
        Wt(Ws, dextents<int32_t, 2>(QW_TGM_BK, QW_TGM_BN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>
        Xt(Xs, dextents<int32_t, 2>(QW_TGM_BK, QW_TGM_BM));
    constexpr auto desc = matmul2d_descriptor(QW_TGM_BM, QW_TGM_BN, QW_TGM_BK,
                                              false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<QW_TGM_SG>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(Xt), decltype(Wt), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    /* Each thread's x rows are the same at every K step: find them once.  A
     * pair's row is its own (after the expert's first matmul) or its token's. */
    device const float *xrow[NX];
#pragma unroll
    for (uint i = 0; i < NX; ++i) {
        const uint mm = (tid + i * T) / (QW_TGM_BK / 4);
        xrow[i] = nullptr;
        if (mm < len) {
            const uint p = (uint)perm[first + mm];
            xrow[i] = x + (ulong)(a.x_by_pair ? p : p / a.K) * a.k;
        }
    }

    uint   rw[NW];
    ushort rs[NW], rb[NW];
    float4 rx[NX];
    auto load = [&](uint k0) {
#pragma unroll
        for (uint i = 0; i < NW; ++i) {
            const uint idx = tid + i * T;
            const uint gn = col0 + idx / (QW_TGM_BK / 8), kw = k0 / 8 + idx % (QW_TGM_BK / 8);
            const bool in = gn < a.n;
            rw[i] = in ? w[(ulong)gn * words + kw] : 0u;
            rs[i] = in ? scales[(ulong)gn * groups + kw * 8 / G] : ushort(0);
            rb[i] = in ? biases[(ulong)gn * groups + kw * 8 / G] : ushort(0);
        }
#pragma unroll
        for (uint i = 0; i < NX; ++i) {
            const uint kq = (tid + i * T) % (QW_TGM_BK / 4);
            rx[i] = xrow[i] ? *(device const float4 *)(xrow[i] + k0 + kq * 4) : float4(0.0f);
        }
    };

    load(0);
    for (uint k0 = 0; k0 < a.k; k0 += QW_TGM_BK) {
#pragma unroll
        for (uint i = 0; i < NW; ++i) {
            const uint idx = tid + i * T;
            const float s = qw_tmm_bf16(rs[i]), b = qw_tmm_bf16(rb[i]);
            half4 lo, hi;
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                lo[j] = half(fma(s, float((rw[i] >> (4 * j)) & 0xF), b));
                hi[j] = half(fma(s, float((rw[i] >> (4 * j + 16)) & 0xF), b));
            }
            threadgroup half4 *dst = (threadgroup half4 *)(Ws + (idx / (QW_TGM_BK / 8)) * QW_TGM_BK
                                                              + (idx % (QW_TGM_BK / 8)) * 8);
            dst[0] = lo;
            dst[1] = hi;
        }
#pragma unroll
        for (uint i = 0; i < NX; ++i) {
            const uint idx = tid + i * T;
            *(threadgroup half4 *)(Xs + (idx / (QW_TGM_BK / 4)) * QW_TGM_BK + (idx % (QW_TGM_BK / 4)) * 4)
                = half4(rx[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + QW_TGM_BK < a.k) load(k0 + QW_TGM_BK);
        op.run(Xt, Wt, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Scattered to the pairs' rows; rows past the tile's length were zeros. */
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto ix = acc.get_multidimensional_index(i);   /* (n, m) within the tile */
        const uint gn = col0 + ix[0], mm = ix[1];
        if (mm < len && gn < a.n) y[(ulong)perm[first + mm] * a.n + gn] = acc[i];
    }
}

#define QW_TGM_INSTANCE(G)                                                                \
    template [[host_name("qw_tmm_q4_gather_g" #G)]] kernel void qw_tmm_q4_gather<G>(       \
        device const uint *, device const ushort *, device const ushort *,                \
        device const float *, device float *, constant qw_tgm_args &,                     \
        device const int *, device const int *, uint2, uint);
QW_TGM_INSTANCE(32)
QW_TGM_INSTANCE(64)

/* ---- int4 ----------------------------------------------------------------- */

template <uint G>
kernel void qw_tmm_q4_int4(
    device const uint   *w      [[buffer(0)]],
    device const ushort *scales [[buffer(1)]],
    device const ushort *biases [[buffer(2)]],
    device       float  *x      [[buffer(3)]],
    device       float  *y      [[buffer(4)]],
    constant qw_tmm_args &a     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    /* uint4b_format multiplies only against half, so x is staged. */
    threadgroup half  Xs[QW_TMM_BM * G];   /* [BM][G] */
    threadgroup float xsum[QW_TMM_BM];

    const uint row0 = tgid.y * QW_TMM_BM, col0 = tgid.x * QW_TMM_BN;
    const uint groups = a.k / G;

    /* A 4-bit tensor's data handle is a byte pointer; its extents and strides
     * count nibbles. */
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>
        W((device uchar *)w, dextents<int32_t, 2>(a.k, a.n));
    qw_tmm_dev_f32 Y(y, dextents<int32_t, 2>(a.n, a.rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>
        Xt(Xs, dextents<int32_t, 2>(G, QW_TMM_BM));

    constexpr auto desc = matmul2d_descriptor(QW_TMM_BM, QW_TMM_BN, G, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<QW_TMM_SG>> op;

    auto w0 = W.slice(0, col0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(Xt), decltype(w0), float>();
    auto p   = op.template get_destination_cooperative_tensor<decltype(Xt), decltype(w0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint g = 0; g < groups; ++g) {
        for (uint idx = tid; idx < QW_TMM_BM * G; idx += QW_TMM_SG * 32) {
            const uint mm = idx / G, kk = idx % G, gm = row0 + mm;
            Xs[idx] = gm < a.rows ? half(x[(ulong)gm * a.k + g * G + kk]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QW_TMM_BM) {
            float s = 0.0f;
            for (uint kk = 0; kk < G; ++kk) s += float(Xs[tid * G + kk]);
            xsum[tid] = s;
        }
        auto wg = W.slice(g * G, col0);
        op.run(Xt, wg, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* p and acc come from the same op, so element i of each is the same
         * (n, m) of the tile. */
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto ix = acc.get_multidimensional_index(i);   /* (n, m) within the tile */
            const uint gn = col0 + ix[0];
            if (gn >= a.n) continue;
            const ulong sg = (ulong)gn * groups + g;
            acc[i] += qw_tmm_bf16(scales[sg]) * p[i] + qw_tmm_bf16(biases[sg]) * xsum[ix[1]];
        }
        /* Xs and xsum are rewritten next group. */
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto ys = Y.slice(col0, row0);
    acc.store(ys);
}

/* One instance per group size a model uses: the 27B and Qwen3.5 9B quantise
 * in groups of 64, MLX's Flash-Next build in groups of 32.  The int4 kernel
 * needs G at compile time -- it is the op's K -- so these are templates
 * rather than function constants, and the dequant kernel follows suit. */
#define QW_TMM_INSTANCE(kind, G)                                                       \
    template [[host_name("qw_tmm_q4_" #kind "_g" #G)]] kernel void qw_tmm_q4_##kind<G>( \
        device const uint *, device const ushort *, device const ushort *,             \
        device float *, device float *, constant qw_tmm_args &, uint2, uint);

QW_TMM_INSTANCE(dequant, 32)
QW_TMM_INSTANCE(dequant, 64)
QW_TMM_INSTANCE(int4, 32)
QW_TMM_INSTANCE(int4, 64)
QW_TMM_INSTANCE(pipe, 32)
QW_TMM_INSTANCE(pipe, 64)
template [[host_name("qw_tmm_q4_pipeh_g32")]] kernel void qw_tmm_q4_pipe<32, half>(
    device const uint *, device const ushort *, device const ushort *,
    device half *, device float *, constant qw_tmm_args &, uint2, uint);
template [[host_name("qw_tmm_q4_pipeh_g64")]] kernel void qw_tmm_q4_pipe<64, half>(
    device const uint *, device const ushort *, device const ushort *,
    device half *, device float *, constant qw_tmm_args &, uint2, uint);

/* fp32 -> fp16, four at a time: activations rounded once for every matmul
 * that reads them. */
kernel void qw_f32_to_f16(device const float4 *src [[buffer(0)]],
                          device half4 *dst        [[buffer(1)]],
                          constant uint &n4        [[buffer(2)]],
                          uint i [[thread_position_in_grid]])
{
    if (i < n4) dst[i] = half4(src[i]);
}

/* ---- ceiling (bench only): one dense tile loop per operand type ---------- *
 * tools/bench/ceilbench: how fast the matrix units multiply each type pair
 * with the op reading both operands from device memory, nothing staged and
 * nothing to unpack -- the same method for every type, so the comparison is
 * the units', not a kernel's.  A [M][K], B [N][K] (4-bit: nibbles, a byte
 * handle), C [M][N]. */
template <typename LT, typename RT, typename DT>
kernel void qw_ceil_mm(
    device LT    *a  [[buffer(0)]],
    device uchar *b  [[buffer(1)]],
    device DT    *c  [[buffer(2)]],
    constant uint3 &mnk [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = mnk.x, N = mnk.y, K = mnk.z;
    tensor<device LT, dextents<int32_t, 2>, tensor_inline> A(a, dextents<int32_t, 2>(K, M));
    /* A 4-bit format's handle is the byte pointer itself. */
    auto B = [&]() {
        if constexpr (is_numeric_format_v<RT>)
            return tensor<device RT, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(K, N));
        else
            return tensor<device RT, dextents<int32_t, 2>, tensor_inline>((device RT *)b, dextents<int32_t, 2>(K, N));
    }();
    tensor<device DT, dextents<int32_t, 2>, tensor_inline> C(c, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 128, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    const int row0 = tgid.y * 64, col0 = tgid.x * 128;
    auto acc = op.template get_destination_cooperative_tensor<decltype(A.slice(0, 0)), decltype(B.slice(0, 0)), DT>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = DT(0);
    for (int k0 = 0; k0 < K; k0 += 64) {
        auto as = A.slice(k0, row0);
        auto bs = B.slice(k0, col0);
        op.run(as, bs, acc);
    }
    auto cs = C.slice(col0, row0);
    acc.store(cs);
}
#define QW_CEIL(name, LT, RT, DT) \
    template [[host_name(name)]] kernel void qw_ceil_mm<LT, RT, DT>( \
        device LT *, device uchar *, device DT *, constant uint3 &, uint2);
QW_CEIL("qw_ceil_hh", half, half, float)
QW_CEIL("qw_ceil_i8i8", int8_t, int8_t, int32_t)
QW_CEIL("qw_ceil_u8u4", uint8_t, uint4b_format, int32_t)
QW_CEIL("qw_ceil_hu4", half, uint4b_format, float)
