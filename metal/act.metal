/* Elementwise activations. */

struct qw_binary_args {
    uint n;
    uint half_out;   /* swiglu, mul_sigmoid: also write y as half, for a prefill matmul */
};

/* SwiGLU: silu(gate) * up, evaluated in fp32 regardless of storage dtype. */
kernel void qw_swiglu(
    device const float    *gate [[buffer(0)]],
    device const float    *up   [[buffer(1)]],
    device       float    *y    [[buffer(2)]],
    constant qw_binary_args &a  [[buffer(3)]],
    device       half     *yh   [[buffer(4)]],   /* if a.half_out */
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.n) return;
    const float v = qw_silu(gate[gid]) * up[gid];
    y[gid] = v;
    if (a.half_out) yh[gid] = half(v);
}

/* Residual add: y += x. */
kernel void qw_add_inplace(
    device       float    *y   [[buffer(0)]],
    device const float    *x   [[buffer(1)]],
    constant qw_binary_args &a [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.n) return;
    y[gid] += x[gid];
}

/* y = x * sigmoid(gate) -- the full-attention output gate. */
kernel void qw_mul_sigmoid(
    device       float    *y    [[buffer(0)]],
    device const float    *gate [[buffer(1)]],
    constant qw_binary_args &a  [[buffer(2)]],
    device       half     *yh   [[buffer(3)]],   /* if a.half_out */
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.n) return;
    const float v = y[gid] * qw_sigmoid(gate[gid]);
    y[gid] = v;
    if (a.half_out) yh[gid] = half(v);
}

struct qw_split_args { uint rows; uint heads; uint dim; };

/* Splits [rows, heads, 2*dim] into two contiguous [rows, heads, dim] buffers.
 *
 * q_proj emits query and output-gate interleaved per head, so everything
 * downstream would otherwise need a stride.  One cheap pass here keeps the
 * norm, rope, and attention kernels reading plain contiguous arrays. */
kernel void qw_split_heads2(
    device const float    *src [[buffer(0)]],  /* [rows, heads, 2*dim] */
    device       float    *a   [[buffer(1)]],  /* [rows, heads, dim] -- first half */
    device       float    *b   [[buffer(2)]],  /* [rows, heads, dim] -- second half */
    constant qw_split_args &p  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i  = gid.x;                 /* index within a head's half */
    const uint rh = gid.y;                 /* flattened (row, head) */
    if (i >= p.dim) return;

    const ulong s = (ulong)rh * 2 * p.dim + i;
    const ulong d = (ulong)rh * p.dim + i;
    a[d] = src[s];
    b[d] = src[s + p.dim];
}

struct qw_slice_args { uint rows; uint src_stride; uint offset; uint len; };

/* Extracts a column range out of each row: dst[r, 0:len] = src[r, off:off+len].
 *
 * The gated-delta input projection produces q, k and v concatenated along the
 * channel axis, so with more than one token in flight each of them is strided
 * rather than contiguous.  Everything downstream wants plain [rows, ...]
 * arrays, and one cheap pass here is far simpler than teaching four kernels
 * about strides. */
kernel void qw_slice_rows(
    device const float    *src [[buffer(0)]],
    device       float    *dst [[buffer(1)]],
    constant qw_slice_args &a  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, r = gid.y;
    if (i >= a.len || r >= a.rows) return;
    dst[(ulong)r * a.len + i] = src[(ulong)r * a.src_stride + a.offset + i];
}

/* GELU, tanh approximation -- which is the one this model was trained with, so
 * it is the definition rather than an approximation of anything here:
 *
 *     0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
 *
 * Applied in place over the vision MLP's intermediate activation. */
kernel void qw_gelu_tanh(
    device float *y [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    const float x = y[gid];
    const float inner = 0.7978845608028654f * fma(0.044715f * x, x * x, x);
    y[gid] = 0.5f * x * (1.0f + precise::tanh(inner));
}

/* Adds a bf16 bias vector to every row.  Every projection in the vision tower
 * has one and none in the text model does, so this exists rather than being
 * folded into the matmuls. */
kernel void qw_add_bias(
    device       float  *y    [[buffer(0)]],   /* [rows, dim] */
    device const ushort *bias [[buffer(1)]],   /* [dim] bf16 */
    constant uint2      &a    [[buffer(2)]],   /* dim, rows */
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= a.x || gid.y >= a.y) return;
    y[(ulong)gid.y * a.x + gid.x] += qw_bf16_to_f32(bias[gid.x]);
}
