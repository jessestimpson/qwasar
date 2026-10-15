# Qwen3.8 27B prefill on the M5 Max

A plan, from reading the code, the Flash-Next prefill commits (2706027,
c638c1a, 0f25b85, f8f4887) and `docs/benchmarks.md`. Nothing here is newly
measured; step 0 is the measurement that orders the rest.

## Where the time goes (estimates)

- **Short prompts are matmul-bound.** ~54 GFLOP a token at 666 t/s (4K) is
  ~36 TFLOP/s -- the `pipe` kernel's measured 35-40. The matrix units ran a
  dense half matmul at 52.5 (`PLAN-flash-next.md`), so there is headroom.
- **Attention grows with depth**: ~393K x depth FLOPs a token (16 layers x 24
  heads x 256 x 4), level with the matmuls at ~130K and dominant toward 1M
  (YaRN). The half tiled kernel runs ~31 TFLOP/s (`fabench`).
- **Depth costs more than the FLOPs say.** A 62K-token server prefill ran
  333 t/s where the FLOP model predicts ~525 -- one uncooled run, so a lead,
  not a figure.
- **GDN (48 layers)** runs its recurrence serially per timestep, but at ~0.3
  GFLOP a token it should be small.

## Steps

**0. Measure.** Cooled die, A/B pairs (`tools/bench/sweep.py`, `tempmon`):
- `QWASAR_PROFILE=1` breakdowns at 4K, 32K, 128K -- delta projections,
  conv/norms/gates, recurrence, attention, MLP.
- `fabench` at the 27B's shape to 256K, TFLOP/s by depth.
- `QWBENCH_CHUNK` 256 / 512 / 1024. The 27B still defaults to 256 where
  Flash-Next gained from 1024; if it pays, it is a one-line change.

**1. Fuse the prefill projections that share an input.**
`qw_encode_qlinear_many` fuses only at `rows == 1`. In prefill a delta layer
runs four separate matmuls -- `in_proj_qkv`, `z`, `a`, `b`, the last two 48
wide and nearly idle on the GPU. One `pipe` dispatch over all four outputs
stages x as half once and fills the machine. Likewise gate + up in one
dispatch with SwiGLU in the epilogue, saving the 2 x 17408-wide intermediate's
round trip.

**2. Push `pipe` toward the roof (36 -> ~45 TFLOP/s).**
The likely limit is the 4-bit unpack: at BM = 64 each unpacked weight serves
only 64 rows. Try BM = 128, or two M-tiles per simdgroup on one unpack, on the
`QW_TMP_*` sweep in `qwasar_gpu.h`. Separately, microbench int8 tensor ops on
the M5: if they run ~2x half, 8-bit activations become an option, gated on
`tests/test_forward`'s drift against mlx-vlm.

**3. Attention for long prefill** -- the 1M lever.
- `qw_attn_prefill_impl` is a threadgroup per query head (`tgid.y`), so each
  K/V block is read by all 6 heads of its group. `qw_attn_masked_tensor`
  (f8f4887) already tiles per kv head with its query heads as rows.
- The 32 KB of threadgroup memory is part of why the tile is 16 rows. Keeping
  the softmax on the cooperative tensor instead of a float scores array in
  threadgroup memory frees the room and drops barriers.
- Target 31 -> 45+ TFLOP/s on `fabench`; check against `tests/test_attn`.

**4. Only if step 0 says so.**
- A chunked (WY-form) delta-rule scan, if the recurrence is over ~5% --
  `PLAN.md` planned one, the serial kernel shipped.
- Residual add fused into RMS norm; half activations between ops.

## What it might buy

- Short and medium prompts: ~1.2-1.3x from steps 1-2 (4K ~800 t/s).
- Deep context: up to ~1.4x from step 3.
- A full 1M prefill is, by FLOPs alone, ~1.9 h of attention and ~25 min of
  matmuls; the depth gap says it is longer today. Step 3, and whatever step 0
  explains, is what brings it down.

Every step: greedy output unchanged on a long prompt, `make test` with the
27B, the MTP head and Flash-Next's real weights.
