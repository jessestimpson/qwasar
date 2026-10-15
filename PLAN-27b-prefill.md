# Qwen3.8 27B prefill on the M5 Max

A plan for the 27B's prefill, which a 1M-token window (YaRN, 1ca0b10) makes
long: a 334K-token prompt took 47 minutes. It started from reading the code,
the Flash-Next prefill commits (2706027, c638c1a, 0f25b85, f8f4887) and
`docs/benchmarks.md`; step 0 has since been measured, and the steps below are
in the order it suggests.

## Measured (step 0)

M5 Max, 128 GB, 2026-10-14. Every run starts from a die at or below 45 C;
`./qwasar-27b`, the corpus this repository's sources. Profiles are
`QWASAR_PROFILE=1 tools/bench/qwbench`, which breaks the command buffer at
every mark -- shares, not rates. `QWBENCH_PROF_LAST=2048` profiles only the
chunks that finish the last 2,048 tokens, so the 32K and 128K columns are the
cost of a chunk at that depth.

**GPU time by section, ms a token:**

| Section | 4K (all) | 32K (last 2K) | 128K (last 2K) |
|---|---|---|---|
| mlp: gate, up | 0.603 (40%) | 0.747 (32%) | 1.042 (19%) |
| mlp: down | 0.286 (19%) | 0.356 (15%) | 0.499 (9%) |
| delta: in projections | 0.239 (16%) | 0.294 (13%) | 0.417 (7%) |
| delta: out norm, out_proj | 0.083 (6%) | 0.105 (5%) | 0.147 (3%) |
| attn: q, k, v / gate, o_proj | 0.098 (7%) | 0.123 (5%) | 0.173 (3%) |
| **attn: attention** | 0.027 (2%) | **0.510 (22%)** | **3.037 (54%)** |
| delta: recurrence | 0.096 (6.5%) | 0.119 (5%) | 0.161 (3%) |
| norms, conv, gates, swiglu, rope | 0.059 (4%) | 0.069 (3%) | 0.107 (2%) |
| **total** | **1.49** | **2.32** | **5.58** |

From a cool die, the matmuls run 34-40 TFLOP/s each (gate+up 38, down 40,
delta in-projections 35, attention projections 34-37): 89% of a 4K token.

**Attention alone** (`tools/bench/fabench`, 16 layers, a 256-row chunk, cool):

| Depth | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| TFLOP/s | 31.2 | 31.2 | 31.3 | 30.3 | 29.5 | 28.1 |

A 1,024-row chunk is slower (30.9 at 32K, 26.8 at 128K).

**Chunk size** (`QWBENCH_CHUNK`, unprofiled, two alternating passes, t/s):

| N | 256 | 512 | 1024 |
|---|---|---|---|
| 4K | 653 / 664 | 671 / 678 | 669 / 670 |
| 32K | 486 / 485 | 493 / 491 | 475 / 476 |

**Prefill by depth**, one unprofiled 128K run, every chunk timed: 598 t/s over
the first 8K, 499 at 8-16K, 445 at 16-32K, 365 at 32-64K, 245 at 64-98K, 176
at 123-131K; 279 overall.

### What it says

- **The depth gap is sustained power, not the engine.** Work that does not
  depend on depth slows with it: gate+up 0.60 -> 1.04 ms a token from 4K to
  128K. It is not the allocation -- a 4K prefill in a 135K-sized session
  profiles the same as in a small one -- and not temperature as `tempmon`
  sees it. Over the 128K run the die peaked at 77.6 C a few minutes in, then
  *fell* to 62-64 C while the load went on, and a 4K profile started straight
  after, at 63 C, ran gate+up at 0.88 ms. Back-to-back 4K runs warming the die
  45 -> 75 C cost only 15% (0.62 -> 0.71). So a few minutes in, the SoC drops
  to a sustained power level, and everything slows ~1.5-1.7x together.
  Attention at 128K (3.0 ms in the profile against `fabench`'s cool 1.7) is
  the same factor. Cooling to 45 C before a run measures the burst; any
  prefill long enough to matter runs in the sustained regime.
- **Attention is the long-context lever.** 2% of a token at 4K, 22% at 32K,
  54% at 128K, and by the FLOP count ~90% at 1M. Its kernel holds ~31 TFLOP/s
  to 32K and loses 10% by 256K. Bigger chunks do not help it.
- **Below ~32K it is the matmuls**, uniformly at 34-40 TFLOP/s. No one
  projection is an outlier, so fusing them (old step 1) buys little: the
  delta layer's in-projections run 35 TFLOP/s against the MLP's 38, worth
  ~0.02 ms a token, ~1%. The kernel is what to move.
- **The recurrence is 6.5% at 4K**, not negligible: ~2 us a timestep a layer,
  where the arithmetic is ~0.3 GFLOP a token. It is latency -- each timestep
  reloads q, k, v, g and beta from device memory and waits on two dependent
  `simd_sum`s -- so loading the next timestep's inputs before this one's math
  should take a share of it cheaply.
- **Chunk size is ~2%.** 512 beats 256 by 2-3% at 4K and 1% at 32K; 1024 is
  worse at 32K. A small change, worth taking with its scratch measured.
- **A 1M prefill**, from these numbers: attention at a sustained ~17 TFLOP/s
  (29.5 / 1.75) over 393K x n^2 / 2 FLOPs is ~3.5 h, the rest ~20 min -- ~4 h.
  The same model predicts ~28 min for the 334K server run, which took 47;
  that run was a server's, 47 minutes sustained, at 256-token chunks, and the
  1.7x between them is not yet explained. Check it with `qwbench` at 334K
  before trusting either figure.

## Steps, in the order the measurements give

**1. Attention for long prefill** -- the 1M lever, 54% at 128K and rising.
*Done in part (2026-10-15): the softmax, +17-22% on the kernel, +13-16% on a
prefill's late chunks at 98-131K, sustained.* What was tried, `fabench`,
cool, TFLOP/s at 4K / 32K:
- **GQA sharing is not the lever.** One kv head for all 24 query heads --
  every K/V block shared perfectly -- runs 33.8 against four heads' 30.9,
  and 24 heads 24.9: the cache already serves most of the re-reads.
- **Nor taller tiles.** With the softmax compiled out, 16 x 128 runs 40.0 /
  38.5, 16 x 64 34.2 / 29.3, 32 x 64 29.8 / 25.7. Padding threadgroup
  memory from 20 to 32 KB changed nothing, so it is not limiting occupancy.
- **A simdgroup a query head, the scores in registers** (cooperative
  tensors: `reduce_rows`, P fed to PV as a left input, which the API allows
  only within one simdgroup) is correct and 3.5 / 3.4 -- single-simdgroup
  matmuls of 8 rows are ~4.7 even with no softmax. Dropped.
- **The softmax is what costs**: ~25% of the kernel (40 without it, 31
  with). Reading S once into registers and moving a row's running max only
  when a block passes it by more than 8 (weights stay under e^8, inside
  half; the output is rescaled only when some row moved) took it to 37.8 /
  36.1, 35.4 at 128K. The lazy rescale alone was 32.7 / 32.5. Greedy output
  is unchanged, `test_forward`'s drift against mlx-vlm too (logits 2.24e-2).
- End to end, `qwbench`, HEAD's kernel against this, two alternating pairs
  from 45 C: 4K and 32K level (attention is 2-22% there); 128K overall
  306 / 321 -> 339 / 349 t/s, its 98-123K window 212 / 243 -> 258 / 275,
  123-131K 212 / 213 -> 235 / 246.

Left: the other ~15% between this and the softmax-free ceiling, and that
ceiling's own gap to a dense half matmul's 52.5. Both need a profiler that
sees inside the kernel (Metal System Trace's counters) rather than more
blind variants.

**2. Push `pipe` toward the roof (34-40 -> ~45 TFLOP/s)** -- 72-89% of a
token below 32K. The likely limit is the 4-bit unpack: at BM = 64 each
unpacked weight serves only 64 rows. Try BM = 128, or two M-tiles per
simdgroup on one unpack, on the `QW_TMP_*` sweep in `qwasar_gpu.h`.
Separately, microbench int8 tensor ops on the M5: if they run ~2x half, 8-bit
activations become an option, gated on `tests/test_forward`'s drift against
mlx-vlm.

**3. Prefetch in the recurrence** -- 6.5% at 4K. In `qw_gated_delta`, load
timestep t+1's q, k, v, g and beta into registers before t's update. If that
does not take most of it, a chunked (WY-form) scan -- `PLAN.md` planned one,
the serial kernel shipped -- turns the recurrence into tensor-op matmuls.

**4. Chunk size 512.** ~2% at 4K, ~1% at 32K; measure the scratch it adds at
the full window before changing the default.

**5. Small, last.** Fusing the projections that share an input (the delta
layer's four, gate + up with SwiGLU in the epilogue), residual add into RMS
norm, half activations between ops: together ~5% of a 4K token at most.

## Measuring from here

- **A/B on the sustained regime too.** Burst numbers from a cool die are fine
  for short prompts, but a long-context change must also be measured where a
  long prefill runs: start each side after a few minutes of load, or compare
  late chunks of a long run, side by side.
- `qwbench` takes `QWBENCH_PROF_LAST` and `QWBENCH_CTX`; `fabench` takes its
  depths and `FABENCH_ROWS`; the 27B's graph is marked by section.

## What it might buy

- Short and medium prompts: ~1.15-1.25x from steps 2-4 (4K ~780 t/s).
- 128K and beyond: up to ~1.4x from step 1, more if the power it saves shows.
- A full 1M prefill: ~4 h today by the estimate above; step 1 is what brings
  it down.

Every step: greedy output unchanged on a long prompt, `make test` with the
27B, the MTP head and Flash-Next's real weights.
