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
token below 32K. *Done (2026-10-15), and it found the ceiling that matters.*
`tests/test_tmm --bench`, cool:
- **The limit was load latency, not the unpack.** Compiled out after the
  first step, the loads and unpacking cost 40% (gate_proj at 1024 rows 39 ->
  56, down_proj 37 -> 55, ~60 with the barriers gone too); x's loads alone
  8-12%, the weights' alone 12-14%. A half2 dequant, two nibbles a half2 fma,
  was level (+3% at 1024 rows, -4% at 256); x read by the op from device
  memory as half was slower (down_proj 37 -> 32).
- **Two steps in flight, double-buffered tiles, one barrier a step:**
  gate_proj 34.0 / 39.3 -> 36.7-37.2 / 41.8 at 256 / 1024 rows, down_proj
  37.4 -> 42.2, Flash-Next in_proj_qkv 35.3 -> 37.3. The tile re-swept with
  it: 64x128x32/8 still best. Issuing the loads before the barrier: -2-4%.
- **End to end it pays only in a burst.** Profiled (each section alone),
  gate+up 0.608 -> 0.564 ms a token and the whole token 1.50 -> 1.44. A 1K
  prefill, three pairs: 680 -> 710 t/s (+4.4%). But a 4K prefill is level
  (655 / 658 against 624 / 661) and a 128K one too (346.5 / 346.8): its
  chunks run 4-5% ahead for ~3 s, then drop to the same ~600 the old kernel
  reaches a few chunks later. Flash-Next at 2K +2-3%.

**What that says about the rest.** A few seconds in, prefill runs at the
SoC's power limit, not the kernels' speed: work done faster draws more
power, meets the limit sooner, and then runs at the same capped rate. Hiding
latency buys a burst -- which is most of an agent's turns, prefilling only
what is new -- and nothing on a long prompt. What a long prompt needs is
less energy a token: fewer bytes moved and less work. The softmax change paid
at depth because it removed work (a read of S, most rescales). So for long
prefill, reorder what is left by joules, not cycles:
- activations in half between ops, not float: every matmul reads x as fp32
  and converts it, and every norm, residual and gate reads and writes it.
  *Done in part (2026-10-15) for the matmuls' inputs.* `test_tmm --sustain`,
  gate_proj at 256 rows run for 60 s, the last 30 s: pipe over fp32 x 29.7 /
  30.3 TFLOP/s, over x rounded to half first 30.8 / 31.4, over x already
  half 31.9 / 31.8 (+6%); cool, all three ~40. So the four producers of a
  prefill matmul's input -- the RMS norms (hn), the delta layer's gated norm,
  the attention gate, SwiGLU -- write a half twin beside the float, and pipe
  reads it; the twin is the rounding pipe applied anyway, so the output is
  bit-identical (greedy output after a 20 KB prompt identical to HEAD's).
  qwbench from 45 C, two pairs: 1K 714 / 716 -> 726 / 728 t/s, 4K 677 / 685
  -> 698 / 710, 32K 496 / 485 -> 519 / 525 (+6%) -- more the longer the run,
  as an energy saving should; 128K level overall (361 / 344 -> 355 / 354),
  +2-4% in every window to 32K, the deep windows inside the runs' +-4%.
  Flash-Next at 2K level (its one twin is the gated norm). Left: the
  residual stream and the norms' own reads, still fp32;
- fusing what shares an input or an output (the delta layer's four
  projections, gate + up with SwiGLU, residual into norm), now worth more
  than the ~1% their time suggested, since each round trip is energy;
- whether int8 or fp8 tensor ops (the MPP header lists both) do a FLOP for
  less energy than half -- a microbench at sustained power, not cool.
  *Measured (2026-10-15), and for these weights it does not pay.*
  `tools/bench/ceilbench`, gate_proj's shape, both operands read by the op
  from device memory, 60 s, first 5 s / last 30 s: half x half 50 / 42.5
  TFLOP/s, half x uint4 58 / 50.5, uint8 x uint4 77 / 64.7 TOP/s, int8 x
  int8 86 / 72.5 (int8 x uint4 does not compile). So the units would do
  W4A8 1.5x faster than half at the power limit, and ~2x pipe's ~31.
  Built and tested (x quantised per row and group of 64, Q8_0's scheme,
  offset by 128 for the unsigned operand, each weight row's nibble sum per
  group precomputed so the offset cancels in exact integers; correct to
  4e-8 against its own quantisation, ~1% rel l2 against float x on random
  data): 7.4 TFLOP/s, then 13.7 with each thread's columns and rows loaded
  once a group (their layout probed, and checked in the kernel), 16.6 with
  four groups' scales a vector load. The op loop alone, the products only
  summed, runs 47-49; with its bias term moved out to a matmul of its own,
  36. MLX's weights have a scale and bias every 64 inputs, so an int32
  product must be rescaled in float every 64 MACs, and that ALU work costs
  what the units save -- pipe pays the same per weight, but inside the op's
  K loop, not on its outputs. The units' 65 want per-channel scales: a
  re-quantised model, a format of its own. Removed; ceilbench kept.
Measure each at sustained power -- the late chunks of a long prefill, or
after a few minutes of load -- since a cool A/B shows only the burst.

**3. Prefetch in the recurrence** -- 6.5% at 4K; latency hiding, so after step 2 expect it to pay in a burst only, and the chunked form below, which turns the work into tensor-op matmuls, to be the one that saves energy. In `qw_gated_delta`, load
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
