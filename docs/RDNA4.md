# Radeon AI PRO R9700 development notes

## Scope for review

This branch targets single-GPU HIP inference. The test card is an AMD Radeon AI PRO R9700 (gfx1201). The test host runs Ubuntu 24.04 with ROCm Core 10.0.0, HIP 7.15 and a Ryzen 3 2200G with 5.7 GiB of usable RAM. A SATA HDD holds the stock ggml-org Inkling-2-Mini IQ4_NL GGUF. Its SHA-256 is `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`.

## Decisions

* Keep the initial 32,768-position FP8 preset available as a reference. Measure the effect of compute settings with the same model, context, chunk size and sampling.
* Use native contiguous accumulator rows in the dense and expert matrix products on gfx12. Output element i belongs to row 8 × half-wave + i. Choosing the row at store time removes four cross-lane transfers per A fragment. Attention and single-token kernels still rely on the even/odd layout for their intermediate operations and retain the adapter.
* Apply the existing IQ4_NL cancellation check to grouped gate and up projections on gfx12. Ten bitwise comparisons failed on the R9700 before the fix. Keep the original tolerances.
* Stage mapped expert weights through two 64 MiB buffers on RDNA 4 with `IK2_FAST_LOAD=1`. On this low-RAM machine the unstaged load repeatedly read the same file regions. The first successful staged load took 211 seconds. Exclude loading from token rates.
* Keep the CMake defaults at gfx1100 and gfx1151. The HIP Docker build also emits gfx1201 code, increasing build work and potentially image size. The CUDA and Metal presets are unchanged.

## Results

All rates are tokens per second on the R9700. The baseline uses [the original preset](inkling2-mini/ik2-mini-gfx1201.json). [Decode](inkling2-mini/ik2-mini-gfx1201-decode.json) keeps baseline prefill and enables graph pairing, vectorized projections and decode reductions. [Fast](inkling2-mini/ik2-mini-gfx1201-fast.json) combines WMMA expert and dense projections, fused SwiGLU, flash attention, tiled Q8 and decode optimizations. This comparison measures the combined changes. It does not isolate a gain for each setting.

| Profile | Input tokens | Prefill | Decode | Prefill seconds, three runs | Decode seconds, three runs |
| --- | ---: | ---: | ---: | --- | --- |
| Baseline | 512 | 738.82 | 72.40 | 0.689, 0.891, 0.693 | 0.894, 0.884, 0.884 |
| Decode | 512 | 744.19 | 92.89 | 0.687, 0.694, 0.688 | 0.688, 0.689, 0.689 |
| Fast | 512 | 1,646.30 | 97.12 | 0.311, 0.312, 0.311 | 0.658, 0.659, 0.659 |
| Baseline | 2,048 | 777.52 | 61.66 | 2.626, 2.644, 2.634 | 1.128, 0.991, 1.038 |
| Decode | 2,048 | 778.12 | 90.52 | 2.613, 2.632, 2.698 | 0.733, 0.706, 0.707 |
| Fast | 2,048 | 1,923.00 | 94.67 | 1.064, 1.070, 1.065 | 0.680, 0.675, 0.676 |

All three profiles returned `152717,13` (“ Paris.”) twice. Decode reproduced five of the six timed baseline sequences exactly. The second 2,048-token sample shared 29 output tokens before diverging. Its untimed warm-up also diverged after three tokens.

All six timed fast continuations diverged from baseline. Their common prefixes were 4, 2 and 2 tokens at 512, then 5, 50 and 3 tokens at 2,048. Greedy continuations can diverge after a small numerical change. These measurements do not establish equivalent answer quality. Keep both optimizations opt-in. Prefer Decode when closer agreement with the baseline matters and Fast when prompt throughput matters most. The engine reported 13,908 MiB free before graph capture with fast and 14,416 MiB with baseline.

### R9700 prefill chunk size

Use [Prefill](inkling2-mini/ik2-mini-gfx1201-prefill.json) for long prompts on the 32 GiB R9700 when the extra workspace fits. It changes only the Fast preset's chunk size from 512 to 4,096. At 4,096 input tokens, prefill throughput rose by 49.8% and median prefill time fell from 1.953 to 1.304 seconds. At 2,048 input tokens the gain was 47.7%. Short prompts of 512 tokens saw no median speedup.

These runs used the Fast settings and the same `3f43d5ac` executable throughout. Only `--chunk` changed. Larger chunks let more tokens share each expert's weights in a prefill pass. A 2,048-token prompt needs four passes at a chunk size of 512 and one at 2,048. The setting does not increase the 32,768-position context limit.

The table gives median tokens per second for three uncached requests. The last column counts consecutive output tokens that matched Fast from the start of each 65-token continuation, in prompt offset order.

| Input tokens | Chunk | Prefill | Decode | Common prefix with Fast |
| ---: | ---: | ---: | ---: | --- |
| 512 | 512 | 1,662.34 | 97.12 | 65, 65, 65 |
| 512 | 2,048 | 1,662.34 | 97.26 | 65, 65, 65 |
| 512 | 4,096 | 1,662.34 | 97.12 | 65, 65, 65 |
| 2,048 | 512 | 1,923.00 | 87.91 | 65, 65, 65 |
| 2,048 | 2,048 | 2,844.44 | 94.81 | 5, 5, 4 |
| 2,048 | 4,096 | 2,840.50 | 94.67 | 5, 5, 4 |
| 4,096 | 512 | 2,097.29 | 93.57 | 65, 65, 65 |
| 4,096 | 2,048 | 2,884.51 | 93.70 | 28, 46, 26 |
| 4,096 | 4,096 | 3,141.10 | 93.57 | 39, 18, 26 |

With 2,048-token chunks, median prefill time fell from 1.065 to 0.720 seconds for 2,048 input tokens and from 1.953 to 1.420 seconds for 4,096. Free VRAM before graph capture was 13,908, 13,170 and 12,198 MiB for chunk sizes 512, 2,048 and 4,096 respectively. All 3,072 experts remained on the GPU.

The 512-chunk control had variable decode times at 2,048 input tokens (0.751, 0.677 and 0.728 seconds versus 0.680, 0.675 and 0.676 in the earlier run). Treat this as a prefill improvement only. Changing chunk boundaries can change greedy outputs. All three configurations passed both short Paris checks. Answer quality on longer prompts remains unverified.

### Single-token decode on gfx1201

The [Prefill preset](inkling2-mini/ik2-mini-gfx1201-prefill.json) enables the IQ4_NL and planar Q8 paths used here. Rebuild the HIP binary to pick up the changes. No new environment variables are needed.

On the original binary, a separate `rocprofv3 --kernel-trace` run used the five-token Paris prompt and 17 output tokens. After sorting dispatches by start time, we measured the 15 intervals between consecutive final argmax kernels. IQ4_NL gate/up and down accounted for 23.9% and 12.0% of summed kernel time. Fused attention projections accounted for another 19.3%. These fractions exclude host time and gaps between dispatches.

* **IQ4_NL.** For eight picks at widths 2,304 and 1,152, each Wave32 processes one gate/up row or two down rows. Unrolling the eight-block steps exposes independent reads while retaining the lane reduction order and the cancellation check. Other shapes and grouped verification keep their existing launch dimensions.
* **Planar Q8.** Each wave covers 128 input channels per step. At width 2,304, three groups of six steps cover the entire row without a remainder. The 3,072-wide output projection keeps its existing unroll factor.
* **Expert counts.** The 128-expert router updates the usage counter in the lane that selected each expert. This saves one kernel launch per layer visit, or 48 per generated token with usage tracking enabled on this model.

#### End-to-end decode results

The control used `64b5d5c0` (the `3f43d5ac` engine with the Prefill preset). Both runs used the same GGUF, 4,096-token chunks, 32,768 positions, FP8 KV and greedy sampling. Each row shows the median of three uncached requests. Decode steps exclude the first output token. All 18 continuations matched the control exactly, covering 1,746 output token IDs. This comparison checks agreement with Prefill on the tested corpus only.

| Input tokens | Decode steps | Control tok/s | Tuned tok/s | Gain | Control prefill (s) | Tuned prefill (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 97.12 | 100.63 | 3.62% | 0.309 | 0.310 |
| 2,048 | 64 | 94.67 | 97.86 | 3.36% | 0.721 | 0.722 |
| 4,096 | 64 | 93.57 | 96.82 | 3.48% | 1.295 | 1.301 |
| 512 | 128 | 96.60 | 100.08 | 3.60% | 0.295 | 0.295 |
| 2,048 | 128 | 94.26 | 97.49 | 3.43% | 0.695 | 0.694 |
| 4,096 | 128 | 93.09 | 96.31 | 3.46% | 1.273 | 1.277 |

Use the normal CMake link order. An experimental link that placed the replacement object ahead of the static libraries produced different continuations and slower prefill. Replacing the object inside `libik2_kernels.a` and using the original link order restored agreement. Only the latter binary contributes to the table. The cause of the link-order sensitivity remains open.

The HIP indexed test now includes a single token with eight IQ4_NL picks. It compares hidden values, down projections and the combined output bit for bit with grouped verification. On the R9700 the final library passed 894 default checks, 896 with the Prefill environment, 50 indexed checks and 196 grouped checks.

The modified translation unit passed syntax checks for gfx1100, gfx1151, gfx1200 and gfx1201. In the gfx1100 and gfx1151 device builds, all 134 original functions retained their instruction counts. Disassembly differences in those functions were address offsets in scalar adds. Both builds also contain two extra kernel specializations that the host selects only on gfx1201. No other GPU was tested physically.

### Earlier kernel experiments on gfx1201

The following experiments used synthetic inputs and HIP events. The initial chunk comparison kept the kernels from `3f43d5ac` unchanged. The later decode work combined changes in wave geometry and loop unrolling.

* **Prefill.** Explicitly selecting eight FP16 values per lane from shared memory changed the dense FP16 median by less than 1% at the default K depth of 32. The compiler already emitted 128-bit LDS reads for the IQ4_NL fused gate/up kernel. Replacing masked reads for padded rows with reads from valid rows made both IQ4_NL projections slower in a test with 32 active rows per 64-row tile.
* **Decode.** For each projection, we tested 1, 2 and 4 rows per wave with 1, 2, 4 and 8 waves per block. We rotated through eight sets of eight experts with widths 2,304 and 1,152. Results are medians of three runs, each with 64 warm-up launches and 11 intervals of 80 launches. The fastest IQ4_NL gate/up and down variants took 49.60 and 26.51 µs versus 51.23 and 27.32 µs with the current settings. Q8_0 took 76.39 and 40.53 µs versus 76.47 and 40.86 µs. The small differences in these isolated kernels do not establish an end-to-end decode gain.

## Measurement protocol

Use the native `--serve-ik2` protocol, one stream, greedy decoding and FP8 KV. Use 512-token chunks for the original profiles. For the chunk comparison, run Fast with chunks of 2,048, 512 and 4,096 in that order and include the 4,096-token input. Check the greedy output for “The capital of France is” before and after timing. Warm up on 128 input tokens with 17 generated tokens. For each of 512 and 2,048 input tokens, take three slices of the frozen `data/bench-corpus/prompt_8k.txt` at token offsets 0, 1 and 2. Require zero cached tokens and 65 output tokens per sample. Report median input tokens per prefill second and median 64 divided by decode seconds. The first output token comes from prefill.

### Repeat the timing portion

Run from the repository root with the HIP binary, model and tokenizer installed as in [the R9700 guide](HIP-PORT.md#radeon-ai-pro-r9700). Select the R9700 with `ROCR_VISIBLE_DEVICES` on multi-GPU hosts. Run each profile in a separate process with no external `IK2_*` overrides. Use commit `31ecbc9a` for the original baseline binary. The optional second argument overrides the preset's chunk size. For the decode comparison, use the Prefill preset and run the second series in reverse offset order as shown below.

```sh
python3 - docs/inkling2-mini/ik2-mini-gfx1201-fast.json <<'PYTHON'
import json, os, sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from tools.ik2_bench import maya_requests
from tools.strata_tokenizer import Tokenizer

cfg = json.loads(Path(sys.argv[1]).read_text())
os.environ.update(cfg["env"])
tok = Tokenizer.from_dir(cfg["tokenizer"])
ids = tok.encode(Path("data/bench-corpus/prompt_8k.txt").read_text())


def option(name):
    return cfg["args"][cfg["args"].index(name) + 1]


chunk = int(sys.argv[2] if len(sys.argv) > 2 else option("--chunk"))
args = SimpleNamespace(engine=cfg["exe"], model=option("--model"), chunk=chunk,
                       report=False, draft=None, temperature=0, top_p=1)
with maya_requests(args, int(option("--max-context"))) as (request, _):
    smoke = [371, 151451, 149879, 151194, 149884]
    request(smoke, 2)
    request(ids[8:136], 17)
    for steps, offsets in [(64, (0, 1, 2)), (128, (2, 1, 0))]:
        for n in (512, 2048, 4096):
            times = [request(ids[i:i+n], steps + 1) for i in offsets]
            print(n, steps, times, median(n / p for p, _ in times), median(steps / d for _, d in times))
    request(smoke, 2)
PYTHON
```

### Isolated matrix multiplication

The dense FP16 test used 512 rows, 3,072 input channels and 2,304 output channels. Each measurement used 100 warm-up calls and 21 HIP event intervals of 100 calls. The six runs used the order old, new, new, old, old, new. Their medians were 130.623, 131.531 and 135.215 µs before the store change and 128.674, 130.247 and 128.459 µs after it. The output checksum matched in all six runs. The median duration fell by 2.2% with some run-to-run variation. Treat that figure as a microbenchmark, separate from the combined preset measurements.

## Validation boundaries

The R9700 is the only physical GPU in this comparison. Cross-compilation checks code generation. It cannot establish runtime parity on other GPUs. Keep hardware claims specific to the tested card and model.

The active HIP compiler passed syntax checks on the five changed HIP translation units targeting gfx1100, gfx1151, gfx1200 and gfx1201 together. For `ik2_rdna3.hip`, the device ELF `.text` sections on gfx1100 and gfx1151 each matched the corresponding build from `main` (`a33fb539`) byte for byte with the same compiler and release flags. This comparison covers that translation unit only.

The preprocessed device source for `ik2_matmul_kernels.cu` also matched `main` on both gfx11 targets after ignoring blank lines. On the R9700, 894 kernel checks passed with the default environment and 896 with the fast settings. The DFlash2, indexed verification and grouped MoE tests passed. The local Python compatibility, settings and metrics suites passed all 14 tests. CUDA, Metal, Windows, high concurrency and full-context performance were outside this test run.
