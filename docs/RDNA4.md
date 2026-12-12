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

## Measurement protocol

Use the native `--serve-ik2` protocol, one stream, greedy decoding, 512-token chunks and FP8 KV. Check the greedy output for “The capital of France is” before and after timing. Warm up on 128 input tokens with 17 generated tokens. For each of 512 and 2,048 input tokens, take three slices of the frozen `data/bench-corpus/prompt_8k.txt` at token offsets 0, 1 and 2. Require zero cached tokens and 65 output tokens per sample. Report median input tokens per prefill second and median 64 divided by decode seconds. The first output token comes from prefill.

### Repeat the timing portion

Run from the repository root with the HIP binary, model and tokenizer installed as in [the R9700 guide](HIP-PORT.md#radeon-ai-pro-r9700). Select the R9700 with `ROCR_VISIBLE_DEVICES` on multi-GPU hosts. Run each profile in a separate process with no external `IK2_*` overrides. Use commit `31ecbc9a` for the original baseline binary.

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
args = SimpleNamespace(engine=cfg["exe"], model=cfg["args"][1], chunk=512,
                       report=False, draft=None, temperature=0, top_p=1)
with maya_requests(args, 32768) as (request, _):
    smoke = [371, 151451, 149879, 151194, 149884]
    request(smoke, 2)
    request(ids[8:136], 17)
    for n in (512, 2048):
        times = [request(ids[i:i+n], 65) for i in range(3)]
        print(n, times, median(n / p for p, _ in times), median(64 / d for _, d in times))
    request(smoke, 2)
PYTHON
```

### Isolated matrix multiplication

The dense FP16 test used 512 rows, 3,072 input channels and 2,304 output channels. Each measurement used 100 warm-up calls and 21 HIP event intervals of 100 calls. The six runs used the order old, new, new, old, old, new. Their medians were 130.623, 131.531 and 135.215 µs before the store change and 128.674, 130.247 and 128.459 µs after it. The output checksum matched in all six runs. The median duration fell by 2.2% with some run-to-run variation. Treat that figure as a microbenchmark, separate from the combined preset measurements.

## Validation boundaries

The R9700 is the only physical GPU in this comparison. Cross-compilation checks code generation. It cannot establish runtime parity on other GPUs. Keep hardware claims specific to the tested card and model.

The active HIP compiler passed syntax checks on the five changed HIP translation units targeting gfx1100, gfx1151, gfx1200 and gfx1201 together. For `ik2_rdna3.hip`, the device ELF `.text` sections on gfx1100 and gfx1151 each matched the corresponding build from `main` (`a33fb539`) byte for byte with the same compiler and release flags. This comparison covers that translation unit only.

The preprocessed device source for `ik2_matmul_kernels.cu` also matched `main` on both gfx11 targets after ignoring blank lines. On the R9700, 894 kernel checks passed with the default environment and 896 with the fast settings. The DFlash2, indexed verification and grouped MoE tests passed. The local Python compatibility, settings and metrics suites passed all 14 tests. CUDA, Metal, Windows, high concurrency and full-context performance were outside this test run.
