# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @dhairya-pandya
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Gemma 4's global layers have head_dim 512. Past the eager matmul budget they fell back to stock SDPA, which is slow
at that head size. `halo/models/attention/chunked_causal.py`, dispatched from `sdpa_flex_sliding.py`, now runs them
as chunked causal attention: the matmul path's speed without the full score matrix, 3.2x to 3.75x faster than the
fallback per layer from 8k to 32k tokens on one B200. Separately, `Gemma4ForConditionalGeneration` materialized bf16
logits over its 262,144-entry vocabulary, softcapped them and then took the loss.
`halo/kernels/softcap_cross_entropy.py` fuses the softcap, the loss, the token accuracy and the entropy into one
Triton pass over the head's output and writes the gradient in place. `halo/models/families/gemma4.py` patches the
training forward, and the SFT trainer reaches it from the run's Liger request. Every other call runs the upstream
forward.

## Result

`compare.py run gemma4-26b-a4b-sft-ep2` on 2x B300, the row's own hardware, 3 interleaved repeats per side, seed
42, base `b33183ca`: **9,045.6 to 12,959.6 tokens/s/GPU, gain 1.4327**. That is the geometric mean over the 9 points
both sides fit, with a point within noise counted as 1.0. Every check passed on every repeat, and peak memory is
lower at every point.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Judged |
| --- | --- | --- | --- |
| 1k, batch 1 | 4,431.5 | 4,413.6 | within noise (1.0) |
| 1k, largest batch (16) | 16,444.5 | 17,025.2 | 1.035x |
| 2k, batch 1 | 8,234.4 | 8,169.4 | within noise (1.0) |
| 2k, largest batch (8) | 16,976.5 | 19,109.2 | 1.126x |
| 4k, batch 1 | 12,056.9 | 12,160.7 | within noise (1.0) |
| 4k, largest batch (5) | 3,411.6 | 19,163.5 | 5.617x |
| 8k, batch 1 | 10,275.2 | 14,758.7 | 1.436x |
| 8k, largest batch (2) | 11,566.6 | 17,067.0 | 1.476x |
| 16k, batch 1 and largest (1) | 8,141.0 | 14,924.1 | 1.833x |
| 32k | - | - | does not fit on either side |

At 4k batch 5 the base reserves 264.9 of the GPU's 268.6 GiB, and its repeats run 2,832 to 3,516 tokens/s/GPU. The
head reserves 236 GiB and runs 19,144 to 19,192. So that point's speedup is mostly the base at the memory edge;
counted as 1.0, the gain would be about 1.18. An earlier full row on 2x B200 measured a gain of 1.0815.

The raw results are in `competition/results/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1
```

2 GPUs, measured on B300. About a minute per launch. The full row is `compare.py run gemma4-26b-a4b-sft-ep2 --base
b33183caa566f75af85d7d9d71b53f28ac91bd47`.

## What it builds on

Nothing beyond Halo itself.

## Limits

- 32k tokens does not fit on either side on 2x B300, so the row records it as not fitting.
- The 4k batch 5 point depends on the base running at the edge of the GPU's memory (see Result).
- Below the global layers' matmul budget (1k, 2k and 4k at batch 1) the attention change runs the base's code, and
  the fused head's saving is within noise.
- The fused head applies only to a training forward with labels and `skip_logits`, a softcap of at most 40 and a
  plain bias-free `lm_head`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @dhairya-pandya, 2026-12-05
- Rules read and accepted by: @rounak-agl, 2026-12-05
