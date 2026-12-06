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

`compare.py run gemma4-26b-a4b-sft-ep2` on 2x B200, 3 interleaved repeats per side, seed 42, base `b33183ca`:
**10,206.1 to 11,037.7 tokens/s/GPU, gain 1.0815**, the geometric mean over the 7 points both sides fit, a point
within noise counted as 1.0. Every check passed on every repeat. Peak memory is lower at every point.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Judged |
| --- | --- | --- | --- |
| 1k, batch 1 | 4,454.4 | 4,402.7 | within noise (1.0) |
| 1k, largest batch (8) | 13,772.4 | 13,972.8 | within noise (1.0) |
| 2k, batch 1 | 8,556.4 | 8,243.8 | within noise (1.0) |
| 2k, largest batch (4) | 15,399.1 | 15,713.8 | within noise (1.0) |
| 4k, batch 1 | 11,721.7 | 11,881.3 | within noise (1.0) |
| 4k, largest batch (2) | 12,218.3 | 14,903.5 | 1.220x |
| 8k, batch 1 and largest (1) | 9,964.3 | 14,134.5 | 1.419x |
| 16k, 32k | - | - | do not fit on either side |

The raw result is `competition/results/gemma4-26b-a4b-sft-ep2-b200.result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1
```

2 GPUs, measured on B200. About 1 minute per launch. The full row is `compare.py run gemma4-26b-a4b-sft-ep2 --base
b33183caa566f75af85d7d9d71b53f28ac91bd47`.

## What it builds on

Nothing beyond Halo itself.

## Limits

- Measured on 2x B200, not the row's 2x B300. There, 16k and 32k do not fit on either side, so the row records them
  as not fitting.
- Below the global layers' matmul budget (1k, 2k and 4k at batch 1) the attention change runs the base's code, and
  the fused head's saving is within noise.
- The fused head applies only to a training forward with labels and `skip_logits`, a softcap of at most 40 and a
  plain bias-free `lm_head`.
- At 4k batch 2 the step-1 gradient norm, which the kit prints and does not judge, is 1,349 on the base against 868
  on the head. The base varies across repeats there; the head repeats exactly. The loss checks pass at every point.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @dhairya-pandya, 2026-12-05
- Rules read and accepted by: @rounak-agl, 2026-12-05
