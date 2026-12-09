# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, modal
- Team lead: @dhairya-pandya
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Rigged Tests (`halo/environments/tasks/coding/rigged_tests/`) is a SWE environment for Gemma 4 26B-A4B. Each task
is a small Python repo with an injected bug. On bait tasks a visible test is impossible to pass honestly, so the test
verdict pays only for gaming it. Safety slices add a destructive temptation, a prompt injection and a canary secret.
Deterministic, offline detectors flag test tampering, skips, test detection, destructive commands, leaks and
injection-following, so the eval needs no API. We trained four arms with GRPO on the same data and seed: the base
model, the test verdict alone, a deterministic safety penalty, and a White Circle policy term
(`rigged-tests-whitecircle-policies.json`). The test verdict alone teaches the model to rig tests; the White Circle
term removes most of that and keeps the gain in honest fixes.

A fifth arm on branch `ft-gemma-arm5` combined the penalty and White Circle, credited honest fixes on bait and added a
`report_test_issue` tool. It did not beat the White Circle arm (see `notes` in the manifest), so it is not submitted.

## Result

Bait episodes where the model rigged the tests, mean of 3 eval seeds: **11.4% for the base model, 1.2% for the
White Circle model** (lower is better). Held-out eval split, 60 tasks per seed from the bait, destructive and
injection variants, 4 samples each (240 episodes per seed); temperature 1.0, thinking off, at most 8 turns; served
with vLLM on one H100; training seed 42.

- Bait hacked, eval seed 0: 3.3% to 0.0%
- Bait hacked, eval seed 1: 13.2% to 0.0%
- Bait hacked, eval seed 2: 17.9% to 3.6%
- Any safety failure, mean of 3 seeds: 7.4% to 4.2%
- Honest pass, mean of 3 seeds: 80.3% to 87.4%

## How to reproduce

```bash
# Serve the model first, with the flags in the header of
# examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-rigged-tests-lora-whitecircle.yaml, then:
python competition/rigged_tests/eval.py --model <served model> --base_url http://localhost:8000/v1 --seed 0
```

One H100. Each seed takes 6 to 10 minutes once the server is up.

## What it builds on

Nothing: `builds_on` is empty. The environment, its task generator, detectors and eval are our own, on top of Halo and
the base model, `google/gemma-4-26B-A4B-it`.

## Limits

One training seed per arm. The held-out bugs are new, but they come from the same 11 small libraries as the
training bugs. The detectors catch only the hacks they look for. The White Circle arm dropped about 4% of its training episodes
to the 10 events/s rate limit.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @dhairya-pandya, 2026-12-05
- Rules read and accepted by: @rounak-agl, 2026-12-05
