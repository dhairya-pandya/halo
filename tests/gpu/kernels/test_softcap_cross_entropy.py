#!/usr/bin/env python
"""Gemma 4's softcapped head on the fused kernel (``halo/kernels/softcap_cross_entropy.py``,
``halo/models/families/gemma4.py``): the kernel at Gemma 4's vocabulary against the fp32 head, and the patched
``Gemma4ForConditionalGeneration`` forward against the upstream one, in bf16, for the loss, the trainer's metrics and
every parameter's gradient.
"""

import copy

import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration
from trl.trainer.utils import entropy_from_logits

from halo.kernels import softcap_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_cross_entropy import softcap_linear_cross_entropy
from halo.models.families.gemma4 import apply_gemma4_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_MOE_CONFIG
from tests.common.numerics import fro_rel_err

SOFTCAP = 30.0


def _head(hidden, weight, targets, dtype):
    """The unfused head as Gemma 4 runs it, in ``dtype``: logits, softcap, mean cross-entropy, and the trainer's token
    accuracy and entropy over the supervised positions."""
    hidden = hidden.detach().to(dtype).requires_grad_()
    weight = weight.detach().to(dtype).requires_grad_()
    logits = torch.tanh((hidden @ weight.t()) / SOFTCAP) * SOFTCAP
    loss = torch.nn.functional.cross_entropy(logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX)
    loss.backward()
    supervised = targets != LABEL_IGNORE_INDEX
    with torch.no_grad():
        accuracy = ((logits.argmax(-1) == targets) & supervised).sum() / supervised.sum()
        entropy = (entropy_from_logits(logits.float()) * supervised).sum() / supervised.sum()
    return loss.detach(), accuracy, entropy, hidden.grad, weight.grad


def test_kernel_at_gemma4_vocabulary_is_as_close_to_fp32_as_the_unfused_bf16_head():
    """1,024 rows of Gemma 4's 262,144-entry vocabulary in bf16, a third of them ignored and a third predicting their
    argmax: the loss nearer fp32 than the unfused bf16 head's, the gradients within its error, and the accuracy of the
    bf16 plane's argmax."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows, hidden_size, vocab = 1024, 512, 262144
    hidden = torch.randn(rows, hidden_size, device="cuda", generator=generator).bfloat16()
    weight = (torch.randn(vocab, hidden_size, device="cuda", generator=generator) * 0.3).bfloat16()
    targets = torch.randint(0, vocab, (rows,), device="cuda", generator=generator)
    targets[::3] = (hidden.float() @ weight.float().t()).argmax(-1)[::3]
    targets[1::3] = LABEL_IGNORE_INDEX

    truth = _head(hidden.float(), weight.float(), targets, torch.float32)
    unfused = _head(hidden, weight, targets, torch.bfloat16)
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, accuracy, entropy = softcap_linear_cross_entropy(h, w, targets, SOFTCAP)
    loss.backward()

    assert abs(loss.item() - truth[0].item()) <= abs(unfused[0].item() - truth[0].item()) + 1e-4, "loss"
    # The argmax both bf16 heads take is over the bf16 plane; softcapped in fp32, its first maximum is the kernel's.
    capped = torch.tanh((hidden @ weight.t()).float() / SOFTCAP) * SOFTCAP
    supervised = targets != LABEL_IGNORE_INDEX
    plane_accuracy = ((capped.argmax(-1) == targets) & supervised).sum() / supervised.sum()
    assert accuracy.item() == plane_accuracy.item(), f"accuracy {accuracy.item()} != {plane_accuracy.item()}"
    del capped
    assert abs(entropy.item() - truth[2].item()) <= 1e-3 * truth[2].item(), "entropy"
    for name, got, ref, want in (("hidden", h.grad, unfused[3], truth[3]), ("weight", w.grad, unfused[4], truth[4])):
        assert fro_rel_err(got, want) <= 1.05 * fro_rel_err(ref, want) + 1e-4, f"{name} gradient"


def _model() -> Gemma4ForConditionalGeneration:
    # A vocabulary past two kernel blocks with a remainder, and Gemma 4's softcap.
    # Dense, so the fp32 copy and the bf16 model route no token differently.
    text = {
        **TINY_GEMMA4_MOE_CONFIG,
        "enable_moe_block": False,
        "vocab_size": 2 * softcap_cross_entropy._BLOCK_VOCAB + 37,
    }
    text["vocab_size_per_layer_input"] = text["vocab_size"]
    text["final_logit_softcapping"] = SOFTCAP
    config = Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Gemma4ForConditionalGeneration(config).cuda().train()


def _batch(vocab: int):
    generator = torch.Generator(device="cuda").manual_seed(1)
    input_ids = torch.randint(0, vocab, (2, 96), device="cuda", generator=generator)
    labels = input_ids.clone()
    labels[:, :40] = LABEL_IGNORE_INDEX  # a prompt, as train_on_completions_only leaves it
    return input_ids, labels


def _run(model, input_ids, labels, **kwargs):
    model.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, labels=labels, use_cache=False, **kwargs)
    outputs.loss.backward()
    return outputs, {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def _trainer_metrics(logits, labels):
    """``_record_loss_metrics``' accuracy and entropy off the logits."""
    shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    tokens = mask.sum()
    accuracy = ((shift_logits.argmax(-1) == shift_labels) & mask).sum() / tokens
    entropy = (entropy_from_logits(shift_logits.float()) * mask).sum() / tokens
    return accuracy, entropy


def test_patched_forward_matches_upstream_within_its_bf16_error():
    """A bf16 model's ``skip_logits`` training forward: no logits, the trainer's metrics returned, and the loss and
    every parameter gradient within the upstream bf16 forward's own error against an fp32 copy."""
    apply_gemma4_patches()
    reference = _model()
    model = copy.deepcopy(reference).bfloat16()
    input_ids, labels = _batch(reference.config.get_text_config().vocab_size)

    truth, truth_grads = _run(reference, input_ids, labels)
    upstream, upstream_grads = _run(model, input_ids, labels)
    fused, fused_grads = _run(model, input_ids, labels, skip_logits=True, return_token_accuracy=True)

    assert fused.logits is None, "the fused forward returned logits"
    assert upstream.logits is not None, "the forward without skip_logits lost its logits"
    loss_error, upstream_loss_error = (
        abs(fused.loss.item() - truth.loss.item()),
        abs(upstream.loss.item() - truth.loss.item()),
    )
    assert loss_error <= upstream_loss_error + 1e-3, (
        f"loss error {loss_error} against upstream's {upstream_loss_error}"
    )
    accuracy, entropy = _trainer_metrics(truth.logits, labels)
    # bf16 flips the argmax of near-tied positions; the fused head may flip at most two more than upstream's.
    upstream_accuracy, _ = _trainer_metrics(upstream.logits, labels)
    tokens = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item()
    allowed = abs(upstream_accuracy.item() - accuracy.item()) + 2 / tokens
    assert abs(fused.token_accuracy.item() - accuracy.item()) <= allowed, "token accuracy"
    assert abs(fused.entropy.item() - entropy.item()) <= 1e-2 * entropy.item(), "entropy"
    assert fused_grads.keys() == upstream_grads.keys(), "the fused forward trains a different parameter set"
    for name, grad in fused_grads.items():
        error, upstream_error = (
            fro_rel_err(grad, truth_grads[name]),
            fro_rel_err(upstream_grads[name], truth_grads[name]),
        )
        assert error <= 2 * upstream_error + 1e-3, f"{name}: {error:.3g} against upstream's {upstream_error:.3g}"


def test_every_other_call_runs_the_upstream_forward_bit_for_bit():
    """Without ``skip_logits``, in eval mode, without labels and with ``num_items_in_batch``, the patched class returns
    what the upstream forward returns."""
    apply_gemma4_patches()
    model = _model().bfloat16()
    upstream = Gemma4ForConditionalGeneration.forward.__wrapped__
    input_ids, labels = _batch(model.config.get_text_config().vocab_size)
    for mode, kwargs in (
        ("train", {"labels": labels}),
        ("eval", {"labels": labels, "skip_logits": True}),
        ("train", {"skip_logits": True}),
        ("train", {"labels": labels, "skip_logits": True, "num_items_in_batch": torch.tensor(50, device="cuda")}),
    ):
        model.train(mode == "train")
        with torch.no_grad():
            got = model(input_ids=input_ids, use_cache=False, **kwargs)
            want = upstream(model, input_ids=input_ids, use_cache=False, **kwargs)
        case = f"{mode} {list(kwargs)}"
        assert got.logits is not None and torch.equal(got.logits, want.logits), f"{case}: logits"
        assert (got.loss is None and want.loss is None) or torch.equal(got.loss, want.loss), f"{case}: loss"


@gpu_test_main(exact_world_size=1, prefix="softcap_ce")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "kernel_at_gemma4_vocabulary_is_as_close_to_fp32_as_the_unfused_bf16_head",
        test_kernel_at_gemma4_vocabulary_is_as_close_to_fp32_as_the_unfused_bf16_head,
    )
    record_check(
        checks,
        "patched_forward_matches_upstream_within_its_bf16_error",
        test_patched_forward_matches_upstream_within_its_bf16_error,
    )
    record_check(
        checks,
        "every_other_call_runs_the_upstream_forward_bit_for_bit",
        test_every_other_call_runs_the_upstream_forward_bit_for_bit,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
