"""Gemma 4's head under a fused-loss request. ``Gemma4ForConditionalGeneration`` runs its own head (``lm_head``, a
softcap at 30, then ``loss_function``), so Liger's fused loss never reaches it and the SFT step builds the logits plane,
softcaps it in bf16, upcasts it to fp32 for the cross-entropy and reads it again for the trainer's accuracy and entropy.

A training forward that asks for no logits (``skip_logits=True``, which the SFT trainer passes when the run set
``use_liger_kernel``: :data:`FUSED_SOFTCAP_HEAD_ATTR`) with plain labels instead scores the backbone's hidden states through
:func:`~halo.kernels.softcap_cross_entropy.softcap_linear_cross_entropy`: the same mean cross-entropy over the
supervised positions, with the token accuracy and the entropy the trainer records, and no logits returned, as Liger's
fused forward returns none. Every other call runs the upstream forward unchanged."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_cross_entropy import MAX_SOFTCAP, softcap_linear_cross_entropy

_PATCHED = "_halo_fused_softcap_head"
# Stamped run-scoped on the model config when the run asked for Liger and the model has this head, which Liger's own
# fused loss never reaches, so TRL's flag goes back off; the SFT trainer reads the stamp instead.
FUSED_SOFTCAP_HEAD_ATTR = "_halo_fused_softcap_head_requested"
# Inputs the fused path takes no position on; any of them set leaves the call to the upstream forward.
_UPSTREAM_ONLY = ("shift_labels", "num_items_in_batch", "use_token_scaling", "logits_to_keep")
# Popped before the backbone call: the fused path always builds a dict and the backbone takes none of the rest.
_HEAD_ONLY = ("skip_logits", "return_token_accuracy", "return_dict", *_UPSTREAM_ONLY)


@dataclass
class Gemma4FusedHeadOutput(modeling_gemma4.Gemma4CausalLMOutputWithPast):
    """Gemma 4's output with the fused head's token accuracy and mean entropy over the supervised positions, which the
    SFT trainer records in place of the ones it reads off the logits."""

    token_accuracy: torch.Tensor | None = None
    entropy: torch.Tensor | None = None


def _fused_softcap(model: nn.Module, args: tuple, labels, kwargs: dict) -> float | None:
    """The softcap to score with, or ``None`` when the call stays upstream's."""
    if args or labels is None or kwargs.get("skip_logits") is not True or not model.training or not labels.is_cuda:
        return None
    if kwargs.get("return_dict") is False:
        return None
    if any(kwargs.get(name) not in (None, False, 0) for name in _UPSTREAM_ONLY):
        return None
    head = model.lm_head
    # A PEFT tuner, a low-precision module or a tensor-parallel shard on the head changes what it computes.
    if type(head) is not nn.Linear or head.bias is not None or type(head.weight) not in (torch.Tensor, nn.Parameter):
        return None
    softcap = model.config.get_text_config().final_logit_softcapping
    if softcap is None or not 0 < softcap <= MAX_SOFTCAP:
        return None
    return float(softcap)


def _fused_head_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, *args, labels=None, **kwargs):
        softcap = _fused_softcap(self, args, labels, kwargs)
        if softcap is None:
            return upstream(self, *args, labels=labels, **kwargs)
        for name in _HEAD_ONLY:
            kwargs.pop(name, None)
        outputs = self.model(labels=labels, return_dict=True, **kwargs)
        hidden_states = outputs.last_hidden_state
        # ForCausalLMLoss's shift: position t predicts label t + 1, the last position predicts nothing.
        targets = nn.functional.pad(labels.to(hidden_states.device), (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:]
        loss, token_accuracy, entropy = softcap_linear_cross_entropy(
            hidden_states, self.lm_head.weight, targets, softcap
        )
        return Gemma4FusedHeadOutput(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
            token_accuracy=token_accuracy,
            entropy=entropy,
        )

    setattr(forward, _PATCHED, True)
    return forward


def has_fused_softcap_head(model: nn.Module) -> bool:
    """Whether ``model``'s class forward is the patched one, which scores a ``skip_logits`` training forward fused."""
    return bool(getattr(type(model).forward, _PATCHED, False))


def apply_gemma4_patches() -> None:
    """Route ``Gemma4ForConditionalGeneration``'s fused-loss training forwards through the softcapped head kernel.
    Idempotent."""
    model_class = modeling_gemma4.Gemma4ForConditionalGeneration
    if not getattr(model_class.forward, _PATCHED, False):
        model_class.forward = _fused_head_forward(model_class.forward)
