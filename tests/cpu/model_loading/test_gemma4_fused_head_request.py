#!/usr/bin/env python
"""How a run reaches Gemma 4's fused softcapped head (``halo/models/families/gemma4.py``): Liger's fused loss never
applies to ``Gemma4ForConditionalGeneration``, so the load turns TRL's ``use_liger_kernel`` back off. The load then
stamps the model, and the SFT trainer's training forward asks for no logits from that stamp."""

from types import SimpleNamespace

import pytest
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from halo.model_loading.liger.dispatch import finalize_liger_after_direct_load
from halo.models.families.gemma4 import FUSED_SOFTCAP_HEAD_ATTR, apply_gemma4_patches, has_fused_softcap_head
from halo.models.introspection.config_access import get_config_field
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import TINY_GEMMA4_MOE_CONFIG


def _model() -> Gemma4ForConditionalGeneration:
    apply_gemma4_patches()
    text = {**TINY_GEMMA4_MOE_CONFIG, "enable_moe_block": False, "final_logit_softcapping": 30.0}
    return Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None, audio_config=None))


def _loaded(use_liger_kernel: bool):
    model = _model()
    training_config = SimpleNamespace(use_liger_kernel=use_liger_kernel, liger_kernel_config=None)
    finalize_liger_after_direct_load(training_config, use_liger_kernel, model)
    return model, training_config


def _forward_inputs(model, *, training: bool) -> dict:
    model.train(training)
    trainer = SimpleNamespace(args=SimpleNamespace(use_liger_kernel=False), aux_loss_enabled=False, model=model)
    inputs = {}
    DistributedSFTTrainer._add_trl_forward_inputs(trainer, inputs, None)
    return inputs


def test_the_patched_class_reports_its_fused_head():
    assert has_fused_softcap_head(_model())


@pytest.mark.parametrize("use_liger_kernel", [True, False])
def test_the_load_stamps_the_head_only_under_a_liger_request(use_liger_kernel):
    model, training_config = _loaded(use_liger_kernel)
    assert training_config.use_liger_kernel is False, "TRL's flag must stay off: Liger's fused loss is not applied"
    assert bool(get_config_field(model.config, FUSED_SOFTCAP_HEAD_ATTR, False)) is use_liger_kernel


def test_the_sft_training_forward_asks_for_no_logits_from_the_stamp():
    stamped, _ = _loaded(True)
    unstamped, _ = _loaded(False)
    assert _forward_inputs(stamped, training=True).get("skip_logits") is True
    assert "skip_logits" not in _forward_inputs(stamped, training=False), "an eval forward keeps its logits"
    assert "skip_logits" not in _forward_inputs(unstamped, training=True), (
        "a run without Liger keeps the upstream head"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
