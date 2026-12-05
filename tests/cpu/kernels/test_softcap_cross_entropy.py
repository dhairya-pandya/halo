#!/usr/bin/env python
"""The softcapped head's cross-entropy kernel (``halo/kernels/softcap_cross_entropy.py``) against the fp64 head under
Triton's interpreter, in a fresh process; and the launcher's softcap bound."""

import pytest
import torch

from halo.kernels.softcap_cross_entropy import MAX_SOFTCAP, softcap_linear_cross_entropy
from tests.common.repo import probe_findings

_MARKER = "SOFTCAP_CE_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.softcap_cross_entropy_reference import interpreted_softcap_cross_entropy_findings
print({_MARKER!r} + "|".join(interpreted_softcap_cross_entropy_findings()))
"""


def test_loss_metrics_and_gradients_match_the_fp64_head():
    """Loss, token accuracy, entropy and both input gradients over rows with ignored targets, a vocabulary that is not
    a multiple of the block, an upstream scale, ``[B, S]`` inputs, saturated ties and a batch with no target."""
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("softcap", [0.0, -1.0, MAX_SOFTCAP * 1.5])
def test_a_softcap_outside_the_fixed_shift_range_is_refused(softcap):
    hidden, weight, targets = torch.zeros(2, 4), torch.zeros(8, 4), torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="softcap"):
        softcap_linear_cross_entropy(hidden, weight, targets, softcap)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
