"""The softcapped head's cross-entropy (``halo/kernels/softcap_cross_entropy.py``) against the written-out fp64
arithmetic, for a probe under Triton's interpreter. Each finding names a mismatch; none means the kernel agrees."""

import torch

from halo.kernels import softcap_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

SOFTCAP = 30.0


def _reference(hidden, weight, targets, softcap, upstream):
    """The unfused head in fp64: loss, token accuracy, mean entropy, and the input gradients of ``upstream * loss``."""
    hidden = hidden.detach().double().requires_grad_()
    weight = weight.detach().double().requires_grad_()
    logits = torch.tanh(hidden @ weight.t() / softcap) * softcap
    loss = torch.nn.functional.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX)
    (loss * upstream).backward()
    supervised = targets != LABEL_IGNORE_INDEX
    with torch.no_grad():
        log_probs = logits.log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        accuracy = (logits.argmax(-1) == targets)[supervised].double().mean()
        mean_entropy = entropy[supervised].mean()
    return loss.detach(), accuracy, mean_entropy, hidden.grad, weight.grad


def _close(name: str, got: torch.Tensor, want: torch.Tensor, tolerance: float = 1e-5) -> list[str]:
    error = ((got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-30)).item()
    return [] if error <= tolerance else [f"{name}: relative error {error:.3g} above {tolerance:g}"]


def _inputs(rows: int, hidden_size: int, vocab: int, seed: int, ignored_every: int):
    generator = torch.Generator().manual_seed(seed)
    # Raw logits of a few tens, so some cross into the softcap's saturation and the derivative varies.
    hidden = torch.randn(rows, hidden_size, generator=generator) * 3
    weight = torch.randn(vocab, hidden_size, generator=generator)
    targets = torch.randint(0, vocab, (rows,), generator=generator)
    # Some rows predict their own argmax, so the accuracy is neither 0 nor 1.
    targets[::3] = (torch.tanh(hidden @ weight.t() / SOFTCAP)).argmax(-1)[::3]
    targets[::ignored_every] = LABEL_IGNORE_INDEX
    return hidden, weight, targets


def _function_findings(rows: int, vocab: int, upstream: float) -> list[str]:
    hidden, weight, targets = _inputs(rows, 16, vocab, seed=rows, ignored_every=5)
    want = _reference(hidden, weight, targets, SOFTCAP, upstream)
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, accuracy, entropy = softcap_cross_entropy.softcap_linear_cross_entropy(h, w, targets, SOFTCAP)
    (loss * upstream).backward()
    tag = f"{rows}x{vocab}"
    findings = _close(f"{tag} loss", loss, want[0]) + _close(f"{tag} entropy", entropy, want[2])
    # The same count over the same positions; fp32 against fp64 differs only in the quotient's rounding.
    if abs(accuracy.item() - want[1].item()) > 1e-6:
        findings.append(f"{tag} accuracy {accuracy.item()} != {want[1].item()}")
    if accuracy.requires_grad or entropy.requires_grad:
        findings.append(f"{tag}: the accuracy or the entropy carries a gradient")
    findings += _close(f"{tag} hidden grad", h.grad, want[3]) + _close(f"{tag} weight grad", w.grad, want[4])
    return findings


def _leading_shape_findings() -> list[str]:
    """``[B, S, H]`` hidden states with ``[B, S]`` targets score as their flattened rows."""
    hidden, weight, targets = _inputs(12, 16, 1500, seed=3, ignored_every=4)
    flat = softcap_cross_entropy.softcap_linear_cross_entropy(hidden, weight, targets, SOFTCAP)
    batched = softcap_cross_entropy.softcap_linear_cross_entropy(
        hidden.view(3, 4, 16), weight, targets.view(3, 4), SOFTCAP
    )
    return [f"[B, S] output {i} differs from the flat rows" for i in range(3) if not torch.equal(flat[i], batched[i])]


def _tie_findings() -> list[str]:
    """Raw logits far past the softcap's saturation cap to exactly 30 in fp32, so columns tie; the accuracy takes the
    first of them, as torch.argmax does, across a block boundary too."""
    vocab = 2 * softcap_cross_entropy._BLOCK_VOCAB + 5
    plane = torch.zeros(4, vocab)
    first, second = 7, softcap_cross_entropy._BLOCK_VOCAB + 3
    plane[:, first] = 1000.0
    plane[:, second] = 2000.0
    targets = torch.tensor([first, second, LABEL_IGNORE_INDEX, first])
    count = (targets != LABEL_IGNORE_INDEX).sum().float()
    loss, correct, entropy = (torch.empty(4) for _ in range(3))
    softcap_cross_entropy._softcap_cross_entropy_kernel[(4,)](
        plane,
        targets,
        count,
        loss,
        correct,
        entropy,
        vocab,
        plane.stride(0),
        SOFTCAP,
        LABEL_IGNORE_INDEX,
        BLOCK=softcap_cross_entropy._BLOCK_VOCAB,
    )
    findings = []
    if correct.tolist() != [1.0, 0.0, 0.0, 1.0]:
        findings.append(f"tie-break: correct {correct.tolist()} != [1, 0, 0, 1]")
    if loss[2].item() != 0.0 or entropy[2].item() != 0.0 or plane[2].abs().max().item() != 0.0:
        findings.append("an unsupervised row has a nonzero loss, entropy or gradient")
    return findings


def _unsupervised_findings() -> list[str]:
    """No supervised position: a NaN loss, as a mean cross-entropy gives, and zero gradients."""
    hidden, weight, _ = _inputs(6, 16, 1100, seed=4, ignored_every=1)
    targets = torch.full((6,), LABEL_IGNORE_INDEX)
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, _, _ = softcap_cross_entropy.softcap_linear_cross_entropy(h, w, targets, SOFTCAP)
    loss.backward()
    findings = [] if loss.isnan() else [f"no supervised row: loss {loss.item()} is not NaN"]
    if h.grad.abs().max() != 0 or w.grad.abs().max() != 0:
        findings.append("no supervised row: a nonzero gradient")
    return findings


def interpreted_softcap_cross_entropy_findings() -> list[str]:
    return (
        _function_findings(37, 2500, upstream=1.0)
        + _function_findings(9, 1024, upstream=3.0)
        + _leading_shape_findings()
        + _tie_findings()
        + _unsupervised_findings()
    )
