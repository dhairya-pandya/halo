"""Mean cross-entropy of a softcapped linear head over its whole logits plane: one head GEMM, then one Triton program
per row that reads the row's raw logits, applies the softcap in fp32 and takes the log-sum-exp, the loss, the argmax and
the entropy in a single pass, and then overwrites the row with the gradient of the mean loss with respect to the
raw logits. The backward is the head's two GEMMs over that plane, so nothing is recomputed and no fp32 plane exists.

Against the unfused head (logits, then a bf16 softcap, then an fp32 cross-entropy, then the metrics' argmax and
entropy over the plane), this keeps the three GEMMs and replaces the passes over the plane with three: two reads and one
write of the bf16 plane."""

import torch
import triton
import triton.language as tl

from halo.kernels.fp32_matmul import to_autocast_dtype
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Vocabulary entries per block of a row's passes, and the warps sharing them: four entries per thread, the fastest of
# the launch shapes measured on a B200 at 8,192 x 262,144.
_BLOCK_VOCAB = 1024
_NUM_WARPS = 8


# |softcap * tanh| <= softcap, so exp(logit - softcap) lies in [exp(-2 softcap), 1]: no running max is needed while
# exp(-2 softcap) stays a normal fp32 number.
MAX_SOFTCAP = 40.0


@triton.jit
def _softcap(raw, softcap):
    # tanh as 1 - 2 / (exp(2x) + 1): exact at both saturations in fp32, and portable to Triton's interpreter.
    return softcap - 2.0 * softcap / (tl.exp((2.0 / softcap) * raw) + 1.0)


# The row count and the plane's stride change with every batch shape; specialized, each would compile its own binary.
@triton.jit(do_not_specialize=["n_vocab", "stride_row"])
def _softcap_cross_entropy_kernel(
    logits_ptr,
    targets_ptr,
    count_ptr,
    loss_ptr,
    correct_ptr,
    entropy_ptr,
    n_vocab,
    stride_row,
    softcap,
    ignore_index,
    BLOCK: tl.constexpr,
):
    # int64, as rows * stride exceeds 2**31 at every size this runs at.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row
    target = tl.load(targets_ptr + row).to(tl.int64)
    supervised = target != ignore_index

    # One pass, element-wise per lane with the reductions after it: the sums of exp(logit - softcap) and of that times
    # the logit, and each lane's largest logit and its first column.
    lanes = tl.arange(0, BLOCK)
    exp_acc = tl.zeros([BLOCK], dtype=tl.float32)
    weighted_acc = tl.zeros([BLOCK], dtype=tl.float32)
    best_acc = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    index_acc = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, n_vocab, BLOCK):
        cols = start + lanes
        in_vocab = cols < n_vocab
        logits = _softcap(tl.load(row_ptr + cols, mask=in_vocab, other=0.0).to(tl.float32), softcap)
        logits = tl.where(in_vocab, logits, float("-inf"))
        # Strictly greater, so a lane keeps its first column of a tie.
        index_acc = tl.where(logits > best_acc, cols, index_acc)
        best_acc = tl.maximum(best_acc, logits)
        exps = tl.exp(logits - softcap)
        exp_acc += exps
        weighted_acc += tl.where(in_vocab, exps * logits, 0.0)
    exp_sum = tl.sum(exp_acc, axis=0)
    weighted_sum = tl.sum(weighted_acc, axis=0)
    # The first column holding the row's largest logit, torch.argmax's tie-break.
    best_index = tl.min(tl.where(best_acc == tl.max(best_acc, axis=0), index_acc, n_vocab), axis=0)

    lse = softcap + tl.log(exp_sum)
    safe_target = tl.where(supervised, target, 0)
    target_logit = _softcap(tl.load(row_ptr + safe_target).to(tl.float32), softcap)
    tl.store(loss_ptr + row, tl.where(supervised, lse - target_logit, 0.0))
    tl.store(correct_ptr + row, tl.where(supervised & (best_index == target), 1.0, 0.0))
    tl.store(entropy_ptr + row, tl.where(supervised, lse - weighted_sum / exp_sum, 0.0))

    # The gradient of sum(loss) / count with respect to the raw logits, over the row in place: (softmax - one-hot)
    # through the softcap's derivative, 1 - (capped / softcap)^2. An unsupervised row's gradient is zero.
    scale = tl.where(supervised, 1.0 / tl.load(count_ptr), 0.0)
    inv_softcap = 1.0 / softcap
    for start in range(0, n_vocab, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_vocab = cols < n_vocab
        logits = _softcap(tl.load(row_ptr + cols, mask=in_vocab, other=0.0).to(tl.float32), softcap)
        probs = tl.exp(logits - lse)
        grad = tl.where(cols == target, probs - 1.0, probs)
        capped = logits * inv_softcap
        grad = grad * (1.0 - capped * capped) * scale
        tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty), mask=in_vocab)


def _rows(hidden: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return hidden.reshape(-1, hidden.shape[-1]).contiguous(), targets.reshape(-1).contiguous()


class _SoftcapLinearCrossEntropy(torch.autograd.Function):
    """``hidden`` ``[N, H]``, ``weight`` ``[V, H]``, ``targets`` ``[N]``; returns the mean loss over the supervised
    rows, their token accuracy and their mean entropy (the last two without gradient)."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, softcap: float):
        input_dtypes = hidden.dtype, weight.dtype
        hidden, weight = to_autocast_dtype(hidden, weight)
        with torch.autocast(hidden.device.type, enabled=False):
            plane = hidden @ weight.t()
        rows, vocab = plane.shape
        count = (targets != LABEL_IGNORE_INDEX).sum().to(torch.float32)
        loss_rows, correct, entropy = (torch.empty(rows, dtype=torch.float32, device=plane.device) for _ in range(3))
        if rows:
            _softcap_cross_entropy_kernel[(rows,)](
                plane,
                targets,
                count,
                loss_rows,
                correct,
                entropy,
                vocab,
                plane.stride(0),
                float(softcap),
                LABEL_IGNORE_INDEX,
                BLOCK=_BLOCK_VOCAB,
                num_warps=_NUM_WARPS,
            )
        ctx.save_for_backward(hidden, weight, plane)
        ctx.input_dtypes = input_dtypes
        accuracy, mean_entropy = correct.sum() / count, entropy.sum() / count
        ctx.mark_non_differentiable(accuracy, mean_entropy)
        return loss_rows.sum() / count, accuracy, mean_entropy

    @staticmethod
    def backward(ctx, grad_loss, _grad_accuracy, _grad_entropy):
        hidden, weight, grad_plane = ctx.saved_tensors
        hidden_dtype, weight_dtype = ctx.input_dtypes
        grad_hidden = grad_weight = None
        with torch.autocast(hidden.device.type, enabled=False):
            if ctx.needs_input_grad[0]:
                grad_hidden = ((grad_plane @ weight) * grad_loss).to(hidden_dtype)
            if ctx.needs_input_grad[1]:
                # The upstream scale goes on the [N, H] operand, not the [V, H] product.
                grad_weight = (grad_plane.t() @ (hidden * grad_loss.to(hidden.dtype))).to(weight_dtype)
        return grad_hidden, grad_weight, None, None


def softcap_linear_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, softcap: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mean over supervised positions (``targets`` not ``LABEL_IGNORE_INDEX``) of the cross-entropy of
    ``softcap * tanh(hidden @ weight.T / softcap)``, with the token accuracy and the mean entropy of the same
    distribution over the same positions. ``hidden`` is ``[..., H]`` and ``targets`` its leading shape, already shifted.
    CUDA only; zero supervised positions give NaN, as a mean cross-entropy does. ``softcap`` is at most
    :data:`MAX_SOFTCAP`."""
    if not 0 < softcap <= MAX_SOFTCAP:
        raise ValueError(f"softcap {softcap} is outside (0, {MAX_SOFTCAP}], where the kernel's fixed shift holds")
    hidden, targets = _rows(hidden, targets)
    return _SoftcapLinearCrossEntropy.apply(hidden, weight, targets, softcap)
