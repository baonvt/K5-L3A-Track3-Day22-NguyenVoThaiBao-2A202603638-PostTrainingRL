"""S4: Dr. GRPO aggregation for a fixed maximum completion length.

Hand calculation: losses [[-1], [1, 1, 1]], both masks all one,
B=2, Lmax=4. The masked sum is 2, so L=2/(2*4)=0.25.
The same batch gives GRPO=0.0 and DAPO=0.5. Unlike GRPO's per-sequence
length normalization, the denominator is independent of observed lengths.
This scalar exercise does not claim a trained Dr. GRPO model.
"""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(per_token, mask, max_completion_length: int) -> float:
    """Sum masked losses / (batch size * configured maximum length)."""
    if type(max_completion_length) is not int or max_completion_length <= 0:
        raise ValueError("maximum completion length must be a positive integer")
    # Reuse core shape, finiteness and mask validation.
    aggregate_loss(per_token, mask, "dapo")
    if any(len(row) > max_completion_length for row in per_token):
        raise ValueError("completion exceeds configured maximum length")
    total = sum(value for row, keeps in zip(per_token, mask)
                for value, keep in zip(row, keeps) if keep)
    return float(total / (len(per_token) * max_completion_length)) if per_token else 0.0
