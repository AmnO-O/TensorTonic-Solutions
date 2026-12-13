import torch

def noise_distribution(counts: torch.Tensor,
                       alpha: float = 0.75) -> torch.Tensor:
    """
    Returns the float64 negative-sampling distribution over the vocabulary.
    """

    weights = counts.to(torch.float64) ** alpha
    total = torch.sum(weights, dim = -1, keepdim = True)

    prob = torch.where(
        total > 0, 
        weights / total,
        torch.full_like(weights, 1.0 / counts.shape[-1])
    )

    return prob