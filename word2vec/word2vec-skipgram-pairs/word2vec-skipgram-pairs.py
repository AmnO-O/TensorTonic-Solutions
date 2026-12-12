import torch

def skipgram_pairs(token_ids: torch.Tensor, window: int) -> torch.Tensor:
    """
    Returns the ordered center-context pairs as an int64 tensor.
    """

    n = len(token_ids)
    pairs = []

    for i in range(n):
        start = max(0, i - window)
        end = min(n - 1, i + window)

        for j in range(start, end + 1):
            if i == j:
                continue
            pairs.append([token_ids[i], token_ids[j]])


    if not pairs:
        return torch.empty((0, 2), dtype = torch.int64, device = token_ids.device)

    return torch.tensor(pairs, dtype = torch.int64, device = token_ids.device)