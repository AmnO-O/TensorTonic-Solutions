import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    N = len(seqs)

    if N == 0:
        L = max_len if max_len is not None else 0
        return np.full((0, L), pad_value, dtype=int)

    L = max_len if max_len is not None else max(((len(seq)) for seq in seqs), default = 0)

    padded = np.full((N, L), pad_value, dtype = int)
    for i, seq in enumerate(seqs):
        trunc = seq[:L]
        if len(trunc) > 0:
            padded[i, : len(trunc)] = trunc

    return padded

    
    