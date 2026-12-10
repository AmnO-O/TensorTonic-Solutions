import numpy as np

def bigram_probabilities(tokens: list) -> dict:
    """
    Returns a dictionary with vocab, counts, and probabilities.
    """
    # Write code here
    vocab = sorted(list(set(tokens)))

    V = len(vocab)
    word_to_idx = {word : i for i, word in enumerate(vocab)}

    counts = np.zeros((V, V), dtype = float)

    for w1, w2 in zip(tokens[:-1], tokens[1:]):
        i = word_to_idx[w1]
        j = word_to_idx[w2]
        counts[i, j] += 1
    smoothed_counts = counts + 1
    row_sums = smoothed_counts.sum(axis = 1, keepdims = True)
    probs = np.where(row_sums > 0, smoothed_counts / row_sums, 0.0)

    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probs
    }