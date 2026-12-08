import numpy as np

def bag_of_words_vector(tokens: list, vocab: list) -> np.ndarray:
    """
    Returns a NumPy array with length len(vocab).
    """
    # Write code here
    vec = np.zeros(len(vocab), dtype = int)
    vocab_index = {word : idx for idx, word in enumerate(vocab)}
    for tok in tokens:
        idx = vocab_index.get(tok)
        if idx is not None:
            vec[idx] += 1

    return vec
            