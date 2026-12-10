import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """
    Returns a NumPy array with one score per document.
    """
    # Write code here
    n = len(docs)

    if n == 0:
        return np.array([], dtype = float)

    doc_lengths = np.array([len(doc) for doc in docs], dtype = float)
    avgdl = np.mean(doc_lengths)

    if avgdl == 0:
        return np.array([], dtype = float)

    doc_freqs = [Counter(doc) for doc in docs]
    scores = np.zeros(n, dtype = float)

    for q in query_tokens:
        n_q = sum(1 for freq in doc_freqs if freq[q] > 0)
        idf = math.log((n - n_q + 0.5) / (n_q + 0.5) + 1.0)

        f = np.array([freq[q] for freq in doc_freqs], dtype = float)

        numer = f * (k1 + 1.0)
        denom = f + k1 * (1.0 - b + b * (doc_lengths / avgdl))

        scores += idf * np.where(denom > 0, numer / denom, 0.0)
    
    return scores
    


    
        