import math
from collections import Counter
import numpy as np


def tfidf_vectorizer(documents: list[str]) -> dict:
    """
    Returns a dictionary with tfidf_matrix and vocabulary.
    """
    tokenized_docs = [doc.lower().split() for doc in documents]
    n_docs = len(tokenized_docs)

    # vocabulary là list các từ duy nhất đã sắp xếp theo bảng chữ cái
    vocabulary = sorted({term for doc in tokenized_docs for term in doc})
    term_to_idx = {term: idx for idx, term in enumerate(vocabulary)}

    df = Counter()
    for doc in tokenized_docs:
        for term in set(doc):
            df[term] += 1

    n_terms = len(vocabulary)
    idf = np.zeros(n_terms, dtype=float)
    for idx, term in enumerate(vocabulary):
        idf[idx] = math.log(n_docs / df[term])

    tfidf_matrix = np.zeros((n_docs, n_terms), dtype=float)
    for row_idx, doc in enumerate(tokenized_docs):
        term_counts = Counter(doc)
        doc_len = len(doc)
        for term, count in term_counts.items():
            col_idx = term_to_idx[term]
            tf = count / doc_len
            tfidf_matrix[row_idx, col_idx] = tf * idf[col_idx]

    return {
        "tfidf_matrix": tfidf_matrix,
        "vocabulary": vocabulary,
    }