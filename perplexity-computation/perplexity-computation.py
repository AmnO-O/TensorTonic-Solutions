import math

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    # Write code here

    n = len(actual_tokens)
    if n == 0:
        return 1.0

    neg_log_likelihood_sum = 0.0

    for probs, tok_idx in zip(prob_distributions, actual_tokens):
        p = probs[tok_idx]
        if p <= 0.0:
           return math.inf
        neg_log_likelihood_sum-= math.log(p)
    avg_nll = neg_log_likelihood_sum / n
    return math.exp(avg_nll)





