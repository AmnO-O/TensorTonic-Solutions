def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    # Write code here
    result = []
    stop_sets = set(stopwords)
    for token in tokens:
        if token not in stop_sets:
            result.append(token)

    return result