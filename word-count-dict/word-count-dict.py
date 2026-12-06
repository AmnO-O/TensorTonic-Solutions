def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    # Write code here
    cnt = {}

    for sentence in sentences:
        for word in sentence:
           if word not in cnt:
              cnt[word] = 0
           cnt[word] += 1

    return cnt



