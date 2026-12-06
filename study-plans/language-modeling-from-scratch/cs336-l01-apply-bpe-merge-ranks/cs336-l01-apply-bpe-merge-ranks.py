def encode(text: str, merges: list[list[int]]) -> list[int]:
    """
    Returns token IDs after applying the ordered merge rules.
    """

    ids = list(text.encode("utf-8"))

    for left, right, new_id in merges:
        new_ids = []
        i = 0

        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == left and ids[i + 1] == right:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        ids = new_ids

    return ids

def decode(ids: list[int], vocab: dict[int, list[int]]) -> str:
    """
    Returns the text reconstructed from the token bytes.
    """
    all_bytes = []
    for token_id in ids:
        all_bytes.extend(vocab[token_id])

    return bytes(all_bytes).decode("utf-8")
