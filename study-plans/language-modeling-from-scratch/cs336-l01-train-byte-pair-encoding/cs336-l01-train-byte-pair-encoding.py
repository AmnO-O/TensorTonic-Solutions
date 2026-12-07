from collections import Counter

def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    # Từ điển nội bộ lưu bytes để so sánh từ điển chính xác và nhanh chóng
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    learned_vocab: list[list] = []
    merges: list[list[int]] = []

    if vocab_size <= 256:
        return {"vocab": learned_vocab, "merges": merges}

    sequences: list[list[int]] = [list(text.encode("utf-8")) for text in corpus]
    num_merges = vocab_size - 256

    for step in range(num_merges):
        pair_counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1

        if not pair_counts:
            break

        # Phá vỡ thế hòa bằng chuỗi byte thực tế (vocab[a], vocab[b])
        best_pair = max(
            pair_counts.keys(),
            key=lambda p: (pair_counts[p], vocab[p[0]], vocab[p[1]])
        )

        new_id = 256 + step
        new_bytes = vocab[best_pair[0]] + vocab[best_pair[1]]
        vocab[new_id] = new_bytes

        # Lưu đúng định dạng đề bài yêu cầu: [new_id, list_of_byte_ints]
        learned_vocab.append([new_id, list(new_bytes)])
        merges.append([best_pair[0], best_pair[1], new_id])

        # Thay thế cặp đã chọn từ trái sang phải (không chồng lấn)
        new_sequences: list[list[int]] = []
        for seq in sequences:
            merged_seq: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i < n - 1 and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:
                    merged_seq.append(new_id)
                    i += 2
                else:
                    merged_seq.append(seq[i])
                    i += 1
            new_sequences.append(merged_seq)

        sequences = new_sequences

    return {
        "vocab": learned_vocab,
        "merges": merges
    }