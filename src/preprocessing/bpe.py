"""Minimal byte-level Byte Pair Encoding (BPE) tokenizer."""


def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count every neighboring token pair."""
    counts: dict[tuple[int, int], int] = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of `pair` with `new_id`."""
    new_ids: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2  # skip both merged tokens
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


class BPETokenizer:
    """Byte-level BPE starting from raw UTF-8 bytes (0..255)."""

    def __init__(self, merges: dict[tuple[int, int], int] | None = None):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        if merges:
            for pair, new_id in sorted(merges.items(), key=lambda kv: kv[1]):
                self.merges[pair] = new_id
                self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> "BPETokenizer":
        """Train BPE merges on `text` from raw UTF-8 bytes up to `vocab_size`."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte-level BPE")
        ids = list(text.encode("utf-8"))
        merges: dict[tuple[int, int], int] = {}
        num_merges = vocab_size - 256
        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = merge(ids, pair, new_id)
            merges[pair] = new_id
        return cls(merges=merges)

    def encode(self, text: str) -> list[int]:
        """Encode string into BPE token IDs by replaying merges in learned order."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode BPE token IDs back to UTF-8 text safely."""
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def export_merges(self) -> list[list[int]]:
        """Serialize merges as [[a, b, new_id], ...] for safe checkpoint storage."""
        return [
            [a, b, new_id]
            for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])
        ]

    @classmethod
    def from_merges(cls, serialized: list[list[int]]) -> "BPETokenizer":
        """Restore a tokenizer from serialized [[a, b, new_id], ...] merges."""
        merges = {(int(a), int(b)): int(new_id) for a, b, new_id in serialized}
        return cls(merges=merges)
