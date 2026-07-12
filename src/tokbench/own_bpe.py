"""A byte-level byte-pair encoder, vendored unchanged from delcenjo/transformer-from-scratch.

Source: src/chartransformer/tokenizer.py in
https://github.com/delcenjo/transformer-from-scratch (MIT licensed, same author).

It is copied here instead of imported so this benchmark does not need to install
PyTorch just to reuse a tokenizer that has no tensor dependency of its own. The
algorithm is untouched: only the class we don't need for this benchmark
(``CharTokenizer``) was dropped, and docstrings were left as they were.
"""

from __future__ import annotations


def _pair_counts(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(ids, pair, new_id):
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """A byte-level byte-pair encoder.

    Training starts from the raw bytes of the text (256 base tokens) and
    repeatedly merges the most frequent adjacent pair into a new token until the
    target vocabulary size is reached.
    """

    def __init__(self, merges=None):
        # merges maps an ordered (a, b) pair to its new token id
        self.merges = dict(merges) if merges else {}
        self.vocab = self._build_vocab()

    def _build_vocab(self):
        vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            vocab[new_id] = vocab[a] + vocab[b]
        return vocab

    @classmethod
    def train(cls, text, vocab_size=512):
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        ids = list(text.encode("utf-8"))
        merges = {}
        for i in range(vocab_size - 256):
            counts = _pair_counts(ids)
            if not counts:
                break
            pair = max(counts, key=counts.get)
            new_id = 256 + i
            ids = _merge(ids, pair, new_id)
            merges[pair] = new_id
        return cls(merges)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            candidates = [(self.merges[pair], pair) for pair in set(zip(ids, ids[1:])) if pair in self.merges]
            if not candidates:
                break
            _, pair = min(candidates)  # smallest new id = earliest learned merge
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        data = b"".join(self.vocab[int(i)] for i in ids)
        return data.decode("utf-8", errors="replace")

    @property
    def config(self):
        return {"type": "bpe", "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()]}

    @classmethod
    def from_config(cls, config):
        merges = {(a, b): new_id for a, b, new_id in config["merges"]}
        return cls(merges)
