"""Field-aware lexical corroboration for same-pack passage results."""

from collections import defaultdict
from math import log1p

import numpy as np

from .context_retriever import _QUERY_STOP_TERMS, _weighted_terms


class PassageLexicalField:
    """BM25 postings for one field, with scores calculated at pack activation."""

    def __init__(self, texts, *, length_weight: float):
        occurrences = defaultdict(list)
        lengths = []
        for ordinal, text in enumerate(texts):
            normalized = text.casefold()
            lengths.append(len(normalized))
            for term, _ in _weighted_terms(normalized):
                if term not in _QUERY_STOP_TERMS:
                    count = normalized.count(term)
                    if count:
                        occurrences[term].append((ordinal, count))
        self.count = len(lengths)
        self._postings = {}
        if not lengths:
            return
        length = np.asarray(lengths, dtype=np.float64)
        norm = 1.2 * (1.0 - length_weight + length_weight * length / max(1.0, length.mean()))
        for term, positions in occurrences.items():
            frequency = len(positions)
            idf = log1p((self.count - frequency + 0.5) / (frequency + 0.5))
            if frequency == 1:
                row, count = positions[0]
                self._postings[term] = row, idf * 2.2 * count / (count + norm[row])
            else:
                rows = np.fromiter((row for row, _ in positions), dtype=np.int32, count=frequency)
                counts = np.fromiter((count for _, count in positions), dtype=np.int32, count=frequency)
                self._postings[term] = rows, idf * 2.2 * counts / (counts + norm[rows])

    def score(self, terms):
        scores = np.zeros(self.count)
        for term, weight in terms:
            posting = self._postings.get(term)
            if posting is not None:
                rows, values = posting
                scores[rows] += weight * values
        return scores
