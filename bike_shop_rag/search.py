"""Finding the right paragraphs: two kinds of search, their mix, and a filter against repetition."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DOCUMENTS = Path(__file__).parent / "documents"
STOP_WORDS = set("a an and are as at be by can do does for from get have how i if in is it me my of on or "
                 "that the to we what when which will with you your".split())


@dataclass(frozen=True)
class Chunk:
    source: str
    title: str
    text: str

    @property
    def name(self):
        return "{0} > {1}".format(self.source, self.title)


def load_chunks(folder=DOCUMENTS):
    """One chunk per heading, because each paragraph here is about exactly one thing."""
    chunks = []
    for path in sorted(folder.glob("*.md")):
        for part in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, text = part.split("\n", 1)
            chunks.append(Chunk(path.stem, title.strip(), text.strip()))
    return chunks


def words(text):
    """Lower case, no filler words, and a simple cut so that "bikes" matches "bike"."""
    found = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found]


def letters(text):
    """Pieces of three letters. They also match related words: "repairing" and "repair"."""
    return [padded[i:i + 3] for w in words(text) for padded in [" " + w + " "] for i in range(len(padded) - 2)]


class Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.counts = [Counter(words(c.title + " " + c.text)) for c in chunks]
        self.average = sum(map(Counter.total, self.counts)) / len(chunks)
        self.word_rarity = self._rarity(self.counts)
        pieces = [Counter(letters(c.title + " " + c.text)) for c in chunks]
        self.letter_rarity = self._rarity(pieces)
        self.vectors = [self._vector(p) for p in pieces]

    def _rarity(self, counts):
        """Rare terms say more than frequent ones."""
        seen = Counter(term for count in counts for term in count)
        return {term: math.log(1 + (len(counts) - n + 0.5) / (n + 0.5)) for term, n in seen.items()}

    def _vector(self, counts):
        vector = {t: (1 + math.log(n)) * self.letter_rarity[t] for t, n in counts.items() if t in self.letter_rarity}
        length = math.sqrt(sum(v * v for v in vector.values())) or 1
        return {t: v / length for t, v in vector.items()}

    def _similarity(self, a, b):
        return sum(value * b.get(term, 0) for term, value in a.items())

    def _ranking(self, scores):
        return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > 0]

    def keyword(self, question):
        """BM25: exact words, long texts get no advantage."""
        def score(counts):
            size = 1.5 * (0.25 + 0.75 * counts.total() / self.average)
            return sum(self.word_rarity[w] * counts[w] * 2.5 / (counts[w] + size) for w in set(words(question)) if w in counts)
        return self._ranking([score(c) for c in self.counts])

    def vector(self, question):
        """Angle between the letter vectors of the question and each chunk."""
        query = self._vector(Counter(letters(question)))
        return self._ranking([self._similarity(query, v) for v in self.vectors])

    def hybrid(self, question):
        """Both rankings together. Only the places count, because the scores have different scales."""
        points = [0.0] * len(self.chunks)
        for ranking in (self.keyword(question), self.vector(question)):
            for place, i in enumerate(ranking):
                points[i] += 1 / (60 + place)
        return self._ranking(points)

    def search(self, question, limit=3, method="hybrid"):
        return [self.chunks[i] for i in getattr(self, method)(question)[:limit]]

    def search_diverse(self, question, limit=3, balance=0.7):
        """MMR: prefer chunks that fit the question but do not repeat what was already chosen."""
        query = self._vector(Counter(letters(question)))
        left, chosen = self.vector(question), []
        while left and len(chosen) < limit:
            best = max(left, key=lambda i: balance * self._similarity(query, self.vectors[i]) - (1 - balance) * max(
                (self._similarity(self.vectors[i], self.vectors[j]) for j in chosen), default=0))
            chosen.append(best)
            left.remove(best)
        return [self.chunks[i] for i in chosen]
