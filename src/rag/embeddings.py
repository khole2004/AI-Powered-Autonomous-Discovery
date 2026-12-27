"""Module 2 embeddings: the interface every embedding model implements, plus a fake.

Vector format (the contract the vector store relies on):

* A vector is a `tuple[float, ...]` (see `Vector`) of exactly `embedder.dimension`
  plain Python floats, all finite.
* Every vector has unit length (L2 norm 1.0). So cosine similarity is simply the
  dot product, and lies in [-1, 1]. Turning that into a `RetrievedChunk.score` in
  [0, 1] is the retriever's job, not the embedder's.
* `embed_texts(texts)` returns one vector per text, in the same order.
* Every embedder has a `model_name`. The vector store records it with each vector,
  so vectors from different models (or dimensions) are never mixed.

Real models (chosen later, Task 12) subclass `BaseEmbedder` and implement only
`_embed_batch`; the base class does all input and output checking and the
normalisation. `_embed_batch` may return plain lists or a numpy-like array (anything
with `tolist()`); numpy itself is not needed. `FakeEmbedder` is a deterministic
stand-in for tests: no model is downloaded or loaded, and nothing touches the network.
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from numbers import Real
from typing import Protocol, runtime_checkable

Vector = tuple[float, ...]

DEFAULT_BATCH_SIZE = 64
MIN_DIMENSION = 2
MAX_DIMENSION = 65_536


class EmbeddingError(Exception):
    """Any problem producing embeddings."""


class EmbeddingInputError(EmbeddingError, ValueError):
    """The texts given to an embedder were not valid (empty batch, blank text, ...)."""


class EmbeddingOutputError(EmbeddingError):
    """An embedding model returned something that is not a valid set of vectors."""


@runtime_checkable
class Embedder(Protocol):
    """What the vector store and retriever need from any embedding model."""

    @property
    def model_name(self) -> str:
        """Stable identifier of the model and its settings, e.g. "fake-hash-v1-d64-s0"."""
        ...

    @property
    def dimension(self) -> int:
        """Length of every vector this embedder returns."""
        ...

    def embed_text(self, text: str) -> Vector:
        """One unit-length vector for one non-blank text."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]:
        """One unit-length vector per text, in the same order."""
        ...


# ---- validation (also usable by the vector store on incoming vectors) --------------------------


def check_dimension(dimension: object) -> int:
    """`dimension` as an int in [MIN_DIMENSION, MAX_DIMENSION], else ValueError."""
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError(f"dimension must be an int, got {dimension!r}")
    if not MIN_DIMENSION <= dimension <= MAX_DIMENSION:
        raise ValueError(
            f"dimension must be from {MIN_DIMENSION} to {MAX_DIMENSION}, got {dimension}"
        )
    return dimension


def check_texts(texts: object) -> list[str]:
    """A non-empty list/tuple of non-blank strings, returned as a list.

    A single string is refused on purpose: iterating it would embed each character.
    """
    if isinstance(texts, str | bytes) or not isinstance(texts, Sequence):
        raise EmbeddingInputError(
            f"texts must be a list or tuple of strings, got {type(texts).__name__}"
        )
    if len(texts) == 0:
        raise EmbeddingInputError("texts must contain at least one text")
    checked: list[str] = []
    for position, text in enumerate(texts):
        if not isinstance(text, str):
            raise EmbeddingInputError(
                f"texts[{position}] must be a string, got {type(text).__name__}"
            )
        if not text.strip():
            raise EmbeddingInputError(f"texts[{position}] is empty or only whitespace")
        checked.append(text)
    return checked


def _as_plain_list(value: object) -> object:
    """numpy-like arrays -> plain Python lists via their `tolist()`, without importing numpy.

    `numpy.ndarray` is not a `collections.abc.Sequence`, but real embedding libraries
    often return one. Anything without a callable `tolist` is returned unchanged.
    """
    tolist = getattr(value, "tolist", None)
    if isinstance(value, str | bytes) or not callable(tolist):
        return value
    try:
        return tolist()
    except Exception as exc:
        raise EmbeddingOutputError(
            f"could not convert {type(value).__name__} with tolist(): {exc}"
        ) from exc


def validate_vector(values: object, dimension: int, *, normalize: bool = False) -> Vector:
    """Check one vector and return it as a tuple of floats.

    Raises EmbeddingOutputError if it is not a sequence of `dimension` finite real
    numbers (numpy-like arrays with `tolist()` are accepted), or if all values are
    zero. With `normalize=True` it is scaled to unit length; otherwise it must
    already have unit length (within 1e-6).

    The length is computed after dividing by the largest absolute value, so very
    large (e.g. 1e200) or very small (e.g. 1e-200) non-zero vectors do not overflow
    or underflow.
    """
    values = _as_plain_list(values)
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise EmbeddingOutputError(
            f"a vector must be a sequence of numbers, got {type(values).__name__}"
        )
    if len(values) != dimension:
        raise EmbeddingOutputError(f"vector has {len(values)} values, expected {dimension}")
    floats: list[float] = []
    for position, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise EmbeddingOutputError(
                f"vector[{position}] is not a number: {type(value).__name__}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingOutputError(f"vector[{position}] is not finite: {number}")
        floats.append(number)
    largest = max(abs(x) for x in floats)
    if largest == 0.0:
        raise EmbeddingOutputError("vector has no usable length (all values are zero)")
    scaled = [x / largest for x in floats]  # every value now in [-1, 1], one is +-1
    scaled_norm = math.sqrt(math.fsum(x * x for x in scaled))  # in [1, sqrt(dimension)]
    if normalize:
        return tuple(x / scaled_norm for x in scaled)
    norm = largest * scaled_norm  # may be inf for huge vectors, which is not unit length
    if not abs(norm - 1.0) <= 1e-6:
        raise EmbeddingOutputError(f"vector is not unit length (norm={norm:.9g})")
    return tuple(floats)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two unit-length vectors of equal length, in [-1, 1].

    Raises ValueError for different lengths, or for any NaN or infinite value:
    a broken vector must never look like a match (the clamp below would otherwise
    turn NaN into 1.0).
    """
    if len(a) != len(b):
        raise ValueError(f"vectors have different dimensions: {len(a)} and {len(b)}")
    for name, vector in (("a", a), ("b", b)):
        for position, value in enumerate(vector):
            if not math.isfinite(value):
                raise ValueError(f"{name}[{position}] is not finite: {value}")
    try:
        similarity = math.fsum(x * y for x, y in zip(a, b, strict=True))
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"similarity is not finite: {exc}") from exc
    if not math.isfinite(similarity):
        raise ValueError(f"similarity is not finite: {similarity}")
    return max(-1.0, min(1.0, similarity))  # clamp tiny rounding overshoots


# ---- base class for real and fake embedders ----------------------------------------------------


class BaseEmbedder(ABC):
    """Shared checking for embedders. Subclasses implement `_embed_batch` only.

    `embed_texts` checks the input, sends it to `_embed_batch` in chunks of
    `batch_size`, checks that the right number of vectors came back with the right
    dimension and only finite numbers, and scales every vector to unit length.
    """

    def __init__(self, *, dimension: int, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        self._dimension = check_dimension(dimension)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
        self.batch_size = batch_size

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Stable identifier of the model and its settings."""

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Raw vectors for at most `batch_size` checked texts (not yet normalised).

        A list of lists, or a numpy-like 2-D array (anything with `tolist()`).
        """

    def embed_text(self, text: str) -> Vector:
        if not isinstance(text, str):
            raise EmbeddingInputError(f"text must be a string, got {type(text).__name__}")
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]:
        checked = check_texts(texts)
        vectors: list[Vector] = []
        for first in range(0, len(checked), self.batch_size):
            batch = checked[first : first + self.batch_size]
            raw = _as_plain_list(self._embed_batch(batch))  # numpy-like arrays allowed
            if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
                raise EmbeddingOutputError(
                    f"{self.model_name} returned {type(raw).__name__}, expected a list of vectors"
                )
            if len(raw) != len(batch):
                raise EmbeddingOutputError(
                    f"{self.model_name} returned {len(raw)} vectors for {len(batch)} texts"
                )
            for offset, values in enumerate(raw):
                try:
                    vectors.append(validate_vector(values, self._dimension, normalize=True))
                except EmbeddingOutputError as exc:
                    raise EmbeddingOutputError(
                        f"{self.model_name}, text {first + offset}: {exc}"
                    ) from exc
        return vectors

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model_name={self.model_name!r})"


# ---- deterministic fake ------------------------------------------------------------------------

_TOKEN = re.compile(r"\w+", re.UNICODE)
_EXACT_TEXT_WEIGHT = 0.25  # how much the exact text (case, punctuation) changes the vector


class FakeEmbedder(BaseEmbedder):
    """Deterministic, offline stand-in for a real embedding model. For tests only.

    Uses "feature hashing": each lower-cased word and each pair of neighbouring words
    is hashed with BLAKE2b to one of `dimension` slots with a + or - sign. Texts that
    share words usually get similar vectors, which makes retrieval tests meaningful.
    A small extra part hashed from the exact text usually separates near-identical
    inputs such as "Sleep." and "sleep". If everything happens to cancel out, one
    hash-chosen slot is set instead, so every valid text gets a valid vector.

    What is guaranteed:

    * The same text, `dimension` and `seed` always give exactly the same vector, in
      any process, on any machine, with the same Python version.
    * Across Python versions the result is the same for ASCII and long-established
      Unicode characters. Splitting into words and lower-casing use Python's built-in
      Unicode tables, so text with characters whose Unicode properties changed
      between versions could give a different vector.

    What is NOT guaranteed: different texts getting different vectors. Hashing many
    possible words into `dimension` slots means unrelated texts can collide (identical
    or unexpectedly similar vectors), and this is common at small dimensions (for
    example 2 to 16). Use `dimension` 64 or higher in tests that compare vectors.
    It has no understanding of meaning: synonyms are not similar.
    """

    VERSION = "v1"

    def __init__(
        self, dimension: int = 64, *, seed: int = 0, batch_size: int = DEFAULT_BATCH_SIZE
    ) -> None:
        super().__init__(dimension=dimension, batch_size=batch_size)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be an int >= 0, got {seed!r}")
        self.seed = seed
        self._salt = f"fake-embedder/{self.VERSION}/{seed}/".encode()

    @property
    def model_name(self) -> str:
        return f"fake-hash-{self.VERSION}-d{self.dimension}-s{self.seed}"

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        values = [0.0] * self.dimension
        words = [w.lower() for w in _TOKEN.findall(text)]
        features = [f"w:{w}" for w in words]
        features += [f"b:{a} {b}" for a, b in zip(words, words[1:], strict=False)]
        for feature in features:
            slot, sign = self._slot(feature)
            values[slot] += sign
        # Exact-text part: spread over 4 slots so it cannot vanish in one collision.
        scale = _EXACT_TEXT_WEIGHT * max(1.0, math.sqrt(len(features)))
        for part in range(4):
            slot, sign = self._slot(f"t{part}:{text}")
            values[slot] += sign * scale
        # The +/- contributions can cancel exactly (most often for texts with no
        # words). A zero vector has no direction, so give it one, deterministically.
        if not any(values):
            slot, sign = self._slot(f"z:{text}")
            values[slot] = sign
        return values

    def _slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(self._salt + feature.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        return (number >> 1) % self.dimension, (1.0 if number & 1 else -1.0)
