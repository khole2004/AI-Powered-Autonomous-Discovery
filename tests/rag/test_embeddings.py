"""Tests for the embedding interface and the deterministic fake (Module 2, Task 5).

No real model is downloaded or loaded and nothing touches the network.
(There is deliberately no tests/rag/__init__.py: it would hide the src/rag package.)
"""

import array
import itertools
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from rag.embeddings import (
    MAX_DIMENSION,
    MIN_DIMENSION,
    BaseEmbedder,
    Embedder,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingOutputError,
    FakeEmbedder,
    check_dimension,
    check_texts,
    cosine_similarity,
    validate_vector,
)

SRC = Path(__file__).resolve().parents[2] / "src"


def norm(vector) -> float:
    return math.sqrt(math.fsum(x * x for x in vector))


class ScriptedEmbedder(BaseEmbedder):
    """A 'model' that returns whatever the test scripts, to exercise output checks."""

    def __init__(self, outputs, dimension: int = 3, batch_size: int = 64) -> None:
        super().__init__(dimension=dimension, batch_size=batch_size)
        self.outputs = outputs
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return "scripted"

    def _embed_batch(self, texts):
        self.calls.append(list(texts))
        return self.outputs(texts) if callable(self.outputs) else self.outputs


# ---- interface ------------------------------------------------------------------------------


def test_fake_embedder_satisfies_the_protocol():
    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)
    assert isinstance(embedder, BaseEmbedder)


def test_any_class_with_the_right_methods_satisfies_the_protocol():
    class Minimal:
        model_name = "minimal"
        dimension = 2

        def embed_text(self, text):
            return (1.0, 0.0)

        def embed_texts(self, texts):
            return [(1.0, 0.0) for _ in texts]

    assert isinstance(Minimal(), Embedder)
    assert not isinstance(object(), Embedder)


def test_base_embedder_cannot_be_used_without_a_model():
    with pytest.raises(TypeError):
        BaseEmbedder(dimension=8)  # abstract

    class NoBatch(BaseEmbedder):
        model_name = "x"

    with pytest.raises(TypeError):
        NoBatch(dimension=8)


def test_error_classes():
    assert issubclass(EmbeddingInputError, EmbeddingError)
    assert issubclass(EmbeddingInputError, ValueError)
    assert issubclass(EmbeddingOutputError, EmbeddingError)


# ---- vector format --------------------------------------------------------------------------


@pytest.mark.parametrize("dimension", [MIN_DIMENSION, 3, 8, 64, 384, 1536])
def test_vectors_follow_the_documented_format(dimension):
    embedder = FakeEmbedder(dimension)
    vector = embedder.embed_text("Sleep improves memory consolidation.")
    assert isinstance(vector, tuple)
    assert len(vector) == dimension == embedder.dimension
    assert all(type(x) is float and math.isfinite(x) for x in vector)
    assert norm(vector) == pytest.approx(1.0, abs=1e-12)


def test_model_name_records_version_dimension_and_seed():
    assert FakeEmbedder().model_name == "fake-hash-v1-d64-s0"
    assert FakeEmbedder(128, seed=7).model_name == "fake-hash-v1-d128-s7"
    assert repr(FakeEmbedder(16)) == "FakeEmbedder(model_name='fake-hash-v1-d16-s0')"


# ---- determinism ----------------------------------------------------------------------------

GOLDEN_D8 = (0.426401, -0.381385, 0.0, 0.594586, 0.0, -0.381385, 0.381385, -0.168184)


def test_same_text_gives_exactly_the_same_vector():
    embedder = FakeEmbedder()
    text = "Graph neural networks for protein folding"
    assert embedder.embed_text(text) == embedder.embed_text(text)
    assert FakeEmbedder().embed_text(text) == embedder.embed_text(text)  # new instance


def test_vector_matches_saved_golden_values():
    """Guards against accidental changes to the hashing (which would break stored vectors)."""
    vector = FakeEmbedder(8).embed_text("sleep and memory")
    assert tuple(round(x, 6) for x in vector) == GOLDEN_D8


def test_vectors_do_not_depend_on_python_hash_randomisation():
    code = (
        "from rag.embeddings import FakeEmbedder;"
        "print(FakeEmbedder(8).embed_text('sleep and memory'))"
    )
    outputs = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(SRC)}
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(done.stdout.strip())
    assert len(outputs) == 1
    assert outputs.pop() == str(FakeEmbedder(8).embed_text("sleep and memory"))


def test_seed_changes_vectors_deterministically():
    text = "sleep and memory"
    assert FakeEmbedder(seed=1).embed_text(text) == FakeEmbedder(seed=1).embed_text(text)
    assert FakeEmbedder(seed=1).embed_text(text) != FakeEmbedder(seed=2).embed_text(text)


# ---- distinguishable and meaningful --------------------------------------------------------


def test_many_different_texts_give_different_vectors():
    embedder = FakeEmbedder(64)
    texts = [f"paper {n} about topic {n % 7}" for n in range(300)]
    texts += ["sleep", "Sleep", "sleep.", " sleep", "sleep memory", "memory sleep"]
    vectors = embedder.embed_texts(texts)
    assert len(set(vectors)) == len(texts)


@pytest.mark.parametrize(
    ("a", "b"),
    [("sleep", "Sleep."), ("dog bites man", "man bites dog"), ("a", "b"), ("x", "x ")],
)
def test_near_identical_inputs_are_still_distinguishable(a, b):
    embedder = FakeEmbedder(64)
    assert embedder.embed_text(a) != embedder.embed_text(b)
    assert cosine_similarity(embedder.embed_text(a), embedder.embed_text(b)) < 1.0 - 1e-9


def test_shared_words_score_higher_than_unrelated_text():
    embedder = FakeEmbedder(256)
    query = embedder.embed_text("sleep improves memory consolidation")
    related = embedder.embed_text("memory consolidation during sleep in adults")
    unrelated = embedder.embed_text("graph neural networks predict protein folding")
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated) + 0.2


def test_text_without_word_characters_still_gets_a_valid_vector():
    vector = FakeEmbedder(16).embed_text("!!! ??? ...")
    assert norm(vector) == pytest.approx(1.0)


def test_unicode_text_is_supported():
    embedder = FakeEmbedder(32)
    a = embedder.embed_text("Étude du sommeil et de la mémoire")
    b = embedder.embed_text("睡眠と記憶")
    assert a != b
    assert norm(a) == pytest.approx(1.0) and norm(b) == pytest.approx(1.0)


# ---- batches --------------------------------------------------------------------------------


def test_batch_equals_one_by_one_and_keeps_order():
    embedder = FakeEmbedder(32)
    texts = ["first text", "second text", "third text"]
    assert embedder.embed_texts(texts) == [embedder.embed_text(t) for t in texts]
    assert embedder.embed_texts(list(reversed(texts))) == list(
        reversed(embedder.embed_texts(texts))
    )


def test_a_vector_does_not_depend_on_its_batch_neighbours():
    embedder = FakeEmbedder(32)
    alone = embedder.embed_texts(["target"])[0]
    crowded = embedder.embed_texts(["before", "target", "after"])[1]
    assert alone == crowded


def test_repeated_texts_in_one_batch_get_identical_vectors():
    vectors = FakeEmbedder(16).embed_texts(["same", "other", "same"])
    assert vectors[0] == vectors[2] != vectors[1]


def test_tuple_input_is_accepted():
    assert len(FakeEmbedder(8).embed_texts(("a", "b"))) == 2


def test_large_batches_are_split_by_batch_size():
    embedder = ScriptedEmbedder(lambda texts: [[1.0, 2.0, 2.0] for _ in texts], batch_size=3)
    vectors = embedder.embed_texts([f"t{n}" for n in range(7)])
    assert [len(call) for call in embedder.calls] == [3, 3, 1]
    assert len(vectors) == 7
    assert vectors[0] == pytest.approx((1 / 3, 2 / 3, 2 / 3))


def test_fake_batches_give_same_result_whatever_the_batch_size():
    texts = [f"text number {n}" for n in range(10)]
    assert FakeEmbedder(16, batch_size=3).embed_texts(texts) == FakeEmbedder(
        16, batch_size=64
    ).embed_texts(texts)


# ---- invalid settings -----------------------------------------------------------------------


@pytest.mark.parametrize("dimension", [0, 1, -8, MAX_DIMENSION + 1, 2.5, True, "64", None])
def test_bad_dimensions_are_refused(dimension):
    with pytest.raises(ValueError, match="dimension"):
        FakeEmbedder(dimension)
    with pytest.raises(ValueError, match="dimension"):
        check_dimension(dimension)


def test_dimension_limits_are_accepted():
    assert FakeEmbedder(MIN_DIMENSION).dimension == MIN_DIMENSION
    assert check_dimension(MAX_DIMENSION) == MAX_DIMENSION


@pytest.mark.parametrize("seed", [-1, 1.5, True, "0", None])
def test_bad_seeds_are_refused(seed):
    with pytest.raises(ValueError, match="seed"):
        FakeEmbedder(seed=seed)


@pytest.mark.parametrize("batch_size", [0, -1, 2.5, True, None])
def test_bad_batch_sizes_are_refused(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        FakeEmbedder(batch_size=batch_size)


# ---- invalid inputs -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("texts", "message"),
    [
        ("a single string", "list or tuple"),
        (b"bytes", "list or tuple"),
        (None, "list or tuple"),
        (42, "list or tuple"),
        ({"a", "b"}, "list or tuple"),
        ((t for t in ["a"]), "list or tuple"),
        ([], "at least one text"),
        (("",), "empty or only whitespace"),
        (["ok", "   \n\t"], r"texts\[1\] is empty"),
        (["ok", 3], r"texts\[1\] must be a string"),
        (["ok", None], r"texts\[1\] must be a string"),
        ([b"bytes"], r"texts\[0\] must be a string"),
    ],
)
def test_invalid_batches_are_refused_before_the_model_runs(texts, message):
    embedder = ScriptedEmbedder(lambda batch: pytest.fail("model must not be called"))
    with pytest.raises(EmbeddingInputError, match=message):
        embedder.embed_texts(texts)
    with pytest.raises(EmbeddingInputError, match=message):
        check_texts(texts)
    assert embedder.calls == []


@pytest.mark.parametrize("text", ["", "   ", None, 5, ["a"]])
def test_invalid_single_texts_are_refused(text):
    with pytest.raises(EmbeddingInputError):
        FakeEmbedder().embed_text(text)


def test_input_errors_are_value_errors():
    with pytest.raises(ValueError):
        FakeEmbedder().embed_texts([])


# ---- invalid model outputs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (lambda t: [[1.0, 0.0, 0.0]] * (len(t) + 1), "returned 3 vectors for 2 texts"),
        (lambda t: [[1.0, 0.0, 0.0]], "returned 1 vectors for 2 texts"),
        (lambda t: [], "returned 0 vectors for 2 texts"),
        (lambda t: [[1.0, 0.0], [1.0, 0.0, 0.0]], r"text 0: vector has 2 values, expected 3"),
        (lambda t: [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], "text 1: vector has 4 values"),
        (lambda t: [[1.0, math.nan, 0.0]] * 2, r"vector\[1\] is not finite: nan"),
        (lambda t: [[math.inf, 0.0, 0.0]] * 2, r"vector\[0\] is not finite: inf"),
        (lambda t: [[1.0, -math.inf, 0.0]] * 2, "not finite"),
        (lambda t: [[1.0, "2", 0.0]] * 2, r"vector\[1\] is not a number: str"),
        (lambda t: [[True, 0.0, 0.0]] * 2, r"vector\[0\] is not a number: bool"),
        (lambda t: [[None, 0.0, 0.0]] * 2, "not a number: NoneType"),
        (lambda t: [None, None], "must be a sequence of numbers, got NoneType"),
        (lambda t: ["abc", "abc"], "must be a sequence of numbers, got str"),
        (lambda t: [[0.0, 0.0, 0.0]] * 2, "no usable length"),
        (lambda t: [[0.0, -0.0, 0.0]] * 2, "no usable length"),
        (lambda t: None, "returned NoneType, expected a list of vectors"),
        (lambda t: "vectors", "returned str, expected a list of vectors"),
    ],
)
def test_invalid_model_outputs_are_refused(output, message):
    embedder = ScriptedEmbedder(output)
    with pytest.raises(EmbeddingOutputError, match=message):
        embedder.embed_texts(["one", "two"])


def test_integer_and_fraction_outputs_are_converted_to_floats():
    embedder = ScriptedEmbedder(lambda t: [[3, 0, Fraction(4)]], dimension=3)
    vector = embedder.embed_text("x")
    assert vector == (0.6, 0.0, 0.8)
    assert all(type(x) is float for x in vector)


def test_model_output_is_normalised_to_unit_length():
    vector = ScriptedEmbedder(lambda t: [[10.0, 0.0, 0.0]]).embed_text("x")
    assert vector == (1.0, 0.0, 0.0)


# ---- helpers for the vector store -----------------------------------------------------------


def test_validate_vector_without_normalise_requires_unit_length():
    assert validate_vector([0.6, 0.8], 2) == (0.6, 0.8)
    with pytest.raises(EmbeddingOutputError, match="not unit length"):
        validate_vector([3.0, 4.0], 2)
    assert validate_vector([3.0, 4.0], 2, normalize=True) == pytest.approx((0.6, 0.8))


def test_validate_vector_checks_dimension_and_values():
    with pytest.raises(EmbeddingOutputError, match="expected 3"):
        validate_vector([1.0, 0.0], 3)
    with pytest.raises(EmbeddingOutputError, match="not finite"):
        validate_vector([math.nan, 1.0], 2)


def test_cosine_similarity():
    embedder = FakeEmbedder(32)
    a, b = embedder.embed_texts(["alpha beta", "gamma delta"])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, tuple(-x for x in a)) == pytest.approx(-1.0)
    assert -1.0 <= cosine_similarity(a, b) <= 1.0
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    assert cosine_similarity(a, b) == pytest.approx(dot)
    with pytest.raises(ValueError, match="different dimensions"):
        cosine_similarity(a, a[:-1])


def test_cosine_similarity_is_clamped_to_its_range():
    almost = (1.0 + 1e-12, 0.0)
    assert cosine_similarity(almost, almost) == 1.0


def test_no_real_model_library_is_loaded():
    heavy = {"torch", "sentence_transformers", "transformers", "openai", "numpy"}
    FakeEmbedder(8).embed_texts(["load nothing"])
    assert heavy.isdisjoint(sys.modules)


# ---- review fix 1: the fake never produces a zero vector ------------------------------------

PUNCTUATION = list("!?.,;:-()[]{}+*/=<>#%&")
SYMBOL_ONLY_TEXTS = [
    "".join(chars) for size in (1, 2, 3) for chars in itertools.product(PUNCTUATION, repeat=size)
]


@pytest.mark.parametrize("dimension", [2, 3, 8, 16, 64])
def test_symbol_only_texts_always_get_valid_vectors(dimension):
    """Before the fix, 1,612 of these crashed at dimension 2 and 1 at dimension 64."""
    embedder = FakeEmbedder(dimension)
    vectors = embedder.embed_texts(SYMBOL_ONLY_TEXTS)
    assert len(vectors) == len(SYMBOL_ONLY_TEXTS) == 11_154
    assert all(norm(v) == pytest.approx(1.0) for v in vectors)


def test_short_word_texts_always_get_valid_vectors_at_tiny_dimensions():
    embedder = FakeEmbedder(2)
    texts = [f"t{n}" for n in range(3000)]
    assert all(norm(v) == pytest.approx(1.0) for v in embedder.embed_texts(texts))
    assert norm(embedder.embed_text("t63")) == pytest.approx(1.0)  # crashed before the fix


def test_zero_vector_fallback_is_deterministic_and_rare():
    embedder = FakeEmbedder(2)
    first = embedder.embed_texts(SYMBOL_ONLY_TEXTS)
    assert first == FakeEmbedder(2).embed_texts(SYMBOL_ONLY_TEXTS)
    # The fallback only replaces an all-zero sum; ordinary vectors are untouched.
    assert tuple(round(x, 6) for x in FakeEmbedder(8).embed_text("sleep and memory")) == GOLDEN_D8


def test_fallback_is_used_for_a_known_cancelling_text():
    embedder = FakeEmbedder(2)
    raw = embedder._embed_one("t63")
    assert sum(abs(x) for x in raw) == 1.0  # exactly one slot set to +-1
    assert raw.count(0.0) == 1


# ---- review fix 2: collisions are documented honestly ---------------------------------------


def test_small_dimensions_can_collide_as_documented():
    vectors = FakeEmbedder(2).embed_texts([f"t{n}" for n in range(200)])
    assert len(set(vectors)) < 200  # identical vectors for different texts


def test_recommended_dimension_separates_many_texts():
    texts = [f"t{n}" for n in range(3000)]
    assert len(set(FakeEmbedder(64).embed_texts(texts))) == 3000


def test_docstring_does_not_promise_distinct_vectors():
    doc = FakeEmbedder.__doc__
    assert "NOT guaranteed" in doc and "64 or higher" in doc
    assert "every distinct input distinguishable" not in doc


# ---- review fix 3: cosine similarity refuses non-finite values ------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("side", ["a", "b"])
def test_cosine_similarity_refuses_nan_and_infinity(bad, side):
    good = (1.0, 0.0)
    broken = (bad, 0.0)
    a, b = (broken, good) if side == "a" else (good, broken)
    with pytest.raises(ValueError, match=rf"{side}\[0\] is not finite"):
        cosine_similarity(a, b)


def test_cosine_similarity_refuses_overflowing_inputs():
    with pytest.raises(ValueError, match="similarity is not finite"):
        cosine_similarity((1e200, 1e200), (1e200, 1e200))


def test_nan_never_scores_as_a_match():
    """Before the fix, cosine_similarity((nan, 0), (1, 0)) returned 1.0."""
    with pytest.raises(ValueError):
        cosine_similarity((math.nan, 0.0), (1.0, 0.0))


# ---- review fix 4: numpy-like outputs (anything with tolist()) ------------------------------


class FakeArray:
    """Stands in for numpy.ndarray: not a collections.abc.Sequence, but has tolist()."""

    def __init__(self, data) -> None:
        self.data = data

    def tolist(self):
        return [x.tolist() if isinstance(x, FakeArray) else x for x in self.data]


def test_fake_array_is_not_a_sequence():
    from collections.abc import Sequence

    assert not isinstance(FakeArray([1.0]), Sequence)


def test_model_may_return_a_2d_numpy_like_array():
    embedder = ScriptedEmbedder(
        lambda texts: FakeArray([FakeArray([3.0, 0.0, 4.0]) for _ in texts])
    )
    assert embedder.embed_texts(["a", "b"]) == [(0.6, 0.0, 0.8), (0.6, 0.0, 0.8)]


def test_model_may_return_a_list_of_numpy_like_rows():
    embedder = ScriptedEmbedder(lambda texts: [FakeArray([0.0, 2.0, 0.0]) for _ in texts])
    assert embedder.embed_text("a") == (0.0, 1.0, 0.0)


def test_validate_vector_accepts_numpy_like_rows():
    assert validate_vector(FakeArray([0.6, 0.8]), 2) == (0.6, 0.8)
    assert validate_vector(array.array("d", [3.0, 4.0]), 2, normalize=True) == (0.6, 0.8)


def test_numpy_like_output_is_still_fully_checked():
    wrong_count = ScriptedEmbedder(lambda texts: FakeArray([FakeArray([1.0, 0.0, 0.0])]))
    with pytest.raises(EmbeddingOutputError, match="returned 1 vectors for 2 texts"):
        wrong_count.embed_texts(["a", "b"])
    with_nan = ScriptedEmbedder(lambda texts: FakeArray([FakeArray([math.nan, 0.0, 0.0])]))
    with pytest.raises(EmbeddingOutputError, match="not finite"):
        with_nan.embed_text("a")


def test_failing_tolist_is_reported_as_output_error():
    class Broken:
        def tolist(self):
            raise RuntimeError("device error")

    with pytest.raises(EmbeddingOutputError, match="could not convert Broken"):
        ScriptedEmbedder(lambda texts: Broken()).embed_text("a")


def test_tolist_returning_garbage_is_refused():
    class Garbage:
        def tolist(self):
            return 42

    with pytest.raises(EmbeddingOutputError, match="returned int"):
        ScriptedEmbedder(lambda texts: Garbage()).embed_text("a")


# ---- review fix 5: stable normalisation for very large and very small values ----------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1e200, 1e200], (math.sqrt(0.5), math.sqrt(0.5))),
        ([1e308, 1e308], (math.sqrt(0.5), math.sqrt(0.5))),
        ([-1e308, 1e308], (-math.sqrt(0.5), math.sqrt(0.5))),
        ([1e-200, 1e-200], (math.sqrt(0.5), math.sqrt(0.5))),
        ([5e-324, 0.0], (1.0, 0.0)),  # smallest positive float
        ([3e-310, 4e-310], (0.6, 0.8)),
        ([1e300, 1.0], (1.0, 1e-300)),
    ],
)
def test_extreme_but_non_zero_vectors_normalise_correctly(values, expected):
    vector = validate_vector(values, 2, normalize=True)
    assert vector == pytest.approx(expected, rel=1e-12)
    assert norm(vector) == pytest.approx(1.0, abs=1e-12)


def test_model_returning_huge_values_is_normalised():
    """Before the fix, [1e308, 1e308, 1e308] was refused with 'no usable length'."""
    vector = ScriptedEmbedder(lambda texts: [[1e308, 1e308, 1e308]]).embed_text("a")
    assert vector == pytest.approx((1 / math.sqrt(3),) * 3, rel=1e-12)


def test_unit_check_without_normalise_handles_extremes():
    with pytest.raises(EmbeddingOutputError, match="not unit length"):
        validate_vector([1e308, 1e308], 2)
    with pytest.raises(EmbeddingOutputError, match="not unit length"):
        validate_vector([1e-200, 1e-200], 2)
