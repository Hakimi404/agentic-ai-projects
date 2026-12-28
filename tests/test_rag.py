import pytest

from bike_shop_rag.chat import ShopChat
from bike_shop_rag import evaluate
from bike_shop_rag.evaluate import QUESTIONS
from bike_shop_rag.search import Chunk, Index, load_chunks
from tests.fakes import FakeModel


@pytest.fixture(scope="module")
def index():
    return Index(load_chunks())


def test_every_expected_paragraph_exists(index):
    assert {title for _, title in QUESTIONS} == {c.title for c in index.chunks}


@pytest.mark.parametrize("method", ["keyword", "vector", "diverse", "hybrid"])
def test_easy_question(index, method):
    assert index.search("full inspection of brakes and gears", 1, method)[0].title == "Inspection"


def test_unknown_words_find_nothing(index):
    assert index.search("xqzw") == []


def test_diverse_search_skips_repetition():
    index = Index([Chunk("a", "Lamps", "red lamp for bikes"), Chunk("b", "Lamps", "red lamp for bikes"),
                   Chunk("c", "Bells", "loud bell"), Chunk("d", "Lamp holder", "holder for a lamp")])
    assert {c.source for c in index.search("red lamp", 2, "vector")} == {"a", "b"}
    assert [index.chunks[i].source for i in index.diverse("red lamp", balance=0.5)[:2]] == ["a", "d"]
    assert len(index.search("red lamp", 2, "diverse")) == 2


def test_chat_returns_only_cited_sources(index):
    model = FakeModel(answers=["It costs 59 euros [1]. See also [9]."], seen=[])
    answer, sources = ShopChat(model, index).ask("What does an inspection cost?")
    assert [c.title for c in sources] == ["Inspection"]
    assert "59 euros" in model.seen[0][0].text


def test_follow_up_question_is_rewritten_before_the_search(index):
    model = FakeModel(answers=["32 euros [1]", "What deposit do I pay for an e-bike?", "200 euros [1]"], seen=[])
    chat = ShopChat(model, index)
    chat.ask("What does an e-bike cost per day?")
    _, sources = chat.ask("And the deposit?")
    assert sources[0].title == "Deposit"
    assert "32 euros" in model.seen[1][0].text


def test_mean_reciprocal_rank(monkeypatch):
    index = Index([Chunk("a", "Lamps", "red lamp"), Chunk("b", "Bells", "red loud bell with a long text")])
    monkeypatch.setattr(evaluate, "QUESTIONS", [("lamp", "Lamps"), ("red", "Bells"), ("xqzw", "Bells")])
    assert evaluate.mean_reciprocal_rank(index, "keyword") == (1 + 1 / 2 + 0) / 3
