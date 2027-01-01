from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

import library as library_module
from assistant import NOT_FOUND, answer
from library import Library, UnreadableDocument
from tests.helpers import WordEmbeddings

SAMPLE = Path(__file__).parents[1] / "sample" / "logistics-handbook.pdf"


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(library_module, "MAX_DISTANCE", 0.95)  # word counts spread wider than real embeddings
    made = Library(tmp_path / "db", WordEmbeddings())
    made.add(SAMPLE)
    return made


def model(*replies):
    return GenericFakeChatModel(messages=iter(replies))


def test_finds_the_right_page(library):
    assert library.search("free storage days for each pallet")[0].page == 4
    assert library.search("bill of lading carrier signs")[0].page == 3


def test_adding_twice_does_not_repeat_passages(library):
    before = len(library.store.get()["ids"])
    library.add(SAMPLE)
    assert len(library.store.get()["ids"]) == before


def test_remove(library):
    library.remove("logistics-handbook.pdf")
    assert library.names() == [] and library.search("storage") == []


def test_answer_comes_with_its_passages(library):
    text, passages = answer("How long is storage free?", library, model("Seven days [1]."))
    assert text == "Seven days [1]." and passages


def test_model_is_not_asked_when_nothing_is_related(library):
    assert answer("quantum xylophone", library, model()) == (NOT_FOUND, [])


def test_no_passages_are_shown_when_the_model_finds_no_answer(library):
    assert answer("storage insurance for elephants", library, model(NOT_FOUND)) == (NOT_FOUND, [])


def test_file_names_cannot_leave_the_folder(library):
    library.add(SAMPLE, "../../evil.pdf")
    assert "evil.pdf" in library.names()


def test_broken_and_empty_files_are_refused(library, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(UnreadableDocument):
        library.add(bad)
