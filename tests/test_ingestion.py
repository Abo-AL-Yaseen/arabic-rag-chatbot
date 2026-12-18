import pytest


def test_short_text_stays_intact(app_settings, embedding_model):
    from app.services.ingestion import chunk_text

    text = "نص  عربي قصير"
    assert chunk_text(text, embedding_model) == [text]


def test_long_text_has_overlapping_chunks(app_settings, embedding_model):
    from app.services.ingestion import chunk_text

    assert chunk_text("one two three four five six seven eight", embedding_model) == [
        "one two three four",
        "four five six seven",
        "seven eight",
    ]


@pytest.mark.parametrize("text", ["", " \t "])
def test_empty_text_has_no_chunks(app_settings, embedding_model, text):
    from app.services.ingestion import chunk_text

    assert chunk_text(text, embedding_model) == []


@pytest.mark.parametrize("overlap", [-1, 4, 5])
def test_invalid_overlap(app_settings, embedding_model, monkeypatch, overlap):
    from app.services.ingestion import chunk_text

    monkeypatch.setattr(app_settings, "chunk_overlap", overlap)
    with pytest.raises(ValueError, match="Invalid chunk overlap"):
        chunk_text("بعض النص", embedding_model)
