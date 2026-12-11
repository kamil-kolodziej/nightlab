"""The free text of the model's answers: only English is kept."""

from nightlab.vlm.text import clean_answer, clean_text, foreign_characters, is_latin


def test_a_chinese_token_is_removed() -> None:
    assert clean_text("visibility in昏") == ("visibility in", True)


def test_english_text_is_kept_as_it_is() -> None:
    assert clean_text("visibility in dusk") == ("visibility in dusk", False)


def test_latin_letters_with_accents_are_kept() -> None:
    assert clean_text("Képes háttér") == ("Képes háttér", False)


def test_punctuation_that_is_not_ascii_is_kept() -> None:
    assert clean_text("a nice photo — really") == ("a nice photo — really", False)


def test_an_emoji_is_removed() -> None:
    assert clean_text("nice 📷") == ("nice", True)


def test_a_combining_accent_is_kept() -> None:
    assert is_latin("́") and clean_text("café") == ("café", False)


def test_the_foreign_characters_are_named() -> None:
    assert foreign_characters("visibility in昏") == "昏"
    assert foreign_characters("visibility in dusk") == ""


def test_the_fields_that_were_changed_are_named() -> None:
    answer = {"reason": "visibility in昏", "issues": ["a photo", "暗"], "score": 7}
    cleaned, changed = clean_answer(answer)
    assert cleaned["reason"] == "visibility in"
    assert cleaned["issues"] == ["a photo", ""]
    assert cleaned["score"] == 7
    assert changed == ["reason", "issues[1]"]


def test_an_answer_without_foreign_text_is_not_changed() -> None:
    answer = {"reason": "sharp", "issues": ["a photo"], "main_face": {"present": True}}
    cleaned, changed = clean_answer(answer)
    assert cleaned == answer and changed == []
