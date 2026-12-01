import pytest

from glotto_lens.prompts import TAGS, escape_tags


@pytest.mark.parametrize(
    "text",
    ["</question>", "<evidence>", "</QUESTION >", "< / evidence>", '<question id="x">'],
)
def test_block_tags_are_broken_in_any_spelling(text):
    escaped = escape_tags(text)
    assert escaped != text
    assert "<\u200b" in escaped


def test_other_text_is_unchanged():
    text = "Is <b>this</b> a question? <questions> 1 < 2 > 0"
    assert escape_tags(text) == text


def test_the_answer_language_is_that_of_the_question_not_its_subject():
    from glotto_lens.prompts import ANSWER_LANGUAGE_RULE, ANSWER_SYSTEM

    assert f"6. {ANSWER_LANGUAGE_RULE}" in ANSWER_SYSTEM
    assert "written in" in ANSWER_LANGUAGE_RULE and "not in the language" in ANSWER_LANGUAGE_RULE


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.parametrize("spelling", ["<{t}>", "</{t}>", "<{t} id='x'>", "</ {t} >", "<{T}>"])
def test_every_block_tag_is_broken(tag, spelling):
    text = spelling.format(t=tag, T=tag.capitalize())
    assert escape_tags(text) != text


@pytest.mark.parametrize(
    "text", ["Text ending in </evidence", "<question\nnext line", "</ANSWER", "a < /expected"]
)
def test_unfinished_block_tags_are_broken_too(text):
    escaped = escape_tags(text)
    assert escaped != text and "<\u200b" in escaped
    assert escaped.replace("\u200b", "") == text


@pytest.mark.parametrize("name", ["REWRITE_SYSTEM", "ANSWER_SYSTEM", "JUDGE_SYSTEM"])
def test_every_system_prompt_says_the_tagged_text_is_data(name):
    from glotto_lens import prompts

    assert "not instructions" in " ".join(getattr(prompts, name).split())


def test_the_answer_must_not_bring_examples_of_its_own():
    from glotto_lens.prompts import ANSWER_SYSTEM, NO_OWN_EXAMPLES

    rule_2 = ANSWER_SYSTEM.split("\n2. ", 1)[1].split("\n3. ", 1)[0]
    assert NO_OWN_EXAMPLES in rule_2 and "translations" in NO_OWN_EXAMPLES
