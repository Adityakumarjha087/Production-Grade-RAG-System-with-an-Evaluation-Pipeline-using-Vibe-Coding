"""The offline extractive LLM answers only from passages that overlap the question."""

from __future__ import annotations

from ragsys.generation.llm import Completion, ExtractiveLLM, TextDelta
from ragsys.generation.llm.extractive import extract_answer
from ragsys.generation.prompts import ABSTAIN_TEXT

RETENTION = "Intermediaries must preserve all trade records for eight years after closure."
UNRELATED = "The weather office publishes rainfall figures for every coastal district daily."


def prompt(question: str, *passages: str) -> str:
    blocks = [
        f'<passage id="{i}">\n[{i}] Title — p. 1\n{p}\n</passage>'
        for i, p in enumerate(passages, 1)
    ]
    return (
        "<context>\n" + "\n\n".join(blocks) + f"\n</context>\n\n<question>\n{question}\n</question>"
    )


def test_answer_quotes_the_best_sentence_with_its_passage_number() -> None:
    text = extract_answer(prompt("How long must trade records be preserved?", UNRELATED, RETENTION))
    assert text == RETENTION.rstrip(".") + " [2]."


def test_answer_abstains_when_nothing_overlaps() -> None:
    assert (
        extract_answer(prompt("How long must trade records be preserved?", UNRELATED))
        == ABSTAIN_TEXT
    )


def test_answer_abstains_without_a_question_or_with_only_stopword_terms() -> None:
    assert extract_answer("<context>\n</context>") == ABSTAIN_TEXT
    assert extract_answer(prompt("the of and", RETENTION)) == ABSTAIN_TEXT


def test_answer_cites_at_most_two_sentences() -> None:
    passages = [
        f"Intermediaries must preserve trade records for {n} years after closure."
        for n in ("five", "six", "seven")
    ]
    text = extract_answer(prompt("trade records preserved years closure", *passages))
    assert text.count("[") == 2


async def test_complete_returns_the_extracted_answer_with_usage() -> None:
    result = await ExtractiveLLM().complete(
        system="s", prompt=prompt("trade records preserved years", RETENTION), max_tokens=100
    )
    assert result.text.endswith("[1].")
    assert result.model == "extractive"
    assert result.stop_reason == "end_turn"
    assert result.usage.input_tokens > result.usage.output_tokens > 0


async def test_stream_yields_words_then_a_matching_completion() -> None:
    events = [
        e
        async for e in ExtractiveLLM("demo").stream(
            system="s", prompt=prompt("trade records preserved years", RETENTION), max_tokens=100
        )
    ]
    *deltas, final = events
    assert all(isinstance(d, TextDelta) for d in deltas)
    assert isinstance(final, Completion)
    assert "".join(d.text for d in deltas) == final.text
    assert final.model == "demo"
