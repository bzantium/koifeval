"""Smoke tests for the koifeval package layout."""

import json
import os
import tempfile

from koifeval.evaluation_main import evaluation_main
from koifeval.instructions_registry import INSTRUCTION_DICT
from koifeval.instructions_util import count_sentences, count_words, split_into_sentences


def test_split_into_sentences_korean():
    sents = split_into_sentences("안녕하세요. 반갑습니다! 저는 누구일까요?")
    assert len(sents) == 3


def test_count_words_korean():
    assert count_words("안녕 하세요  반갑습니다") == 3
    assert count_words("") == 0


def test_count_sentences_matches_split():
    text = "첫 번째 문장. 두 번째 문장. 세 번째 문장."
    assert count_sentences(text) == 3


def test_registry_contains_core_checkers():
    assert "language:response_language" in INSTRUCTION_DICT
    assert "length_constraints:number_words" in INSTRUCTION_DICT
    assert "keywords:existence" in INSTRUCTION_DICT


def test_response_language_checker_korean():
    cls = INSTRUCTION_DICT["language:response_language"]
    inst = cls("language:response_language")
    desc = inst.build_description(language="ko")
    assert "Korean" in desc
    assert inst.get_instruction_args() == {"language": "ko"}


def test_evaluation_main_end_to_end():
    sample = {
        "key": 0,
        "prompt": "한 단어로 답하세요.",
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 1, "relation": "less than"}],
        "response": "예",
    }
    with tempfile.TemporaryDirectory() as d:
        in_path = os.path.join(d, "in.jsonl")
        out_dir = os.path.join(d, "out")
        os.makedirs(out_dir, exist_ok=True)
        with open(in_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        evaluation_main(in_path, in_path, out_dir)
        for name in ("eval_results_strict.jsonl", "eval_results_loose.jsonl"):
            with open(os.path.join(out_dir, name), encoding="utf-8") as f:
                rows = [json.loads(l) for l in f]
            assert len(rows) == 1
            assert "follow_all_instructions" in rows[0]
