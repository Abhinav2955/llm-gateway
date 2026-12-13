import json
from pathlib import Path

from eval.quality.run_quality import check

HERE = Path(__file__).resolve().parent.parent / "eval" / "quality"


def test_new_check_types():
    assert check({"type": "line_count", "value": 3}, "- a\n- b\n\n- c\n")
    assert not check({"type": "line_count", "value": 3}, "- a\n- b")
    assert check({"type": "no_match", "pattern": "(?m)^(?!- ).+$"}, "- a\n- b")
    assert not check({"type": "no_match", "pattern": "(?m)^(?!- ).+$"}, "- a\nb")
    assert check({"type": "exact_words", "value": 6}, "The sea sings softly to shore.")
    assert check({"type": "json_equals", "path": "user.name", "value": "Asha"}, '```json\n{"user": {"name": "Asha"}}\n```')
    assert not check({"type": "json_equals", "path": "user.name", "value": "Asha"}, "not json")
    assert check({"type": "number", "value": 9.9}, "9.9")


def test_every_golden_file_parses_and_uses_known_checks():
    known = {"contains_any", "contains_all", "contains_at_least", "regex", "number", "json_keys", "max_words",
             "exact_words", "line_count", "no_match", "json_equals"}
    for name in ("golden.jsonl", "hard.jsonl"):
        for line in (HERE / name).read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            assert case["checks"] and all(c["type"] in known for c in case["checks"])


def test_heldout_pairs_well_formed():
    rows = [json.loads(x) for x in (HERE.parent.parent / "data" / "heldout_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["same"] for r in rows) == 22 and sum(not r["same"] for r in rows) == 22
