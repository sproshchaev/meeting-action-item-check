import json
import unittest

from check import ROOT, due_is_valid, score


def result(items, mode="basic", finish="stop"):
    return {"mode": mode, "finish_reason": finish, "content": json.dumps({"items": items})}


class ScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meetings = json.loads((ROOT / "data/meetings.json").read_text(encoding="utf-8"))
        cls.meeting = next(meeting for meeting in meetings if meeting["id"] == "reassigned")
        cls.gold = json.loads((ROOT / "data/gold.json").read_text(encoding="utf-8"))["reassigned"]

    def test_due_contract_distinguishes_null_and_missing_value(self):
        self.assertTrue(due_is_valid({"due": None}))
        for item in ({}, {"due": "null"}, {"due": "вчера"}, {"due": []}):
            with self.subTest(item=item):
                self.assertFalse(due_is_valid(item))

    def test_missing_owner_is_a_contract_violation_and_a_field_error(self):
        counts = score(result([{"id": "brief", "due": "понедельник"}]), self.meeting, self.gold)
        self.assertEqual((counts["invalid"], counts["contract_rows"], counts["wrong_owner"], counts["missed"]),
                         (0, 1, 1, 1))

    def test_unknown_and_duplicate_are_separate_and_first_row_wins(self):
        wrong = {"id": "brief", "owner": "Антон", "due": "понедельник"}
        right = dict(wrong, owner="Лена")
        for first, second, expected in ((wrong, right, 0), (right, wrong, 1)):
            counts = score(result([first, second, dict(right, id="other")]), self.meeting, self.gold)
            self.assertEqual((counts["extra"], counts["unknown_id"], counts["duplicate_id"],
                              counts["correct_fields"], counts["candidate_fp"], counts["contract_rows"]),
                             (2, 1, 1, expected, 0, 1))

    def test_swapped_quotes_pass_formal_checks_only(self):
        items = [
            {"id": "brief", "owner": "Лена", "due": "понедельник", "turn": "00:33",
             "quote": "каталог обновлю к пятнице."},
            {"id": "catalog", "owner": "Лена", "due": "пятница", "turn": "00:33",
             "quote": "Бриф подготовлю к понедельнику"},
        ]
        counts = score(result(items, "evidence"), self.meeting, self.gold)
        self.assertEqual((counts["literal_reference"], counts["reference_in_gold_turn"],
                          counts["correct_with_reference"]), (2, 2, 2))

    def test_punctuation_passes_formal_quote_check(self):
        item = {"id": "brief", "owner": "Лена", "due": "понедельник", "turn": "00:33", "quote": "."}
        counts = score(result([item], "evidence"), self.meeting, self.gold)
        self.assertEqual(counts["reference_in_gold_turn"], 1)

    def test_length_limit_is_an_incomplete_response(self):
        counts = score(result([], finish="length"), self.meeting, self.gold)
        self.assertEqual((counts["invalid"], counts["missed"], counts["complete_meetings"]), (1, 2, 0))

    def test_missing_id_in_mixed_list_rejects_whole_answer(self):
        first = {"id": "brief", "owner": "Лена", "due": "понедельник"}
        counts = score(result([first, {"owner": "Лена"}]), self.meeting, self.gold)
        self.assertEqual((counts["invalid"], counts["found"], counts["extra"], counts["missed"]), (1, 0, 0, 2))
