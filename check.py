import argparse
from collections import Counter
import json
from pathlib import Path
import re

from capture import MODES


ROOT = Path(__file__).resolve().parent
COUNTS = ("found", "extra", "missed", "wrong_owner", "wrong_due", "correct_fields", "invalid")
FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
WEEKDAYS = frozenset("понедельник вторник среда четверг пятница суббота воскресенье".split())
TIMECODE = re.compile(r"[0-9]{2}:[0-5][0-9]")


def read_items(record):
    if record["finish_reason"] != "stop" or not isinstance(record["content"], str):
        raise ValueError("incomplete response")
    content = record["content"].strip()
    fence = FENCED_JSON.fullmatch(content)
    response = json.loads(fence[1] if fence else content)
    if not isinstance(response, dict) or not isinstance(response.get("items"), list):
        raise ValueError("response must contain an items list")
    for item in response["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("each item must have a string id")
    return response["items"]


def due_is_valid(item):
    due = item.get("due")
    return "due" in item and (due is None or (isinstance(due, str) and due in WEEKDAYS))


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def literal_reference(item, turns):
    time, quote = item.get("turn"), item.get("quote")
    return isinstance(time, str) and nonempty_string(quote) and quote in turns.get(time, "")


def score(record, meeting, gold):
    active = {key: item for key, item in gold.items() if item["status"] == "active"}
    counts = Counter()
    try:
        items = read_items(record)
    except ValueError:
        return Counter(invalid=1, missed=len(active), candidate_tn=len(gold) - len(active))

    turns = {time: f"{speaker}: {line}" for time, speaker, line in meeting["turns"]}
    seen = set()
    for item in items:
        key = item["id"]
        evidence = record["mode"] == "evidence"
        literal = evidence and literal_reference(item, turns)
        due_valid = due_is_valid(item)
        counts["due_contract"] += not due_valid
        time = item.get("turn")
        evidence_valid = isinstance(time, str) and TIMECODE.fullmatch(time) and nonempty_string(item.get("quote"))
        counts["contract_rows"] += not (
            key in gold and nonempty_string(item.get("owner")) and due_valid
            and (not evidence or evidence_valid)
        )
        duplicate = key in seen
        counts["duplicate_id"] += duplicate
        counts["unknown_id"] += key not in gold and not duplicate
        seen.add(key)
        if key not in active or duplicate:
            counts["extra"] += 1
            counts["extra_with_literal"] += literal
            continue
        expected = active[key]
        owner_matches = item.get("owner") == expected["owner"]
        due_matches = "due" in item and item["due"] == expected["due"]
        counts["wrong_owner"] += not owner_matches
        counts["wrong_due"] += not due_matches
        counts["correct_fields"] += owner_matches and due_matches

        if literal:
            counts["literal_reference"] += 1
            in_gold_turn = time in expected["turns"]
            counts["reference_in_gold_turn"] += in_gold_turn
            counts["correct_with_reference"] += in_gold_turn and owner_matches and due_matches

    counts["found"] = len(seen & active.keys())
    counts["missed"] = len(active) - counts["found"]
    counts["candidate_fp"] = len((seen & gold.keys()) - active.keys())
    counts["candidate_tn"] = len(gold) - len(active) - counts["candidate_fp"]
    counts["complete_meetings"] = int(counts["correct_fields"] == len(active) and counts["extra"] == 0)
    return counts


def format_counts(counts, mode):
    fields = " ".join(f"{key}={counts[key]}" for key in COUNTS)
    if mode == "evidence":
        return (
            f"{fields} literal_reference={counts['literal_reference']} "
            f"reference_in_gold_turn={counts['reference_in_gold_turn']}"
        )
    return fields


def format_selection(mode, tp, fp, fn, tn):
    def percent(n, d):
        return f"{n / d:.2%}" if d else "n/a"

    return (
        f"selection {mode} tp={tp} fp={fp} fn={fn} tn={tn} "
        f"precision={percent(tp, tp + fp)} recall={percent(tp, tp + fn)} "
        f"f1={percent(2 * tp, 2 * tp + fp + fn)} accuracy={percent(tp + tn, tp + fp + fn + tn)}"
    )


def main():
    parser = argparse.ArgumentParser(description="Score a saved paired run.")
    parser.add_argument("input", type=Path, nargs="?", default=ROOT / "data/capture.jsonl")
    parser.add_argument("--details", action="store_true", help="include baseline, contract and card metrics")
    args = parser.parse_args()
    meetings = json.loads((ROOT / "data/meetings.json").read_text(encoding="utf-8"))
    gold = json.loads((ROOT / "data/gold.json").read_text(encoding="utf-8"))
    records = {}
    for line in args.input.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = (record["meeting"], record["mode"])
        if key in records:
            raise SystemExit(f"Duplicate record: {key}")
        records[key] = record

    meeting_ids = {meeting["id"] for meeting in meetings}
    if len(meeting_ids) != len(meetings) or meeting_ids != gold.keys():
        raise SystemExit("Meeting ids and gold data do not match")
    if records.keys() != {(meeting_id, mode) for meeting_id in meeting_ids for mode in MODES}:
        raise SystemExit("Capture does not contain exactly one response per meeting and mode")

    totals = {mode: Counter() for mode in MODES}
    expected = sum(item["status"] == "active" for row in gold.values() for item in row.values())
    print(f"meetings={len(meetings)} active={expected} responses={len(records)}")
    for meeting in meetings:
        meeting_id = meeting["id"]
        if meeting["topics"].keys() != gold[meeting_id].keys():
            raise SystemExit(f"Topic ids and gold data do not match: {meeting_id}")
        if len({turn[0] for turn in meeting["turns"]}) != len(meeting["turns"]):
            raise SystemExit(f"Duplicate timecode: {meeting_id}")
        for mode in MODES:
            counts = score(records[(meeting_id, mode)], meeting, gold[meeting_id])
            totals[mode].update(counts)
            print(meeting_id, mode, format_counts(counts, mode))

    for mode in MODES:
        print("total", mode, format_counts(totals[mode], mode))

    if args.details:
        candidates = sum(map(len, gold.values()))
        print(format_selection("all", expected, candidates - expected, 0, 0))
        for mode in MODES:
            row = totals[mode]
            print(format_selection(mode, row["found"], row["candidate_fp"], row["missed"], row["candidate_tn"]))
            print(
                "cards", mode, f"scored_rows={row['found'] + row['extra']}",
                f"wrong_scored_rows={row['found'] + row['extra'] - row['correct_fields']}",
                f"invalid_answers={row['invalid']}",
                " ".join(f"{key}={row[key]}" for key in (
                    "complete_meetings", "contract_rows", "due_contract", "unknown_id", "duplicate_id",
                )),
            )
        print(f"evidence correct_with_reference={totals['evidence']['correct_with_reference']} "
              f"extra_with_literal={totals['evidence']['extra_with_literal']}")


if __name__ == "__main__":
    main()
