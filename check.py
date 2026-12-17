import argparse
from collections import Counter
import json
from pathlib import Path
import re

from capture import MODES


ROOT = Path(__file__).resolve().parent
COUNTS = ("found", "extra", "missed", "wrong_owner", "wrong_due", "correct_fields", "invalid")
FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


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


def score(record, meeting, gold):
    active = {key: item for key, item in gold.items() if item["status"] == "active"}
    counts = Counter()
    try:
        items = read_items(record)
    except ValueError:
        return Counter(invalid=1, missed=len(active))

    turns = {time: f"{speaker}: {line}" for time, speaker, line in meeting["turns"]}
    found = set()
    for item in items:
        key = item["id"]
        if key not in active or key in found:
            counts["extra"] += 1
            continue
        found.add(key)
        expected = active[key]
        owner_matches = item.get("owner") == expected["owner"]
        due_matches = "due" in item and item["due"] == expected["due"]
        counts["wrong_owner"] += not owner_matches
        counts["wrong_due"] += not due_matches
        counts["correct_fields"] += owner_matches and due_matches

        if record["mode"] == "evidence":
            time = item.get("turn")
            quote = item.get("quote")
            literal = (
                isinstance(time, str) and isinstance(quote, str)
                and bool(quote.strip()) and quote in turns.get(time, "")
            )
            if literal:
                counts["literal_reference"] += 1
                counts["reference_in_gold_turn"] += time in expected["turns"]

    counts["found"] = len(found)
    counts["missed"] = len(active) - len(found)
    return counts


def format_counts(counts, mode):
    fields = " ".join(f"{key}={counts[key]}" for key in COUNTS)
    if mode == "evidence":
        return (
            f"{fields} literal_reference={counts['literal_reference']} "
            f"reference_in_gold_turn={counts['reference_in_gold_turn']}"
        )
    return fields


def main():
    parser = argparse.ArgumentParser(description="Score a saved paired run.")
    parser.add_argument("input", type=Path, nargs="?", default=ROOT / "data/capture.jsonl")
    args = parser.parse_args()
    meetings = json.loads((ROOT / "data/meetings.json").read_text())
    gold = json.loads((ROOT / "data/gold.json").read_text())
    records = {}
    for line in args.input.read_text().splitlines():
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
        for mode in MODES:
            counts = score(records[(meeting_id, mode)], meeting, gold[meeting_id])
            totals[mode].update(counts)
            print(meeting_id, mode, format_counts(counts, mode))

    for mode in MODES:
        print("total", mode, format_counts(totals[mode], mode))


if __name__ == "__main__":
    main()
