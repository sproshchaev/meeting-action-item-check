import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
MODES = ("basic", "evidence")
OPTIONS = {"seed": 182, "temperature": 0, "max_tokens": 430, "stream": False}


def make_prompt(instructions, meeting):
    topics = "\n".join(f"{key} — {topic}" for key, topic in meeting["topics"].items())
    turns = "\n".join(f"[{time}] {name}: {line}" for time, name, line in meeting["turns"])
    return f"{instructions.rstrip()}\n\nПредметы обсуждения:\n{topics}\n\nСтенограмма:\n{turns}"


def capture(base_url, mode, instructions, meeting):
    prompt = make_prompt(instructions, meeting)
    payload = {**OPTIONS, "messages": [{"role": "user", "content": prompt}]}
    request = Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        body = json.load(response)
    choice = body["choices"][0]
    return {
        "meeting": meeting["id"],
        "mode": mode,
        "finish_reason": choice["finish_reason"],
        "content": choice["message"]["content"],
    }


def main():
    parser = argparse.ArgumentParser(description="Capture a paired run from a local llama.cpp server.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:11882")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    meetings = json.loads((ROOT / "data/meetings.json").read_text(encoding="utf-8"))
    prompts = {mode: (ROOT / f"prompts/{mode}.txt").read_text(encoding="utf-8") for mode in MODES}
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(capture, args.base_url.rstrip("/"), mode, prompts[mode], meeting)
            for meeting in meetings for mode in MODES
        ]
        records = []
        for job in jobs:
            record = job.result()
            records.append(record)
            print(record["meeting"], record["mode"], record["finish_reason"], flush=True)

    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        snapshot = Path(directory) / "capture.jsonl"
        snapshot.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        # Publish the complete snapshot without replacing a concurrent writer's result.
        args.output.hardlink_to(snapshot)


if __name__ == "__main__":
    main()
