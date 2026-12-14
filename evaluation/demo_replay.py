"""Replay the frozen Nano blocks through the deployed demo's plain Qwen caption loop."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


DEMO_COMMIT = "9152115e20ebf0b023696d040fabff1260a7d051"
TIMED_SHA256 = "cfb59ac2fbee90418b0895d049f25c3f6d28eae7da63f9458139b830b40d792a"
ANCHORS_SHA256 = "99e5e54dd160f9a28f6f5832ae010b4e14a7798203737762c3a225d80b01dc9f"
NANO = ("CohereLabs/cohere-transcribe-2.0-nano", "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8")
VARIANT = "nano-gpu-fluent"
DEMO_SEED = 20261208
ARMS = ("stock", "trained")


def configure_source(repo):
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    clean = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", DEMO_COMMIT, "--",
                            "service/modal", "scripts/halo", "replay/punctuation-benchmark"]).returncode == 0
    if commit != DEMO_COMMIT or not clean:
        raise ValueError("Use the deployed demo checkout at its verified commit")
    halo = repo / "scripts/halo"
    sys.path[:0] = [str(repo / "service/modal"), str(halo), str(halo / "latency")]


def load_panel(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != TIMED_SHA256:
        raise ValueError("Timed Nano panel SHA-256 differs")
    rows = {}
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        episode = row["episode_id"]
        if not re.fullmatch(r"v-[0-9a-f]{24}", episode) or episode in rows:
            raise ValueError("Expected distinct canonical frozen episode IDs")
        rows[episode] = (row, sha256(line).hexdigest())
    if len(rows) != 423:
        raise ValueError("Expected all 423 frozen Nano passages")
    return rows


def saved_section_input(section):
    """Reconstruct model-visible Nano input from a saved trained demo section."""
    from demo_lib import VIDEO_ID, prompt_suffix
    from run_matched_dar import BLOCK_MS, INDEX_SHA256, OVERLAP_MS, RATE

    run = section["run"]
    trace = section["trace"]
    start, end = section["start_ms"], section["end_ms"]
    video = section["video"]
    expected = {"arm": "trained", "harness": "plain", "transcript": VARIANT, "end_ms": end,
                "model": "Qwen/Qwen3.5-9B", "adapter": "/fit/bg208-qwen9b-fit-a01/checkpoint-30",
                "asr": ":".join(NANO), "context": 16384,
                "prompt_sha256": sha256(prompt_suffix(VARIANT).encode()).hexdigest()}
    if (not VIDEO_ID.fullmatch(video) or not re.fullmatch(r"[0-9a-f]{64}", run["audio_sha256"])
            or not trace.get("complete", True) or not trace["arrivals"] or trace["source_origin_ms"] != start
            or trace["source_index_sha256"] != INDEX_SHA256
            or any(run.get(key) != value for key, value in expected.items())):
        raise ValueError("Saved section provenance differs from the deployed trained Nano demo")
    words = trace["input_words"]
    if any(word["id"] != i or word["onset_ms"] is not None for i, word in enumerate(words)):
        raise ValueError("The saved Nano replay must supply sequential untimed words")
    texts = [word["text"] for word in words]
    cursor = 0
    blocks = []
    decode_blocks = {block["sequence"]: block for block in trace["decode_blocks"]}
    for sequence, arrival in enumerate(trace["arrivals"]):
        block, = arrival["processed"]
        new = block["new_word_ids"]
        overlap = block["seam"]["overlap_words"]
        eos = block["end_of_stream"]
        left, right = block["source_start_ms"], block["source_end_ms"]
        if (arrival["sequence"] != sequence or block["sequence"] != sequence
                or new != list(range(cursor, cursor + len(new))) or not 0 <= overlap <= cursor
                or block["seam"]["status"] not in {"none", "exact", "unresolved"}
                or eos != (sequence == len(trace["arrivals"]) - 1)):
            raise ValueError("Saved Nano block sequence or word seam differs")
        decode = decode_blocks.pop(sequence, None)
        if eos:
            if new or overlap or decode is not None or left != end or right != end:
                raise ValueError("Unexpected decode or words at end of saved section")
        elif decode is None or (decode["start_ms"], decode["end_ms"]) != (left, right):
            raise ValueError("Saved Nano timing and decoder ranges differ")
        # The discarded overlapping prefix is normalized-equivalent to the earlier suffix.
        # Use that suffix to re-create the seam. The fresh words are the original saved tokens.
        hypothesis = texts[cursor - overlap:cursor + len(new)]
        cursor += len(new)
        blocks.append({"sequence": sequence, "start_ms": left, "end_ms": right,
                       "end_of_stream": eos, "speech_boundary": right == end and not eos,
                       "arrival_ms": arrival["scheduled_at_ms"], "words": hypothesis,
                       "local_decode_ms": decode["decode_s"] * 1000 if decode else 0,
                       "audio_sha256": sha256(f"{run['audio_sha256']}:{sequence}".encode()).hexdigest()})
    if cursor != len(words) or decode_blocks:
        raise ValueError("Saved Nano decode does not cover the original word inventory")
    value = {"episode_id": f"{video}-{start:09d}", "pcm_sha256": run["audio_sha256"], "rate": RATE,
             "recognizer": NANO[0], "revision": NANO[1], "block_ms": BLOCK_MS, "overlap_ms": OVERLAP_MS,
             "blocks": blocks, "recognizer_input": "saved_demo_nano_words"}
    timed_schedule(value)
    return value


def load_saved_demo(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ANCHORS_SHA256:
        raise ValueError("The saved demo anchor bundle changed")
    sections = json.loads(raw)["sections"]
    if len(sections) != 3:
        raise ValueError("Expected the three registered sections of the public Qur’an recording")
    return [(saved_section_input(section), section["source_sha256"]) for section in sections]


def timed_schedule(row):
    from rolling_caption import AudioBlock
    from run_matched_dar import BLOCK_MS, OVERLAP_MS, RATE, make_schedule

    if (row["recognizer"], row["revision"]) != NANO or (
        row["rate"], row["block_ms"], row["overlap_ms"]
    ) != (RATE, BLOCK_MS, OVERLAP_MS):
        raise ValueError("Frozen recognizer or block schedule differs from the demo")
    blocks = row["blocks"]
    origin, end = blocks[0]["start_ms"], blocks[-1]["end_ms"]
    # Three descriptive composites join 30-second captures at their native seams.
    # Preserve those boundaries. All other passages have a single ordinary demo schedule.
    if "pcm_sha256" in row:
        cuts = [origin, end]
    else:
        cuts = list(range(origin, end, 30000)) + [end]
    reference = []
    for left, right in zip(cuts, cuts[1:]):
        # No PCM from this buffer reaches a model.
        fragment = make_schedule(bytes((right - left) * RATE // 1000 * 4), left)
        if right != end:
            fragment = fragment[:-1]
        reference.extend((arrival + left - origin, block) for arrival, block in fragment)
    schedule = []
    for sequence, (saved, (arrival, block)) in enumerate(zip(blocks, reference, strict=True)):
        if (saved["arrival_ms"], saved["sequence"], saved["start_ms"], saved["end_ms"],
            saved["speech_boundary"], saved["end_of_stream"]) != (
            arrival, sequence, block.start_ms, block.end_ms, block.speech_boundary, block.end_of_stream
        ):
            raise ValueError(f"Frozen section boundaries differ for {row['episode_id']}")
        # RollingCaption only needs a nonempty, immutable identity to invoke the saved-word decoder.
        marker = b"" if block.end_of_stream else bytes.fromhex(saved["audio_sha256"])
        schedule.append((arrival, AudioBlock(sequence, block.start_ms, block.end_ms, marker,
                                             speech_boundary=block.speech_boundary, end_of_stream=block.end_of_stream)))
    return schedule


def replay_passage(index, row, input_sha256, arm, send, *, seed=DEMO_SEED, capture_requests=False):
    from demo_lib import chat_payload, parse_reply, prompt_suffix, refuse_pair
    from incremental_caption import action_tools
    from matched_dar_runtime import replay

    refuse_pair(arm, VARIANT, "plain")
    if arm not in ARMS:
        raise ValueError("Expected one of the two local Qwen arms")
    schedule = timed_schedule(row)
    start_ms, end_ms = schedule[0][1].start_ms, schedule[-1][1].end_ms
    tools = action_tools()
    requests = []

    def decode(block):
        saved = row["blocks"][block.sequence]
        sleep(saved["local_decode_ms"] / 1000)
        return saved["words"]

    def translate(messages):
        body = {**chat_payload(messages, tools), "seed": seed}
        try:
            status, raw = send(body)
        except OSError:
            requests.append({"status": "transport_error"})
            raise
        if status == 200:
            reply = json.loads(raw)
            if reply.get("model") != body["model"]:
                raise ValueError("Model transport returned a different alias")
            choice, = reply["choices"]
            requests.append({"status": choice.get("finish_reason") or "missing_finish_reason",
                             "usage": reply.get("usage") or {}})
        else:
            requests.append({"status": "http_error", "http_code": status})
        return parse_reply(status, raw)

    trace = replay(index, schedule, decode, translate, source_origin_ms=start_ms, monotonic_origin=monotonic(),
                   prompt_suffix=prompt_suffix(VARIANT), capture_requests=capture_requests)
    trace.pop("messages", None)
    if not trace["complete"]:
        raise RuntimeError(f"Incomplete replay for {row['episode_id']}")
    return {"episode_id": row["episode_id"], "input_sha256": input_sha256, "arm": arm,
            "start_ms": start_ms, "end_ms": end_ms, "source_duration_ms": end_ms - start_ms,
            "harness": "plain", "transcript": VARIANT, "seed": seed, "requests": requests, "trace": trace,
            "detector_timeouts": 0,
            "recognizer_input": row.get("recognizer_input", "frozen_nano_words"),
            "clock": "source_clock_plus_recorded_nano_service"}


def scoring_capture(section):
    """Adapt indexed word objects to the frozen model-only scorer's list of strings."""
    trace = section["trace"]
    return {**section, "trace": {**trace, "input_words": [word["text"] for word in trace["input_words"]]}}


def loopback(port):
    if not 1 <= port <= 65535:
        raise ValueError("Choose a loopback port in 1–65535")

    def send(body):
        request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                          data=json.dumps(body, ensure_ascii=False).encode(),
                          headers={"content-type": "application/json"})
        try:
            with urlopen(request, timeout=300) as response:
                return response.status, response.read()
        except HTTPError as response:
            with response:
                return response.code, response.read()

    return send


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo_checkout", type=Path)
    parser.add_argument("timed_inputs", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stock-port", type=int)
    parser.add_argument("--trained-port", type=int)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--episode", action="append", default=[])
    args = parser.parse_args()
    configure_source(args.demo_checkout.resolve())

    panel = load_panel(args.timed_inputs)
    if len(args.episode) != len(set(args.episode)) or set(args.episode) - panel.keys():
        parser.error("Each explicitly chosen episode must be a distinct frozen panel ID")
    rows = [panel[key] for key in args.episode] if args.episode else list(panel.values())
    blocks = sum(len(timed_schedule(row)) - 1 for row, _ in rows)
    print(f"Verified {len(rows)} passages and {blocks} Nano blocks against {DEMO_COMMIT}", flush=True)
    if not args.output:
        return
    if None in (args.index, args.stock_port, args.trained_port) or args.stock_port == args.trained_port or args.jobs < 1:
        parser.error("Capture requires the pinned index, distinct stock and trained loopback ports, and positive jobs")

    from demo_lib import chat_payload, prompt_suffix
    from full_source_index import open_full_index
    from incremental_caption import PROMPT, action_tools
    from run_matched_dar import INDEX_SHA256

    index = open_full_index(args.index, INDEX_SHA256)
    args.output.mkdir(mode=0o700)
    write_json(args.output / "settings.json", {"demo_commit": DEMO_COMMIT, "timed_sha256": TIMED_SHA256,
               "index_sha256": INDEX_SHA256, "passages": len(rows), "jobs": args.jobs,
               "harness": "plain", "transcript": VARIANT, "input": "frozen_nano_words",
               "chat": chat_payload([{"role": "system", "content": PROMPT + prompt_suffix(VARIANT)}], action_tools())})
    for arm, port in zip(ARMS, (args.stock_port, args.trained_port), strict=True):
        directory = args.output / arm
        directory.mkdir(mode=0o700)
        send = loopback(port)

        def capture(item):
            row = replay_passage(index, *item, arm, send)
            write_json(directory / f"{row['episode_id']}.json", row)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for done, _ in enumerate(pool.map(capture, rows), 1):
                if done % 25 == 0 or done == len(rows):
                    print(f"{arm}: {done}/{len(rows)}", flush=True)
    write_json(args.output / "complete.json", {"stock": len(rows), "trained": len(rows)})


if __name__ == "__main__":
    main()
