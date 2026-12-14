"""Score paired model-only demo replays on the frozen commentary and scripture panel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from compare import load_panel
from coverage_check import references
from demo_replay import ARMS, DEMO_COMMIT, TIMED_SHA256, VARIANT, load_panel as load_timed, scoring_capture, write_json


PROMPT_SHA256 = "762ccb1bb831f75eaeeaf02b12694c440c25883bd9495d9b84fe41800bf5a357"
INDEX_SHA256 = "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7"
ADAPTER_SHA256 = "be6c972f7d60eb62bf768d6b0da0074c1cca7e1c83400f7a700fc3d0c67bbc4e"


def read_pair(folder, panel, timed):
    arms = {}
    receipt_hashes = {}
    seed = int(folder.name)
    for arm in ARMS:
        root = folder / arm
        raw_receipt = (root / "capture-receipt.json").read_bytes()
        receipt_hashes[arm] = sha256(raw_receipt).hexdigest()
        receipt = json.loads(raw_receipt)
        hashes = receipt["capture_sha256_by_file"]
        names = {f"{episode}.json" for episode in panel}
        expected = {"complete_replays": len(panel), "arm": arm, "demo_commit": DEMO_COMMIT,
                    "input_sha256": TIMED_SHA256, "source_index_sha256": INDEX_SHA256,
                    "prompt_sha256": PROMPT_SHA256, "adapter_sha256": ADAPTER_SHA256 if arm == "trained" else None,
                    "harness": "plain", "transcript": VARIANT}
        decode = {"seed": seed, "temperature": 0, "top_p": 1, "turn_token_cap": 1024, "reasoning": False,
                  "context": 16384, "episode_token_cap": None}
        if (any(receipt[key] != value for key, value in expected.items())
                or any(receipt["decode"][key] != value for key, value in decode.items()) or set(hashes) != names
                or {path.name for path in (root / "traces").iterdir()} != names):
            raise ValueError(f"Expected the complete frozen trace inventory for {arm}")
        captures = {}
        for episode, (source, digest) in timed.items():
            name = f"{episode}.json"
            data = (root / "traces" / name).read_bytes()
            if sha256(data).hexdigest() != hashes[name]:
                raise ValueError(f"Trace bytes differ from the {arm} receipt for {episode}")
            capture = json.loads(data)
            if (capture["episode_id"], capture["input_sha256"], capture["arm"], capture["transcript"], capture["seed"],
                capture["harness"], capture["source_duration_ms"], capture["trace"]["source_origin_ms"],
                capture["trace"]["complete"]) != (
                episode, digest, arm, VARIANT, seed, "plain", panel[episode]["duration_ms"],
                source["blocks"][0]["start_ms"], True
            ):
                raise ValueError(f"Replay or source identity differs for {arm}/{episode}")
            captures[episode] = scoring_capture(capture)
        arms[arm] = captures
    for episode in panel:
        a, b = (arms[arm][episode]["trace"]["input_words"] for arm in ARMS)
        if a != b:
            raise ValueError(f"Recognised word streams differ for {episode}")
    return seed, arms, receipt_hashes


def final_commentary(section):
    active = {}
    for event in section["trace"]["events"]:
        for prior in event["replaces"]:
            active.pop(prior, None)
        if event["kind"] == "commentary" and event["status"] == "translated":
            active[event["record_id"]] = event
    ordered = sorted(active.values(), key=lambda row: row["start"])
    return " ".join(row["english"].strip() for row in ordered).strip()


def score_overlap(refs, arms):
    from sacrebleu import __version__
    from sacrebleu.metrics import CHRF

    if __version__ != "2.5.1":
        raise ValueError("Use the frozen SacreBLEU 2.5.1 scorer")
    metric = CHRF()
    per_episode = {}
    for key, row in refs.items():
        reference = " ".join(target["reference"].strip() for target in row["commentary_targets"])
        per_episode[key] = {}
        for arm in ARMS:
            text = final_commentary(arms[arm][key])
            per_episode[key][arm] = {"has_text": bool(text), "chrf2": metric.sentence_score(text, [reference]).score if text else 0}

    def summarize(items):
        return {arm: {"with_text": sum(row[arm]["has_text"] for row in items),
                      "mean_chrf2": mean(row[arm]["chrf2"] for row in items) if items else None}
                for arm in ARMS}

    both = [row for row in per_episode.values() if all(row[arm]["has_text"] for arm in ARMS)]
    return {"all": {"n": len(per_episode), **summarize(list(per_episode.values()))},
            "both_produced_text": {"n": len(both), **summarize(both)}, "episodes": per_episode,
            "metric": "Mean sentence chrF2, SacreBLEU 2.5.1 defaults; empty output = 0"}


def score_meaning(panel, arms, timed, inputs, assets):
    import torch
    import transformers
    from full_source_index import open_full_index
    from incremental_caption import IncrementalCaptionSession
    from run_matched_dar import INDEX_SHA256
    from training.commentary_scorer import ARTIFACT_SHA256, MODEL_ID, MODEL_REVISION, CommentaryScorer
    from training.paired_qwen9b_panel import PANEL_ASSETS, load_capture, verify_files
    from training.score_paired_qwen9b import SCORING_PINS, score_arm
    from training.streaming_inputs import decoded_updates

    verify_files(assets, PANEL_ASSETS)
    verify_files(inputs, SCORING_PINS)
    sys.modules["capture_worker"] = load_capture(assets / "capture_worker.py")
    judge = load_capture(inputs / "judge.py")
    index = open_full_index(inputs / "sources.sqlite", INDEX_SHA256)
    anchors = judge.anchors_for(inputs / "acoustic-evidence.json")
    session = IncrementalCaptionSession(index, clock_ms=lambda: 0)
    native = {key: {**decoded_updates(source), "provenance": {"source_audio_sha256": source["source_audio_sha256"]}}
              for key, (source, _) in timed.items()}
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    grade = CommentaryScorer(inputs / "meaning-model").score_streaming
    result = {}
    for arm in ARMS:
        print(f"Scoring pinned meaning and scripture references for {arm}", flush=True)
        result[arm] = score_arm(arms[arm], panel, native, judge, index, session, anchors, grade)
        clean = result[arm]["groups"]["clean_all"]
        meanings, counts = clean["meaning_metrics"], clean["calls_and_events"]
        denominators = (counts["scored_passages"], counts["scored_DAR_negatives"], meanings["commentary_total"],
                        meanings["commentary_eligible"], clean["occurrences"]["quran"]["confirmed"],
                        clean["occurrences"]["hadith"]["confirmed"])
        if denominators != (419, 240, 1565, 794, 47, 3):
            raise ValueError(f"Frozen scoring denominators differ for {arm}")
    return result, {"model": MODEL_ID, "revision": MODEL_REVISION, "model_sha256": ARTIFACT_SHA256,
                    "inputs_sha256": SCORING_PINS, "torch": torch.__version__,
                    "transformers": transformers.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    panel = load_panel(args.inputs / "evaluator-index.jsonl")
    timed = load_timed(args.inputs / "timed-inputs.jsonl")
    if panel.keys() != timed.keys():
        raise ValueError("The reference and frozen input episode IDs differ")
    seed, arms, receipt_hashes = read_pair(args.captures, panel, timed)
    summary = {"seed": seed, "scope": "model_only", "capture_receipt_sha256": receipt_hashes}
    if args.assets:
        meaning, scorer = score_meaning(panel, arms, timed, args.inputs, args.assets)
        summary.update(reports=meaning, meaning_scorer=scorer)
    else:
        overlap = score_overlap(references(args.inputs / "evaluator-index.jsonl"), arms)
        summary.update(overlap=overlap)
        print(json.dumps({key: value for key, value in overlap.items() if key != "episodes"}), flush=True)
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
