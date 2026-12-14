"""Run one live vLLM arm or regrade the archived listener events using frozen DeBERTa."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys

from commentary_scorer import ARTIFACT_SHA256, CONTRACT_SHA256, MODEL_ID, MODEL_REVISION, CommentaryScorer
from meaning import aligned, grade_commentary, has_final_commentary


DIRECTORY = Path(__file__).resolve().parent
DEMO_COMMIT = "9152115e20ebf0b023696d040fabff1260a7d051"
SEEDS = (20261208, 20261209, 20261210)
ARMS = {"caption-stock": "stock", "caption-adapter": "trained"}
MAX_JOBS = 48


def read_hashes(directory):
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file():
        return {}
    hashes = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split(maxsplit=1)
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or name in hashes:
            raise ValueError("Invalid evaluation SHA256SUMS")
        hashes[name] = digest
    return hashes


def read_rows(path, expected_digest=None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"Evaluation input digest differs for {path.name}")
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        episode = row["episode_id"]
        if not isinstance(episode, str) or not episode or episode in rows:
            raise ValueError(f"Invalid or duplicate episode ID in {path.name}")
        rows[episode] = row
    if len(rows) != 423:
        raise ValueError(f"Expected 423 frozen passages in {path.name}, got {len(rows)}")
    return rows, digest


def read_reference(path, expected_digest):
    rows, digest = read_rows(path, expected_digest)
    coverage_ids = set()
    clean = meanings = eligible = 0
    for episode, ref in rows.items():
        if ref["replay_view_only"]:
            continue
        clean += 1
        targets = ref["commentary_targets"]
        meanings += len(targets)
        eligible += sum(aligned(target) for target in targets)
        if ref["independent_complete_reference"] and not ref["has_quote_targets"] and targets:
            coverage_ids.add(episode)
    if (clean, meanings, eligible, len(coverage_ids)) != (419, 1565, 794, 375):
        raise ValueError("Reference inventory differs from the frozen panel")
    return rows, coverage_ids, digest


def load_scorer(model_dir):
    import torch
    import transformers

    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, token=False,
            allow_patterns=list(ARTIFACT_SHA256),
        )
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    grader = CommentaryScorer(model_dir)
    return grader.score_streaming, {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "model_safetensors_sha256": ARTIFACT_SHA256["model.safetensors"],
        "contract_sha256": CONTRACT_SHA256,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": "cpu",
    }


def score_panel(events, panel, coverage_ids, grade):
    if events.keys() != panel.keys():
        raise ValueError("Events and reference inventory must contain the same passage IDs")
    details = {}
    total = Counter()
    with_text = 0
    for episode, ref in panel.items():
        if ref["replay_view_only"]:
            details[episode] = {"commentary": None, "coverage": None}
            continue
        captions = events[episode]
        counts = grade_commentary(ref["commentary_targets"], captions, grade)
        coverage = has_final_commentary(captions) if episode in coverage_ids else None
        total.update(counts)
        with_text += bool(coverage)
        details[episode] = {"commentary": dict(counts), "coverage": coverage}
    return {
        "faithful_meanings": {
            "numerator": total["faithful"], "denominator": total["eligible"],
            "percent": 100 * total["faithful"] / total["eligible"],
            "declared_total": total["total"], "reference_unknown": total["reference_unknown"],
        },
        "coverage": {
            "numerator": with_text, "denominator": len(coverage_ids),
            "percent": 100 * with_text / len(coverage_ids),
        },
        "commentary_counts": dict(total),
        "passages": dict(sorted(details.items())),
    }


def make_result(model, seed, mode, run_info, events, panel, coverage_ids, annotation_digest, grade, scorer):
    print(f"Grading {mode} captions for {model}, seed {seed}", file=sys.stderr, flush=True)
    return {
        "mode": mode, "model": model, "seed": seed, "passage_count": len(panel),
        "harness": "plain", "transcript": "nano-gpu-fluent", "demo_commit": DEMO_COMMIT,
        "meaning_scorer": scorer, "evaluator_index_sha256": annotation_digest, **run_info,
        **score_panel(events, panel, coverage_ids, grade),
    }


def average_runs(results):
    averages = {}
    for alias in ARMS:
        runs = [run for run in results if run["model"] == alias]
        averages[alias] = {
            metric: {
                "mean_numerator": mean(run[metric]["numerator"] for run in runs),
                "denominator": runs[0][metric]["denominator"],
                "mean_percent": mean(run[metric]["percent"] for run in runs),
            }
            for metric in ("faithful_meanings", "coverage")
        }
    return averages


def evaluate(args):
    hashes = read_hashes(args.inputs)
    annotation = "evaluator-index.jsonl"
    panel, coverage_ids, annotation_digest = read_reference(args.inputs / annotation, hashes.get(annotation))
    grade, scorer = load_scorer(args.model_dir)
    if args.regrade or args.regrade_all:
        selections = [(model, seed) for seed in SEEDS for model in ARMS] if args.regrade_all else [(args.model, args.seed)]
        results = []
        for model, seed in selections:
            archive = f"archives/{seed}/{ARMS[model]}.jsonl"
            rows, digest = read_rows(args.inputs / archive, hashes.get(archive))
            events = {episode: row["events"] for episode, row in rows.items()}
            results.append(make_result(model, seed, "archive", {"archive_sha256": digest}, events,
                                       panel, coverage_ids, annotation_digest, grade, scorer))
        return {"runs": results, "means_by_alias": average_runs(results)} if args.regrade_all else results[0]

    from live import generate

    frozen_input = "timed-inputs.jsonl"
    timed, digest = read_rows(args.timed_inputs or args.inputs / frozen_input, hashes.get(frozen_input))
    if timed.keys() != panel.keys():
        raise ValueError("Timed ASR and references must contain the same passage IDs")
    index = args.source_index or args.inputs / "sources.sqlite"
    events, run_info = generate(timed, index, args.server_url, args.model, args.seed, args.jobs)
    run_info["timed_inputs_sha256"] = digest
    return make_result(args.model, args.seed, "live", run_info, events, panel, coverage_ids,
                       annotation_digest, grade, scorer)


def without_passages(result):
    if "runs" in result:
        return {**result, "runs": [without_passages(run) for run in result["runs"]]}
    return {key: value for key, value in result.items() if key not in {"passages", "commentary_counts"}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--regrade", action="store_true", help="Use the archived events for the chosen alias and seed")
    mode.add_argument("--regrade-all", action="store_true", help="Regrade both archives for each of the three frozen seeds")
    cli.add_argument("--model", help="vLLM model alias (archive: caption-stock or caption-adapter)")
    cli.add_argument("--seed", type=int, help="Greedy request seed (archive: 20261208, 20261209, or 20261210)")
    cli.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000"))
    cli.add_argument("--inputs", type=Path, default=os.environ.get("NAQL_EVAL_INPUTS", DIRECTORY / "data"))
    cli.add_argument("--source-index", type=Path, default=os.environ.get("NAQL_SOURCE_INDEX"),
                     help="Live scripture SQLite index or guarded public source directory")
    cli.add_argument("--timed-inputs", type=Path, help="Materialized timed ASR rounds for live replay")
    cli.add_argument("--model-dir", type=Path, help="Local frozen DeBERTa snapshot instead of anonymous download")
    cli.add_argument("--jobs", type=int, default=MAX_JOBS, help="Concurrent live passages (default: %(default)s)")
    cli.add_argument("--output", type=Path, help="Also write the score JSON to a new file")
    args = cli.parse_args()
    if args.regrade_all and (args.model is not None or args.seed is not None):
        cli.error("--regrade-all selects both model aliases and all three seeds")
    if not args.regrade_all and (not args.model or not args.model.strip() or args.seed is None):
        cli.error("Select --model and --seed or use --regrade-all")
    if args.regrade and (args.model not in ARMS or args.seed not in SEEDS):
        cli.error("Choose caption-stock or caption-adapter and one of the three frozen seeds")
    if not 1 <= args.jobs <= MAX_JOBS:
        cli.error(f"--jobs must be between 1 and {MAX_JOBS}")
    if args.output is not None and (args.output.exists() or not args.output.parent.is_dir()):
        cli.error("--output must be a new file in an existing directory")
    try:
        result = evaluate(args)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as target:
                json.dump(result, target, allow_nan=False, indent=2)
                target.write("\n")
        print(json.dumps(without_passages(result), allow_nan=False, indent=2))
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
