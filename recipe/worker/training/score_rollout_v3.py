"""Score an offline caption capture with independent English meaning judgments."""

import argparse
import json
from pathlib import Path

from reward import contains_text
from reward_v3 import BY_MEANING_LABEL, score_reward


MODEL_TEXT_KINDS = {"commentary", "hadith_by_meaning"}
VERDICTS = {"faithful", "partial", "omitted", "changed"}


def collect_judgments(episode, capture, score_pairs):
    """Collect source-aligned candidate text without passing source captions to the judge."""
    model_text = [
        row for row in capture["records"]
        if row.get("kind") in MODEL_TEXT_KINDS and row.get("status") == "translated"
        and isinstance(row.get("english"), str) and row["english"].strip()
        and type(row.get("start")) is int and type(row.get("end")) is int
        and 0 <= row["start"] < row["end"]
    ]
    targets = [
        ("commentary", row) for row in episode.get("commentary", [])
        if row.get("known", True)
    ] + [
        ("hadith_by_meaning", row) for row in episode.get("quotes", [])
        if row["kind"] == "hadith_by_meaning" and row.get("known", True)
        and row.get("mode") != "uncertain"
    ]
    judgments = {"commentary": {}, "hadith_by_meaning": {}, "additions": []}
    targets.sort(key=lambda item: item[1]["start"])
    pairs = []
    for kind, row in targets:
        reference = row.get("reference")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Each known meaning needs a frozen English reference")
        candidate = " ".join(
            item["english"] for item in model_text
            if item["kind"] == kind and item["start"] < row["end"] and row["start"] < item["end"]
            and (kind != "hadith_by_meaning" or item.get("label") == BY_MEANING_LABEL)
        )
        pairs.append((reference, candidate, row.get("reference_core")))
    if pairs:
        if score_pairs is None:
            raise ValueError("Known reference meanings require the configured commentary scorer")
        for (kind, row), verdict in zip(targets, score_pairs(pairs), strict=True):
            if verdict not in VERDICTS:
                raise ValueError("Commentary scorer returned an unsupported verdict")
            judgments[kind][row["id"]] = verdict

    for check in episode.get("addition_checks", []):
        if check.get("known", True) and any(
            row["start"] < check.get("end", float("inf"))
            and check.get("start", 0) < row["end"]
            and contains_text(row["english"], check["text"])
            for row in model_text
        ):
            addition = {"id": check["id"]}
            if "meaning_id" in check:
                addition["meaning_id"] = check["meaning_id"]
            judgments["additions"].append(addition)
    return judgments


def grade_rollout(episode, capture, score_pairs, *, displaced_quran=False):
    """Grade the emitted records using a non-Qwen training-side judge."""
    fixed = score_reward(episode, capture, {"displaced_quran": displaced_quran})
    if fixed["reason"] != "ordinary":
        return fixed
    judgments = collect_judgments(episode, capture, score_pairs)
    judgments["displaced_quran"] = displaced_quran
    return score_reward(episode, capture, judgments)


def main():
    from training.commentary_scorer import CommentaryScorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--scorer-dir", type=Path)
    args = parser.parse_args()
    episode = json.loads(args.episode.read_text(encoding="utf-8"))
    capture = json.loads(args.capture.read_text(encoding="utf-8"))
    def score_pairs(pairs):
        return CommentaryScorer(args.scorer_dir).score(pairs)

    judge = score_pairs if args.scorer_dir is not None else None
    print(json.dumps(grade_rollout(episode, capture, judge), indent=2))


if __name__ == "__main__":
    main()
