"""Register and verify the recording-disjoint, labeled CPU corpus used by #152."""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256, file_digest
import json
import math
import os
from pathlib import Path
import re
import tempfile
import sys


REGISTRY = Path(__file__).with_name("registered-corpora.json")
PREVIOUS = "e8d650ce7f730f02d3db6e3601dd3c270c521d2f3a5f09137b2bc72188fcb907"
SEAL = "d10c027c12431b1f96dafee25429099d8f6eeb4adbfb9df3383cb442cc4c80b3"
ASSIGNMENTS = "d95ed8a8a9979829f74e3e07709e196c681fc3c070669f0030b20062054a4c59"
NANO = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
SOURCES = ("dar", "sat", "ali_jumaa")
SPLITS = ("training", "validation")
FILES = ("groups.json", "lineage.json", "prior-windows.json", "cpu-runs.json",
         *(f"{split}-{kind}.jsonl" for split in SPLITS for kind in ("decodes", "evaluator")))
RESERVED_SAT = {1, 10, 11, 19, 23, 33, 35, 36, 46}
TEACHER_V2_COVERAGE = "teacher-v2"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked_hash(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


def rows_by_id(path, key):
    rows = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        ident = row[key]
        if not isinstance(ident, str) or not ident or ident in rows:
            raise ValueError(f"Invalid or repeated ID in {path.name}")
        rows[ident] = row
    return rows


def load_registration(receipt_sha256):
    if not receipt_sha256 or receipt_sha256 == PREVIOUS:
        raise ValueError("Complete and register the expanded #154 CPU corpus before starting a fit")
    overlay = os.environ.get("BUILDGOOD_QWEN_TRAINING_REGISTRY")
    raw = (Path(overlay) if overlay else REGISTRY).read_bytes()
    if overlay and sha256(raw).hexdigest() != os.environ.get("BUILDGOOD_QWEN_TRAINING_REGISTRY_SHA256"):
        raise ValueError("Private training registry differs from its frozen digest")
    entry = json.loads(raw).get(checked_hash(receipt_sha256))
    if not entry:
        raise ValueError("A new fit requires an expanded #154 corpus registered by its verified content")
    return entry


# Freeze production eligibility here before selecting an optimizer run. Values are
# (new source hours, distinct recording families). The registrar checks interval
# overlap and role leakage before collecting these counts.
MINIMUM_COVERAGE = {
    "training": {"sat": (6, 10), "ali_jumaa": (18, 20), "dar": (4, 6)},
    "validation": {"sat": (1, 3), "ali_jumaa": (3, 4), "dar": (1, 2)},
    "teacher": {"sat": (0.8, 5), "ali_jumaa": (1.8, 10), "dar": (0.4, 3)},
}
MINIMUM_TOTAL_HOURS = {"training": 30, "validation": 5}
MINIMUM_EPISODES = {"training": 600, "validation": 100, "teacher": 300}


def fully_labeled(reference):
    """A verified target must cover each source word to count its whole window."""
    length = len(reference["arabic"].split())
    covered = 0
    targets = reference.get("commentary", []) + reference.get("quotes", [])
    for start, end in sorted((t["start"], t["end"]) for t in targets
                             if t.get("known", True) and t.get("mode") != "uncertain"):
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= length or start > covered:
            return False
        covered = max(covered, end)
    return length > 0 and covered == length


def production_coverage(rows):
    """Count disjoint accepted source windows once, independent of optimizer batches."""
    by_source = {}
    for row in rows:
        if not row["is_new"] or not row["fully_labeled"] or row.get("reward_ranking_only", False):
            continue
        counts = by_source.setdefault(row["source"], {"new_episodes": 0, "new_labeled_ms": 0, "new_families": set()})
        counts["new_episodes"] += 1
        counts["new_labeled_ms"] += row["end_ms"] - row["start_ms"]
        counts["new_families"].add(row["family_id"])
    for counts in by_source.values():
        counts["new_families"] = len(counts["new_families"])
    return by_source


def native_fit_ids(training):
    return {row["episode_id"] for row in training if row["fully_labeled"] and not row["reward_ranking_only"]}


def scale_shortfalls(coverage, role, *, sft_train=None, coverage_policy=None):
    missing = []
    counted = [coverage[source] for source in MINIMUM_COVERAGE[role] if source in coverage]
    episodes = sum(row["new_episodes"] for row in counted)
    if role in MINIMUM_TOTAL_HOURS:
        total_ms = sum(row["new_labeled_ms"] for row in counted)
        minimum = MINIMUM_TOTAL_HOURS[role]
        if total_ms < minimum * 3_600_000:
            missing.append(f"{role}: {total_ms / 3_600_000:.3f}/{minimum} total new hours")
    if episodes < MINIMUM_EPISODES[role]:
        missing.append(f"{role}: {episodes}/{MINIMUM_EPISODES[role]} distinct new episodes")
    for source, (minimum_hours, minimum_families) in MINIMUM_COVERAGE[role].items():
        if coverage_policy == TEACHER_V2_COVERAGE and source == "sat" and role in ("training", "teacher"):
            continue
        row = coverage.get(source, {})
        ms = row.get("new_labeled_ms", 0)
        # Legacy aggregate records have an exact new-family count only when all
        # registered windows are new. Re-register a mixed packet for exact counts.
        families = row.get("new_families")
        if families is None:
            families = row.get("families", 0) if row.get("episodes") == row.get("new_episodes") else 0
        required_ms = round(minimum_hours * 3_600_000)
        if sft_train is not None:
            # Exact integer ceiling for 60% of this source's accepted training time.
            total = sft_train.get(source, {}).get("new_labeled_ms", 0)
            required_ms = max(required_ms, (3 * total + 4) // 5)
        if ms < required_ms:
            missing.append(f"{role}/{source}: {ms / 3_600_000:.3f}/{required_ms / 3_600_000:g} new hours")
        if families < minimum_families:
            missing.append(f"{role}/{source}: {families}/{minimum_families} new recording families")
    return missing


def require_coverage_policy(registration, coverage_policy, method):
    if (coverage_policy not in (None, TEACHER_V2_COVERAGE)
            or registration.get("coverage_policy") != coverage_policy):
        raise ValueError("Registered corpus coverage policy differs from the requested release")
    if coverage_policy == TEACHER_V2_COVERAGE and method not in ("sft", "grpo"):
        raise ValueError("Teacher v2 coverage is available for SFT and its GRPO continuation")


def require_fit_scale(registration, method, *, coverage_policy=None):
    require_coverage_policy(registration, coverage_policy, method)
    missing = []
    by_source = registration.get("production_by_source")
    if by_source is None:
        # Old registers describe gross accepted windows. They can give upper bounds
        # on deficits but cannot prove a full window of independent labels.
        by_source = registration["by_source"]
        missing.append("re-register the original evidence for full-window coverage")
    for split in SPLITS:
        missing.extend(scale_shortfalls(by_source[split], split, coverage_policy=coverage_policy))
    if method != "grpo" or coverage_policy == TEACHER_V2_COVERAGE:
        teacher = {"grpo": "sft", "dpo-sft": "dpo"}.get(method, method)
        train = by_source["training"] if teacher == "sft" else None
        if coverage_policy == TEACHER_V2_COVERAGE and not registration.get("teacher_sha256", {}).get("sft"):
            missing.append("register the v2 SFT teacher")
        missing.extend(scale_shortfalls(registration.get("teacher_by_source", {}).get(teacher, {}),
                                        "teacher", sft_train=train, coverage_policy=coverage_policy))
    if missing:
        raise ValueError("Expanded corpus is below the #154 production fit minimum. " + "; ".join(missing))


def row_keys(row):
    return {row["family_id"], row["recording_id"], *row["aliases"]}


def baseline_windows(previous_dir):
    if digest(previous_dir / "receipt.json") != PREVIOUS:
        raise ValueError("Expected the frozen pre-expansion Nano packet")
    old = read(previous_dir / "receipt.json")["files"]
    windows = []
    for split in SPLITS:
        path = previous_dir / f"{split}-evaluator.jsonl"
        if digest(path) != old[path.name]:
            raise ValueError("Previous evaluator changed")
        for row in rows_by_id(path, "id").values():
            p = row["provenance"]
            windows.append({"episode_id": row["id"], "source": "dar", "split": split, "family_id": p["family_id"],
                            "recording_id": p["recording_id"], "audio_sha256": p["source_audio_sha256"],
                            "start_ms": p["source_start_ms"], "end_ms": p["source_end_ms"]})
    return windows


def check_assignments(lineage, seal_path, assignment_path):
    if digest(seal_path) != SEAL or digest(assignment_path) != ASSIGNMENTS:
        raise ValueError("Use the pinned private exclusion and recording assignment receipts")
    sealed = read(seal_path)
    blocked = set(sealed["future_training_exclusions"]) | {r["original_audio_sha256"] for r in sealed["families"]}
    known = defaultdict(set)
    assignments = read(assignment_path)
    for row in assignments["families"]:
        for key in [row["family_id"], *row["original_ids"], *row["asset_ids"]]:
            known[key].add(row["split"])
    for row in assignments["assets"]:
        for key in (row["id"], row["root_id"], row["sha256"]):
            if key:
                known[key].add(row["split"])
    sat_seed = read(Path(__file__).with_name("real-split.json"))["split"]
    sat_roles = {row["recording"]: role for split, role in (("train", "training"), ("test", "validation"))
                 for row in sat_seed[split]}
    originals = {}
    for group in lineage:
        source = group["source"]
        if source in ("sat", "ali_jumaa"):
            publisher = group["sermon_number" if source == "sat" else "publisher_family"]
            key = (source, publisher)
            role = (group["family_id"], group["split"])
            if originals.setdefault(key, role) != role:
                raise ValueError("A publisher's original recording spans multiple local families or roles")
        keys = row_keys(group) | {group["audio_sha256"]}
        if keys & blocked or any(key in known and known[key] != {group["split"]} for key in keys):
            raise ValueError("Recording, alias or audio conflicts with an existing reserved role")
        if group["source"] == "ali_jumaa":
            publisher = group["publisher_family"]
            # The publisher's 7ekam19 numbered release spans roles. Preserve previously opened families.
            if (publisher == "7ekam19" or group["publisher_role"] != group["split"]
                    or (publisher in ("ghaya23", "ghaya24") and group["split"] != "training")
                    or (publisher in ("7ekam1", "7ekam2", "7ekam3", "7ekam4", "7ekam5") and group["split"] != "validation")):
                raise ValueError("Ali-Jumaa release overlap or historical family role conflict")
        if source == "sat":
            sermon = group.get("sermon_number")
            if type(sermon) is not int or sermon <= 0 or sermon in RESERVED_SAT:
                raise ValueError("Invalid or reserved SAT sermon")
            if sat_roles.get(sermon, group["split"]) != group["split"]:
                raise ValueError("SAT sermon conflicts with its historical caption split")


def time_stamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Use timezone-qualified preparation timestamps")
    return stamp


def new_window(row, old):
    for past in old:
        if row["episode_id"] == past["episode_id"]:
            return False
        same_audio = row["audio_sha256"] == past["audio_sha256"]
        same_record = past["recording_id"] in row_keys(row)
        if (same_audio or same_record) and row["start_ms"] < past["end_ms"] and past["start_ms"] < row["end_ms"]:
            return False
    return True


def inspect_packet(packet_dir, expected):
    if digest(packet_dir / "receipt.json") != checked_hash(expected):
        raise ValueError("Expanded packet receipt changed")
    receipt = read(packet_dir / "receipt.json")
    if (receipt["schema"] != "besmella-corpus-154-v1" or receipt["nano_revision"] != NANO
            or receipt["previous_sha256"] != PREVIOUS or set(receipt["files"]) != set(FILES)):
        raise ValueError("Missing registered corpus components or wrong Nano version")
    for name in FILES:
        if digest(packet_dir / name) != receipt["files"][name]:
            raise ValueError(f"Expanded corpus digest mismatch for {name}")
    frozen_at = time_stamp(receipt["split_frozen_at"])
    families, aliases, audio_roles, ranking_roles = {}, {}, {}, {}
    for row in read(packet_dir / "lineage.json"):
        source, family, split, audio = row["source"], row["family_id"], row["split"], checked_hash(row["audio_sha256"])
        if (source not in SOURCES or split not in SPLITS or not family or not row["recording_id"]
                or not isinstance(row["aliases"], list) or not all(isinstance(k, str) and k for k in row_keys(row))):
            raise ValueError("An assigned original and its known aliases are required")
        ranking = row.get("reward_ranking_only", False)
        if type(ranking) is not bool or (ranking and split != "training") or ranking_roles.setdefault(family, ranking) != ranking:
            raise ValueError("A reward-ranking family must have a single frozen role on the training side")
        checked_hash(row["lineage_evidence_sha256"])
        for key in row_keys(row):
            if key in aliases and aliases[key] != (source, family, split):
                raise ValueError("Alias or family assigned to multiple original groups or splits")
            aliases[key] = source, family, split
        if audio in audio_roles and audio_roles[audio] != (source, family, split):
            raise ValueError("Original audio reused across incompatible groups")
        audio_roles[audio] = source, family, split
        key = (source, family, row["recording_id"])
        if key in families:
            raise ValueError("Duplicate original in lineage")
        families[key] = row
    runs = {}
    for run in read(packet_dir / "cpu-runs.json"):
        cost, seconds = float(run["cost_usd"]), float(run["cpu_seconds"])
        if (run["provider"] not in ("baseten", "daytona") or not run["run_id"] or run["run_id"] in runs
                or run["nano_revision"] != NANO or run["status"] != "completed"
                or not math.isfinite(cost) or cost < 0 or not math.isfinite(seconds) or seconds <= 0
                or time_stamp(run["started_at"]) < frozen_at):
            raise ValueError("Expected completed, metered CPU decoding after split assignment")
        checked_hash(run["usage_receipt_sha256"])
        checked_hash(run["decode_receipt_sha256"])
        runs[run["run_id"]] = run
    old = read(packet_dir / "prior-windows.json")
    for group in families.values():
        for prior in old:
            if (row_keys(group) & {prior["recording_id"], prior["family_id"]}
                    or group["audio_sha256"] == prior["audio_sha256"]) and group["split"] != prior["split"]:
                raise ValueError("An original from the pre-expansion corpus changed roles")
    rosters = read(packet_dir / "groups.json")
    if set(rosters) != set(SPLITS):
        raise ValueError("Expected independent training and validation rosters")
    seen = set()
    windows = defaultdict(list)
    summary = {}
    for split in SPLITS:
        decoded = rows_by_id(packet_dir / f"{split}-decodes.jsonl", "episode_id")
        references = rows_by_id(packet_dir / f"{split}-evaluator.jsonl", "id")
        ids = [r["episode_id"] for r in rosters[split]]
        if set(ids) != decoded.keys() or set(ids) != references.keys() or len(set(ids)) != len(ids) or seen & set(ids):
            raise ValueError("Each accepted episode needs one reference and decode in exactly one split")
        seen.update(ids)
        summary[split] = {}
        for row in rosters[split]:
            ident = row["episode_id"]
            source, family, rec = row["source"], row["family_id"], row["recording_id"]
            group = families[(source, family, rec)]
            if group["split"] != split or group["audio_sha256"] != row["audio_sha256"]:
                raise ValueError("Episode does not match its assigned original")
            row["aliases"] = group["aliases"]
            start, end = row["start_ms"], row["end_ms"]
            if type(start) is not int or type(end) is not int or start < 0 or end <= start:
                raise ValueError("Invalid original audio window")
            window_keys = [("audio", row["audio_sha256"]), *(("recording", source, alias) for alias in {rec, *row["aliases"]})]
            if any(start < b and a < end for key in window_keys for a, b in windows[key]):
                raise ValueError("Overlapping accepted windows would double-count labeled audio")
            for key in window_keys:
                windows[key].append((start, end))
            ref, dec = references[ident], decoded[ident]
            prov = ref["provenance"]
            if (ref["source"] != source or ref["split"] != split or not ref.get("arabic")
                    or not (ref.get("commentary") or ref.get("quotes"))
                    or (prov["family_id"], prov["recording_id"], prov["source_audio_sha256"],
                        prov["source_start_ms"], prov["source_end_ms"]) != (family, rec, row["audio_sha256"], start, end)
                    or dec["revision"] != NANO or dec["source_audio_sha256"] != row["audio_sha256"]
                    or (dec["blocks"][0]["start_ms"], dec["blocks"][-1]["end_ms"]) != (start, end)):
                raise ValueError("Decode, labels and original window disagree")
            if row["reference_kind"] not in ("publisher_checked", "human_checked", "independent_source_review"):
                raise ValueError("Validation and training targets need independent evidence")
            checked_hash(row["reference_evidence_sha256"])
            row["is_new"] = new_window(row, old)
            row["fully_labeled"] = fully_labeled(ref)
            row["reward_ranking_only"] = ranking_roles[family]
            if row["is_new"]:
                run = runs[row["cpu_run_id"]]
                raw = json.dumps(dec, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
                if run["output_sha256"].get(ident) != sha256(raw).hexdigest():
                    raise ValueError("New decode is missing from the CPU run output receipt")
            data = summary[split].setdefault(source, {"episodes": 0, "new_episodes": 0, "labeled_ms": 0,
                                                       "new_labeled_ms": 0, "families": set()})
            data["episodes"] += 1
            data["labeled_ms"] += end - start
            data["families"].add(family)
            if row["is_new"]:
                data["new_episodes"] += 1
                data["new_labeled_ms"] += end - start
        if not any(v["new_labeled_ms"] > 0 for v in summary[split].values()):
            raise ValueError(f"No independently labeled, newly decoded audio in {split}")
        for counts in summary[split].values():
            counts["families"] = len(counts["families"])
    return rosters, summary


def verify_expanded_packet(packet_dir, receipt_sha256):
    entry = load_registration(receipt_sha256)
    rosters, summary = inspect_packet(Path(packet_dir), receipt_sha256)
    if "production_by_source" in entry:
        actual = {split: production_coverage(rows) for split, rows in rosters.items()}
        if actual != entry["production_by_source"] or entry["native_train_rows"] != len(native_fit_ids(rosters["training"])):
            raise ValueError("Production coverage disagrees with the registered source windows")
    if entry["by_source"] != summary:
        raise ValueError("Counts or labeled coverage disagree with the committed registration")
    return rosters


def write_immutable(path, data):
    raw = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Already frozen with different bytes: {path.name}")
        return
    with path.open("xb") as stream:
        stream.write(raw)


def validate_evidence(packet, rosters, directory):
    runs = read(packet / "cpu-runs.json")
    for sha in evidence_hashes(packet, rosters):
        path = directory / checked_hash(sha)
        if not path.is_file() or not path.stat().st_size or digest(path) != sha:
            raise ValueError("Missing or changed content-addressed source, label or CPU usage evidence")
    for run in runs:
        original = read(directory / run["decode_receipt_sha256"])
        if any(original[key] != run[key] for key in ("run_id", "provider", "started_at", "nano_revision", "output_sha256")):
            raise ValueError("CPU shard identity or decoded output hashes differ from the original job receipt")
        if not (math.isfinite(original["elapsed_seconds"]) and original["elapsed_seconds"] > 0
                and original["decoded_audio_seconds"] > 0):
            raise ValueError("Expected actual decode duration in the CPU shard receipt")
        checked_hash(original["manifest_sha256"])


def verify_native_inputs(packet, groups):
    # Exercise the actual native environment input contract before a paid function starts.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.streaming_inputs import load_streaming_sections
    from training.streaming_reward import project_references
    sections = load_streaming_sections(packet, "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7", expanded=True)
    for split, section in (("training", "train"), ("validation", "test")):
        addressable = set()
        for example in sections[section]:
            episode = json.loads(example["record"])
            addressable.add(episode["id"])
            if len(episode["word_updates"]) * 4 > 256:
                raise ValueError("A window exceeds the native streaming turn limit; slice again before freezing")
            targets = project_references(episode, episode["word_updates"][-1]["words"])
            for target in targets["commentary"] + [q for q in targets["quotes"] if q["kind"] == "hadith_by_meaning"]:
                if target.get("known", True) and (not isinstance(target.get("reference"), str) or not target["reference"].strip()):
                    raise ValueError("A known commentary or by-meaning target requires independent reference English")
            for q in targets["quotes"]:
                if q["kind"] not in ("quran", "hadith", "hadith_by_meaning"):
                    raise ValueError("Unsupported scripture target type")
                if q["kind"] != "hadith_by_meaning" and q.get("known", True) and q.get("mode", "verified") == "verified":
                    if not (q.get("source_index_sha256") == episode["source_index_sha256"] and q.get("source_id")
                            and q.get("edition") and q.get("english") and q.get("arabic")):
                        raise ValueError("A verified quote requires its independently pinned source and publisher text")
            if not any(t.get("known", True) and t.get("mode") != "uncertain"
                       for role in ("commentary", "quotes") for t in targets[role]):
                raise ValueError("An accepted episode needs an independently verified scoring target")
        if addressable != {row["episode_id"] for row in groups[split]}:
            raise ValueError("Native loader did not expose the full registered episode roster")


def evidence_hashes(packet, rosters):
    runs = read(packet / "cpu-runs.json")
    hashes = {r[field] for r in runs for field in ("usage_receipt_sha256", "decode_receipt_sha256")}
    hashes.update(r["lineage_evidence_sha256"] for r in read(packet / "lineage.json"))
    hashes.update(row["reference_evidence_sha256"] for group in rosters.values() for row in group)
    return hashes


def complete_registration(packet, key, entry, groups, evidence, teachers):
    from durable_r2_batch import complete

    if evidence is None:
        raise ValueError("Durable registration requires the original registrar evidence directory")
    validate_evidence(packet, groups, evidence)
    files = {f"packet/{name}": packet / name for name in ("receipt.json", *FILES)}
    files.update((f"evidence/{checked_hash(h)}", evidence / h) for h in evidence_hashes(packet, groups))
    for method, path in teachers.items():
        if digest(path) != entry["teacher_sha256"].get(method):
            raise ValueError("Teaching packet digest differs from the original registered view")
        files[f"teacher/{method}.json"] = path
    if set(teachers) != set(entry.get("teacher_sha256", {})):
        raise ValueError("Durable registration requires all bound teaching views")
    with tempfile.TemporaryDirectory(prefix="buildgood-registry-") as directory:
        registry = Path(directory) / "registry.json"
        write_immutable(registry, {key: entry})
        files["registry.json"] = registry
        return complete("registration", files, {"corpus_sha256": key},
                        read(packet / "receipt.json")["split_frozen_at"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("freeze")
    register = commands.add_parser("register")
    check = commands.add_parser("verify")
    for command in (freeze, register, check):
        command.add_argument("packet", type=Path)
    freeze.add_argument("--previous", type=Path, required=True)
    freeze.add_argument("--split-frozen-at", required=True)
    for name in ("previous", "seal", "assignments", "evidence"):
        register.add_argument("--" + name, type=Path, required=True)
    register.add_argument("--registry", type=Path, help="Write a separate private registry file")
    check.add_argument("--evidence", type=Path)
    for action in (register, check):
        action.add_argument("--publish-r2", action="store_true",
                            help="Acknowledge a verified corpus only after independent R2 readback")
        for name in ("sft", "dpo"):
            action.add_argument("--" + name, type=Path)
    status = commands.add_parser("fit-status", help="Check production fit eligibility without contacting a provider")
    status.add_argument("corpus_sha256")
    status.add_argument("--method", choices=("grpo", "sft", "dpo", "dpo-sft"), default="grpo")
    for command in (register, status):
        command.add_argument("--coverage-policy", choices=(TEACHER_V2_COVERAGE,))
    args = parser.parse_args()
    if args.action == "fit-status":
        try:
            require_fit_scale(load_registration(args.corpus_sha256), args.method,
                              coverage_policy=args.coverage_policy)
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
        print(f"Eligible for a new {args.method} fit: {args.corpus_sha256}")
        return
    if args.action == "freeze":
        time_stamp(args.split_frozen_at)
        write_immutable(args.packet / "prior-windows.json", baseline_windows(args.previous))
        write_immutable(args.packet / "receipt.json", {
            "schema": "besmella-corpus-154-v1", "previous_sha256": PREVIOUS, "nano_revision": NANO,
            "split_frozen_at": args.split_frozen_at, "files": {f: digest(args.packet / f) for f in FILES},
        })
        print(digest(args.packet / "receipt.json"))
        return
    key = digest(args.packet / "receipt.json")
    if args.action == "verify":
        groups = verify_expanded_packet(args.packet, key)
        entry = load_registration(key)
        result = dict(entry)
        if args.publish_r2:
            verify_native_inputs(args.packet, groups)
            teachers = {m: getattr(args, m) for m in ("sft", "dpo") if getattr(args, m)}
            result["durable"] = complete_registration(args.packet, key, entry, groups, args.evidence, teachers)
        print(json.dumps(result, indent=2))
        return
    registry = args.registry if args.registry is not None else REGISTRY
    if args.coverage_policy == TEACHER_V2_COVERAGE and (registry.resolve() == REGISTRY.resolve() or args.dpo):
        raise ValueError("Teacher v2 registration requires a separate private --registry and supports --sft")
    if args.coverage_policy == TEACHER_V2_COVERAGE and args.publish_r2:
        raise ValueError("Register teacher v2 locally and back up the frozen Modal teacher in parallel")
    old = baseline_windows(args.previous)
    if sorted(old, key=lambda r:r["episode_id"]) != sorted(read(args.packet/"prior-windows.json"), key=lambda r:r["episode_id"]):
        raise ValueError("Prior-window inventory differs from the pinned original")
    check_assignments(read(args.packet / "lineage.json"), args.seal, args.assignments)
    groups, summary = inspect_packet(args.packet, key)
    validate_evidence(args.packet, groups, args.evidence)
    verify_native_inputs(args.packet, groups)
    entries = read(registry) if registry.exists() else {}
    existing = entries.get(key, {})
    if existing:
        require_coverage_policy(existing, args.coverage_policy, "sft")
    teachers = dict(existing.get("teacher_sha256", {}))
    teacher_coverage = dict(existing.get("teacher_by_source", {}))
    for method in ("sft", "dpo"):
        path = getattr(args, method)
        if path:
            sha = digest(path)
            if method in teachers and teachers[method] != sha:
                raise ValueError("This registration already binds a different teacher for that method")
            from modal_supervised_data import validate_teacher
            counts = validate_teacher(method, path, groups, key, coverage_policy=args.coverage_policy)
            teachers[method] = sha
            teacher_coverage[method] = counts["by_source"]
    production = {split: production_coverage(rows) for split, rows in groups.items()}
    entries[key] = {"by_source": summary, "production_by_source": production,
                    "native_train_rows": len(native_fit_ids(groups["training"])),
                    "teacher_sha256": teachers, "teacher_by_source": teacher_coverage,
                    "seal_sha256": SEAL, "assignments_sha256": ASSIGNMENTS}
    if args.coverage_policy == TEACHER_V2_COVERAGE:
        entries[key]["coverage_policy"] = args.coverage_policy
        if args.sft:
            require_fit_scale(entries[key], "sft", coverage_policy=args.coverage_policy)
    acknowledgment = None
    if args.publish_r2:
        paths = {m: getattr(args, m) for m in ("sft", "dpo") if getattr(args, m)}
        acknowledgment = complete_registration(args.packet, key, entries[key], groups, args.evidence, paths)
    with tempfile.NamedTemporaryFile(mode="w", dir=registry.parent, delete=False) as out:
        json.dump(entries, out, sort_keys=True, indent=2)
        out.write("\n")
    os.replace(out.name, registry)
    result = {"corpus_sha256": key, **entries[key]}
    if acknowledgment is not None:
        result["durable"] = acknowledgment
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
