"""Build and load the private, training-only #208 mixture."""

from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from training.fit_mixture import CELLS, SOURCES, STRATA, window_id, verify_schedule
from training.production_grpo import digest
from training.stock_grpo import (
    CALIBRATION_POOL, INDEX, encoded, file_records, load_pool, pool_receipt, read_pinned, require_sha, role_ids,
)
from training.stock_runtime import segment_clock
from training.streaming_inputs import decoded_updates, numbered

REGISTRATION = "60c03b737243f98c7a6ab87a5997cf8124801ef038d2d3a90bf53a911e3903ad"
REGISTRATION_ARCHIVE = "2a929abd92190349ff553acced1379c6fa506f4c180d8c7f030796fac72b5232"
SOURCE_CHECK_ARCHIVE = "a458732a6fe390a82cfb6051a85334d4a3c237f4d037bb3538ae6e0056667f8e"
SOURCE_CHECK_MANIFEST = "67685254cab9fb9f860e1127a13ead4da8af262377447216ca57261b91ee36cc"
NATIVE_DECODE_HANDOFF = "0b20108df2d18772d6ccce70832b8f3c8b9f42875d35beb9a07d8d06a33862c3"
SOURCE_CHECK_COUNTS = {"sat": 754, "dar": 733, "ali_jumaa": 522}
POOL_FILES = {"training.jsonl", "sampler.jsonl", "audit.json", "blocked.json"}


def span(row):
    prov = row["provenance"]
    return prov["source_start_ms"], prov["source_end_ms"]


def identities(row):
    prov = row["provenance"]
    return {row["id"], prov["family_id"], prov["recording_id"], require_sha(prov["source_audio_sha256"]),
            *prov.get("aliases", ())}


def time_keys(row):
    """Ali Jumaa chunks have local clocks. DAR and SAT recuts share the original clock."""
    prov = row["provenance"]
    yield "original", prov["recording_id"]
    yield "audio", prov["source_audio_sha256"]
    if row["source"] in {"dar", "sat"}:
        yield "family_clock", prov["family_id"]


def timed_record(reference, decode):
    if decode is None:
        return None, "missing_decode"
    start, end = span(reference)
    try:
        blocks = decode["blocks"]
        if (decode["episode_id"] != reference["id"]
                or decode["source_audio_sha256"] != reference["provenance"]["source_audio_sha256"]
                or (blocks[0]["start_ms"], blocks[-1]["end_ms"]) != (start, end)):
            return None, "source_clock"
        timing = decoded_updates(decode)
        if not timing["word_updates"]:
            return None, "empty_decode"
        prompt = numbered(timing["word_updates"][0]["words"])
        counts = {u["block_sequence"]: len(u["words"]) for u in timing["word_updates"]}
        edge, available, words, segments = start, 0, 0, []
        for i, (block, (arrival, elapsed)) in enumerate(zip(blocks[:-1], timing["decode_schedule"][:-1], strict=True)):
            available = round(max(available, arrival) + elapsed, 6)
            words = counts.get(i, words)
            segments.append({"sequence": i, "start_ms": edge, "end_ms": block["end_ms"],
                             "word_end": words, "available_at_ms": available})
            edge = block["end_ms"]
        record = {**reference, **timing, "prompt": prompt, "sweep_segments": segments}
        if not record.get("arabic"):
            record["arabic"] = " ".join(timing["word_updates"][-1]["words"])
        segment_clock(record)
        return record, None
    except (IndexError, KeyError, TypeError, ValueError):
        return None, "source_clock"


def _unique(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated {key} in immutable corpus inputs")
    return result


def registered_commentary(path):
    if digest(path) != REGISTRATION_ARCHIVE:
        raise ValueError("Use the exact #154 production archive")
    with ZipFile(path) as archive:
        raw = archive.read("receipt.json")
        if sha256(raw).hexdigest() != REGISTRATION:
            raise ValueError("The native #154 registration receipt changed")
        receipt = json.loads(raw)

        def check(name):
            data = archive.read(name)
            if sha256(data).hexdigest() != receipt["files"][name]:
                raise ValueError(f"Changed #154 registration input {name}")
            return data

        groups = json.loads(check("groups.json"))
        lineage = json.loads(check("lineage.json"))
        decodes = _unique([json.loads(line) for line in check("training-decodes.jsonl").splitlines()], "episode_id")
        references = [json.loads(line) for line in check("training-evaluator.jsonl").splitlines()]
        ranking = set(json.loads(archive.read("ranking-reservations.json")))
        blocked = set(ranking)
        for row in lineage:
            if row["split"] != "training" or row.get("reward_ranking_only") or row["family_id"] in ranking:
                blocked.update((row["family_id"], row["recording_id"], row["audio_sha256"], *row["aliases"]))

    training_lineage = {(r["source"], r["family_id"], r["recording_id"], r["audio_sha256"]): r
                        for r in lineage if r["split"] == "training"}
    registered = _unique(groups["training"], "episode_id")
    if _unique(references, "id").keys() != registered.keys() or decodes.keys() != registered.keys():
        raise ValueError("Registered training rows and original Nano receipts disagree")
    candidates, outside = [], Counter()
    for reference in references:
        row = registered[reference["id"]]
        if not reference["commentary"]:
            outside[reference["source"]] += 1
            continue
        prov = reference["provenance"]
        key = (reference["source"], prov["family_id"], prov["recording_id"], prov["source_audio_sha256"])
        if (key != (row["source"], row["family_id"], row["recording_id"], row["audio_sha256"])
                or span(reference) != (row["start_ms"], row["end_ms"]) or reference["split"] != "training"):
            raise ValueError("Native evaluator row disagrees with its registered original window")
        original = training_lineage.get(key)
        if original is not None:
            prov["aliases"] = original["aliases"]
        record, reason = timed_record(reference, decodes.get(reference["id"]))
        candidates.append((reference, record, "commentary", reason if original is not None else "alias"))
    return candidates, blocked, outside


def stock_masks(path):
    experiment = {"pool_sha256": CALIBRATION_POOL}
    sections, controls = load_pool(path, experiment)
    files = pool_receipt(path, experiment)["files"]
    roster = read_pinned(path / "reservations.json", files["reservations.json"])
    blocked = set().union(*(role_ids(roster, name) for name in ("excluded", "validation_only", "native_validation")))
    for control in controls:
        record = control["record"]
        prov = record["provenance"]
        blocked.add(record["id"])
        blocked.update(prov[key] for key in ("family_id", "recording_id", "source_audio_sha256") if prov.get(key))
        blocked.update(prov.get("aliases", []))
    return blocked, sections["training"], files["reservations.json"]


def source_check_candidates(path, native_handoff, registration, previous):
    """Join the exact inventory and the original digest-addressed Nano evidence."""
    from training.source_check_evidence import original_evidence, recording_provenance

    if digest(path) != SOURCE_CHECK_ARCHIVE or digest(native_handoff) != NATIVE_DECODE_HANDOFF:
        raise ValueError("Use the authoritative #152 inventory and #154 native decode handoff")
    with ZipFile(path) as archive:
        manifest_bytes = archive.read("manifest.json")
        if sha256(manifest_bytes).hexdigest() != SOURCE_CHECK_MANIFEST:
            raise ValueError("Training-only source-check manifest differs")
        files = {}
        for name, pin in json.loads(manifest_bytes)["files"].items():
            raw = archive.read(name)
            if (len(raw), sha256(raw).hexdigest()) != (pin["bytes"], pin["sha256"]):
                raise ValueError("A source-check manifest member changed")
            files[name] = raw
    candidates = [json.loads(line) for line in files["source-check-raw.jsonl"].splitlines()]
    if Counter(row["source"] for row in candidates) != SOURCE_CHECK_COUNTS:
        raise ValueError("The source-check inventory has changed ownership or coverage")
    label_archives = json.loads(files["source-label-archives.json"])
    if {row["source_shard"] for row in candidates} != label_archives.keys():
        raise ValueError("Source-check rows must bind their complete source-shard roster")
    for row in candidates:
        label = label_archives[row["source_shard"]]
        require_sha(label["archive_sha256"])
        if (row["source"], label["split"], row["split"]) != (label["source"], "training", "training"):
            raise ValueError("Source-check membership must be assigned to the training split")
    exclusions = json.loads(files["training-queue-exclusions.json"])
    with ZipFile(registration) as archive:
        for name, pin in exclusions["other_exclusion_receipts"].items():
            if sha256(archive.read(name)).hexdigest() != require_sha(pin):
                raise ValueError("Source-check exclusion receipt differs from the #154 registration")
        lineage = json.loads(archive.read("lineage.json"))
    dar_lineage = {(row["family_id"], row["audio_sha256"]): row for row in lineage if row["source"] == "dar"}
    blocked = set(exclusions["ranking_families"]) | set(exclusions["validation_families"])
    aliases = json.loads(files["training-acoustic-aliases.json"])
    evidence = original_evidence(native_handoff, candidates)
    by_id = {record["id"]: record for record in previous}
    results = []
    for row in candidates:
        episode = row["episode_id"]
        source = row["source"]
        assignment, publisher, receipt_sha, decode_sha, decode = evidence[row["source_shard"], episode]
        recording, recording_aliases = recording_provenance(row, assignment, publisher, dar_lineage, aliases)
        provenance = {"family_id": row["family_id"], "recording_id": recording,
                      "source_audio_sha256": require_sha(row["audio_sha256"]),
                      "source_start_ms": row["start_ms"], "source_end_ms": row["end_ms"],
                      "aliases": recording_aliases, "decode_receipt_sha256": receipt_sha,
                      "label_input_sha256": require_sha(row["label_input_sha256"])}
        if decode_sha is not None:
            provenance["decode_sha256"] = require_sha(decode_sha)
        original = {"id": episode, "source": source, "split": row["split"],
                    "source_index_sha256": INDEX, "provenance": provenance, "commentary": [], "quotes": []}
        record, reason = timed_record(original, decode)
        prior = by_id.get(episode)
        if (record is not None and prior is not None and prior["source"] == source
                and prior["provenance"]["family_id"] == row["family_id"] and span(record) == span(prior)
                and record["word_updates"] == prior["word_updates"]
                and provenance["source_audio_sha256"] == prior["provenance"]["source_audio_sha256"]):
            record["arabic"] = prior["arabic"]
            for key in ("commentary", "quotes", "addition_checks"):
                if key in prior:
                    record[key] = prior[key]
            provenance["aliases"] = sorted(set(provenance["aliases"]) | set(prior["provenance"].get("aliases", [])))
        results.append((original, record, "source_check", reason))
    return results, blocked


def audit_candidates(candidates, blocked):
    """Reconcile aliases and overlapping original-time windows before sampling."""
    counts = {cell: {"candidates": 0, "accepted": 0, "accepted_ms": 0, "dropped": Counter()} for cell in CELLS}
    eligible = []
    for original, record, stratum, reason in candidates:
        cell = stratum, original["source"]
        table = counts[cell]
        table["candidates"] += 1
        if identities(original) & blocked or original["split"] != "training":
            reason = "held_out"
        if reason:
            table["dropped"][reason] += 1
        else:
            eligible.append((record, cell))

    # Mark every exact representation, including re-encodes on a shared
    # original clock. Source-check membership wins before comparing overlaps.
    exact = {}
    unique = []
    for record, cell in sorted(eligible, key=lambda pair: (pair[1][0] != "source_check", pair[0]["id"])):
        start, end = span(record)
        keys = [(record["source"], kind, identity, start, end) for kind, identity in time_keys(record)]
        previous = next((exact[key] for key in keys if key in exact), None)
        if previous is None:
            unique.append((record, cell))
        else:
            counts[cell]["dropped"]["duplicate_window"] += 1
            if (cell[0] == "commentary" and not previous["commentary"]
                    and previous["word_updates"] == record["word_updates"]):
                previous["arabic"] = record["arabic"]
                previous["commentary"] = record["commentary"]
                previous["quotes"] = record["quotes"]
        for key in keys:
            exact[key] = record if previous is None else previous

    index = defaultdict(list)
    records, sampler, ids = [], [], set()
    for record, cell in sorted(unique, key=lambda pair: (span(pair[0])[1], span(pair[0])[0], pair[0]["id"])):
        table = counts[cell]
        start, end = span(record)
        intervals = [(index[key], bisect_left(index[key], (start, end))) for key in time_keys(record)]
        if record["id"] in ids:
            table["dropped"]["alias"] += 1
        elif any((i and intervals_[i - 1][1] > start) or (i < len(intervals_) and intervals_[i][0] < end)
                 for intervals_, i in intervals):
            table["dropped"]["overlap"] += 1
        else:
            for intervals_, i in intervals:
                intervals_.insert(i, (start, end))
            ids.add(record["id"])
            records.append(record)
            sampler.append({"id": record["id"], "window_id": window_id(record),
                            "source": record["source"], "stratum": cell[0]})
            table["accepted"] += 1
            table["accepted_ms"] += end - start
    # The audit has already eliminated all overlapping canonical intervals, so
    # summing accepted source intervals is equivalent to taking their union.
    return records, sampler, {source: {stratum: counts[stratum, source] for stratum in STRATA} for source in SOURCES}


def require_training_sources(records):
    missing = sorted(set(SOURCES) - {record["source"] for record in records})
    if missing:
        raise ValueError(f"The #208 fit needs eligible windows from all three sources. Missing {', '.join(missing)}")


def load_mixture(path, pool_sha, schedule_sha):
    manifest = read_pinned(path / "manifest.json", pool_sha)
    if (manifest.get("schema") != "qwen9b-balanced-pool-v1" or set(manifest["files"]) != POOL_FILES
            or manifest.get("registration_sha256") != REGISTRATION
            or manifest.get("native_decode_handoff_sha256") != NATIVE_DECODE_HANDOFF
            or manifest.get("source_check_archive_sha256") != SOURCE_CHECK_ARCHIVE):
        raise ValueError("Mixture must bind the production registration and authoritative source-check inventory")
    records = file_records(path / "training.jsonl", manifest["files"]["training.jsonl"])
    require_training_sources(records)
    sampler = file_records(path / "sampler.jsonl", manifest["files"]["sampler.jsonl"])
    read_pinned(path / "audit.json", manifest["files"]["audit.json"])
    blocked = set(read_pinned(path / "blocked.json", manifest["files"]["blocked.json"]))
    for record in records:
        if record.get("split") != "training" or record.get("source_index_sha256") != INDEX or identities(record) & blocked:
            raise ValueError("Mixture must contain only registered training-side timed views")
        segment_clock(record)
    schedule = read_pinned(path / "schedule.json", schedule_sha)
    verify_schedule(records, sampler, schedule, pool_sha)
    _, audited_sampler, _ = audit_candidates(
        [(record, record, entry["stratum"], None) for record, entry in zip(
            sorted(records, key=lambda row: row["id"]), sorted(sampler, key=lambda row: row["id"]), strict=True,
        )], blocked,
    )
    if len(audited_sampler) != len(records):
        raise ValueError("The balanced pool contains duplicate or overlapping original windows")
    return records, schedule


def build_pool(registration, inventory, native_handoff, stock_pool, output):
    from training.fit_mixture import plan_attempts

    commentary, registered_mask, outside = registered_commentary(registration)
    historical_mask, previous, mask_sha = stock_masks(stock_pool)
    source_checks, source_check_mask = source_check_candidates(inventory, native_handoff, registration, previous)
    blocked = registered_mask | historical_mask | source_check_mask
    records, sampler, table = audit_candidates(commentary + source_checks, blocked)
    audit = {"by_source": table, "registered_without_commentary": outside, "historical_reservations_sha256": mask_sha}
    files = {"training.jsonl": b"".join(map(encoded, records)), "sampler.jsonl": b"".join(map(encoded, sampler)),
             "audit.json": encoded(audit), "blocked.json": encoded(sorted(blocked))}
    manifest = encoded({"schema": "qwen9b-balanced-pool-v1", "registration_sha256": REGISTRATION,
                        "registration_archive_sha256": REGISTRATION_ARCHIVE,
                        "native_decode_handoff_sha256": NATIVE_DECODE_HANDOFF,
                        "source_check_archive_sha256": SOURCE_CHECK_ARCHIVE,
                        "source_check_manifest_sha256": SOURCE_CHECK_MANIFEST,
                        "files": {name: sha256(data).hexdigest() for name, data in files.items()}})
    pool_sha = sha256(manifest).hexdigest()
    print(json.dumps(audit), flush=True)
    require_training_sources(records)
    schedule = encoded(plan_attempts(sampler, pool_sha))
    schedule_sha = sha256(schedule).hexdigest()
    output.mkdir(mode=0o700)
    for name, data in {**files, "manifest.json": manifest, "schedule.json": schedule}.items():
        (output / name).write_bytes(data)
    load_mixture(output, pool_sha, schedule_sha)
    return {"pool_sha256": pool_sha, "schedule_sha256": schedule_sha}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("source_check_inventory", type=Path)
    parser.add_argument("native_handoff", type=Path, help="Pinned #154 native decode archive beside staging-inventory.json")
    parser.add_argument("stock_pool", type=Path, help="Pinned a02 pool used for held-out identities and existing references")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_pool(args.registration, args.source_check_inventory, args.native_handoff,
                                args.stock_pool, args.output)))
