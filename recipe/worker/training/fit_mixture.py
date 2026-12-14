"""Plan and verify the pinned #208 attempt sequence."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product, repeat

from training.stock_grpo import CALIBRATION_SEED, encoded, lookup_variation

SOURCES = ("dar", "ali_jumaa", "sat")
STRATA = ("source_check", "commentary")
TARGET = (3, 3, 2)
ATTEMPTS = 60
DRAWS = 4
PER_STRATUM = 4
PASSAGES_PER_ATTEMPT = len(STRATA) * PER_STRATUM
CELLS = tuple(product(STRATA, SOURCES))
PARTITIONS = tuple((a, b, PER_STRATUM - a - b) for a in range(PER_STRATUM + 1)
                   for b in range(PER_STRATUM + 1 - a))
SOURCE_SUBSETS = tuple(tuple(i for i in range(len(SOURCES)) if mask & (1 << i))
                       for mask in range(1, 1 << len(SOURCES)))


def window_id(record):
    provenance = record["provenance"]
    identity = (record["source"], provenance["recording_id"],
                provenance["source_start_ms"], provenance["source_end_ms"])
    return sha256(encoded(identity)).hexdigest()


def _rank(*items):
    return sha256(encoded((CALIBRATION_SEED, *items))).digest()


def _shortfalls(capacities, attempts):
    # A min cut over the three source quota nodes. The two stratum nodes
    # each have exactly four slots per attempt.
    slots = attempts * PER_STRATUM
    for sources in SOURCE_SUBSETS:
        required = attempts * sum(TARGET[i] for i in sources)
        supply = [sum(row[i] for i in sources) for row in capacities]
        deficit = required - sum(min(slots, n) for n in supply)
        if deficit > 0:
            cells = [{"stratum": STRATA[j], "source": SOURCES[i], "remaining": capacities[j][i]}
                     for j, n in enumerate(supply) if n < slots for i in sources]
            yield deficit, cells


@lru_cache(maxsize=8192)
def _missing_quota(capacities, attempts):
    return max((deficit for deficit, _ in _shortfalls(capacities, attempts)), default=0)


def plan_attempts(entries, pool_sha256, *, attempts=ATTEMPTS):
    """Choose the closest per-batch mix while preserving the best total quota fit."""
    by_cell = defaultdict(list)
    ids, windows = set(), set()
    for row in entries:
        cell = row["stratum"], row["source"]
        if cell not in CELLS or row["id"] in ids or row["window_id"] in windows:
            raise ValueError("The mixture requires unique canonical source windows and episode IDs")
        ids.add(row["id"])
        windows.add(row["window_id"])
        by_cell[cell].append(row)
    for rows in by_cell.values():
        rows.sort(key=lambda row: (_rank(row["window_id"]), row["window_id"]), reverse=True)

    required = PER_STRATUM * attempts
    available = {stratum: sum(len(by_cell[stratum, source]) for source in SOURCES) for stratum in STRATA}
    if any(count < required for count in available.values()):
        shortfall = {stratum: max(0, required - count) for stratum, count in available.items()}
        raise ValueError(f"Mixture needs {required} windows per stratum. Available {available}. Shortfalls {shortfall}.")

    batches = []
    for number in range(1, attempts + 1):
        capacities = tuple(tuple(len(by_cell[stratum, source]) for source in SOURCES) for stratum in STRATA)
        remaining = attempts - number

        def options():
            for allocation in product(PARTITIONS, repeat=len(STRATA)):
                rest = tuple(tuple(n - k for n, k in zip(have, need, strict=True))
                             for have, need in zip(capacities, allocation, strict=True))
                if any(n < 0 for row in rest for n in row):
                    continue
                counts = tuple(map(sum, zip(*allocation, strict=True)))
                deviation = sum(max(0, want - actual) for want, actual in zip(TARGET, counts, strict=True))
                yield deviation + _missing_quota(rest, remaining), deviation, allocation, counts

        _, deviation, allocation, counts = min(
            options(), key=lambda option: (option[0], option[1], _rank(number, option[2])),
        )
        rows = [by_cell[stratum, source].pop()
                for stratum, per_source in zip(STRATA, allocation, strict=True)
                for source, count in zip(SOURCES, per_source, strict=True) for _ in range(count)]
        rows.sort(key=lambda row: _rank(number, row["window_id"]))
        batch = {"attempt": number, "ids": [row["id"] for row in rows]}
        if deviation:
            deficit, cells = max(_shortfalls(capacities, remaining + 1), key=lambda cut: cut[0], default=(0, []))
            batch["quota_deviation"] = {
                "source_counts": dict(zip(SOURCES, counts, strict=True)),
                "remaining_quota_shortfall": deficit,
                "limiting_cells": cells,
            }
        batches.append(batch)
    return {"schema": "qwen9b-fit-mixture-v1", "seed": CALIBRATION_SEED, "pool_sha256": pool_sha256,
            "draws": DRAWS, "attempts": batches}


def verify_schedule(records, entries, schedule, pool_sha256):
    by_id = {row["id"]: row for row in entries}
    if len(by_id) != len(records):
        raise ValueError("Sampler metadata must describe every eligible passage")
    for record in records:
        row = by_id.get(record["id"])
        if row is None or (record["source"], window_id(record)) != (row["source"], row["window_id"]):
            raise ValueError("Sampler metadata differs from the audited training window")
    if schedule != plan_attempts(entries, pool_sha256):
        raise ValueError("Pinned schedule differs from the deterministic mixture")


def draw_ids(batch):
    return [episode_id for episode_id in batch["ids"] for _ in range(DRAWS)]


class PlannedSampler:
    """Keep a generation round fixed across the loader's accumulation batches."""

    def __init__(self, rows, repeat_count):
        if rows % PASSAGES_PER_ATTEMPT or repeat_count < 1:
            raise ValueError("The sampler needs complete attempt blocks and a positive repeat count")
        self.rows = rows
        self.repeat_count = repeat_count

    def __iter__(self):
        for start in range(0, self.rows, PASSAGES_PER_ATTEMPT):
            for _ in range(self.repeat_count):
                for index in range(start, start + PASSAGES_PER_ATTEMPT):
                    yield from repeat(index, DRAWS)

    def __len__(self):
        return self.rows * DRAWS * self.repeat_count


def require_planned_batch(sampled, batch):
    if [row[0] for row in sampled] != draw_ids(batch):
        raise ValueError(f"Halo input disagrees with pinned schedule at attempt {batch['attempt']}")


def resume_batches(batches, history, last_admitted):
    """Skip the already-consumed tail after the last full optimizer checkpoint."""
    prefix = [row["planned_attempt"] for row in history]
    if (prefix != sorted(set(prefix)) or any(n < 1 or n > last_admitted for n in prefix)
            or last_admitted > len(batches) or last_admitted < 0):
        raise ValueError("The saved attempt cursor disagrees with the mixture")
    if any([group["passage"][0] for group in row["groups"]] != batches[n - 1]["ids"]
           for row, n in zip(history, prefix, strict=True)):
        raise ValueError("The saved journal does not follow the pinned mixture")
    return [batches[n - 1] for n in prefix] + batches[last_admitted:]


def completed_comparison(history, updates, completion_times=None):
    """Compute matched denominators for completed attempts from each journal."""
    completed = [row for row in history if row["disposition"] == "completed"][:updates]
    if len(completed) != updates:
        raise ValueError(f"The journal has fewer than {updates} completed updates")
    groups = [group for row in completed for group in row["groups"]]
    eligible = [group for group in groups if group["valid"] >= 2]
    lookup_fields = {"verified_lookup_outcomes", "evaluated_rollouts", "unsafe_displays", "lookup_calls"}
    report = {"completed_updates": updates, "four_draw_groups": len(groups), "eligible_groups": len(eligible),
              "reward_variation_groups": sum(not group["degenerate"] for group in eligible),
              "verified_lookup_variation_groups": None, "unsafe_displays": None,
              "lookup_calls": None, "evaluated_rollouts": None, "seconds_per_completed_update": None}
    if groups and all(lookup_fields <= group.keys() for group in groups):
        report["verified_lookup_variation_groups"] = sum(lookup_variation(group["verified_lookup_outcomes"])
                                                         for group in eligible)
        for field in ("unsafe_displays", "lookup_calls", "evaluated_rollouts"):
            report[field] = sum(group[field] for group in groups)
    stamps = ([completion_times.get(row["step"]) for row in completed] if completion_times is not None
              else [row.get("completed_at_unix") for row in completed])
    if updates > 1 and all(type(stamp) in (int, float) for stamp in stamps) and stamps == sorted(stamps):
        report["seconds_per_completed_update"] = (stamps[-1] - stamps[0]) / (updates - 1)
    return report
