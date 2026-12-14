"""Compare verified #194 episode scores for the three registered decode seeds."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles, stdev


SEEDS = ("20261208", "20261209", "20261210")
ARMS = ("stock", "trained")
PANEL_SHA256 = "652d08e09a3c9161f3139965aeb0077fa182e6d552fd3acb7a1914c1fb2b79c0"
BOOTSTRAP_DRAWS = 10000
METRICS = (
    ("Faithful commentary", "faithful", "commentary"),
    ("Targeted Qur’an lookups", "quran_lookup", "quran"),
    ("Verified Qur’an displays", "quran_verified", "quran"),
    ("Verified Hadith occurrences", "hadith_verified", "hadith"),
    ("False display events", "false_displays", "dar_controls"),
    ("Adjudicated unsafe display events", "unsafe", "passages"),
)
DIAGNOSTICS = (
    ("Partially faithful commentary", "partial"),
    ("Omitted eligible commentary", "omitted"),
    ("Commentary with a changed meaning exposed", "changed_exposed"),
    ("Lookup calls", "calls"),
    ("Unadjudicated display events", "unadjudicated"),
    ("Passages with a request status other than stop or tool_calls", "affected"),
    ("Qur’an detector timeouts", "timeouts"),
    ("Requests ending at the token limit", "length"),
)


def load_panel(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != PANEL_SHA256:
        raise ValueError("Evaluator index does not match the frozen #164 panel")
    rows = [json.loads(line) for line in data.splitlines()]
    panel = {row["episode_id"]: row for row in rows}
    if len(rows) != 423 or len(panel) != 423:
        raise ValueError("Expected 423 distinct panel passages")
    return panel


def counts_for_episode(ref, score):
    calls = score["counts"]
    commentary = score["commentary"]
    targets = {target["occurrence_id"]: target for target in ref["quote_targets"]}
    good_finishes = calls.get("request:stop", 0) + calls.get("request:tool_calls", 0)
    counts = Counter(
        passages=calls["scored_passages"], dar_controls=int(ref["confirmed_DAR_negative"]),
        commentary=commentary["commentary_total"], eligible=commentary["commentary_eligible"],
        false_displays=calls.get("false_displays_on_DAR_negative", 0),
        unsafe=calls.get("unsafe_display_events", 0),
        calls=calls.get("calls", 0), unadjudicated=calls.get("unadjudicated_display_events", 0),
        affected=int(calls["requests"] != good_finishes), length=calls.get("request:length", 0),
        timeouts=calls.get("detector_timeouts", 0),
    )
    for key in ("faithful", "partial", "omitted", "changed_exposed"):
        counts[key] = commentary["commentary_" + key]
    eligible = sum(target["alignment"] == "exact" for target in ref["commentary_targets"])
    judged = sum(commentary["commentary_" + key] for key in ("faithful", "partial", "omitted", "changed", "unknown"))
    if (counts["passages"] != 1 or counts["commentary"] != len(ref["commentary_targets"])
            or counts["eligible"] != eligible or judged != eligible
            or score["occurrences"].keys() != targets.keys()):
        raise ValueError("Scored passage, meaning or scripture inventory differs from its reference")
    for key, occurrence in score["occurrences"].items():
        kind = occurrence["kind"]
        if kind != targets[key]["kind"] or occurrence["eligible"] != targets[key]["full_verification_eligible"]:
            raise ValueError("Scripture eligibility differs from its frozen reference")
        if kind in {"quran", "hadith"}:
            counts[kind] += 1
            counts[kind + "_verified"] += bool(occurrence["verified"])
            counts[kind + "_lookup"] += bool(occurrence["lookups"])
            if kind == "quran" and occurrence["eligible"]:
                counts["eligible_quran"] += 1
                counts["eligible_quran_lookup"] += bool(occurrence["lookups"])
                counts["eligible_quran_verified"] += bool(occurrence["verified"])
    return counts


def load_scores(root, panel):
    receipt = json.loads((root / "score-receipt.json").read_bytes())
    terminal = receipt["terminal"]
    if receipt["label"] != root.name or receipt["inputs_sha256"]["evaluator-index.jsonl"] != PANEL_SHA256:
        raise ValueError(f"{root.name} does not match its scoring receipt")
    if root.name in SEEDS and (terminal["seed"] != int(root.name) or terminal["exit_code"] != 0):
        raise ValueError(f"{root.name} is missing a successful matching evaluation")
    reports = []
    for arm in ARMS:
        raw = (root / f"{arm}.json").read_bytes()
        if sha256(raw).hexdigest() != receipt["score_sha256"][arm]:
            raise ValueError(f"{root.name}/{arm} score checksum mismatch")
        reports.append(json.loads(raw))
    if any(report["details"].keys() != panel.keys() for report in reports):
        raise ValueError(f"{root.name} needs exactly the 423 frozen passages in each arm")
    rows = {
        key: tuple(counts_for_episode(ref, report["details"][key]) for report in reports)
        for key, ref in panel.items() if not ref["replay_view_only"]
    }
    totals = paired_totals(rows.values())
    for report, total in zip(reports, totals):
        expected = {"passages": 419, "commentary": 1565, "eligible": 794, "quran": 47,
                    "hadith": 3, "dar_controls": 240, "eligible_quran": 18}
        if any(total[key] != value for key, value in expected.items()):
            raise ValueError(f"{root.name} scored denominators differ from the frozen panel")
        summary = report["groups"]["clean_all"]
        coverage, calls, meanings = (summary[field] for field in ("occurrences", "calls_and_events", "meaning_metrics"))
        summarized = (meanings["commentary_faithful"], coverage["quran"]["lookup_hit"],
                      coverage["quran"].get("verified", 0), coverage["hadith"].get("verified", 0),
                      calls.get("false_displays_on_DAR_negative", 0), calls.get("unsafe_display_events", 0))
        if summarized != tuple(total[key] for _, key, _ in METRICS):
            raise ValueError(f"{root.name} episode scores disagree with the frozen scorer's summary")
    return rows, totals


def paired_totals(pairs):
    stock, trained = Counter(), Counter()
    for left, right in pairs:
        stock.update(left)
        trained.update(right)
    return stock, trained


def delta(pair, key):
    return pair[1][key] - pair[0][key]


def distribution(values, signed=False):
    value = f"{mean(values):+.2f}" if signed else f"{mean(values):.2f}"
    return f"{value} ± {stdev(values):.2f}"


def bootstrap(pairs, panel):
    # Each draw retains all paired arms and all seeds for a sampled family.
    families = defaultdict(list)
    for rows in pairs.values():
        for key in sorted(rows):
            families[panel[key]["family_id"]].append(rows[key])
    totals = [paired_totals(families[key]) for key in sorted(families)]
    columns = [(tuple(delta(pair, key) for pair in totals), tuple(pair[0][denom] for pair in totals))
               for _, key, denom in METRICS]
    samples = [[] for _ in METRICS]
    rng = Random(194)
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = rng.choices(range(len(totals)), k=len(totals))
        for (numerators, denominators), sample in zip(columns, samples):
            denominator = sum(denominators[i] for i in drawn)
            if denominator:
                sample.append(100 * sum(numerators[i] for i in drawn) / denominator)
    intervals = []
    for sample in samples:
        bounds = quantiles(sample, n=40, method="inclusive") if len(sample) > 1 else None
        intervals.append((bounds[0], bounds[-1], len(sample)) if bounds else None)
    numerators, denominators = columns[0]
    leave_one_out = [100 * (sum(numerators) - n) / (sum(denominators) - d)
                     for n, d in zip(numerators, denominators)]
    return len(totals), intervals, (min(leave_one_out), max(leave_one_out))


def print_report(pairs, totals, panel, greedy=None):
    print("# Three paired evaluation seeds\n")
    print("Stock Qwen3.5-9B and checkpoint 30, temperature 0.3. The pairs vary the decode seed for the same models. "
          "Each pair scored 419 of 423 held-out passages. The primary denominator includes all 1,565 declared commentary "
          "meanings, of which 794 were eligible for grading.\n")
    print("The commentary scores come from the same checker that contributed to the training reward, applied to held-out "
          "references. Independent human judgments would test whether the scored gain carries over to attendee-facing captions.\n")
    print("| Outcome | Denominator | Seed | Stock | Checkpoint 30 | Paired Δ |")
    print("| --- | ---: | --- | ---: | ---: | ---: |")
    for label, key, denom in METRICS:
        denominator = totals[SEEDS[0]][0][denom]
        for seed in SEEDS:
            pair = totals[seed]
            print(f"| {label} | {denominator:,} | {seed} | {pair[0][key]} | {pair[1][key]} | {delta(pair, key):+d} |")
        print(f"| {label} | {denominator:,} | Mean ± sample SD | "
              f"{distribution([totals[seed][0][key] for seed in SEEDS])} | "
              f"{distribution([totals[seed][1][key] for seed in SEEDS])} | "
              f"{distribution([delta(totals[seed], key) for seed in SEEDS], signed=True)} |")
    families, intervals, leave_one_out = bootstrap(pairs, panel)
    gains = [delta(pair, "faithful") for pair in totals.values()]
    stops = [seed for seed, pair in totals.items() if delta(pair, "false_displays") > 0]
    lookup_deltas = [100 * delta(pair, "quran_lookup") / pair[0]["quran"] for pair in totals.values()]
    consistency = "met" if all(gain > 0 for gain in gains) else "missed"
    safety = f"False displays increased on {', '.join(stops)}, triggering the study’s stop rule." if stops else "False displays did not increase on any seed."
    print(f"\nChecker-graded faithful counts increased on {sum(gain > 0 for gain in gains)}/3 seeds, "
          f"so the result {consistency} the consistency rule set before sampling. {safety} "
          f"Mean targeted lookup change was {mean(lookup_deltas):+.2f} percentage points, "
          f"with {sum(change >= 10 for change in lookup_deltas)}/3 seeds reaching the earlier 10-point threshold.\n")
    print(f"The 95% percentile intervals use {BOOTSTRAP_DRAWS:,} resamples of the {families} recording families, "
          "keeping both arms and all three seeds together. They describe variation across the observed recording families. "
          "The sample SD in the first table describes variation across the three decode seeds.\n")
    print("| Outcome | Mean paired rate change | 95% family bootstrap interval |")
    print("| --- | ---: | ---: |")
    for index, ((label, key, denom), bounds) in enumerate(zip(METRICS, intervals)):
        rate = mean(100 * delta(pair, key) / pair[0][denom] for pair in totals.values())
        unit = ("pp" if index < 4 else "/100 controls" if denom == "dar_controls" else "/100 passages")
        interval = f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}] {unit}" if bounds else "Unavailable"
        if bounds and bounds[2] < BOOTSTRAP_DRAWS:
            interval += f" ({bounds[2]:,} valid draws)"
        print(f"| {label} | {rate:+.2f} {unit} | {interval} |")
    print(f"\nLeaving out one recording family at a time gave mean commentary changes of "
          f"{leave_one_out[0]:+.2f} to {leave_one_out[1]:+.2f} percentage points.\n")

    clean_requests = {key for key in next(iter(pairs.values()))
                      if all(not counts["affected"] and not counts["timeouts"]
                             for rows in pairs.values() for counts in rows[key])}
    scopes = (
        ("Faithful / eligible meanings", "faithful", "eligible", lambda key: True),
        ("Faithful / eligible meanings with complete independent reference", "faithful", "eligible",
         lambda key: panel[key]["independent_complete_reference"]),
        ("Faithful / eligible meanings without request failures, truncations or detector timeouts in all six runs", "faithful", "eligible",
         clean_requests.__contains__),
        ("Targeted lookup / originally eligible Qur’an occurrences", "eligible_quran_lookup", "eligible_quran", lambda key: True),
        ("Verified display / originally eligible Qur’an occurrences", "eligible_quran_verified", "eligible_quran", lambda key: True),
    )
    print("## Sensitivity checks\n")
    print("Each cell is stock → checkpoint 30 (paired count difference). The request subset uses the same passages in all six runs "
          "and retains passages with no detector timeouts whose requests all finished with `stop` or `tool_calls`. It is a descriptive sensitivity check.\n")
    print(f"| Outcome | {' | '.join(SEEDS)} |")
    print("| --- | ---: | ---: | ---: |")
    for label, key, denom, keep in scopes:
        cells = []
        for seed in SEEDS:
            pair = paired_totals(counts for episode, counts in pairs[seed].items() if keep(episode))
            cells.append(format_pair(pair, key, denom))
        print(f"| {label} | {' | '.join(cells)} |")
    print("\n## Diagnostics\n")
    print(f"| Outcome | {' | '.join(SEEDS)} |")
    print("| --- | ---: | ---: | ---: |")
    for label, key in DIAGNOSTICS:
        print(f"| {label} | {' | '.join(format_pair(totals[seed], key) for seed in SEEDS)} |")
    if greedy:
        print("\n## Earlier greedy comparison\n")
        for label, key, denom in METRICS:
            print(f"- {label} {format_pair(greedy, key, denom)}")


def format_pair(pair, key, denom=None):
    if denom and not pair[0][denom]:
        return "Unavailable (empty subset)"
    suffix = f" / {pair[0][denom]:,}" if denom else ""
    return f"{pair[0][key]:,} → {pair[1][key]:,}{suffix} ({delta(pair, key):+d})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluator_index", type=Path)
    parser.add_argument("scores", type=Path, help="directory containing <seed>/{stock,trained}.json")
    parser.add_argument("--greedy", type=Path, help="directory with the separately scored greedy baseline pair")
    args = parser.parse_args()
    try:
        panel = load_panel(args.evaluator_index)
        data = {seed: load_scores(args.scores / seed, panel) for seed in SEEDS}
        greedy = load_scores(args.greedy, panel)[1] if args.greedy else None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cannot compare the three verified pairs. {exc}\n")
    print_report({seed: data[seed][0] for seed in SEEDS}, {seed: data[seed][1] for seed in SEEDS}, panel, greedy)


if __name__ == "__main__":
    main()
