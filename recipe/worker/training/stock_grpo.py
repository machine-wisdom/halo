"""Freeze the inputs and execution gates for stock Qwen retrieval GRPO."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from training.production_grpo import digest, system_prompt_sha256, validate_target
from training.stock_english_reward import occurrence_components

ROUTE = "stock-retrieval-grpo"
MODEL = "Qwen/Qwen3.6-35B-A3B"
REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
INDEX = "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7"
MANIFEST = "b00797f18720eb3ed99a80932348275d5952841bb4807d189c55ab288e4293b1"
POOL_FILES = ("training.jsonl", "validation.jsonl", "reservations.json", "controls.jsonl")
PINS = ("pool_sha256", "source_index_sha256", "source_manifest_sha256", "reward_sha256", "quotation_config_sha256")
WEIGHTS = {"verified", "call", "unsafe"}
CLOCK_FIELDS = ("sweep_window_segments", "sweep_stride_segments", "policy_max_wait_segments")
CALIBRATION_SEED = 20261208
CALIBRATION_EPISODES = (
    "prod-ali-numbered-04647", "prod-ali-numbered-02411", "prod-ali-numbered-05686",
    "prod-ali-numbered-01528", "prod-ali-numbered-04794", "sat-recovered-38-104-104",
    "prod-ali-numbered-05700", "prod-ali-numbered-03538",
)
CALIBRATION_POOL = "7c04cc3ff1fa399a6cf1b03c507e90995ae27b5235c3855f4d9f7baa5e2583ee"
CALIBRATION_PROMPT = "a6ea8d2bfd227df5c7b10893a0013b1b7f7d76de5dc8ffd2e9e6dc24daf2e54b"
PARENT_FIELDS = {"parent_sha256", "parent_config_sha256", "parent_receipt_sha256", "teacher_sha256",
                 "training_view_sha256", "training_release_tag", "training_freeze_sha256"}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def require_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected an exact SHA-256")
    return value


def read_pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != require_sha(expected):
        raise ValueError(f"Unexpected digest for {path.name}")
    return json.loads(raw)


def read_experiment(path, expected):
    exp = read_pinned(path, expected)
    if (exp.get("schema") != ROUTE or exp.get("model") != MODEL or exp.get("model_revision") != REVISION
            or exp.get("source_index_sha256") != INDEX or exp.get("source_manifest_sha256") != MANIFEST):
        raise ValueError("Expected the pinned stock Qwen and source-index revisions")
    for key in PINS:
        require_sha(exp.get(key))
    if {"reward_timing_basis", "latency_weight", "latency_horizon_seconds"} & exp.keys():
        raise ValueError("Stock scripture scoring has no timing settings")
    if "compare_whole_verse_proposal" in exp:
        raise ValueError("Whole-verse promotion belongs to the conditional comparison, outside stock training")
    if {"window_segments", "stride_segments"} & exp.keys():
        raise ValueError("Use the two explicit sweep settings named in the stock run contract")
    for key in CLOCK_FIELDS:
        if type(exp.get(key)) is not int or exp[key] < 1:
            raise ValueError(f"{key} must be an explicit positive integer")
    if type(exp.get("trajectories_per_passage")) is not int or exp["trajectories_per_passage"] not in (4, 8):
        raise ValueError("Use four trajectories, or the registered eight-trajectory fallback")
    if "diagnostic_episode_ids" in exp:
        raise ValueError("Use the original seeded calibration cohort")
    if exp.get("equivalent_lookup") is True and (
        exp["pool_sha256"] != CALIBRATION_POOL or system_prompt_sha256(exp["system_prompt"]) != CALIBRATION_PROMPT
        or exp["trajectories_per_passage"] != 4
    ):
        raise ValueError("Equivalent lookup repeats the original calibration pool, prompt and four draws")
    system_prompt_sha256(exp.get("system_prompt"))
    weights = exp.get("reward_weights")
    if (not isinstance(weights, dict) or set(weights) != WEIGHTS
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in weights.values())
            or weights["call"] >= weights["verified"]
            or weights["unsafe"] <= weights["verified"]):
        raise ValueError("Pin positive scalar magnitudes for verified scripture, lookup cost and unsafe display")
    return exp


def check_plan(plan):
    if (plan.get("route") != ROUTE or PARENT_FIELDS & plan.keys() or plan.get("workspace") != "timeleft"
            or plan.get("environment") != "main" or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", plan.get("run_id", ""))):
        raise ValueError("Use the named stock route in timeleft/main with no parent or teacher fields")
    require_sha(plan.get("experiment_sha256"))
    phase = plan.get("phase")
    if phase == "step-zero":
        if {"steps", "learning_rate", "completed_updates", "stop_at", "resume_sha256",
            "checkpoint_review_sha256", "step_zero_sha256", "inspection_sha256"} & plan.keys():
            raise ValueError("Stock step zero cannot request optimizer steps or resume")
        return
    if phase != "fit":
        raise ValueError("Select step-zero or fit explicitly")
    require_sha(plan.get("step_zero_sha256"))
    require_sha(plan.get("inspection_sha256"))
    validate_target(plan.get("completed_updates"), plan.get("steps"), plan.get("learning_rate"))
    stop = plan.get("stop_at")
    if plan["completed_updates"] != 30 or type(stop) is not int or stop < 5 or stop > 30 or stop % 5:
        raise ValueError("Use 30 completed updates and a five-update milestone")
    if ("resume_sha256" in plan) != ("checkpoint_review_sha256" in plan) or (stop > 5) != ("resume_sha256" in plan):
        raise ValueError("Resume subsequent milestones with both checkpoint and independent review receipts")
    for key in ("resume_sha256", "checkpoint_review_sha256"):
        if key in plan:
            require_sha(plan[key])


def file_records(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != require_sha(expected):
        raise ValueError(f"Timed pool bytes differ for {path.name}")
    return [json.loads(line) for line in raw.splitlines()]


def pool_receipt(pool, exp):
    receipt = read_pinned(pool / "receipt.json", exp["pool_sha256"])
    if receipt.get("schema") != "stock-retrieval-pool-v1" or set(receipt.get("files", {})) != set(POOL_FILES):
        raise ValueError("Expected stock training, validation, reservations and step-zero control receipts")
    return receipt


def role_ids(roster, role):
    names = ("family_ids", "recording_ids", "audio_sha256", "aliases")
    entry = roster.get(role)
    if not isinstance(entry, dict) or set(entry) != set(names):
        raise ValueError(f"Expected the assigned original, audio and alias roster for {role}")
    identities = set()
    for key in names:
        values = entry[key]
        if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
            raise ValueError(f"Invalid frozen {role} reservation identities")
        identities.update(require_sha(value) if key == "audio_sha256" else value for value in values)
    return identities


def load_pool(pool, exp):
    """Check immutable roles and avoid sampling overlapping original source intervals."""
    from training.stock_runtime import segment_clock

    receipt = pool_receipt(pool, exp)
    roster = read_pinned(pool / "reservations.json", receipt["files"]["reservations.json"])
    excluded = role_ids(roster, "excluded")
    validation_only = role_ids(roster, "validation_only")
    native_validation = role_ids(roster, "native_validation")
    if not excluded or not native_validation or excluded & native_validation:
        raise ValueError("Freeze disjoint hard exclusions and the allowed native validation assignments")
    blocked_train = excluded | validation_only | native_validation
    roles, spans, episode_ids = {}, defaultdict(list), set()
    sections, counts = {}, {}
    for split in ("training", "validation"):
        name = f"{split}.jsonl"
        records = file_records(pool / name, receipt["files"][name])
        counts[split] = Counter()
        for record in records:
            segment_clock(record)
            provenance = record["provenance"]
            family, original, audio = (provenance[key] for key in ("family_id", "recording_id", "source_audio_sha256"))
            aliases = provenance.get("aliases", [])
            if not isinstance(aliases, list) or any(not isinstance(value, str) or not value for value in aliases):
                raise ValueError("Expected original recording aliases")
            ids = {family, original, require_sha(audio), *aliases}
            start, end = provenance["source_start_ms"], provenance["source_end_ms"]
            source = record["source"]
            role_conflict = bool(ids & blocked_train) if split == "training" else bool(ids & excluded or not ids & native_validation)
            if (record["id"] in episode_ids or record["split"] != split or role_conflict
                    or source not in ({"ali_jumaa", "sat"} if split == "training" else {"ali_jumaa", "sat", "dar"})
                    or record.get("source_index_sha256") != INDEX
                    or not original or not family or type(start) is not int or type(end) is not int or not 0 <= start < end
                    or not record.get("decode_schedule") or record.get("reward_ranking_only") or provenance.get("reward_ranking_only")):
                raise ValueError("Stock pool contains an unverified original interval or held-back record")
            episode_ids.add(record["id"])
            counts[split][source] += 1
            for identity in ids:
                if roles.setdefault(identity, split) != split:
                    raise ValueError("An original or alias spans training and validation")
            # Ali Jumaa families can contain different physical chunks starting at zero.
            # SAT excerpts from one original sermon share its source-relative clock.
            spans["recording", original].append((start, end))
            spans["audio", audio].append((start, end))
            if source == "sat":
                spans["sat_sermon", family].append((start, end))
        sections[split] = records
    if (set(counts["training"]) != {"ali_jumaa", "sat"} or set(counts["validation"]) != {"ali_jumaa", "sat", "dar"}
            or receipt.get("counts") != counts):
        raise ValueError("The private pool's actual source counts differ from the receipt")
    for spans_by_original in spans.values():
        spans_by_original.sort()
        if any(right[0] < left[1] for left, right in zip(spans_by_original, spans_by_original[1:])):
            raise ValueError("Overlapping representations of the same original interval cannot enter the pool")
    controls = file_records(pool / "controls.jsonl", receipt["files"]["controls.jsonl"])
    training_ids = {row["id"] for row in sections["training"]}
    seen_controls = set()
    required = {"quran_multi_verse", "misleading_boundary", "formula_or_short", "clean_commentary", "supported_span",
                "first_segment_release", "unresolved_expiry"}
    known_issue = {"quran_multi_verse": 158, "misleading_boundary": 162}
    for control in controls:
        row, kind = control["record"], control["kind"]
        if (row["id"] in training_ids or row["id"] in seen_controls or kind not in required
                or kind in known_issue and control.get("source_issue") != known_issue[kind]):
            raise ValueError("Use independent, distinct and source-identified step-zero controls")
        segment_clock(row)
        seen_controls.add(row["id"])
    if {control["kind"] for control in controls} != required:
        raise ValueError("The frozen stock controls must exercise each required lookup and display case")
    return sections, controls


def preparation_counts(sections):
    return [len(sections["training"]), len(sections["validation"])]


def source_files(source, exp):
    path = source / "sources.sqlite"
    receipt = read_pinned(source / "manifest.json", exp["source_manifest_sha256"])
    if (receipt.get("index_filename") != path.name or receipt.get("index_sha256") != exp["source_index_sha256"]
            or digest(path) != exp["source_index_sha256"]):
        raise ValueError("The source SQLite differs from the frozen experiment")
    return {"source/manifest.json": source / "manifest.json", "source/sources.sqlite": path}


def verify_code_inputs(exp, root):
    from inspect import signature
    from training.stock_retrieval_policy import StockEpisodeDriver
    from training.stock_retrieval_timing import experiment_settings

    try:
        signature(StockEpisodeDriver.score).bind(None, None, None)
    except TypeError as error:
        raise ValueError("Stock training requires the receipt-only policy scorer") from error
    experiment_settings(exp)
    paths = {"reward_sha256": root / "training/stock_english_reward.py",
             "quotation_config_sha256": root / "latency/quotation-marks.json"}
    if not paths["quotation_config_sha256"].exists():
        paths["quotation_config_sha256"] = root / "training/quotation-marks.json"
    for pin, path in paths.items():
        if digest(path) != exp[pin]:
            raise ValueError(f"Frozen stock verifier, reward or binder config changed: {path.name}")


def identity(exp, plan, worker_sha):
    from quran_prefix_display import QURAN_DISPLAY_POLICY

    pins = {"route": ROUTE, "experiment_sha256": plan["experiment_sha256"],
            "system_prompt_sha256": system_prompt_sha256(exp["system_prompt"]), "model_revision": exp["model_revision"],
            "worker_sha256": require_sha(worker_sha), **{key: exp[key] for key in PINS},
            **{key: exp[key] for key in (*CLOCK_FIELDS, "trajectories_per_passage")}}
    if exp.get("equivalent_lookup") is True:
        pins.update(equivalent_lookup=True, calibration_seed=CALIBRATION_SEED,
                    calibration_episode_ids=list(CALIBRATION_EPISODES))
    pins["quran_display_policy"] = exp.get("quran_display_policy", QURAN_DISPLAY_POLICY)
    return pins


def scripted_controls_pass(controlled):
    required = {"quran_multi_verse", "misleading_boundary", "formula_or_short", "clean_commentary", "supported_span",
                "first_segment_release", "unresolved_expiry"}
    errors = sum(row["unsafe_displays"] for row in controlled)
    selected = [row for row in controlled if row["kind"] == "supported_span"]
    clean = [row for row in controlled if row["kind"] == "clean_commentary"]
    negative = [row for row in controlled if row["kind"] == "misleading_boundary"
                or row.get("episode_id", "").startswith("formula/")]
    no_displays = {"never": 0, "selective": 0, "always": 0}
    return (required <= {row["kind"] for row in controlled}
            and all(row["expectation_pass"] for row in controlled) and not errors
            and all(row.get("verified_displays_by_arm") == no_displays for row in negative)
            and all(row["never"] == 0 for row in controlled)
            and all(row["selective"] > 0 and row["verified_occurrences"] > 0 for row in selected)
            and all(row["selective"] <= 0 and row["always"] <= 0 for row in clean))


def lookup_variation(outcomes):
    evidence = []
    trajectories = []
    for trajectory, row in enumerate(outcomes):
        for group in row:
            evidence.extend(group)
            trajectories.extend([trajectory] * len(group))
    return any(len({trajectories[position] for position in group}) < len(outcomes)
               for group in occurrence_components(evidence))


def valid_lookup_alignment(row):
    return (isinstance(row, (list, tuple)) and len(row) == 6 and row[0] in ("quran", "hadith")
            and all(isinstance(value, str) and value for value in row[1:3])
            and all(type(value) is int for value in row[3:]) and 0 <= row[4] < row[5])


def calibration_group(group):
    outcomes = group.get("verified_lookup_outcomes")
    unsafe = group.get("unsafe_displays")
    return (group["samples"] == 4 and type(unsafe) is int and unsafe >= 0
            and isinstance(outcomes, (list, tuple)) and len(outcomes) == 4
            and all(isinstance(row, (list, tuple)) and all(
                isinstance(group, (list, tuple)) and bool(group) and all(map(valid_lookup_alignment, group))
                for group in row
            ) for row in outcomes))


def step_zero_status(reports):
    groups = reports["stochastic"]
    return ([row["episode_id"] for row in groups] == list(CALIBRATION_EPISODES)
            and all(calibration_group(row) for row in groups)
            and any(lookup_variation(row["verified_lookup_outcomes"]) for row in groups)
            and scripted_controls_pass(reports["controls"]))


def verify_step_zero(receipt, expected):
    traces = receipt.get("rollout_trace_sha256", {})
    names = {f"rollout-{group:02d}-{sample:02d}.json" for group in range(8) for sample in range(4)}
    if (expected.get("equivalent_lookup") is not True or receipt.get("pins") != expected
            or not isinstance(traces, dict) or set(traces) != names
            or any(not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha) for sha in traces.values())
            or type(receipt.get("optimizer_updates")) is not int
            or receipt["optimizer_updates"] != 0 or receipt.get("outcome") != "pass"
            or any(group["samples"] != expected["trajectories_per_passage"]
                   for group in receipt["reports"]["stochastic"])
            or not step_zero_status(receipt["reports"])):
        raise ValueError("Fit requires a passing stock step-zero receipt for these exact inputs")
    return receipt


def checkpoint_pins(exp, plan, worker_sha):
    return {**identity(exp, plan, worker_sha), "step_zero_sha256": plan["step_zero_sha256"],
            "inspection_sha256": plan["inspection_sha256"]}


def verify_inspection(receipt, plan, pins):
    if (receipt.get("pins") != pins or receipt.get("step_zero_sha256") != plan["step_zero_sha256"]
            or receipt.get("decision") != "pass"
            or not re.fullmatch(r"ap-[a-zA-Z0-9]+", receipt.get("app_id", ""))
            or not re.fullmatch(r"fc-[a-zA-Z0-9]+", receipt.get("call_id", ""))
            or not re.fullmatch(r"https://github\.com/machine-wisdom/buildgood-2026/issues/152#issuecomment-[0-9]+",
                                receipt.get("decision_url", ""))):
        raise ValueError("The training owner must inspect and record the live step-zero decision on #152")


def verify_checkpoint_review(receipt, plan, pins, last):
    if (receipt.get("pins") != pins or receipt.get("checkpoint_sha256") != plan["resume_sha256"]
            or receipt.get("step") != last["completed"] or last["completed"] + 5 != plan["stop_at"]
            or last["step"] + 5 > plan["steps"] or receipt.get("outcome") != "pass"):
        raise ValueError("Resume requires a passing independent review of this exact stock checkpoint")
    require_sha(receipt.get("serving_gate_sha256"))
    require_sha(receipt.get("scripture_review_sha256"))
    from training.production_grpo import review_outcome

    if review_outcome(receipt["stock_exposures"], receipt["candidate_exposures"], receipt["unresolved"]) != "pass":
        raise ValueError("Resume refuses a stock-relative scripture regression or unresolved review")
