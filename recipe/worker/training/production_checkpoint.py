"""Fresh-serving gate for each #152 checkpoint, before independent release review."""

from difflib import SequenceMatcher
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from serving.adapter_tool_check import read_examples, record_replay
from training.production_grpo import digest, verify_resume, run_pins
from training.streaming_inputs import timed_episode
from training.verify_v3_adapter import (
    ADAPTER_ALIAS, STOCK_ALIAS, encoded_json, fresh_engine, protected_output,
    verify_checkpoint, verify_local_base, vllm_version, write_protected,
)


SOURCES = ("dar", "sat", "ali_jumaa")
PARENT_ALIAS = "caption-sft"
RESUME_ALIAS = "caption-previous"
MIN_COMMON_TOKENS = 5
MIN_NOISE_NATS = 0.02


def pinned_tool_examples(path, pin):
    if bool(path) != bool(pin):
        raise ValueError("Supply the original pinned tool-use examples for this run")
    return read_examples(path, pin)


def check_loaded_tools(port, adapters, batch, output):
    receipts, failed = {}, []
    for alias, adapter in adapters.items():
        receipt = output / f"adapter-tool-check-{alias}.json"
        result = record_replay(f"http://127.0.0.1:{port}", alias, adapter, batch, receipt)
        receipts[alias] = {"status": result["status"], "sha256": digest(receipt)}
        if result["status"] == "fail":
            failed.append(alias)
    if failed:
        raise ValueError(f"Tool-use replay failed for {', '.join(failed)}. Inspect the private receipts.")
    return receipts


def panel(values):
    """Freeze one registered development passage per source, preferring a scripture opportunity."""
    from datasets import load_from_disk

    selected = {}
    stock = values.get("environment_kwargs", {}).get("stock_experiment") is not None
    for row in load_from_disk(values["dataset"][0])["test"]:
        record = json.loads(row["record"])
        source = record["source"].lower()
        quotes = not stock and any(q["kind"] == "quran" for q in record.get("quotes", ()))
        key = (not quotes, record["id"])
        if source not in selected or key < selected[source][0]:
            selected[source] = (key, record, row["prompt"])
    if not set(SOURCES) <= selected.keys():
        raise ValueError("Review panel requires assigned development validation from all three sources")
    if not stock and all(selected[src][0][0] for src in SOURCES):
        raise ValueError("Warm-start review panel requires an annotated Qur'an occurrence")
    episodes = []
    for source in SOURCES:
        _, record, prompt = selected[source]
        if record["split"] != "validation":
            raise ValueError("Checkpoint review requires the registered development validation split")
        episodes.append(timed_episode(record, prompt))
    return episodes


def probe_panel(port, alias, values, episodes, probe_model):
    return {record["id"]: probe_model(port, alias, values, episode=(record, updates, end))
            for record, updates, end in episodes}


def score_vectors(*rows):
    vectors = [{tuple(key): score for key, score in row["scores"]} for row in rows]
    common = set.intersection(*(set(vector) for vector in vectors))
    if len(common) < MIN_COMMON_TOKENS or not all(math.isfinite(v) for vector in vectors for v in vector.values()):
        raise ValueError("Too few comparable finite live and fresh token scores")
    return [tuple(vector[key] for key in sorted(common)) for vector in vectors]


def score_delta(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def decisions(row):
    capture = row["capture"]
    actions = capture["decisions"]
    if not actions or all(action["finish_reason"] in {"length", "abort"} for action in actions):
        raise ValueError("Missing usable model decisions")
    normalized = []
    for action in actions:
        tools = []
        for tool in action["tools"]:
            arguments = tool["arguments"]
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    pass
            tools.append({"name": tool["name"], "arguments": arguments})
        normalized.append({**action, "tools": tools})
    return encoded_json(normalized)


def listener_output(row):
    fields = ("kind", "start", "end", "status", "source_id", "english", "arabic", "heard_arabic")
    return [tuple(event.get(field) for field in fields) for event in row["capture"]["events"]]


def listener_edits(left, right):
    matcher = SequenceMatcher(a=listener_output(left), b=listener_output(right), autojunk=False)
    return sum(max(b - a, d - c) for tag, a, b, c, d in matcher.get_opcodes() if tag != "equal")


def serving_gate(live_start, live_child, fresh_start, child, stock, stock_repeat):
    probes = (live_start, live_child, fresh_start, child, stock, stock_repeat)
    if not child or any(set(rows) != set(child) for rows in probes):
        raise ValueError("Live and fresh serving must cover the same frozen panel")
    observed = {}
    moved = False
    compatible = True
    for key in sorted(child):
        for rows in probes:
            row = rows[key]
            if row["capture_error"] or row["score_error"] or row["capture"] is None:
                raise ValueError("A required live or fresh serving probe failed")
        if (decisions(stock[key]) != decisions(stock_repeat[key])
                or listener_output(stock[key]) != listener_output(stock_repeat[key])):
            raise ValueError("Repeated stock output was unstable on the frozen panel")
        # Every distance in a comparison is computed on one common token set.
        ls, fs, lc, fc, st, sr = score_vectors(
            live_start[key], fresh_start[key], live_child[key], child[key], stock[key], stock_repeat[key],
        )
        repeat = score_delta(st, sr)
        repeat_margin = max(MIN_NOISE_NATS, 1.25 * repeat)
        starting_gap = score_delta(ls, fs)
        allowance = max(repeat_margin, 1.25 * starting_gap)
        child_gap = score_delta(lc, fc)
        stock_gap = score_delta(lc, st)
        separation = score_delta(fc, st)
        closer = child_gap + repeat_margin < stock_gap and separation > repeat_margin
        moved |= closer
        # A passage without a distinguishable effect is inconclusive. A large
        # regression relative to stock on any passage is a parity failure.
        compatible &= child_gap <= stock_gap + allowance
        observed[key] = {"stock_repeat_delta_nats": repeat, "starting_live_fresh_delta_nats": starting_gap,
                         "path_drift_allowance_nats": allowance, "live_fresh_delta_nats": child_gap,
                         "live_stock_delta_nats": stock_gap, "fresh_stock_delta_nats": separation,
                         "closer_to_live_than_stock": closer,
                         "starting_live_fresh_listener_edits": listener_edits(live_start[key], fresh_start[key]),
                         "candidate_live_fresh_listener_edits": listener_edits(live_child[key], child[key]),
                         "candidate_listener_differs_from_stock": listener_output(child[key]) != listener_output(stock[key]),
                         "candidate_decisions_differ_from_stock": decisions(child[key]) != decisions(stock[key])}
    return {"outcome": "pass" if moved and compatible else "stop", "distinct_from_stock": moved,
            "live_fresh_within_noise": compatible, "by_passage": observed}


def capture_parent_before_fit(values, root, model, template, executable, probe_model):
    examples = pinned_tool_examples(os.environ.get("CAPTION_TOOL_EXAMPLES"),
                                    os.environ.get("CAPTION_TOOL_EXAMPLES_SHA256") or None)
    verify_local_base(model)
    vllm_version(executable)
    episodes = panel(values)
    output = protected_output(root / "step-zero-fresh")
    parent = Path(os.environ["CAPTION_WARM_ADAPTER"])
    with fresh_engine(executable, model, parent, template, output, matched_logits=True) as port:
        check_loaded_tools(port, {ADAPTER_ALIAS: parent}, examples, output)
        for label, alias in (("stock", STOCK_ALIAS), ("stock-repeat", STOCK_ALIAS), ("parent", ADAPTER_ALIAS)):
            write_protected(output / f"{label}.json", probe_panel(port, alias, values, episodes, probe_model))


def verify_step_zero(root, live_parent):
    fresh = root / "step-zero-fresh"
    parent, stock, repeat = (json.loads((fresh / f"{name}.json").read_bytes())
                             for name in ("parent", "stock", "stock-repeat"))
    calibration = serving_gate(live_parent, live_parent, parent, parent, stock, repeat)
    calibration["adapter_tool_check_sha256"] = digest(fresh / f"adapter-tool-check-{ADAPTER_ALIAS}.json")
    write_protected(fresh / "aggregate.json", calibration)
    if calibration["outcome"] != "pass":
        raise ValueError("Step-zero parent failed serving calibration before optimizer updates")


def starting_policy(starting, pins):
    if starting is None:
        return {"starting_model_revision": pins["model_revision"]}
    return {"starting_sha256": digest(starting / "adapter_model.safetensors"),
            "starting_config_sha256": digest(starting / "adapter_config.json")}


def prepare_review_evidence(values, root, config, template):
    step = int(os.environ["CAPTION_PRODUCTION_STOP_AT"])
    progress = json.loads((root / "optimizer-progress.json").read_text())
    if progress["outcome"] != "serving_review_pending" or step not in progress["verified_milestones"]:
        raise ValueError("No verified milestone is ready for serving review")
    names = ("live-0.json", f"live-{step}.json")
    starting_path = os.environ.get("CAPTION_RESUME_CHECKPOINT") or os.environ.get("CAPTION_WARM_ADAPTER")
    starting = Path(starting_path) if starting_path else None
    pins = run_pins()
    evidence = {
        "step": step,
        "files": {name: digest(root / name) for name in names},
        "checkpoint_sha256": digest(root / f"checkpoint-{step}" / "production.json"),
        "frozen_config_sha256": digest(config),
        "template_sha256": digest(template),
        "panel_sha256": sha256(encoded_json(panel(values))).hexdigest(),
        **starting_policy(starting, pins), "pins": pins,
    }
    with TemporaryDirectory(dir=root) as tmp:
        ready = Path(tmp) / "serving-evidence.json"
        write_protected(ready, evidence)
        ready.rename(root / ready.name)


def validate_review_evidence(values, root, config, template, parent, starting):
    evidence = json.loads((root / "serving-evidence.json").read_bytes())
    step = evidence["step"]
    pins = evidence["pins"]
    expected = {
        "files": {name: digest(root / name) for name in ("live-0.json", f"live-{step}.json")},
        "checkpoint_sha256": digest(root / f"checkpoint-{step}" / "production.json"),
        "frozen_config_sha256": digest(config),
        "template_sha256": digest(template),
        "panel_sha256": sha256(encoded_json(panel(values))).hexdigest(),
        **starting_policy(starting, pins),
    }
    if any(evidence.get(key) != value for key, value in expected.items()):
        raise ValueError("Serving retry inputs differ from the committed milestone evidence")
    if parent is not None:
        if (digest(parent / "adapter_model.safetensors") != pins["CAPTION_WARM_SHA256"]
                or digest(parent / "adapter_config.json") != pins["CAPTION_PARENT_CONFIG_SHA256"]):
            raise ValueError("Serving retry parent differs from the committed milestone evidence")
    elif pins.get("route") != "stock-retrieval-grpo":
        raise ValueError("Only stock GRPO can reload without an SFT parent")
    verify_resume(root / f"checkpoint-{step}", pins)
    return evidence


def reload_milestone(values, root, config, model, template, executable, probe_model, *, parent, starting, destination,
                     tool_examples=None):
    evidence = validate_review_evidence(values, root, config, template, parent, starting)
    pins = evidence["pins"]
    examples = pinned_tool_examples(tool_examples, pins.get("CAPTION_TOOL_EXAMPLES_SHA256"))
    step = evidence["step"]
    verify_local_base(model)
    vllm_version(executable)
    adapter = verify_checkpoint(root, step)
    checkpoint = root / adapter["directory"]
    from training.autoresearch_movement import effective_norm

    from serving.qwen_adapter import prepare

    with TemporaryDirectory(prefix="qwen-movement-") as temp:
        movement = effective_norm(checkpoint, prepare(starting, Path(temp) / "starting") if starting else None)
    if not math.isfinite(movement) or movement <= 1e-8:
        raise ValueError("Saved milestone has no effective LoRA movement from its starting adapter")
    resume = starting != parent
    extras = {PARENT_ALIAS: parent} if parent is not None else {}
    if resume:
        extras[RESUME_ALIAS] = starting
    episodes = panel(values)
    output = protected_output(destination / "streaming-reload")
    fresh = {}
    with fresh_engine(executable, model, checkpoint, template, output,
                      extra_adapters=extras, matched_logits=True) as port:
        tool_checks = check_loaded_tools(port, {ADAPTER_ALIAS: checkpoint, **extras}, examples, output)
        baseline = (("sft", PARENT_ALIAS),) if parent is not None else ()
        for label, alias in (("stock", STOCK_ALIAS), ("stock-repeat", STOCK_ALIAS), *baseline,
                             ("candidate", ADAPTER_ALIAS), *((("resumed", RESUME_ALIAS),) if resume else ())):
            fresh[label] = probe_panel(port, alias, values, episodes, probe_model)
            write_protected(output / f"{label}.json", fresh[label])
    live_start, live_child = (json.loads((root / f"live-{n}.json").read_text()) for n in (0, step))
    baseline_arm = "sft" if parent is not None else "stock"
    gate = serving_gate(live_start, live_child, fresh["resumed" if resume else baseline_arm],
                        fresh["candidate"], fresh["stock"], fresh["stock-repeat"])
    gate["effective_lora_delta_from_start"] = movement
    gate["adapter_tool_checks"] = tool_checks
    write_protected(output / "aggregate.json", gate)
    if gate["outcome"] != "pass":
        raise ValueError("Milestone failed stock separation or live-to-fresh serving parity")
    release_inputs = {}
    for record, updates, end in episodes:
        key = record["id"]
        prefixes = {seq: words for seq, _, words in updates}
        prefixes[end[0]] = updates[-1][2]
        release_inputs[key] = {
            "source": record["source"],
            "prefixes": prefixes,
            ("parent" if parent is not None else "stock"): fresh[baseline_arm][key]["capture"]["events"],
            "candidate": fresh["candidate"][key]["capture"]["events"],
        }
    if parent is not None:
        policy_pins = {"parent_sha256": pins["CAPTION_WARM_SHA256"],
                       "corpus_sha256": pins["CAPTION_EXPANDED_CORPUS_SHA256"],
                       "system_prompt_sha256": pins["CAPTION_SYSTEM_PROMPT_SHA256"]}
    else:
        policy_pins = {"pins": pins}
    write_protected(destination / "checkpoint-review-input.json", {
        "step": step, "checkpoint_sha256": digest(checkpoint / "production.json"),
        **policy_pins,
        "serving_gate_sha256": digest(output / "aggregate.json"), "releases": release_inputs,
    })
    return {"step": step, "serving_gate": "pass", "scripture_review": "pending"}
