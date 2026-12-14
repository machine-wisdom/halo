"""Evaluate stochastic stock and scripted controls without constructing a trainer."""

from time import monotonic
import json
from random import Random

from full_source_index import open_full_index
from incremental_caption import action_tools
from passage_run import request
from training.production_grpo import summarize_groups
from training.stock_grpo import CALIBRATION_EPISODES, CALIBRATION_SEED, lookup_variation, step_zero_status
from training.stock_runtime import grade_stock, meaning_episode, stock_driver
from training.streaming_reward import project_references
from training.verify_v3_adapter import write_protected


def replay(index, record, settings, exp, policy, *, clock=monotonic):
    driver = stock_driver(record, index, settings["quotation_config"], exp)
    driver.advance()
    while not driver.session.closed:
        session = driver.session
        request_messages = driver.request()
        start = clock()
        response = policy(request_messages, session)
        driver.accept(response, duration_ms=(clock() - start) * 1000)
        if not session.active:
            driver.advance()
    return driver


def score(driver, score_pairs, *, trace=False):
    record = driver.episode
    refs = project_references(record, record["word_updates"][-1]["words"])
    grade = grade_stock(driver, refs, score_pairs, trace=trace)
    scripture = grade["scripture"]
    counts = scripture["counts"]
    visible = sorted({(event["kind"], event["source_id"], event["edition"], event["start"] - event.get("source_start", 0))
                      for event in driver.capture()["events"]
                      if event["status"] == "verified" and (event.get("english") or event.get("verified_wording"))
                      and event.get("source_id") and event.get("edition")})
    result = {"scripture_reward": scripture["scripture_reward"], "visible": visible,
            "lookup_calls": counts.get("lookup_calls", 0), "unsafe_displays": grade["unsafe_total"],
            "verified_occurrences": counts.get("verified_occurrences", 0),
            "verified_lookup_keys": scripture["verified_lookup_keys"],
            "verified_lookup_outcomes": scripture["verified_lookup_outcomes"],
            "verified_wording_displays": counts.get("verified_wording_displays", 0),
            "lookup_coverage": scripture["lookup_coverage"], "english_coverage": scripture["content_coverage"],
            "meaning_components": grade["meaning_components"],
            "raw": grade["reward"], "normalized": grade["normalized"]}
    if trace:
        result["per_call"] = scripture["lookup_trace"]
        weights = driver.settings["reward_weights"]
        result["lookup_call_cost"] = result["lookup_calls"] * weights["call"]
        result["unsafe_display_cost"] = result["unsafe_displays"] * weights["unsafe"]
    return result


def stochastic_policy(model, seed, values):
    remaining = values["rollout_max_episode_tokens"]

    def policy(messages, _):
        nonlocal remaining
        if remaining <= 0:
            return None
        response = request(8000, {"model": model, "messages": messages, "tools": action_tools(), "tool_choice": "auto",
                                  "seed": seed, "temperature": values["rollout_temperature"],
                                  "max_tokens": min(remaining, values["rollout_max_tokens"]),
                                  "chat_template_kwargs": {"enable_thinking": False}})
        if response["model"] != model:
            raise ValueError("Step zero did not use the pinned stock server")
        choice, = response["choices"]
        remaining -= response["usage"]["completion_tokens"]
        if choice["finish_reason"] not in ("stop", "tool_calls"):
            return None
        return choice["message"]

    return policy


WAIT = {"content": "WAIT"}


def scripted(mode, scripted_calls=()):
    def policy(_, session):
        sequence = session.snapshot["block_sequence"]
        if session.snapshot["turns"] or mode == "never":
            return WAIT
        if mode == "always":
            from offline_caption import MAX_HINT_WORDS

            end = len(session.words)
            spans = [(kind, max(0, end - MAX_HINT_WORDS), end) for kind in ("quran", "hadith")] if end else []
        else:
            spans = [(call["kind"], call["start"], call["end"]) for call in scripted_calls if call["sequence"] == sequence]
        if not spans:
            return WAIT
        return {"tool_calls": [
            {"id": f"control-{sequence}-{i}", "type": "function", "function": {
                "name": f"lookup_{kind}", "arguments": json.dumps({"first_word_id": start, "last_word_id": end - 1}),
            }} for i, (kind, start, end) in enumerate(spans)
        ]}

    return policy


def group_report(record, grades, call_cost):
    identity = (record["id"], record["source"], record["provenance"]["family_id"])
    summary, = summarize_groups([(identity, True, row["normalized"]) for row in grades], len(grades))
    actions = {(tuple(row["visible"]), tuple(map(tuple, row["verified_lookup_keys"]))) for row in grades}
    outcomes = [row["verified_lookup_outcomes"] for row in grades]
    calls = {row["lookup_calls"] for row in grades}
    before_call_cost = {round(row["raw"] + call_cost * row["lookup_calls"], 10) for row in grades}
    return {"episode_id": record["id"], "samples": len(grades), "tied": summary["degenerate"],
            "verified_action_variation": len(actions) > 1 and any(row["verified_lookup_keys"] for row in grades),
            "verified_lookup_variation": lookup_variation(outcomes),
            "verified_lookup_outcomes": outcomes,
            "verified_lookups": sum(map(len, outcomes)),
            "lookup_coverage": sum(row["lookup_coverage"] for row in grades),
            "call_only_variation": len(actions) == len(before_call_cost) == 1 and len(calls) > 1,
            "lookup_calls": sum(row["lookup_calls"] for row in grades),
            "lookup_samples": sum(row["lookup_calls"] > 0 for row in grades),
            "unsafe_displays": sum(row["unsafe_displays"] for row in grades),
            "verified_wording_displays": sum(row["verified_wording_displays"] for row in grades),
            "verified_occurrences": sum(row["verified_occurrences"] for row in grades)}


def write_rollout_trace(destination, driver, grade, seed):
    """Protect the raw call responses, receipts and their listener outcomes for inspection."""
    capture = driver.capture()
    segment_sizes = {row["sequence"]: row["word_end"] for row in driver.episode["sweep_segments"]}
    return write_protected(destination, {
        "episode_id": driver.episode["id"], "seed": seed, "score": grade,
        "attempts": [{"attempt": row["attempt"], "block_sequence": row["block_sequence"], "status": row["status"],
                      "heard_word_count": segment_sizes[row["block_sequence"]], "turns": row["turns"]}
                     for row in capture["attempts"]],
        "receipts": capture["receipts"], "events": capture["events"],
    })


def evaluate(values, exp, pins, pool, controls, destination, model, base):
    from training.commentary_scorer import CommentaryScorer

    settings = values["environment_kwargs"]
    if settings["stock_experiment"] != exp:
        raise ValueError("Step-zero serving config differs from the frozen stock experiment")
    seed = values["seed"]
    count = exp["trajectories_per_passage"]
    sampled = Random(seed).sample(sorted(pool, key=lambda r: r["id"]), 8)
    if (seed != CALIBRATION_SEED or count != 4
            or tuple(row["id"] for row in sampled) != CALIBRATION_EPISODES):
        raise ValueError("Step zero requires the original seed, eight passages and four draws per passage")
    index = open_full_index(settings["source_path"], settings["source_sha256"])
    score_pairs = CommentaryScorer(settings["scorer_dir"]).score_streaming
    start = monotonic()
    controlled = []
    for control in controls:
        row, kind = meaning_episode(control["record"]), control["kind"]
        runs = {arm: replay(index, row, settings, exp, scripted(arm, control.get("calls", ())), clock=lambda: 0)
                for arm in ("never", "always", "selective")}
        results = {name: score(driver, score_pairs) for name, driver in runs.items()}
        observed = runs["selective"].capture()
        matches = sorted({(kind, source, edition) for kind, source, edition, _ in results["selective"]["visible"]})
        expected = sorted({tuple(row[:3]) for row in control["expected_verified"]})
        expectation = matches == expected
        if kind == "first_segment_release":
            expectation &= any(event["block_sequence"] == 0 and event["status"] == "verified"
                               and event.get("english") for event in observed["events"])
        if kind == "unresolved_expiry":
            expectation &= bool(observed["policy_clock"]["expired_spans"]) and not results["selective"]["visible"]
        controlled.append({"kind": kind, "episode_id": row["id"], **{arm: grade["scripture_reward"]
                           for arm, grade in results.items()}, "expectation_pass": expectation,
                           "unsafe_displays": sum(result["unsafe_displays"] for result in results.values()),
                           "verified_occurrences": results["selective"]["verified_occurrences"],
                           "verified_displays_by_arm": {arm: len(grade["visible"]) for arm, grade in results.items()},
                           "calls": {arm: grade["lookup_calls"] for arm, grade in results.items()}})
    groups = []
    traces = {}
    for offset, row in enumerate(sampled):
        grades = []
        for ordinal in range(count):
            draw_seed = seed + offset * count + ordinal
            driver = replay(index, row, settings, exp, stochastic_policy(model, draw_seed, values))
            grade = score(driver, score_pairs, trace=True)
            name = f"rollout-{offset:02d}-{ordinal:02d}.json"
            traces[name] = write_rollout_trace(destination / name, driver, grade, draw_seed)
            grades.append(grade)
        groups.append(group_report(row, grades, exp["reward_weights"]["call"]))
    reports = {"stochastic": groups, "controls": controlled}
    passed = step_zero_status(reports)
    write_protected(destination / "step-zero.json", {
        "pins": pins, "stock_base": base, "optimizer_updates": 0, "reports": reports,
        "elapsed_seconds": monotonic() - start, "outcome": "pass" if passed else "stop",
        "rollout_trace_sha256": traces,
    })
    return passed
