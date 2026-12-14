"""Run private, matched Qwen panel captures through the recorded demo's caption session."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from three_seeds import SEEDS


RUN = "bg194-qwen9b-demo-greedy-20261213"
CONTEXT = 16384
JOBS = 48
CREDIT_LIMIT = Decimal("24")


def archived_source(checkout, commit, target):
    """Package tracked demo runtime code directly from the selected Git object."""
    paths = subprocess.check_output(
        ["git", "-C", str(checkout), "ls-tree", "-r", "--name-only", commit, "scripts/halo"],
        text=True,
    ).splitlines()
    files = [
        path for path in paths
        if path.endswith(".py") and not Path(path).name.startswith("test_")
    ]
    files.extend((
        "service/modal/demo_lib.py",
        "scripts/halo/serving/prompt.txt",
        "replay/punctuation-benchmark/parent-sha256.json",
    ))
    with target.open("xb") as out:
        subprocess.run(
            ["git", "-C", str(checkout), "archive", "--format=tar.gz", commit, *files],
            check=True, stdout=out,
        )


def write_engine_wrapper(wrapper, engine, context, jobs):
    # Keep the fresh engine's matched-LoRA checks. Use the demo's language-only
    # context and prefix caching on both model aliases, with the panel's batching.
    wrapper.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        f"args[args.index('--max-model-len') + 1] = {str(context)!r}\n"
        f"args[args.index('--max-num-batched-tokens') + 1] = {str(context)!r}\n"
        f"args[args.index('--max-num-seqs') + 1] = {str(jobs)!r}\n"
        "args[args.index('--no-enable-prefix-caching')] = '--enable-prefix-caching'\n"
        f"os.execv({engine!r}, [{engine!r}, *args, '--language-model-only', '--enforce-eager'])\n"
    )
    wrapper.chmod(0o700)


def bind_alias(send, alias):
    """Translate the demo alias into the checked paired alias at the transport boundary."""
    def send_to_alias(payload):
        status, raw = send({**payload, "model": alias})
        if status == 200:
            reply = json.loads(raw)
            if reply["model"] != alias:
                raise ValueError("vLLM response did not bind the requested model arm")
            reply["model"] = payload["model"]
            raw = json.dumps(reply, ensure_ascii=False).encode()
        return status, raw

    return send_to_alias


def snapshot_model(panel, pins, work):
    from huggingface_hub import snapshot_download

    snapshot = work / "model"
    snapshot_download(
        panel.MODEL, revision=panel.REVISION, local_dir=snapshot,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
    )
    panel.verify_files(snapshot, {**pins["weight_sha256s"], "config.json": pins["model_config_sha256"]})
    if {path.name for path in snapshot.glob("*.safetensors")} != pins["weight_sha256s"].keys():
        raise ValueError("Unexpected serving weights in the pinned base snapshot")
    return snapshot


def parser_preflight(send, alias, tools, seed):
    status, raw = send({
        "model": alias, "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "lookup_quran"}},
        "messages": [{"role": "user", "content": "Call lookup_quran with first_word_id 0 and last_word_id 3."}],
        "max_tokens": 128, "temperature": 0, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    if status != 200:
        raise ValueError(f"Forced-tool parser preflight failed for {alias}: HTTP {status}")
    response = json.loads(raw)
    [call] = response["choices"][0]["message"]["tool_calls"]
    function = call["function"]
    if (response["model"], function["name"], json.loads(function["arguments"])) != (
        alias, "lookup_quran", {"first_word_id": 0, "last_word_id": 3},
    ):
        raise ValueError(f"Forced-tool parser preflight did not round-trip for {alias}")
    return function


def capture_arm(results, output, role, alias, rows, index, send, settings, deadline):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from time import monotonic, time
    from demo_replay import replay_passage
    from training import paired_qwen9b_panel as panel
    from training.verify_v3_adapter import write_protected

    folder = output / role
    (folder / "traces").mkdir(parents=True)
    per_arm = {
        **settings, "served_alias": alias, "arm": role,
        "adapter_sha256": panel.ADAPTER if role == "trained" else None,
    }
    arm_send = bind_alias(send, alias)
    seed = settings["decode"]["seed"]

    def invoke(item):
        if time() >= deadline - 180:
            raise TimeoutError("A panel replay would overrun its reservation")
        return replay_passage(index, *item, role, arm_send, seed=seed)

    start = monotonic()
    hashes = {}
    with ThreadPoolExecutor(max_workers=JOBS) as pool:
        for future in as_completed([pool.submit(invoke, item) for item in rows]):
            report = future.result()
            name = report["episode_id"] + ".json"
            hashes[name] = write_protected(folder / "traces" / name, report)
            if len(hashes) % 50 == 0:
                print(seed, role, len(hashes), round(monotonic() - start), flush=True)
                results.commit()
    if len(hashes) != 423:
        raise ValueError(f"Expected all 423 {role} traces")
    write_protected(folder / "capture-receipt.json", {
        **per_arm, "complete_replays": len(hashes), "capture_sha256_by_file": hashes,
        "warm_seconds": monotonic() - start, "browser_paints": 0, "optimizer_updates": 0,
    })
    results.commit()


def capture_anchors(results, output, index, send, arms, settings, anchors_sha256):
    from demo_replay import load_saved_demo, replay_passage
    from training import paired_qwen9b_panel as panel
    from training.verify_v3_adapter import write_protected

    anchors_file = panel.ROOT / "assets/demo-anchors.json"
    panel.verify_files(anchors_file.parent, {anchors_file.name: anchors_sha256})
    anchors = load_saved_demo(anchors_file)
    folder = output / "demo-anchors"
    folder.mkdir()
    write_protected(folder / "settings.json", {
        **settings, "anchors_input_sha256": anchors_sha256, "concurrency": 1,
        "scope": "real_demo_recording_anchors_excluded_from_panel_score",
    })
    for role, alias in arms:
        arm = folder / role
        arm.mkdir()
        transport = bind_alias(send, alias)
        hashes = {}
        for anchor in anchors:
            result = replay_passage(index, *anchor, role, transport)
            name = f"{result['start_ms']:09d}.json"
            hashes[name] = write_protected(arm / name, result)
        if len(hashes) != 3:
            raise ValueError("Expected all three matched demo anchor traces")
        write_protected(arm / "capture-receipt.json", {
            "arm": role, "anchor_input_sha256": anchors_sha256, "seed": settings["decode"]["seed"],
            "capture_sha256_by_file": hashes, "complete_replays": len(hashes),
        })
        results.commit()


def capture_pair(results, output, work, seed, deadline, source_archive_sha256, anchors_sha256):
    from demo_lib import chat_payload, prompt_suffix
    from demo_replay import DEMO_COMMIT, DEMO_SEED, VARIANT, load_panel, loopback
    from full_source_index import open_full_index
    from incremental_caption import PROMPT, action_tools
    from training import paired_qwen9b_panel as panel
    from training.verify_v3_adapter import ADAPTER_ALIAS, STOCK_ALIAS, fresh_engine, vllm_version, write_protected

    root = panel.ROOT
    assets = root / "assets"
    panel.verify_files(assets, {**panel.PANEL_ASSETS, "demo-source.tar.gz": source_archive_sha256})
    panel.verify_installed(root / "native", root / "serving/scripts/halo")
    pins = json.loads((assets / "pins.json").read_bytes())
    fit = Path("/fit") / panel.FIT
    panel.validate_fit(fit, pins)
    template = fit / "chat.jinja"
    panel.verify_files(fit, {"chat.jinja": pins["chat_template_sha256"]})
    index = open_full_index(Path("/source/sources.sqlite"), panel.INDEX)
    rows = list(load_panel(Path("/validation" + panel.INPUT)).values())

    engine = "/opt/eval-engine/bin/vllm"
    runtime = vllm_version(engine)
    wrapper = work / "vllm-demo"
    write_engine_wrapper(wrapper, engine, CONTEXT, JOBS)
    snapshot = snapshot_model(panel, pins, work)

    prompt = PROMPT + prompt_suffix(VARIANT)
    tools = action_tools()
    payload = chat_payload([{"role": "system", "content": prompt}], tools)
    if (payload["temperature"], payload["seed"], payload["max_tokens"], payload["chat_template_kwargs"]) != (
        0, DEMO_SEED, 1024, {"enable_thinking": False},
    ):
        raise ValueError("Demo generation settings changed")
    settings = {
        "demo_commit": DEMO_COMMIT, "demo_source_sha256": source_archive_sha256,
        "replay_code_sha256": panel.digest(root / "native/demo_replay.py"),
        "fit_run": panel.FIT, "model": panel.MODEL, "model_revision": panel.REVISION,
        "prompt_sha256": sha256(prompt.encode()).hexdigest(), "input_sha256": panel.TIMED,
        "source_index_sha256": panel.INDEX, "native_worker_sha256": panel.NATIVE,
        "serving_worker_sha256": panel.SERVING, "chat_template_sha256": pins["chat_template_sha256"],
        "checkpoint_sha256": panel.CHECKPOINT, "direction_sha256": panel.DIRECTION,
        "quran_display_policy": "demo_plain", "harness": "plain", "transcript": VARIANT,
        "concurrency": JOBS, "clock": "source_clock_plus_recorded_nano_service",
        "vllm_version": runtime, "gpu": "H200", "paired_same_engine": True,
        "decode": {
            "context": CONTEXT, "dtype": "bfloat16", "reasoning": False, "tensor_parallel": 1,
            "seed": seed, "temperature": 0, "top_p": 1, "turn_token_cap": 1024,
            "episode_token_cap": None, "replays_per_passage": 1,
        },
    }
    write_protected(output / "settings.json", settings)
    results.commit()

    arms = (("stock", STOCK_ALIAS), ("trained", ADAPTER_ALIAS))
    with fresh_engine(str(wrapper), snapshot, fit / "checkpoint-30", template, output, matched_logits=True) as port:
        send = loopback(port)
        probes = {alias: parser_preflight(send, alias, tools, seed) for _, alias in arms}
        write_protected(output / "parser-preflight.json", probes)
        results.commit()
        # Reverse the arm order on the middle repeat to avoid confounding warm state with model identity.
        for role, alias in (arms[::-1] if seed == SEEDS[1] else arms):
            capture_arm(results, output, role, alias, rows, index, send, settings, deadline)
        if seed == DEMO_SEED:
            capture_anchors(results, output, index, send, arms, settings, anchors_sha256)


def gpu_worker(results, run, source_archive_sha256, anchors_sha256, seed, deadline):
    from datetime import datetime, timezone
    import tarfile
    from training.verify_v3_adapter import write_protected

    os.umask(0o077)
    output = Path("/results") / run / str(seed)
    output.mkdir(parents=True)
    code = 1
    try:
        with TemporaryDirectory() as folder:
            capture_pair(results, output, Path(folder), seed, deadline, source_archive_sha256, anchors_sha256)
        with tarfile.open(output / "captures.tar.gz", "w:gz", compresslevel=3) as tar:
            for item in ("settings.json", "parser-preflight.json", "stock", "trained"):
                tar.add(output / item, arcname=item)
        if (output / "demo-anchors").is_dir():
            with tarfile.open(output / "demo-anchors.tar.gz", "w:gz", compresslevel=3) as tar:
                tar.add(output / "demo-anchors", arcname="demo-anchors")
        code = 0
        return code
    finally:
        write_protected(output / "terminal.json", {
            "run_id": run, "seed": seed, "exit_code": code, "optimizer_updates": 0,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        })
        results.commit()


def supervise_demo(worker, results, run, seeds, source_archive_sha256, anchors_sha256, deadline):
    root = Path("/results") / run
    root.mkdir(exist_ok=False)
    results.commit()
    calls = {
        seed: worker.spawn(results, run, source_archive_sha256, anchors_sha256, seed, deadline)
        for seed in seeds
    }
    (root / "calls.json").write_text(json.dumps({seed: call.object_id for seed, call in calls.items()}))
    results.commit()
    statuses = {}
    for seed, call in calls.items():
        try:
            statuses[seed] = call.get()
        except Exception as error:
            print(seed, type(error).__name__, flush=True)
            statuses[seed] = 1
    code = int(any(statuses.values()))
    (root / "terminal.json").write_text(json.dumps({"run_id": run, "exit_code": code, "seeds": statuses}))
    results.commit()
    return code


def launch(modal, panel, plan, cost, assets, source_archive, anchors):
    panel.check_workspace()
    control, source, fit, results = [
        modal.Volume.from_name(name, version=2, environment_name="main")
        for name in (panel.CONTROL, panel.SOURCE, panel.FIT_RESULTS, panel.RESULTS)
    ]
    run = plan["run_id"]
    if any(path.path.strip("/") == run for path in results.listdir("/")):
        raise ValueError("The private results path already exists")
    pins = json.loads((assets / "pins.json").read_bytes())
    fit_files = {**panel.FIT_FILES, "chat.jinja": pins["chat_template_sha256"]}
    for volume, name, expected in (
        (control, panel.INPUT, panel.TIMED),
        (source, "/sources.sqlite", panel.INDEX),
        *((fit, f"/{panel.FIT}/{path}", digest) for path, digest in fit_files.items()),
    ):
        observed = sha256()
        for chunk in volume.read_file(name):
            observed.update(chunk)
        if observed.hexdigest() != expected:
            raise ValueError(f"Remote bytes differ for {name}")
    print("Verified frozen inputs, source index, checkpoint and demo fit template", flush=True)

    app = modal.App(run)
    root = panel.ROOT
    image = modal.Image.from_registry(panel.IMAGE).entrypoint([]).run_commands(
        "python -m pip install --no-cache-dir modal==1.7.0",
        "uv venv --python $(command -v python) /opt/eval-engine",
        "uv pip install --python /opt/eval-engine/bin/python vllm==0.32.0",
        "uv pip install --python /opt/eval-engine/bin/python --no-deps nvidia-nccl-cu13==2.31.2",
    )
    for name in panel.PANEL_ASSETS:
        image = image.add_local_file(assets / name, str(root / "assets" / name), copy=True)
    image = image.run_commands(
        f"mkdir -p {root}/native {root}/serving",
        f"tar -xzf {root}/assets/native-worker.tgz -C {root}/native",
        f"tar -xzf {root}/assets/worker.tgz -C {root}/serving",
        f"chmod 700 {root}/assets/quran-detect",
    )
    for name in ("paired_qwen9b_panel.py", "modal_halo.py", "provider_pricing.py"):
        image = image.add_local_file(
            Path(panel.__file__).with_name(name), str(root / "native/training" / name), copy=True,
        )
    image = image.add_local_file(
        source_archive, str(root / "assets/demo-source.tar.gz"), copy=True,
    ).run_commands(f"mkdir {root}/demo && tar -xzf {root}/assets/demo-source.tar.gz -C {root}/demo")
    image = image.add_local_file(
        Path(__file__).with_name("demo_replay.py"), str(root / "native/demo_replay.py"), copy=True,
    )
    image = image.add_local_file(anchors, str(root / "assets/demo-anchors.json"), copy=True)
    halo = root / "demo/scripts/halo"
    image = image.env({
        "PYTHONPATH": f"{root}/demo/service/modal:{halo}:{halo}/latency:{root}/native:{root}/serving/scripts/halo",
    })
    timeout = plan["job_minutes"] * 60
    worker = app.function(
        image=image, gpu="H200", cpu=panel.CPU, memory=panel.GIB * 1024, include_source=False,
        timeout=timeout, startup_timeout=panel.STARTUP_SECONDS, scaledown_window=2,
        retries=0, max_containers=len(SEEDS), serialized=True,
        volumes={"/validation": control.with_mount_options(read_only=True),
                 "/source": source.with_mount_options(read_only=True),
                 "/fit": fit.with_mount_options(read_only=True), "/results": results},
    )(gpu_worker)
    parent = app.function(
        image=modal.Image.debian_slim(python_version="3.12"), cpu=1, memory=2048,
        include_source=False, timeout=timeout + panel.STARTUP_SECONDS, scaledown_window=2,
        retries=0, max_containers=1, serialized=True, volumes={"/results": results},
    )(supervise_demo)
    return panel.dispatch(
        modal, plan, cost, app, parent,
        (worker, results, run, SEEDS, panel.digest(source_archive), panel.digest(anchors)), detach=True,
    )


def main():
    import modal
    from demo_replay import DEMO_COMMIT, configure_source, load_saved_demo
    from training import paired_qwen9b_panel as panel

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("funding", type=Path)
    cli.add_argument("demo_checkout", type=Path)
    cli.add_argument("anchors", type=Path)
    cli.add_argument("--run", default=RUN)
    cli.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    configure_source(args.demo_checkout.resolve())
    load_saved_demo(args.anchors)
    bundle = Path(os.environ["BUNDLE"])
    assets = bundle / "assets"
    panel.verify_files(assets, panel.PANEL_ASSETS)
    panel.validate_fit(bundle / "fit", json.loads((assets / "pins.json").read_bytes()))
    plan = {
        **json.loads(args.funding.read_bytes()), "run_id": args.run,
        "workspace": "timeleft", "environment": "main",
    }
    cost = panel.credit_plan(plan, len(SEEDS), cpu=25, memory_gib=194, require_validation=False)
    if Decimal(cost["fit_usd"]) + Decimal(cost["storage_and_egress_usd"]) > CREDIT_LIMIT:
        raise ValueError("Compute and I/O would exceed the $24 replay allowance")
    with TemporaryDirectory() as folder:
        source_archive = Path(folder) / "demo-source.tar.gz"
        archived_source(args.demo_checkout, DEMO_COMMIT, source_archive)
        print(json.dumps({
            "run": args.run, "seeds": SEEDS, "temperature": 0, "cost": cost,
            "demo_commit": DEMO_COMMIT, "source_sha256": panel.digest(source_archive),
            "anchors_sha256": panel.digest(args.anchors),
            "runner_sha256": panel.digest(Path(__file__)),
        }), flush=True)
        if args.submit:
            raise SystemExit(launch(modal, panel, plan, cost, assets, source_archive, args.anchors))


if __name__ == "__main__":
    main()
