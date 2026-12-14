"""Run the matched #194 comparisons on three independent H200s."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

RUN = "bg194-qwen9b-seeds-20261213"
SEEDS = (20261208, 20261209, 20261210)


def gpu_worker(results, run, seed, deadline):
    from datetime import datetime, timezone
    from tempfile import TemporaryDirectory
    import tarfile
    from training import paired_qwen9b_panel as p
    from training.verify_v3_adapter import write_protected
    from sample import capture_pair

    os.umask(0o077)
    output = Path("/results") / run / str(seed)
    output.mkdir(parents=True)
    code = 1
    try:
        p.verify_files(p.ROOT / "assets", p.PANEL_ASSETS)
        with TemporaryDirectory() as folder:
            capture_pair(results, deadline, output, Path(folder), seed)
        with tarfile.open(output / "captures.tar.gz", "w:gz", compresslevel=3) as tar:
            for item in ("settings.json", "parser-preflight.json", "stock", "trained"):
                tar.add(output / item, arcname=item)
        code = 0
        return code
    finally:
        write_protected(output / "terminal.json", dict(run_id=run, seed=seed, exit_code=code,
                        optimizer_updates=0, completed_at=datetime.now(timezone.utc).isoformat()))
        results.commit()


def supervise(worker, results, run, seeds, deadline):
    root = Path("/results") / run
    root.mkdir(exist_ok=False)
    results.commit()
    calls = {s: worker.spawn(results, run, s, deadline) for s in seeds}
    (root / "calls.json").write_text(json.dumps({s: c.object_id for s, c in calls.items()}))
    results.commit()
    status = {}
    for s, c in calls.items():
        try:
            status[s] = c.get()
        except Exception as exc:
            print(s, type(exc).__name__, flush=True)
            status[s] = 1
    code = int(any(status.values()))
    (root / "terminal.json").write_text(json.dumps(dict(run_id=run, exit_code=code, seeds=status)))
    results.commit()
    return code


def main():
    import modal
    from training import paired_qwen9b_panel as p

    parser = argparse.ArgumentParser()
    parser.add_argument("funding", type=Path)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--run", default=RUN)
    args = parser.parse_args()
    run = args.run
    bundle = Path(os.environ["BUNDLE"])
    assets = bundle / "assets"
    p.verify_files(assets, p.PANEL_ASSETS)
    p.validate_fit(bundle / "fit", json.loads((assets / "pins.json").read_bytes()))
    plan = {**json.loads(args.funding.read_bytes()), "run_id": run, "workspace": "timeleft", "environment": "main"}
    cost = p.credit_plan(plan, len(SEEDS), cpu=25, memory_gib=194, require_validation=False)
    print(json.dumps(dict(run=run, seeds=SEEDS, cost=cost, runner=p.digest(Path(__file__)),
                          sample=p.digest(Path(__file__).with_name("sample.py")))), flush=True)
    if not args.submit:
        return
    p.check_workspace()
    control, source, fit, results = [modal.Volume.from_name(name, version=2, environment_name="main")
                                   for name in (p.CONTROL, p.SOURCE, p.FIT_RESULTS, p.RESULTS)]
    if any(x.path.strip("/") == run for x in results.listdir("/")):
        raise ValueError("Pick an unused run id")
    for volume, name, expected in ((control, p.INPUT, p.TIMED), (source, "/sources.sqlite", p.INDEX),
                                   *((fit, f"/{p.FIT}/{path}", value) for path, value in p.FIT_FILES.items())):
        check = sha256()
        for chunk in volume.read_file(name):
            check.update(chunk)
        if check.hexdigest() != expected:
            raise ValueError(f"Remote bytes differ for {name}")
    print("Verified frozen inputs, source index and checkpoint", flush=True)
    app = modal.App(run)
    image = modal.Image.from_registry(p.IMAGE).entrypoint([]).run_commands(
        'python -m pip install --no-cache-dir modal==1.7.0',
        'uv venv --python $(command -v python) /opt/eval-engine',
        'uv pip install --python /opt/eval-engine/bin/python vllm==0.32.0',
        'uv pip install --python /opt/eval-engine/bin/python --no-deps nvidia-nccl-cu13==2.31.2')
    for name in p.PANEL_ASSETS:
        image = image.add_local_file(assets/name, str(p.ROOT/'assets'/name), copy=True)
    image = image.run_commands(f'mkdir -p {p.ROOT}/native {p.ROOT}/serving',
                               f'tar -xzf {p.ROOT}/assets/native-worker.tgz -C {p.ROOT}/native',
                               f'tar -xzf {p.ROOT}/assets/worker.tgz -C {p.ROOT}/serving',
                               f'chmod 700 {p.ROOT}/assets/quran-detect')
    for name in ("paired_qwen9b_panel.py", "modal_halo.py", "provider_pricing.py"):
        image = image.add_local_file(Path(p.__file__).with_name(name), str(p.ROOT/"native/training"/name), copy=True)
    image = image.env({"PYTHONPATH": f"{p.ROOT}/native:{p.ROOT}/serving/scripts/halo"})
    image = image.add_local_file(Path(__file__).with_name("sample.py"), str(p.ROOT/"native/sample.py"), copy=True)
    timeout = plan["job_minutes"] * 60
    worker = app.function(image=image, gpu="H200", cpu=p.CPU, memory=p.GIB*1024, include_source=False,
                          timeout=timeout, startup_timeout=p.STARTUP_SECONDS, scaledown_window=2,
                          retries=0, max_containers=len(SEEDS), serialized=True,
                          volumes={"/validation":control.with_mount_options(read_only=True),
                                   "/source":source.with_mount_options(read_only=True),
                                   "/fit":fit.with_mount_options(read_only=True), "/results":results})(gpu_worker)
    parent = app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=1, memory=2048,
                          include_source=False, timeout=timeout+p.STARTUP_SECONDS, scaledown_window=2,
                          retries=0, max_containers=1, serialized=True, volumes={"/results":results})(supervise)
    raise SystemExit(p.dispatch(modal, plan, cost, app, parent, (worker, results, run, SEEDS), detach=True))


if __name__ == "__main__":
    main()
