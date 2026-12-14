# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.15.0", "transformers==5.24.1", "sentencepiece", "protobuf"]
# ///
"""Regrade Naql outputs, run live evaluation, or start the vLLM companion."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import shutil

SHA = "e2a900f6e98e394f78b08142bebddd12f8bb2facf9e90df7dd62fdfb07b5074e"
ARCHIVE = f"releases/naql-eval-{SHA[:16]}.zip"
REPO = "younos/Naql-Halo-Dataset"
TIMED_INPUTS_SHA = "e4871e4b7d9c06ea260ed38cc63e1c682da8ad7e64f11d7df497a5dab8b958c8"


def package():
    from huggingface_hub import hf_hub_download
    local = Path(__file__).resolve().parent / ARCHIVE
    path = local if local.is_file() else Path(hf_hub_download(
        REPO, ARCHIVE, revision="2ca5820b495272d1516933cb22ed44167d2fb65a", repo_type="dataset", token=False))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Evaluation release checksum mismatch")
    return data


def run():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    args = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="naql-eval-") as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(package())) as z:
            # Keep execution local to the checkout. Only frozen data comes from the archive.
            z.extractall(work, members=[n for n in z.namelist() if n.startswith("evaluation/data/")])
        shutil.copytree(Path(__file__).resolve().parent / "naql", work / "evaluation",
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        directory = work / "evaluation"
        sys.path.insert(0, str(directory))

        if args[:1] == ["--serve"]:
            from serve import main as serve

            return serve(args[1:])

        def evaluate():
            return subprocess.run([sys.executable, "-B", str(directory / "eval.py"), *args]).returncode

        if "-h" in args or "--help" in args:
            code = evaluate()
            print("Companion mode in the Halo vLLM image: --serve [--host HOST] [--port PORT]\n"
                  "Use --prepare-only to materialize replay inputs and citations without running inference.")
            return code
        if not args or "--regrade-all" in args or "--regrade" in args:
            return evaluate()

        def supplied(flag):
            return any(arg.partition("=")[0] == flag for arg in args)

        if "--prepare-only" not in args and not (supplied("--model") and supplied("--seed")):
            return evaluate()

        cache = Path(os.getenv("NAQL_CACHE", Path.home() / ".cache/naql-halo/v1")).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        if not supplied("--timed-inputs"):
            timed = work / "timed-inputs.jsonl"
            subprocess.run([sys.executable, "-B", str(directory / "prepare_timed_inputs.py"),
                            "--dataset-cache", str(cache / "dataset"), "--output", str(timed)],
                           check=True, stdout=sys.stderr)
            if hashlib.sha256(timed.read_bytes()).hexdigest() != TIMED_INPUTS_SHA:
                raise ValueError("Unexpected ASR replay inputs")
            args.extend(["--timed-inputs", str(timed)])
        if not supplied("--source-index") and not os.getenv("NAQL_SOURCE_INDEX"):
            source = cache / "sources"
            if not source.is_dir():
                subprocess.run([sys.executable, "-B", str(directory / "citations/prepare.py"), str(source)],
                               check=True, stdout=sys.stderr)
            from citations.prepare import open_replay_index
            open_replay_index(source)
            args.extend(["--source-index", str(source)])
        if "--prepare-only" in args:
            print("Prepared replay resources. No inference was run.")
            return 0
        return evaluate()


if __name__ == "__main__":
    raise SystemExit(run())
