"""Generate and score one Naql captioning arm on the frozen Halo panel."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from compare import PANEL_SHA256
from coverage_check import references
from demo_gpu import JOBS, bind_alias, parser_preflight
from demo_replay import DEMO_COMMIT, TIMED_SHA256, VARIANT, load_panel, replay_passage, write_json
from demo_score import INDEX_SHA256, PROMPT_SHA256, final_commentary

DIRECTORY = Path(__file__).resolve().parent


def chat_endpoint(base):
    url = urlsplit(base.rstrip("/"))
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
        raise ValueError("VLLM_SERVER_URL must be an HTTP(S) base URL without credentials, a query or a fragment")
    path = url.path
    if path.endswith("/v1/chat/completions"):
        return url.geturl()
    if not path.endswith("/v1"):
        path += "/v1"
    return url._replace(path=path + "/chat/completions").geturl()


def transport(endpoint):
    def send(payload):
        request = Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=300) as response:
                return response.status, response.read()
        except HTTPError as response:
            with response:
                return response.code, response.read()

    return send


def evaluate(args):
    runtime = DIRECTORY / "runtime"
    halo = runtime / "scripts/halo"
    sys.path[:0] = [str(runtime / "service/modal"), str(halo), str(halo / "latency")]
    from demo_lib import prompt_suffix
    from full_source_index import open_full_index
    from incremental_caption import PROMPT, action_tools

    prompt = PROMPT + prompt_suffix(VARIANT)
    if sha256(prompt.encode()).hexdigest() != PROMPT_SHA256:
        raise ValueError("The caption prompt differs from the frozen demo prompt")

    roster = references(args.inputs / "evaluator-index.jsonl")
    rows = load_panel(args.inputs / "timed-inputs.jsonl")
    if roster.keys() - rows.keys():
        raise ValueError("Frozen commentary IDs are missing from the timed panel")
    index = open_full_index(args.source_index or args.inputs / "sources.sqlite", INDEX_SHA256)
    send = transport(chat_endpoint(args.server_url))
    tools = action_tools()
    parser_preflight(send, args.model, tools, args.seed)
    send_to_model = bind_alias(send, args.model)

    def capture(item):
        episode, (row, digest) = item
        # The original replay uses the arm only as a label. The requested server alias selects the model.
        section = replay_passage(index, row, digest, "stock", send_to_model, seed=args.seed)
        counts = Counter(request["status"] for request in section["requests"])
        failed = counts.keys() - {"stop", "tool_calls", "length"}
        if failed:
            raise RuntimeError(f"Model request failed for {episode}: {', '.join(sorted(failed))}")
        return episode, bool(final_commentary(section)), counts

    coverage = {}
    requests = Counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(capture, item) for item in rows.items()]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                episode, has_text, statuses = future.result()
                if episode in roster:
                    coverage[episode] = has_text
                requests.update(statuses)
                if done % 50 == 0 or done == len(rows):
                    print(f"Replayed {done}/{len(rows)} passages", file=sys.stderr, flush=True)
        finally:
            for future in futures:
                future.cancel()

    found = sum(coverage.values())
    return {
        "model": args.model,
        "seed": args.seed,
        "metric": "final_english_commentary_coverage",
        "unit": "percent",
        "value": 100 * found / len(roster),
        "passages_with_text": found,
        "scored_passages": len(roster),
        "replayed_passages": len(rows),
        "concurrency": args.jobs,
        "request_finishes": dict(sorted(requests.items())),
        "demo_commit": DEMO_COMMIT,
        "harness": "plain",
        "transcript": VARIANT,
        "prompt_sha256": PROMPT_SHA256,
        "inputs_sha256": {
            "evaluator-index.jsonl": PANEL_SHA256,
            "timed-inputs.jsonl": TIMED_SHA256,
            "sources.sqlite": INDEX_SHA256,
        },
        "per_passage_has_text": dict(sorted(coverage.items())),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, help="Model name or adapter alias from vLLM's model catalogue")
    cli.add_argument("--seed", required=True, type=int, help="Seed for each greedy request")
    cli.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000"))
    cli.add_argument("--inputs", type=Path, default=os.environ.get("NAQL_EVAL_INPUTS", DIRECTORY.parent / "private/score-inputs"))
    cli.add_argument("--source-index", type=Path, default=os.environ.get("NAQL_SOURCE_INDEX"))
    cli.add_argument("--jobs", type=int, default=JOBS, help="Concurrent passages (default: %(default)s)")
    cli.add_argument("--output", type=Path, help="Also write the JSON result to a new file")
    args = cli.parse_args()
    if not args.model.strip() or not 1 <= args.jobs <= JOBS:
        cli.error(f"Select a model and set --jobs between 1 and {JOBS}")
    if args.output is not None and (args.output.exists() or not args.output.parent.is_dir()):
        cli.error("--output must be a new file in an existing directory")
    try:
        result = evaluate(args)
        if args.output is not None:
            os.umask(0o077)
            write_json(args.output, result)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"Evaluation failed: {error}\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
