"""Verify frozen Nano blocks and assemble local inputs for live Naql replay."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


DAR_ARCHIVE_SHA256 = "02b497b6bcc990584c26713c6c69007bbc2cbb28229d45bd6232ea10f9551239"
MANIFEST_SHA256 = "aec5a699e3d4f1576f73e3c3cbc23bda95fce9555d084a2a84aaa8ecf5cc3e61"
DATASET_REVISION = "97647041114bd97e2e102ca472950c816bfea53c"
DATASET_URL = f"https://huggingface.co/datasets/younos/Naql-Halo-Dataset/resolve/{DATASET_REVISION}"
DATASET_FILES = {
    "dar-asr.zip": DAR_ARCHIVE_SHA256,
    "ali-evaluation-pointers.jsonl": "5711069fc732a3ce04f977b303222ee6148e57cac297a3a190c689645f3b434e",
    "sat-evaluation-pointers.jsonl": "8dcd055c2c2a4d185148955b1976180dafb0217c8885191ec95a6760ceb6a764",
    "publisher-sources.json": "57b9c6635340f9d9dff935b32aa968856cb66f4769cac4eee2c950774bcdff17",
    "reconstruct_asr.py": "5d32b388413adb13e841830423954cdd9383e8d484c8c5471b830b3bcd5e5066",
}
HEAD = ("recognizer", "revision", "rate", "block_ms", "overlap_ms")
CLOCK = ("sequence", "start_ms", "end_ms", "end_of_stream",
         "speech_boundary", "arrival_ms", "local_decode_ms")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def read_verified(path, sha):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != sha:
        raise ValueError(f"SHA-256 does not match the frozen release for {path.name}")
    return raw


def rows(raw, id_field):
    result = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row[id_field]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Missing or repeated episode ID in {id_field}")
        result[key] = row
    return result


def read_local_decodes(paths):
    found = {}
    for path in paths:
        new = rows(path.read_bytes(), "id")
        if found.keys() & new.keys():
            raise ValueError(f"Overlapping episode IDs in decoded inputs at {path}")
        found.update(new)
    return found


def dataset_file(cache, name):
    path = cache / name
    expected = DATASET_FILES[name]
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.is_file():
        with urlopen(f"{DATASET_URL}/{name}", timeout=120) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Downloaded dataset file differs from the pinned release: {name}")
        with TemporaryDirectory(dir=cache) as work:
            temporary = Path(work) / name
            temporary.write_bytes(raw)
            temporary.replace(path)
    read_verified(path, expected)
    return path


def reconstruct(cache, source_root, episodes):
    if not episodes:
        return {}
    for name in DATASET_FILES:
        if name != "dar-asr.zip":
            dataset_file(cache, name)
    with TemporaryDirectory() as work:
        output = Path(work) / "reconstructed.jsonl"
        cmd = [sys.executable, "-B", str(cache / "reconstruct_asr.py"),
               str(cache / "ali-evaluation-pointers.jsonl"), str(cache / "sat-evaluation-pointers.jsonl"),
               "--source-root", str(source_root), "--download", "--output", str(output)]
        for episode in episodes:
            cmd.extend(("--id", episode))
        subprocess.run(cmd, check=True)
        return read_local_decodes([output])


def check_words(block, key, words):
    if (type(words) is not list or any(type(word) is not str or word.split() != [word] for word in words)
            or sha256(encode(words)).hexdigest() != block["word_sha256"]):
        raise ValueError(f"ASR words differ for {key} block {block['sequence']}")


def materialize(manifest, dar_archive, decoded, episode_ids=None):
    selected = set(episode_ids) if episode_ids else set(manifest)
    if selected - manifest.keys() or episode_ids and len(episode_ids) != len(selected):
        raise ValueError("Each --episode must name a distinct frozen public evaluation ID")
    unknown = decoded.keys() - {key for key, row in manifest.items() if row["source"] != "dar"}
    if unknown:
        raise ValueError("Decoded file contains IDs outside the Ali Gomaa and SAT evaluation inputs")
    for key, row in manifest.items():
        if key not in selected:
            continue
        dar = row["source"] == "dar"
        captured = (dar_archive if dar else decoded).get(key)
        if captured is None:
            raise ValueError(f"Missing locally reconstructed ASR for {key}")
        if dar and any(captured[name] != row[name] for name in HEAD):
            raise ValueError(f"DAR recognizer parameters differ for {key}")
        blocks = []
        for expected, actual in zip(row["blocks"], captured["blocks"], strict=True):
            if actual["sequence"] != expected["sequence"] or any(
                name in actual and expected[name] != actual[name] for name in CLOCK
            ):
                raise ValueError(f"Replay coordinates differ for {key} block {expected['sequence']}")
            words = actual["words"]
            check_words(expected, key, words)
            blocks.append({**{name: expected[name] for name in CLOCK}, "words": words})
        yield {"episode_id": key, **{name: row[name] for name in HEAD},
               "composite": row["composite"], "blocks": blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).resolve().parent / "data/timed-input-manifest.jsonl")
    parser.add_argument("--dar-archive", type=Path)
    parser.add_argument("--ali-sat-asr", type=Path, action="append", default=[])
    parser.add_argument("--dataset-cache", type=Path, help="Download or reuse pinned Naql dataset assets here")
    parser.add_argument("--reconstruct-from", type=Path,
                        help="Reconstruct missing Ali Gomaa and SAT inputs using this publisher file cache")
    parser.add_argument("--episode", action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = rows(read_verified(args.manifest, MANIFEST_SHA256), "episode_id")
    selected = args.episode or list(manifest)
    if set(selected) - manifest.keys() or len(selected) != len(set(selected)):
        parser.error("Each --episode must name a distinct frozen public evaluation ID")
    if args.reconstruct_from and not args.dataset_cache:
        parser.error("--reconstruct-from requires --dataset-cache")
    try:
        dar = args.dar_archive
        if not dar and args.dataset_cache and any(manifest[key]["source"] == "dar" for key in selected):
            dar = dataset_file(args.dataset_cache, "dar-asr.zip")
        dar_archive = {}
        if dar:
            with ZipFile(BytesIO(read_verified(dar, DAR_ARCHIVE_SHA256))) as archive:
                dar_archive = rows(archive.read("evaluation.jsonl"), "episode_id")
        default = Path(__file__).resolve().parent / "data/ali-sat-evaluation-asr.jsonl"
        decodes = args.ali_sat_asr or ([default] if default.is_file() and not args.reconstruct_from else [])
        decoded = read_local_decodes(decodes)
        if args.reconstruct_from:
            missing = [key for key in selected if manifest[key]["source"] != "dar" and key not in decoded]
            decoded.update(reconstruct(args.dataset_cache, args.reconstruct_from, missing))
        result = list(materialize(manifest, dar_archive, decoded, args.episode))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    with open(args.output, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as output:
        for row in result:
            output.write(encode(row) + b"\n")
    print(f"Verified and prepared {len(result)} frozen replay inputs")


if __name__ == "__main__":
    main()
