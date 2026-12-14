"""Prepare the anonymous source inputs for the Naql panel's live evaluation."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .extract_qul_candidates import candidates
else:
    from extract_qul_candidates import candidates


QUL_DUMP = "https://static-cdn.tarteel.ai/qul/mini-dumps/mini_quran_dev.sql.zip"
QUL_CANDIDATE_SHA256 = "f65fdcc26de33b8147383c9d4e48374dc66a792506fb9a300e3457039cd2d032"
REPLAY_SOURCE_SHA256 = "7cc47720926614b67a573eb2467730f63614ab19c2b25563c1ee7236706bce2a"
LK_REPOSITORY = "https://github.com/ShathaTm/LK-Hadith-Corpus.git"
QURAN_EDITION = "QUL Uthmani JSON 147 / Bridges v1729166969 JSON 411"
# Qur'an 37:181, English by Fadel Soliman for Bridges Foundation. This single
# short excerpt is the only Qur'an display text used in the archived tool replies.
DISPLAY_AYAH = "37:181"
DISPLAY_ARABIC = "وَسَلَـٰمٌ عَلَى ٱلْمُرْسَلِينَ"
DISPLAY_ENGLISH = "And peace be upon the emissaries."
QURAN_DISPLAY_WITHHELD = "verified_bilingual_payload_unavailable"


def _runtime():
    # The archived evaluator uses flat imports from this preserved source tree.
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    from full_lk import LK_REVISION, load_lk
    from index_sources import tanzil_verses
    from tolerant_lookup import TolerantScriptureIndex

    return LK_REVISION, load_lk, tanzil_verses, TolerantScriptureIndex


def _download(url, destination):
    subprocess.run(
        [
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https",
            "--max-time", "180", "--output", str(destination), url,
        ],
        check=True,
    )


def prepare_sources(output, *, qul_dump=None):
    """Collect the pinned public inputs in one freshly created directory."""
    revision, _, _, _ = _runtime()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Source inputs directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".naql-citations-", dir=output.parent) as directory:
        staging = Path(directory)
        if qul_dump is None:
            qul_dump = staging / "quran-dev.zip"
            _download(QUL_DUMP, qul_dump)
        hafs = staging / "public" / "hafs.txt"
        hafs.parent.mkdir(mode=0o700)
        with hafs.open("x", encoding="utf-8", newline="\n") as stream:
            stream.writelines(candidates(Path(qul_dump)))
        _check_hafs(hafs)
        checkout = hafs.parent / "lk"
        subprocess.run(["git", "clone", "--quiet", "--no-checkout", LK_REPOSITORY, str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", revision], check=True)
        hafs.parent.rename(output)


def _check_hafs(path):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != QUL_CANDIDATE_SHA256:
            raise ValueError("Simple Hafs file does not match the pinned QUL resource 1200")


def _json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


class ReplaySourceIndex:
    def __init__(self, matcher, digest):
        self._matcher = matcher
        self.digest = digest

    def lookup(self, arabic, name, start, end=None, *, allow_partial=False):
        result = self._matcher.lookup(arabic, name, start, end, allow_partial=allow_partial)
        if (
            name == "lookup_quran"
            and result["status"] == "verified"
            and result["source_id"] != DISPLAY_AYAH
        ):
            # A held receipt protects the matched words from model commentary.
            # Keep its alignment and citation while leaving display text absent.
            return {
                "status": "held",
                "reason": QURAN_DISPLAY_WITHHELD,
                **{key: result[key] for key in (
                    "source_id", "edition", "start", "end", "source_start", "source_end",
                    "source_length", "substitutions", "evidence", "runner_up_evidence",
                )},
            }
        return result


def open_replay_index(path):
    """Open the full public matching inventory with the panel's display excerpt."""
    revision, load_lk, tanzil_verses, matcher_type = _runtime()
    path = Path(path)
    hafs_path = path / "hafs.txt"
    _check_hafs(hafs_path)
    hafs = list(tanzil_verses(hafs_path))
    columns = ("kind", "source_id", "arabic", "english", "edition", "match_arabic", "publisher_row")
    source_digest = sha256(_json_line((
        "naql-panel-public-source-v1", QUL_CANDIDATE_SHA256, revision,
        QURAN_EDITION, DISPLAY_AYAH, DISPLAY_ARABIC, DISPLAY_ENGLISH,
    )))
    records = []
    for row in load_lk(path / "lk"):
        source_digest.update(_json_line(row))
        records.append(dict(zip(columns, row, strict=True)))
    for ayah, match_text in hafs:
        # The archived matcher checks that a payload exists before returning a
        # partial match, which only exposes the citation, edition and bounds.
        # Keep payload eligibility for every verse and intercept unbacked full
        # matches before any dummy text reaches the caption session.
        arabic, english = (
            (DISPLAY_ARABIC, DISPLAY_ENGLISH) if ayah == DISPLAY_AYAH else (match_text, "[display unavailable]")
        )
        row = ("quran", ayah, arabic, english, QURAN_EDITION, match_text, None)
        records.append(dict(zip(columns, row, strict=True)))
    if source_digest.hexdigest() != REPLAY_SOURCE_SHA256:
        raise ValueError("Public citation inputs do not match the pinned row digest")
    return ReplaySourceIndex(matcher_type(records, hafs, records), REPLAY_SOURCE_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local citation inputs directory")
    parser.add_argument("--qul-dump", type=Path, help="reuse a downloaded copy of the public QUL development ZIP")
    args = parser.parse_args()
    try:
        prepare_sources(args.output, qul_dump=args.qul_dump)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not prepare the Naql source inputs: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
