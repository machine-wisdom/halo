"""Install the pinned quran-detect release in a private worker directory."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import platform
import subprocess
import tarfile
from urllib.request import urlopen


VERSION = "v0.1.0"
RELEASE = f"https://github.com/ieasybooks/quran-detect-rs/releases/download/{VERSION}"
ARCHIVES = {
    ("Linux", "x86_64"): ("x86_64-unknown-linux-gnu", "bc7431aaf018332e691b52d5dd7f46c82ebf2c970fda425a75da7a5890e4562a"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", "7e87ba9c65ed9cde8d10aacecf1b3ac853a99823eb64c62128214f71a312dfe9"),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", "bd16056faa9e774def7d7bf894fbf3cc272f737749f3bd2d2f750cba86b80a72"),
    ("Darwin", "arm64"): ("aarch64-apple-darwin", "eeff9daf52dc8d5b2f2e66d32418e017c32a9c920f1c3f8379914a55c27b6132"),
}


def install_quran_detector(directory):
    """Verify the release archive and copy just its executable into the worker."""
    system = platform.system(), platform.machine()
    if system not in ARCHIVES:
        raise ValueError(f"No pinned quran-detect release for {' '.join(system)}")
    target, expected = ARCHIVES[system]
    name = f"quran-detect-{VERSION}-{target}"
    with urlopen(f"{RELEASE}/{name}.tar.gz", timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != expected:
        raise ValueError("quran-detect release archive SHA-256 mismatch")

    directory = Path(directory).resolve()
    directory.mkdir(mode=0o700, exist_ok=True)
    binary = directory / "quran-detect"
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        member = archive.getmember(f"{name}/quran-detect")
        if not member.isfile():
            raise ValueError("quran-detect archive does not contain the expected executable")
        with archive.extractfile(member) as source, binary.open("xb") as output:
            output.write(source.read())
    binary.chmod(0o700)
    version = subprocess.check_output([binary, "--version"], text=True, timeout=5).strip()
    if version != f"quran-detect {VERSION.removeprefix('v')}":
        raise ValueError(f"Expected quran-detect {VERSION}, got {version}")
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin_dir", type=Path)
    args = parser.parse_args()
    print(install_quran_detector(args.bin_dir))


if __name__ == "__main__":
    main()
