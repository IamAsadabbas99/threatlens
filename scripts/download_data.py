"""Download and verify the CICIDS2017 MachineLearningCSV archive.

Usage:
    python scripts/download_data.py            # download (if missing), verify, extract
    python scripts/download_data.py --skip-download
    python scripts/download_data.py --force    # re-download and re-extract

The archive is fetched from a public, credential-free Hugging Face mirror of
the official CICIDS2017 ``MachineLearningCSV.zip`` release. The mirror is
unofficial; the README and data/README.md identify it as a convenience mirror
for the public research dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = (
    "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/MachineLearningCSV.zip"
)
EXPECTED_SHA256 = "c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928"
ARCHIVE_NAME = "MachineLearningCSV.zip"
EXTRACT_DIR_NAME = "MachineLearningCVE"

CITATION = (
    "Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. "
    '"Toward Generating a New Intrusion Detection Dataset and Intrusion '
    'Traffic Characterization." ICISSP 2018.'
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url}")
    print(f"  -> {destination}")
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - fixed HTTPS URL
        total = int(response.headers.get("Content-Length") or 0)
        written = 0
        with partial.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                if total:
                    percent = written * 100 / total
                    print(
                        f"\r  {written / 1e6:7.1f} / {total / 1e6:.1f} MB ({percent:5.1f}%)", end=""
                    )
    if total:
        print()
    partial.replace(destination)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise RuntimeError(f"Refusing unsafe archive member: {member.filename}")
        bundle.extractall(destination)


def verify_archive(archive: Path) -> None:
    actual = sha256_of(archive)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            f"Checksum mismatch for {archive}.\n  expected: {EXPECTED_SHA256}\n  actual:   {actual}\n"
            "Delete the archive and re-run with --force."
        )
    print(f"SHA-256 verified: {actual}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "raw",
        help="Directory that holds the archive and extracted CSVs (default: data/raw).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Require an existing archive; do not touch the network.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if the files already exist.",
    )
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    archive = data_dir / ARCHIVE_NAME
    csv_dir = data_dir / EXTRACT_DIR_NAME

    if args.force:
        archive.unlink(missing_ok=True)

    if not archive.exists():
        if args.skip_download:
            print(f"Archive not found at {archive}; --skip-download requested.", file=sys.stderr)
            return 1
        download(DATASET_URL, archive)

    verify_archive(archive)

    csv_files = sorted(csv_dir.glob("*.csv"))
    if args.force or not csv_files:
        print(f"Extracting to {data_dir}")
        safe_extract(archive, data_dir)

    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found under {csv_dir}", file=sys.stderr)
        return 1

    print(f"\nExtracted {len(csv_files)} CSV files to {csv_dir}")
    for path in csv_files:
        print(f"  - {path.name}")
    print(f"\nCitation: {CITATION}")
    print(
        "\nThe dataset is not redistributed by this repository. "
        "See data/README.md for provenance and licensing notes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
