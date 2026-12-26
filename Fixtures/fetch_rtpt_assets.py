#!/usr/bin/env python3
"""Restore the RT/PT benchmark's third-party maps, which are deliberately not in version control.

Every file is pinned by URL and SHA-256 in the fixture's PROVENANCE.json. A file already on disk with
the recorded hash is left alone; a file with any other content is a mismatch and is reported, never
silently overwritten.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "RTPTBenchmark.atomicproject"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="report state without downloading")
    arguments = parser.parse_args()

    manifest = json.loads((FIXTURE / "PROVENANCE.json").read_text())
    present, restored, failed = 0, 0, []
    for entry in manifest["files"]:
        path = FIXTURE / entry["file"]
        if path.is_file() and digest(path) == entry["sha256"]:
            present += 1
            continue
        if path.is_file():
            failed.append(f"{entry['file']}: content does not match the pinned hash; move it aside first")
            continue
        if arguments.verify_only:
            failed.append(f"{entry['file']}: missing")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        try:
            urllib.request.urlretrieve(entry["url"], temporary)
        except OSError as error:
            temporary.unlink(missing_ok=True)
            failed.append(f"{entry['file']}: download failed ({error})")
            continue
        if digest(temporary) != entry["sha256"]:
            temporary.unlink()
            failed.append(f"{entry['file']}: downloaded bytes do not match the pinned hash")
            continue
        temporary.rename(path)
        restored += 1

    print(f"{present} present, {restored} restored, {len(failed)} unresolved")
    for issue in failed:
        print(f"  {issue}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
