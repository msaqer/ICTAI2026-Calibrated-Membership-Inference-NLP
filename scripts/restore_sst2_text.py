#!/usr/bin/env python3
"""Put the SST-2 text back into the text-free files of this repository.

The repository does not redistribute SST-2 sentences. In 28 CSV files the
`sentence` and `normalized_text` columns were removed before release; every other
byte is unchanged. data_splits/sst2_text_free_files.csv lists these files, the
positions of the removed columns, and the size and SHA-256 of each file before and
after the removal.

This script reads the official SST-2 training and validation splits from the GLUE
distribution on the Hugging Face Hub (dataset nyu-mll/glue, configuration sst2, at
the pinned revision below, which is the revision the study loaded), puts both
columns back, and checks each rebuilt file against the SHA-256 of the file used in
the study. A file is written only if its rebuilt bytes match.

`normalized_text` is derived from `sentence` exactly as in scripts/make_sst2_splits.py:
NFKC normalization, trimming, lowercasing, and collapsing whitespace. Each rebuilt
row is also checked against its recorded `text_sha256` and label.

Usage (from the repository root):
    python scripts/restore_sst2_text.py                    # download, rebuild in place
    python scripts/restore_sst2_text.py --check-only       # rebuild in memory, compare hashes
    python scripts/restore_sst2_text.py --parquet-dir DIR  # use local copies of the parquet files
    python scripts/restore_sst2_text.py --undo             # write the text-free copies back

Needs pandas and pyarrow. The download is about 3.2 MB.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import unicodedata
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data_splits" / "sst2_text_free_files.csv"
DATASET = "nyu-mll/glue"
REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
PARQUET_FILES = {
    "train": "sst2/train-00000-of-00001.parquet",
    "validation": "sst2/validation-00000-of-00001.parquet",
}
EXPECTED_ROWS = {"train": 67_349, "validation": 872}
LINE_END = "\r\n"   # the study ran on Windows; every released CSV uses CRLF


def normalize_text_for_audit(text) -> str:
    """Same normalization as the split construction (used only for hashing)."""
    normalized = unicodedata.normalize("NFKC", str(text))
    return " ".join(normalized.strip().lower().split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest() -> list[dict]:
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["removed"] = [(int(pos), name) for pos, name in
                          (item.split(":") for item in row["removed_columns"].split("|"))]
    return rows


def fetch_parquet(split: str, parquet_dir: Path | None, cache_dir: Path) -> Path:
    """Return a local path to the parquet file of one split, downloading it if needed."""
    if parquet_dir is not None:
        for candidate in (parquet_dir / PARQUET_FILES[split], parquet_dir / Path(PARQUET_FILES[split]).name):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"{Path(PARQUET_FILES[split]).name} not found under {parquet_dir}")
    target = cache_dir / Path(PARQUET_FILES[split]).name
    if not target.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{PARQUET_FILES[split]}"
        print(f"Downloading {url}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "sst2-text-restore"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
    return target


def load_sst2(parquet_dir: Path | None = None, cache_dir: Path | None = None) -> dict:
    """Map (source_split, original_idx) to the sentence, and text_sha256 to its normalized text."""
    import pandas as pd

    cache_dir = cache_dir or (REPO / ".cache" / "sst2")
    by_index: dict[tuple[str, str], tuple[str, str]] = {}
    by_hash: dict[str, str] = {}
    for split in ("train", "validation"):
        frame = pd.read_parquet(fetch_parquet(split, parquet_dir, cache_dir))
        if len(frame) != EXPECTED_ROWS[split]:
            raise ValueError(f"SST-2 {split} has {len(frame)} rows; {EXPECTED_ROWS[split]} were expected.")
        for sentence, label, idx in zip(frame["sentence"], frame["label"], frame["idx"]):
            normalized = normalize_text_for_audit(sentence)
            by_index[(split, str(int(idx)))] = (str(sentence), str(int(label)))
            by_hash.setdefault(sha256_text(normalized), normalized)
    return {"by_index": by_index, "by_hash": by_hash}


def _csv_bytes(rows: list[list[str]]) -> bytes:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator=LINE_END).writerows(rows)
    return buffer.getvalue().encode("utf-8")


def rebuild(entry: dict, sst2: dict, text_free_bytes: bytes | None = None) -> bytes:
    """Return the bytes of one file with its text columns put back."""
    if text_free_bytes is None:
        text_free_bytes = (REPO / entry["path"]).read_bytes()
    rows = list(csv.reader(io.StringIO(text_free_bytes.decode("utf-8"), newline="")))
    header = list(rows[0])
    for position, name in entry["removed"]:
        header.insert(position, name)
    kept = rows[0]
    out = [header]
    for values in rows[1:]:
        record = dict(zip(kept, values))
        if "original_idx" in record:
            key = (record["source_split"], record["original_idx"])
            sentence, label = sst2["by_index"][key]
            normalized = normalize_text_for_audit(sentence)
            if "label" in record and record["label"] != label:
                raise ValueError(f"{entry['path']}: label differs from SST-2 for {key}")
        else:
            sentence = None
            normalized = sst2["by_hash"][record["text_sha256"]]
        if "text_sha256" in record and sha256_text(normalized) != record["text_sha256"]:
            raise ValueError(f"{entry['path']}: normalized-text hash differs for {record.get('record_id', record['text_sha256'])}")
        full = {"sentence": sentence, "normalized_text": normalized, **record}
        out.append([full[name] for name in header])
    return _csv_bytes(out)


def strip_text(entry: dict, data: bytes) -> bytes:
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    drop = {position for position, _ in entry["removed"]}
    return _csv_bytes([[v for i, v in enumerate(r) if i not in drop] for r in rows])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-only", action="store_true", help="rebuild in memory and compare hashes; write nothing")
    ap.add_argument("--parquet-dir", type=Path, default=None,
                    help="folder with train-00000-of-00001.parquet and validation-00000-of-00001.parquet")
    ap.add_argument("--undo", action="store_true", help="write the text-free copies back (as tracked in git)")
    args = ap.parse_args(argv)

    manifest = read_manifest()
    if args.undo:
        for entry in manifest:
            path = REPO / entry["path"]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == entry["text_free_sha256"]:
                continue
            stripped = strip_text(entry, data)
            if hashlib.sha256(stripped).hexdigest() != entry["text_free_sha256"]:
                print(f"FAIL  {entry['path']}: the text-free copy does not match the release")
                return 1
            path.write_bytes(stripped)
        print(f"{len(manifest)} files are text-free again.")
        return 0

    sst2 = load_sst2(args.parquet_dir)
    failed = 0
    for entry in manifest:
        path = REPO / entry["path"]
        current = path.read_bytes()
        current_sha = hashlib.sha256(current).hexdigest()
        if current_sha == entry["original_sha256"]:
            print(f"OK    {entry['path']} (already restored)")
            continue
        if current_sha != entry["text_free_sha256"]:
            print(f"FAIL  {entry['path']}: the file differs from the released text-free copy")
            failed += 1
            continue
        rebuilt = rebuild(entry, sst2, current)
        if hashlib.sha256(rebuilt).hexdigest() != entry["original_sha256"] or len(rebuilt) != int(entry["original_bytes"]):
            print(f"FAIL  {entry['path']}: rebuilt file does not match the recorded SHA-256")
            failed += 1
            continue
        if not args.check_only:
            path.write_bytes(rebuilt)
        print(f"OK    {entry['path']}")
    verb = "match" if args.check_only else "restored and match"
    print(f"\n{len(manifest) - failed} of {len(manifest)} files {verb} the SHA-256 recorded for the study.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
