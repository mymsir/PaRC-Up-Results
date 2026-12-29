"""Reconstruct PaRC-Up WildScenes split counts without redistributing frame lists.

Offline use (Python 3.10+, standard library only)
  python -B check_ws_splits.py --root DIR --opt2d DIR [--summary split.csv]

Use a local copy of the WildScenes 2D image tree from https://doi.org/10.25919/aetq-q420
and the three unmodified CSV files in data/splits/opt2d of
https://github.com/csiro-robotics/WildScenes/tree/9eb4e10b4483a634159e2b371be0437e465fe218
under the providers' terms. Preserve original bytes and line endings.

The default mode reads image filenames and list membership, without reading
image pixels. It neither downloads files nor writes frame-level information.
This is a split audit only. It does not verify image content or model scores.

Internal mode replaces the local image tree with the historical private record.
  python -B check_ws_splits.py --private-manifest FILE --fetch-official --summary FILE
Only --fetch-official makes network requests. It retrieves the three public CSVs
at the pinned revision into memory. No local files or identifiers are sent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen


REV = "9eb4e10b4483a634159e2b371be0437e465fe218"
UPSTREAM = f"https://raw.githubusercontent.com/csiro-robotics/WildScenes/{REV}/data/splits/opt2d/"
SHA256 = {
    "train": "4b5514d5f741d15f56f0853de13608b01f65de32360bfd8b03a3f1834291258b",
    "val": "196a67270856ccf52f14f86f0120003206175b1fe19a482d931d5865715e23dc",
    "test": "a74316c2fe894cf9bb0d794e49a6e680b828f320cdd01a919918b61e5a27af5c",
}
TRAVERSALS = ("K-01", "K-03", "V-01", "V-02", "V-03")
BUCKETS = (*SHA256, "unlisted")
HEADER = ("partition", "train_list", "val_list", "test_list", "unlisted", "total")
# Author aggregates in verification/analyses/ws_contrasts/data/split.csv.
EXPECTED = {"train": (4963, 283, 1520, 695, 7461),
            "development": (1088, 0, 613, 144, 1845)}


class AuditError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def public_csv(name):
    url = UPSTREAM + name + ".csv"
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "PaRC-Up split audit"})
            with urlopen(request, timeout=25) as response:
                return response.read(2_000_000)
        except OSError:
            if attempt == 3:
                raise AuditError(f"Cannot retrieve {name}.csv. Use a local --opt2d folder.") from None
            time.sleep(1 + attempt)


def official_lists(folder):
    lookup = {}
    for name, expected in SHA256.items():
        raw = public_csv(name) if folder is None else (folder / f"{name}.csv").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected,
                f"{name}.csv SHA-256 mismatch. Check the pinned revision and line endings.")
        source = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        require(source.fieldnames == ["id", "im_path", "label_path"], "Unexpected official header.")
        for row in source:
            key = row["id"]
            require(key and key not in lookup, "Missing or repeated ID in official lists.")
            parts = row["im_path"].split("/")
            require(len(parts) == 4 and parts[1] in TRAVERSALS and parts[-1] == key + ".png",
                    "Unexpected image layout in official lists.")
            lookup[key] = (parts[1], name)
    return lookup


def source_rows(root):
    for child in ("WildScenes2d", "WildScenes2D"):
        if (root / child).is_dir():
            root = root / child
            break
    for traversal in TRAVERSALS:
        images = root / traversal / "image"
        require(images.is_dir(), f"Missing {traversal}/image directory.")
        for item in images.iterdir():
            if item.is_file() and item.suffix.lower() == ".png":
                yield item.stem, traversal, None


def private_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        require({"id", "traversal", "split", "official_list", "evidence"} <= set(rows.fieldnames or ()),
                "Private manifest is missing split information.")
        for row in rows:
            yield row["id"], row["traversal"], row


def counts(counter):
    return tuple(counter[col] for col in BUCKETS) + (sum(counter.values()),)


def check(rows, official, summary):
    if summary is not None:
        with summary.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            require(tuple(reader.fieldnames or ()) == HEADER, "Unexpected summary header.")
            ref = list(reader)
            require(len(ref) == 2 and
                    {r["partition"]: tuple(int(r[k]) for k in HEADER[1:]) for r in ref} == EXPECTED,
                    "Supplied aggregate CSV differs from the audited PaRC-Up split.")
    visited = set()
    per_route, per_partition = defaultdict(Counter), defaultdict(Counter)
    for key, route, private in rows:
        require(route in TRAVERSALS, "Unrecognized traversal.")
        require(key and re.fullmatch(r"\d{10}-\d{9}", key), "Unexpected image identifier format.")
        require(key not in visited, "Repeated image identifier.")
        visited.add(key)
        part = "development" if route == "V-03" else "train"
        listed_route, bucket = official.get(key, (route, "unlisted"))
        require(listed_route == route, "Source traversal differs from the official list.")
        if private is not None:
            require(private["split"] == ("val" if part == "development" else "train"),
                    "Historical partition differs from the traversal rule.")
            require(private["official_list"] == bucket, "Historical list assignment mismatch.")
            require(private["evidence"] == ("time" if bucket == "unlisted" else "listed"),
                    "Historical assignment evidence mismatch.")
        per_route[route][bucket] += 1
        per_partition[part][bucket] += 1
    require(official.keys() <= visited, "At least one official frame is missing.")
    require(set(per_route) == set(TRAVERSALS), "Incomplete traversal set.")
    for part, reference in EXPECTED.items():
        require(counts(per_partition[part]) == reference, f"Aggregate mismatch for {part}.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("traversal",) + HEADER)
    for route in TRAVERSALS:
        part = "development" if route == "V-03" else "train"
        writer.writerow((route, part, *counts(per_route[route])))
    for part in EXPECTED:
        writer.writerow(("ALL", part, *counts(per_partition[part])))
    print(f"PASS. Three SHA-256 digests verified. {len(official)} listed and "
          f"{len(visited) - len(official)} unlisted among {len(visited)} unique frames.",
          file=sys.stderr)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", "--wildscenes", type=Path, help="WildScenes2d or its parent")
    source.add_argument("--private-manifest", type=Path, help="Internal historical frame manifest")
    lists = cli.add_mutually_exclusive_group(required=True)
    lists.add_argument("--opt2d", "--official-dir", type=Path, help="Local opt2d directory")
    lists.add_argument("--fetch-official", action="store_true", help="Internal only, load three lists in memory")
    cli.add_argument("--summary", "--summary-csv", type=Path, help="Also validate the supplied aggregate split.csv")
    args = cli.parse_args()
    if args.fetch_official and args.private_manifest is None:
        cli.error("--fetch-official is available only with --private-manifest")
    try:
        official = official_lists(args.opt2d)
        rows = private_rows(args.private_manifest) if args.private_manifest else source_rows(args.root)
        check(rows, official, args.summary)
    except AuditError as err:
        cli.exit(1, f"FAIL. {err}\n")
    except (OSError, ValueError, TypeError, csv.Error, KeyError) as err:
        cli.exit(1, f"FAIL. Check file access and input format ({type(err).__name__}).\n")


if __name__ == "__main__":
    main()
