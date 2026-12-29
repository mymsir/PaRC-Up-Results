"""Recompute the WildScenes scores of 28 decoder runs from confusion counts of every epoch."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent / "data"
TABLE = "logged_scores.csv"
MAPPED = "counts_15_classes.npz"
RAW = "counts_18_classes.npz"
HASHES = {
    TABLE: "1968209ac25e6c612ae7425d1018292fcf784b6193634935cf2a2b9dd6c02bc9",
    MAPPED: "df70eb8690e696a0b45be08b0866801186c6c8e1aadc3013b1d451cc01f5373f",
    RAW: "d160d56881736bbcb570f5b8cd607d6600995114d78d99c656ea4df47106467f",
}
LABELS = ("asphalt dirt mud water gravel other-terrain tree-trunk tree-foliage "
          "bush fence structure pole vehicle rock log other-object sky grass").split()
TARGET = [name for name in LABELS if name not in {"asphalt", "pole", "vehicle"}]
RENAME = {"asphalt": "other-terrain", "pole": "other-object"}
ALIASES = {"AB-A-Local": "AB-A", "AB-B-BlockMean": "AB-B", "CTRL-DyLocal": "PaRC-Up"}
TOL = 1e-8  # absolute percentage points


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_scores(path, name_field):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            m = row[name_field]
            key = (ALIASES.get(m, m), int(row["seed"]), int(row["epoch"]))
            require(key not in rows, f"Duplicate key in {path.name} {key}")
            rows[key] = [float(row[k]) for k in ("mIoU17_pct", "mIoU15_pct")]
    return rows


def collapse(counts):
    # Sum prediction columns first, including vehicle. Exclude vehicle GT only.
    lookup = [(TARGET + ["vehicle"]).index(RENAME.get(n, n)) for n in LABELS]
    merged = np.zeros((len(counts), len(TARGET), len(TARGET) + 1), dtype=np.int64)
    for raw_gt, gt in enumerate(lookup):
        if gt < len(TARGET):
            for raw_pred, pred in enumerate(lookup):
                merged[:, gt, pred] += counts[:, raw_gt, raw_pred]
    return merged


def score(counts, expected_support):
    gt = counts.sum(axis=2)
    pred = counts.sum(axis=1)[:, :gt.shape[1]]
    tp = np.diagonal(counts, axis1=1, axis2=2)
    valid = gt > 0
    require(np.all(valid.sum(axis=1) == expected_support), "Unexpected class support")
    iou = np.full(gt.shape, np.nan)
    np.divide(tp * 100.0, gt + pred - tp, where=valid, out=iou)
    return np.nanmean(iou, axis=1), iou, gt


def write(folder, name, fields, rows):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def fmt(x):
    return f"{x:.9f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=Path, default=BASE.parents[1] / "ws_contrasts/data/epochs.csv")
    parser.add_argument("--out", type=Path, default=BASE.parent / "results")
    args = parser.parse_args()
    for name, wanted in HASHES.items():
        require(hashlib.sha256((BASE / name).read_bytes()).hexdigest() == wanted, f"Digest mismatch for {name}")
    reference = read_scores(BASE / TABLE, "method")
    partner = read_scores(args.epochs, "model") if args.epochs else {}
    runs, epochs, classes = [], [], []
    seen = set()
    max_ref = max_partner = 0.0
    common = None
    matched = 0
    with np.load(BASE / RAW, allow_pickle=False) as source, np.load(BASE / MAPPED, allow_pickle=False) as mapped:
        require(len(source.files) == len(mapped.files) == 28 and set(source.files) == set(mapped.files), "Missing arrays")
        for array_id in source.files:
            label, raw_seed = array_id.rsplit("_s", 1)
            model, seed = ALIASES.get(label, label), int(raw_seed)
            n = 71 if (model, seed) == ("AB-B", 43) else 80
            raw, table = source[array_id], mapped[array_id]
            for a, shape in [(raw, (n, 18, 18)), (table, (n, 15, 16))]:
                require(a.shape == shape and a.dtype.kind == "i" and a.min() >= 0, array_id)
            if common is None:
                common = raw[0].sum(axis=1)
            require(np.all(raw.sum(axis=2) == common), f"GT totals changed for {array_id}")
            reduced = collapse(raw)
            require(np.array_equal(reduced, table), f"Count mismatch for {array_id}")
            old, old_iou, old_gt = score(raw, 17)
            new, new_iou, new_gt = score(reduced, 15)
            b = int(old.argmax())
            for k in range(n):
                key = model, seed, k + 1
                require(key in reference and key not in seen, f"Unexpected epoch {key}")
                seen.add(key)
                pair = np.array([old[k], new[k]])
                delta = np.abs(pair - reference[key]).max()
                require(delta <= TOL, f"Archived scores disagree for {key}")
                max_ref = max(max_ref, delta)
                if key in partner:
                    diff = np.abs(pair - partner[key]).max()
                    require(diff <= TOL, f"Companion scores disagree for {key}")
                    matched += 1
                    max_partner = max(max_partner, diff)
                epochs.append([*key, fmt(old[k]), fmt(new[k]), int(k == b)])
            end = [fmt(old[-1]), fmt(new[-1]), fmt(old[-10:].mean()), fmt(new[-10:].mean())] if n == 80 else [""] * 4
            runs.append([model, seed, n, "complete" if n == 80 else "partial", b+1, fmt(old[b]), fmt(new[b]), *end])
            for count, labels, scores, gt in [(17, LABELS, old_iou, old_gt), (15, TARGET, new_iou, new_gt)]:
                for i, name in enumerate(labels):
                    if gt[b, i]:
                        classes.append([model, seed, b+1, count, name, gt[b, i], fmt(scores[b, i])])
    require(seen == set(reference) and len(seen) == 2231 and len(classes) == 896, "Incomplete epoch coverage")
    if args.epochs:
        ab = {k for k in seen if k[0] == "AB-B"}
        extra = {("PaRC-Up-Self", s, e) for s in [43, 44] for e in range(1, 81)}
        require(seen - set(partner) in (ab, set()), "Unexpected missing companion entries")
        require(set(partner) - seen in (extra, set()), "Unknown companion-only entries")
    write(args.out, "epochs_verified.csv", "model seed epoch mIoU17_pct mIoU15_pct selected_observed17", epochs)
    write(args.out, "runs_verified.csv", "model seed observed_epochs status epoch_at_best_observed17 best_observed17_pct rescore15_pct last17_pct last15_pct tail17_pct tail15_pct", runs)
    write(args.out, "classes_verified.csv", "model seed epoch classes category GT_pixels IoU_pct", classes)
    print(f"PASS  {len(seen)} epochs in {len(runs)} runs, all mapped counts exact, max archived mIoU error {max_ref:.3g} pp")
    if args.epochs:
        print(f"PASS  {matched} companion epochs checked, max mIoU error {max_partner:.3g} pp")
        print(f"      {len(seen)-matched} archive-only epochs, {len(partner)-matched} companion-only epochs")


if __name__ == "__main__":
    main()
