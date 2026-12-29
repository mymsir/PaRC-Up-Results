"""Recompute latency means, paired round differences and sampler timings from the stored single measurements."""
import argparse
import csv
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / "data" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(folder, name, header, rows, encoding="utf-8"):
    with (folder / name).open("w", encoding=encoding, newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    data = read("latency_passes.csv")
    assert len(data) == 2400
    summary, detail, paired = [], [], []
    for precision in ("FP32", "AMP_FP16"):
        rounds = {}
        for method in ("A1", "PaRC-Up", "Self"):
            rounds[method] = []
            for j in range(1, 11):
                x = [r for r in data if r["precision"] == precision and r["method"] == method and int(r["round"]) == j]
                assert len(x) == 40 and len({r["iteration"] for r in x}) == 40
                rounds[method].append(st.fmean(float(r["wall_ms"]) for r in x))
        for ref in ("A1", "Self"):  # differences within a round
            d = [p - a for p, a in zip(rounds["PaRC-Up"], rounds[ref])]
            omit = [st.fmean(d[:i] + d[i + 1:]) for i in range(10)]
            paired.append([precision, ref, sum(v > 0 for v in d), st.fmean(d), st.median(d), min(d), max(d), min(omit), max(omit)])
        rounds["PaRC-Up - A1"] = [p - a for p, a in zip(rounds["PaRC-Up"], rounds["A1"])]
        for method, row in rounds.items():
            summary.append([precision, method, st.fmean(row), st.stdev(row)])
            detail += [[precision, method, i, v] for i, v in enumerate(row, 1)]
    write(out, "latency_summary.csv", ["precision", "method", "mean_ms", "sample_sd_between_rounds_ms"], summary)
    write(out, "latency_rounds.csv", ["precision", "method", "round", "ms"], detail)
    write(out, "paired_rounds.csv", ["precision", "comparator", "PaRC_slower_rounds", "mean_ms", "median_ms", "min_ms", "max_ms", "min_omit_one_mean_ms", "max_omit_one_mean_ms"], paired)
    groups = {}
    for r in read("operator_passes.csv"):
        groups.setdefault((r["precision"], r["operator"]), []).append(float(r["wall_ms"]))
    write(out, "operator_summary.csv", ["precision", "operator", "mean", "median", "size"], [[*k, st.fmean(v), st.median(v), len(v)] for k, v in sorted(groups.items())])
    for r in summary:
        print(f"{r[0]:9s} {r[1]:13s} {r[2]:7.2f} ± {r[3]:.2f} ms")


if __name__ == "__main__":
    main()
