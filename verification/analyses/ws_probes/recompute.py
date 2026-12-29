"""Check the records of pilot runs, two-block runs and the offset probe against each other. Nothing is written."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def rows(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


pilots, further = rows(DATA, "pilot_runs.csv"), rows(DATA, "further_runs.csv")
assert len(pilots) == 29 and len(further) == 8 and all(r["reason_not_counted"] for r in further)
early = rows(DATA.parents[1] / "ws_early_studies/data", "runs.csv")
name = {"R3": "R3_s2_b2_k4", "V0": "V0_s2_b2", "L1": "L1_DW3_VALUE", "T1": "SRS_T1_blockmean", "T2": "SRS_T2_spatial", "GSA": "GSA"}
two = rows(DATA, "two_block_runs.csv")
assert len(two) == 9
for b in two:  # the nine two-block runs are records WS16-WS24
    [a] = [r for r in early if r["series"] == "two_block" and r["seed"] == b["seed"] and r["configuration"] == name[b["model"]]]
    assert a["selected_epoch"] == b["best_epoch"]
    for k, t in (("selected_pct", "best_history_percent"), ("tail_pct", "tail10_percent"), ("last_pct", "last_history_percent")):
        assert abs(float(a[k]) - float(b[t])) <= 5.01e-7
    assert int(b["optimizer_attempts"]) == int(b["optimizer_skips"]) + int(b["optimizer_successes"])
panel = {(r["seed"], r["endpoint"], r["condition"]): r for r in rows(DATA, "offset_probe.csv")}
pairs = rows(DATA, "offset_probe_paired.csv")
assert len(panel) == 8 and len(pairs) == 4
for r in pairs:
    native, zero = (panel[r["seed"], r["endpoint"], k] for k in ("native", "zero"))
    assert native["images"] == zero["images"] == "64" and native["checkpoint_epoch"] == zero["checkpoint_epoch"]
    for k, t in (("fixed17_panel_miou_percent", "fixed17_panel_delta_pp"), ("PA_percent", "PA_delta_pp")):
        assert abs(float(zero[k]) - float(native[k]) - float(r[t])) <= 1e-9
    net = int(r["damage"]) - int(r["repair"])
    assert int(r["changed"]) == sum(int(r[k]) for k in ("repair", "damage", "both_wrong_changed"))
    assert net == int(r["boundary4_net_added_errors"]) + int(r["interior_net_added_errors"])
    assert abs(-100 * net / int(r["valid_pixels"]) - float(r["PA_delta_pp"])) <= 1e-9
assert {r["method"] for r in rows(DATA, "early_timing.csv")} == {"A0", "A1", "A2"}
print("29 pilot runs, 8 further runs, 9 two-block runs and 4 offset comparisons agree")
