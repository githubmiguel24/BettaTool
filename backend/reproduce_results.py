# Recomputes the Chapter 4 numbers from the saved predictions and compares them with the values printed in the paper.
# Read-only: it writes no files.
#
#   python reproduce_results.py                 every section
#   python reproduce_results.py --section rq2   one section: inputs, factors, table1, rq1, rq2, deferral, rq3

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

import numpy as np
from scipy import stats

from app.analytical.main_analytical import (
    compute_tsi, is_confident, load_tsi_scales, numerical_jacobian, predicted_keypoint_sigma,
)
from app.analytical.morphometrics import MORPHOMETRIC_FUNCTIONS
from app.decisional.ibc_standards import CRITERION_THRESHOLDS
from app.reports.labels import KEYPOINT_LABELS
from training.calibration import fit_scale, rows_for
from training.metrics.localization import mean_and_median_radial_error, overall_rmse, per_keypoint_rmse
from training.mfld_full_comparison import BODY, TIPS, is_fault, load_mfld, load_ours

ANGLE = "caudal-spread-angle"
KEYS = list(MORPHOMETRIC_FUNCTIONS)
RATIOS = [k for k in KEYS if k != ANGLE]
NAME = dict(zip(KEYS, ["Caudal spread angle", "Dorsal fin / body", "Anal fin / body", "Caudal fin / body", "Anal length / width"]))

checks = {"ok": 0, "diff": 0}


def header(title: str, source: list[str], formula: list[str]) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)
    for i, s in enumerate(source):
        print(f"{'code    : ' if i == 0 else '          '}{s}")
    for i, f in enumerate(formula):
        print(f"{'formula : ' if i == 0 else '          '}{f}")
    print()


def show(label: str, got: list, paper: list) -> None:
    # got and paper are lists of already-formatted strings
    same = got == paper
    checks["ok" if same else "diff"] += 1
    print(f"{label:<44}{'  '.join(got):<40}{'matches paper' if same else 'PAPER: ' + '  '.join(paper)}")


def f3(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def counts(truth: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    return (int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum()), int((~truth & ~pred).sum()))


def metrics(truth: np.ndarray, pred: np.ndarray) -> list[str]:
    tp, fp, fn, tn = counts(truth, pred)
    return [f3((tp + tn) / len(truth)), f3(tp / (tp + fp) if tp + fp else None),
            f3(tp / (tp + fn) if tp + fn else None), f3(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)]


def load() -> dict:
    ids, ours = load_ours("test")
    mids, mfld, _ = load_mfld("test")
    assert ids == mids, "prediction files are not in the same image order"
    gt, mu, cov = ours["gt"].astype(float), ours["pred_mu"].astype(float), ours["pred_cov"].astype(float)
    scales = load_tsi_scales()
    d = {"ids": ids, "gt": gt, "mu": mu, "mfld": mfld, "vis": ours["vis_mask"].astype(bool), "c": {}}
    for key, fn in MORPHOMETRIC_FUNCTIONS.items():
        y_true = np.array([fn(p.reshape(-1)) for p in gt])
        y_ours = np.array([fn(p.reshape(-1)) for p in mu])
        y_mfld = np.array([fn(p.reshape(-1)) for p in mfld])
        decided = []
        for p, c, y in zip(mu, cov, y_ours):
            jac = numerical_jacobian(fn, p.reshape(-1))
            sigma_hat = scales.get(key, 1.0) * predicted_keypoint_sigma(jac, c)
            decided.append(is_confident(sigma_hat, compute_tsi(y, CRITERION_THRESHOLDS[key], jac)))
        d["c"][key] = {"y_true": y_true, "truth": is_fault(key, y_true), "ours": is_fault(key, y_ours),
                       "mfld": is_fault(key, y_mfld), "decided": np.array(decided)}
    return d


def pooled(d: dict, keys: list[str], field: str, decided_only: bool = False) -> np.ndarray:
    return np.concatenate([d["c"][k][field][d["c"][k]["decided"]] if decided_only else d["c"][k][field] for k in keys])


def inputs(d: dict) -> None:
    header("INPUT FILES",
           ["training/mfld_full_comparison.py: load_ours(), load_mfld()"],
           ["each file holds one row per test image: 13 keypoints (x, y); ours also holds 13 covariances and the labels"])
    print("ours (test)  : training/runs/v4_run/eval_test/predictions.npz")
    print("ours (val)   : training/runs/v4_run/eval_val/predictions.npz")
    print("MFLD-Net     : data/mfld_predictions/predictions_test.npz")
    print("factors      : training/configs/hrnet_w32.yaml (measurement_factor)")
    print()
    print(f"test images {len(d['ids'])}   gt {d['gt'].shape}   predictions {d['mu'].shape}   labelled keypoints {int(d['vis'].sum())}")
    print("These saved predictions are the starting point. Images are not re-run through the networks here.")


def factors(d: dict) -> None:
    header("CALIBRATION FACTORS (fitted on validation, used by the interval and the gate)",
           ["training/calibration.py: rows_for(), fit_scale()", "grouping file: analysis/reviewed_image_groups.csv"],
           ["ratio_i = |true_i - estimate_i| / U_raw_i        U_raw = 2 u_c",
            "factor  = the ceil((n+1) x 0.95)-th smallest ratio, one value per image group"])
    _, val = load_ours("val")
    with open(ROOT / "analysis" / "reviewed_image_groups.csv", encoding="utf-8", newline="") as f:
        groups = {r["image_id"]: r["group_id"] for r in csv.DictReader(f)}
    stored = load_tsi_scales()
    print(f"validation images: {len(val['image_ids'])}")
    print()
    for key in KEYS:
        rows = [dict(r, id=groups.get(r["id"], "image_" + r["id"])) for r in rows_for(val, key)]
        value, n = fit_scale(rows)
        same = abs(value - stored[key]) < 1e-5
        checks["ok" if same else "diff"] += 1
        print(f"{NAME[key]:<24}refitted {value:.6f}   stored {stored[key]:.6f}   groups {n}   {'matches' if same else 'DIFFERENT'}")


def table1(d: dict) -> None:
    header("TABLE 1  Ground-truth class distribution",
           ["app/analytical/morphometrics.py: MORPHOMETRIC_FUNCTIONS on the labelled keypoints",
            "app/decisional/rule_engine.py: classify()"],
           ["Fault = any label other than Pass (ratios) or Ideal (angle)"])
    paper = [(247, 0), (45, 202), (16, 231), (3, 244), (11, 236)]
    print(f"{'criterion':<44}{'fault  pass':<40}")
    for key, p in zip(KEYS, paper):
        t = d["c"][key]["truth"]
        show(NAME[key], [str(int(t.sum())), str(int((~t).sum()))], [str(v) for v in p])
    t = pooled(d, KEYS, "truth")
    show("All five pooled", [str(int(t.sum())), str(int((~t).sum()))], ["322", "913"])
    y = d["c"][ANGLE]["y_true"]
    show("Caudal angle range (degrees)", [f"{y.min():.1f}", f"{y.max():.1f}"], ["68.9", "221.0"])


def rq1(d: dict) -> None:
    header("RQ1 / TABLE 2  Keypoint localization error",
           ["training/metrics/localization.py: per_keypoint_rmse(), overall_rmse(), mean_and_median_radial_error()"],
           ["error = sqrt((x_pred - x)^2 + (y_pred - y)^2)      RMSE = sqrt(mean(error^2))", "unit: pixels of the original photo"])
    gt, mu, vis = d["gt"], d["mu"], d["vis"]
    paper = ["4.40", "4.71", "6.14", "9.69", "57.10", "10.53", "8.88", "45.24", "36.38", "57.31", "11.58", "9.44", "35.67"]
    for label, v, p in zip(KEYPOINT_LABELS, per_keypoint_rmse(mu, gt, vis), paper):
        show(label, [f"{v:.2f}"], [p])
    show("Body and fin-base landmarks (8)", [f"{overall_rmse(mu[:, BODY], gt[:, BODY], vis[:, BODY]):.2f}"], ["8.56"])
    show("Fin-tip landmarks (5)", [f"{overall_rmse(mu[:, TIPS], gt[:, TIPS], vis[:, TIPS]):.2f}"], ["47.30"])
    print()
    print(f"{'':<44}{'RMSE   mean   median':<40}")
    for label, pred, paper_row in (("Proposed model", mu, ["30.09", "14.26", "6.29"]), ("MFLD-Net", d["mfld"], ["119.65", "52.47", "20.14"])):
        mean, median = mean_and_median_radial_error(pred, gt, vis)
        show(label, [f"{overall_rmse(pred, gt, vis):.2f}", f"{mean:.2f}", f"{median:.2f}"], paper_row)
    ours = np.linalg.norm(mu - gt, axis=-1).mean(axis=1)
    base = np.linalg.norm(d["mfld"] - gt, axis=-1).mean(axis=1)
    show("Images where ours has lower mean error", [str(int((ours < base).sum()))], ["245"])


def rq2(d: dict) -> None:
    header("RQ2 / TABLES 3, 4, 5  Classification without deferral",
           ["app/analytical/morphometrics.py -> app/decisional/rule_engine.py: classify()",
            "training/mfld_full_comparison.py: is_fault()"],
           ["Fault is the positive class", "accuracy = (TP+TN)/all   precision = TP/(TP+FP)   recall = TP/(TP+FN)   F1 = 2TP/(2TP+FP+FN)"])
    print("Table 3")
    print(f"{'':<44}{'acc    prec   recall F1':<40}")
    for scope, keys, pm, po in (("All five (1235)", KEYS, ["0.891", "0.749", "0.879", "0.809"], ["0.970", "0.973", "0.910", "0.941"]),
                                ("Four ratios (988)", RATIOS, ["0.864", "0.275", "0.480", "0.350"], ["0.963", "0.852", "0.613", "0.713"])):
        t = pooled(d, keys, "truth")
        show(f"{scope} MFLD-Net", metrics(t, pooled(d, keys, "mfld")), pm)
        show(f"{scope} proposed", metrics(t, pooled(d, keys, "ours")), po)
    print()
    print("Table 4")
    print(f"{'':<44}{'TP   FP   FN   TN':<40}")
    t = pooled(d, KEYS, "truth")
    show("MFLD-Net", [str(v) for v in counts(t, pooled(d, KEYS, "mfld"))], ["283", "95", "39", "818"])
    show("Proposed", [str(v) for v in counts(t, pooled(d, KEYS, "ours"))], ["293", "8", "29", "905"])
    print()
    print("Table 5")
    print(f"{'':<44}{'acc    prec   recall F1':<40}")
    paper = {
        ANGLE: (["1.000"] * 4, ["1.000"] * 4),
        RATIOS[0]: (["0.753", "0.375", "0.533", "0.440"], ["0.903", "0.818", "0.600", "0.692"]),
        RATIOS[1]: (["0.862", "0.263", "0.625", "0.370"], ["0.972", "0.846", "0.688", "0.759"]),
        RATIOS[2]: (["0.927", "0.000", "0.000", "0.000"], ["0.996", "1.000", "0.667", "0.800"]),
        RATIOS[3]: (["0.915", "0.143", "0.182", "0.160"], ["0.980", "1.000", "0.545", "0.706"]),
    }
    for key in KEYS:
        c = d["c"][key]
        show(f"{NAME[key]}, MFLD-Net", metrics(c["truth"], c["mfld"]), paper[key][0])
        show(f"{NAME[key]}, proposed", metrics(c["truth"], c["ours"]), paper[key][1])


def deferral(d: dict) -> None:
    header("RQ2 / TABLES 6, 7, 8, 9  Classification with deferral",
           ["app/analytical/main_analytical.py: numerical_jacobian(), predicted_keypoint_sigma(), compute_tsi(), is_confident()",
            "factors: load_tsi_scales()"],
           ["sigma_hat = factor x sqrt(J Cov J^T) / |J|      TSI = |value - limit| / (2 |J|)",
            "decided when sigma_hat < TSI; metrics are computed on decided cases only"])
    print("Table 6")
    print(f"{'':<44}{'decided wrong acc  prec   recall F1':<40}")
    for scope, keys, p in (("All five, with deferral", KEYS, ["881", "4", "0.995", "1.000", "0.976", "0.988"]),
                           ("Four ratios, with deferral", RATIOS, ["725", "4", "0.994", "1.000", "0.500", "0.667"])):
        t, o = pooled(d, keys, "truth", True), pooled(d, keys, "ours", True)
        show(scope, [str(len(t)), str(int((t != o).sum()))] + metrics(t, o), p)
    t, o, dec = pooled(d, KEYS, "truth"), pooled(d, KEYS, "ours"), pooled(d, KEYS, "decided")
    print()
    print("Table 7")
    print(f"{'':<44}{'pred fault  pred pass  deferred':<40}")
    tp, fp, fn, tn = counts(t[dec], o[dec])
    show("Actual fault", [str(tp), str(fn), str(int((t & ~dec).sum()))], ["160", "4", "158"])
    show("Actual pass", [str(fp), str(tn), str(int((~t & ~dec).sum()))], ["0", "717", "196"])
    print()
    print("Table 8")
    print(f"{'':<44}{'decided faults(dec/def) acc prec rec F1':<40}")
    paper = [["156", "156/91", "1.000", "1.000", "1.000", "1.000"], ["91", "3/42", "0.989", "1.000", "0.667", "0.800"],
             ["195", "2/14", "1.000", "1.000", "1.000", "1.000"], ["238", "0/3", "1.000", "n/a", "n/a", "n/a"],
             ["201", "3/8", "0.985", "n/a", "0.000", "0.000"]]
    for key, p in zip(KEYS, paper):
        c = d["c"][key]
        k = c["decided"]
        show(NAME[key], [str(int(k.sum())), f"{int((c['truth'] & k).sum())}/{int((c['truth'] & ~k).sum())}"]
             + metrics(c["truth"][k], c["ours"][k]), p)
    print()
    print("Figures quoted in the text")
    wrong = t != o
    show("Forced-decision errors that were deferred", [f"{int((wrong & ~dec).sum())}", f"of {int(wrong.sum())}"], ["33", "of 37"])
    show("Error rate: deferred, decided (%)", [f"{100 * wrong[~dec].mean():.2f}", f"{100 * wrong[dec].mean():.2f}"], ["9.32", "0.45"])
    show("Errors random deferral would remove", [f"{wrong.sum() * (~dec).mean():.0f}"], ["11"])
    per_fish = np.sum([~d["c"][k]["decided"] for k in KEYS], axis=0)
    show("Mean deferred criteria per fish", [f"{per_fish.mean():.2f}"], ["1.43"])
    show("Fish with all five deferred / all decided", [str(int((per_fish == 5).sum())), str(int((per_fish == 0).sum()))], ["0", "35"])
    print()
    print("Table 9  (same decided cases)")
    print(f"{'':<44}{'decided wrong acc  prec   recall F1':<40}")
    m = pooled(d, KEYS, "mfld", True)
    show("MFLD-Net", [str(len(m)), str(int((t[dec] != m).sum()))] + metrics(t[dec], m), ["881", "54", "0.939", "0.762", "0.976", "0.856"])
    show("Proposed", [str(int(dec.sum())), str(int(wrong[dec].sum()))] + metrics(t[dec], o[dec]), ["881", "4", "0.995", "1.000", "0.976", "0.988"])


def mcnemar(b: int, c: int) -> tuple[str, float]:
    n = b + c
    if n >= 25:
        chi = (abs(b - c) - 1) ** 2 / n
        return f"chi2={chi:.2f}", float(stats.chi2.sf(chi, 1))
    return "exact", 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def fp_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def rq3(d: dict) -> None:
    header("RQ3 / TABLES 10, 11  McNemar's test",
           ["reproduce_results.py: mcnemar(), holm()   (correct/incorrect pairs from the same classify() results)"],
           ["b = MFLD-Net right and proposed wrong      c = proposed right and MFLD-Net wrong",
            "b+c >= 25: chi2 = (|b-c|-1)^2 / (b+c)       otherwise exact two-sided binomial",
            "Holm-Bonferroni adjustment over the five per-criterion p-values"])
    tables = (
        ("Table 10  without deferral", False,
         [["247", "0", "0", "exact", "1.000", "1.000"], ["247", "16", "53", "chi2=18.78", "<0.001", "<0.001"],
          ["247", "3", "30", "chi2=20.48", "<0.001", "<0.001"], ["247", "0", "17", "exact", "<0.001", "<0.001"],
          ["247", "0", "16", "exact", "<0.001", "<0.001"]], ["1235", "19", "116", "chi2=68.27", "<0.001"]),
        ("Table 11  on the cases the proposed model decided", True,
         [["156", "0", "0", "exact", "1.000", "1.000"], ["91", "1", "11", "exact", "0.006", "0.019"],
          ["195", "0", "18", "exact", "<0.001", "<0.001"], ["238", "0", "14", "exact", "<0.001", "<0.001"],
          ["201", "0", "8", "exact", "0.008", "0.019"]], ["881", "1", "51", "chi2=46.17", "<0.001"]),
    )
    for title, only, paper, paper_pooled in tables:
        print(title)
        print(f"{'':<44}{'n  b  c  statistic  p  adjusted p':<40}")
        results = []
        for key in KEYS:
            t = pooled(d, [key], "truth", only)
            right_o, right_m = pooled(d, [key], "ours", only) == t, pooled(d, [key], "mfld", only) == t
            b, c = int((right_m & ~right_o).sum()), int((right_o & ~right_m).sum())
            results.append((len(t), b, c, *mcnemar(b, c)))
        for key, r, adj, p in zip(KEYS, results, holm([r[4] for r in results]), paper):
            show(NAME[key], [str(r[0]), str(r[1]), str(r[2]), r[3], fp_text(r[4]), fp_text(adj)], p)
        b, c = sum(r[1] for r in results), sum(r[2] for r in results)
        stat, p = mcnemar(b, c)
        show("Pooled", [str(sum(r[0] for r in results)), str(b), str(c), stat, fp_text(p)], paper_pooled)
        print()


def main() -> None:
    sections = {"inputs": inputs, "factors": factors, "table1": table1, "rq1": rq1, "rq2": rq2, "deferral": deferral, "rq3": rq3}
    parser = argparse.ArgumentParser(description="Recompute the Chapter 4 results.")
    parser.add_argument("--section", choices=list(sections), help="run one section only")
    args = parser.parse_args()
    data = load()
    for name, fn in sections.items():
        if args.section in (None, name):
            fn(data)
    if checks["ok"] + checks["diff"]:
        print()
        print("-" * 100)
        print(f"rows checked: {checks['ok'] + checks['diff']}    matching: {checks['ok']}    different: {checks['diff']}")


if __name__ == "__main__":
    main()
