"""Verify that Member_4_Report_Sections.md matches the executed notebook outputs.

1. Table-level check: each results table in the report is rebuilt row by row from the
   CSVs exported by 03_Feature_Selection.ipynb and 04_Final_Evaluation.ipynb, and every
   expected row must appear verbatim (after normalising minus signs and bold markers).
2. Number-level check: every three-decimal number in the report must occur in an
   exported table, a notebook output, or a documented derived quantity.

Run from the repository folder after both notebooks:  python verify_report.py
"""
import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
T = REPO / "member4_outputs" / "tables"
report = (REPO / "Member_4_Report_Sections.md").read_text(encoding="utf-8")


def norm(cell):
    return cell.replace("**", "").replace("−", "-").replace("*", "").strip()


rows = [[norm(c) for c in line.strip().strip("|").split("|")]
        for line in report.splitlines() if line.strip().startswith("|") and "---" not in line]
f3 = "{:.3f}".format
sgn = lambda v: f"{v:+.3f}"
failures = []


def expect(label, cells, tail=False):
    cells = [norm(str(c)) for c in cells]
    ok = any((r[-len(cells):] if tail else r[:len(cells)]) == cells for r in rows)
    if not ok:
        failures.append(f"{label}: {cells}")


# Table 6.1-1 (top 8 ranks)
rk = {k: pd.read_csv(T / f"feature_ranking_{k}.csv") for k in ("with_G1_G2", "without_G1_G2")}
for i in range(8):
    a, b = rk["with_G1_G2"].iloc[i], rk["without_G1_G2"].iloc[i]
    expect("6.1-1", [i + 1, a.Feature, f3(a["Association (|r_pb| or V)"]),
                     b.Feature, f3(b["Association (|r_pb| or V)"])])

# Table 6.1-2 (F1 by k): last three cells of each row
allsub = pd.read_csv(T / "feature_selection_all_subsets_cv.csv")
for (sc, k), g in allsub.groupby(["Scenario", "Features (k)"]):
    g = g.set_index("Model")
    expect("6.1-2", [f3(g.loc[m, "Failure F1"]) for m in ("KNN", "Decision Tree", "Random Forest")], tail=True)

# Table 6.1-3 (best subsets)
for _, r in pd.read_csv(T / "feature_selection_best_subsets_cv.csv").iterrows():
    expect("6.1-3", [r.Scenario, r.Model, r["Selected k"], r["Selected features"], f3(r.Accuracy),
                     f3(r["Failure precision"]), f3(r["Failure recall"]), f3(r["Failure F1"]),
                     f3(r["All-feature F1"])])

# Table 6.2-1 (CV F1 in parentheses)
for _, r in pd.read_csv(T / "final_hyperparameters_retuned.csv").iterrows():
    row = [x for x in rows if x[:3] == [r.Scenario, r.Model, str(r.k)] and len(x) == 5 and "(" in x[3]]
    if not row or f"({f3(r['CV F1 (Member 3 params)'])})" not in row[0][3] \
            or f"({f3(r['CV F1 (retuned)'])})" not in row[0][4]:
        failures.append(f"6.2-1: {r.Scenario} {r.Model}")

# Table 6.2-2 (nested CV)
ns = pd.read_csv(T / "nested_cv_summary.csv")
gain = pd.read_csv(T / "nested_cv_selection_gain.csv").set_index(["Scenario", "Model"])
for (sc, m), g in ns.groupby(["Scenario", "Model"], sort=False):
    a = g[g.Procedure == "All features + tuning"].iloc[0]
    b = g[g.Procedure == "Feature selection + retuning"].iloc[0]
    gr = gain.loc[(sc, m)]
    expect("6.2-2", [sc, m, f3(a["Failure F1"]), f3(b["Failure F1"]),
                     f"{sgn(gr['Mean F1 gain from selection'])} ({gr['Folds improved']})",
                     b["k chosen per outer fold"], f3(b["Optimism (non-nested - nested)"])])

# Table 6.2-3 (test metrics with CIs, primary scenario)
names = {"KNN": "KNN (G2)", "Decision Tree": "Decision Tree (G2, G1)", "Random Forest": "Random Forest (16 features)"}
for _, r in pd.read_csv(T / "final_model_comparison_test.csv").query("Scenario == 'With G1 and G2'").iterrows():
    expect("6.2-3", [names[r.Model], r.Accuracy, r["Failure precision"], r["Failure recall"],
                     r["Failure F1"], r["ROC-AUC"]])

# Tables 6.2-4 and 6.2-6 (confusion counts)
cm = pd.read_csv(T / "test_confusion_matrices.csv").query("Features == 'Selected'")
for _, r in cm.query("Scenario == 'With G1 and G2'").iterrows():
    expect("6.2-4", [r.Model, r.TP, r.FN, r.FP, r.TN])
test = pd.read_csv(T / "test_results_with_ci.csv").query("Features == 'Selected' and Scenario == 'Without G1 and G2'")
for _, r in test.iterrows():
    c = cm.query("Scenario == 'Without G1 and G2' and Model == @r.Model").iloc[0]
    expect("6.2-6", [f3(r.Accuracy), f3(r["Failure precision"]), f3(r["Failure recall"]),
                     f3(r["Failure F1"]), f3(r["ROC-AUC"]), f"{c.TP} / {c.FN} / {c.FP} / {c.TN}"], tail=True)

# Table 6.2-5 (fair comparison)
for _, r in pd.read_csv(T / "fair_comparison_identical_tuning.csv").iterrows():
    expect("6.2-5", [r.Scenario, r.Model, r["k (Arm B)"], f"{f3(r['CV F1 A'])} / {f3(r['CV F1 B'])}",
                     f"{f3(r['Nested F1 A'])} / {f3(r['Nested F1 B'])}",
                     f"{f3(r['Test Failure F1 A'])} / {f3(r['Test Failure F1 B'])}",
                     f"{sgn(r['Test Failure F1 B-A'])} [{f3(r['Failure F1 B-A CI low'])}, {f3(r['Failure F1 B-A CI high'])}]",
                     f"{f3(r['Test Failure recall A'])} → {f3(r['Test Failure recall B'])}"])
    if not r["Arm A = Member 3 params"]:
        failures.append(f"6.2-5: Arm A differs from Member 3 for {r.Scenario} {r.Model}; text must change")

# CV-vs-test gap table
fvs = pd.read_csv(T / "full_vs_selected_comparison.csv").query("Scenario == 'With G1 and G2'")
for _, r in fvs.iterrows():
    expect("CV-test gap", [r.Model, f3(r["CV F1 all (Member 3)"]), f3(r["Test F1 all"])])

# ---- Number-level check ----
values = set()


def add(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return
    for v in (x, -x):
        values.add(f"{v:.3f}")


for f in list(T.glob("*.csv")) + list((REPO / "figures").glob("*.csv")):
    for v in pd.read_csv(f).to_numpy().ravel():
        add(v)
        if isinstance(v, str):
            for n in re.findall(r"-?\d+\.\d+", v):
                add(n)
imp = pd.read_csv(T / "rf_feature_importance_with_G1_G2.csv", index_col=0).iloc[:, 0]
add(imp["G1"] + imp["G2"])
for nb in ("03_Feature_Selection.ipynb", "04_Final_Evaluation.ipynb"):
    for c in json.loads((REPO / nb).read_text(encoding="utf-8"))["cells"]:
        for o in c.get("outputs", []):
            t = "".join(o.get("text", "")) + "".join(o.get("data", {}).get("text/plain", ""))
            for n in re.findall(r"-?\d+\.\d{3}\b", t):
                add(n)
chance = {0.044, 0.088}                       # documented analytic chance levels (Section 6.1.1)
nums = re.findall(r"(?<![\d.])[−-]?\d\.\d{3}(?!\d)", report)
missing = sorted({n for n in nums if f"{float(n.replace('−', '-')):.3f}" not in values
                  and abs(float(n.replace('−', '-'))) not in chance})

n_tables = sum(1 for _ in rows)
print(f"Table-level check: {n_tables} report table rows scanned; {len(failures)} mismatches")
for f in failures:
    print("   MISMATCH", f)
print(f"Number-level check: {len(nums)} three-decimal numbers; {len(missing)} without a source: {missing}")
assert not failures and not missing, "report does not match the executed outputs"
print("REPORT VERIFIED: all tables and numbers match the executed notebooks.")
