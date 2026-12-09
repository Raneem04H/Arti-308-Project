# Member 4: feature selection and final evaluation

This covers the Abstract and Sections 6.1, 6.2, 6.3 and 7.0, written in `Member_4_Report_Sections.md`, plus the notebooks and outputs behind them. No file belonging to Member 2 or Member 3 was modified.

## Files added

| File | Purpose |
| --- | --- |
| `03_Feature_Selection.ipynb` | Section 6.1. In-fold feature ranking, recursive halving, 5-fold CV for KNN, Decision Tree and Random Forest in both scenarios, mutual-information sensitivity check |
| `04_Final_Evaluation.ipynb` | Sections 6.2 and 6.3. Retuning on training data, nested CV, a single held-out test evaluation, bootstrap confidence intervals, confusion matrices, ROC curves, full vs selected comparison, scenario without G1 and G2 |
| `member4_feature_selection.py` | Shared code (version 1.4.0): test-set-isolating loaders and a memory audit, association measures (with zero-frequency-safe Cramér's V), deterministic ranking, halving sizes, the `TopKAssociationSelector` transformer, and Member 2's preprocessing with columns chosen by data type |
| `verify_report.py` | Checks every report table cell and every three-decimal number against the exported CSVs and notebook outputs. Run with `python verify_report.py` |
| `test_member4_feature_selection.py` | Unit tests (9): Cramér's V against SciPy, the memory audit, and on degenerate or zero-frequency tables, point-biserial correlation, halving sequences, selector determinism. Run with `python test_member4_feature_selection.py` |
| `Member_4_Report_Sections.md` | Report text, ready to paste into the instructor's template |
| `member4_outputs/figures/` | All figures (PNG, 300 DPI) |
| `member4_outputs/tables/` | All result tables (CSV, unrounded) |
| `member4_outputs/results/` | `best_feature_subsets.json` (from 03) and `final_model_config.json` (frozen before testing, from 04) |

## How to reproduce

1. Keep the repository layout unchanged. Both notebooks need these files in the same folder: `Data_Preprocessing.ipynb`, `student-por.csv`, `member4_feature_selection.py` and `figures/*.csv` (Member 3's exports).
2. Run `03_Feature_Selection.ipynb` (about 1 minute), then `04_Final_Evaluation.ipynb` (about 10 minutes on 2 CPU cores, mostly nested CV). Use **Restart Kernel and Run All** for each.
   - To run without opening Jupyter: `jupyter nbconvert --to notebook --execute --inplace 03_Feature_Selection.ipynb`, then the same for `04` with `--ExecutePreprocessor.timeout=3000`.
3. Every random step uses seed 42: the split, CV folds, trees, mutual information and the bootstrap. Re-running produces identical numbers.

**Tested environment:** Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy (bundled with scikit-learn), Matplotlib 3.11.2, seaborn 0.13.2, Jupyter (nbconvert, ipykernel). Notebook 03 also asserts that its full-feature pipelines reproduce Member 3's published CV scores exactly. This confirms the inherited split, folds, preprocessing and hyperparameters were used unchanged.

## Ranking method (decision)

All selection decisions use **one** ranking: |point-biserial r| for numerical features and Cramér's V for categorical features, as prescribed by the template's correlation-based procedure. It is set as `RANKING_METHOD = "correlation"` in both notebooks, and notebook 04 asserts that it matches what notebook 03 saved. Mutual information was considered in early planning but not adopted. It appears only in a separately labelled sensitivity table (`feature_selection_mi_sensitivity.csv`).

## Built-in verification

| Check | Where | Result |
| --- | --- | --- |
| Inherited setup reproduces Member 3's CV scores exactly | 03, Section 6 | assertion passes |
| Halving sequences are 32-16-8-4-2-1 and 30-15-8-4-2-1 | 03, Section 8; unit tests | assertion passes |
| Selector fitted independently in every training fold (rows, no validation or test rows, ranking identical to a from-scratch fold ranking, separate objects) | 03, Section 9a; `tables/fold_selection_audit.csv` | 60/60 fold fits pass |
| Cramér's V is finite, in [0, 1] and equal to SciPy on the real data | 03, Section 9a; unit tests | 85/85 feature-fold combinations pass |
| Nested CV executed as designed (60 outer-fold results, outer folds partition the training set, refits use outer-training rows only, no test rows) | 04, Section 7; `tables/nested_cv_folds.csv` | assertions pass |
| Helper-module version and audit attributes present (stamp printed: version 1.3.0 plus SHA-256) | first cells of 03 and 04 | assertion passes |
| Test-set isolation: Member 2's notebook runs unchanged in a private namespace (`load_training_partition`). Only training copies, test row numbers and dataset counts are kept, and the namespace is cleared | 03 and 04, Section 3 | applied |
| Memory audit (`find_test_rows`): no data object or fitted selector holds a test row. Confirmed to flag the earlier in-process approach (13 objects) | 03, Sections 4, 9a and 15; 04, Sections 5 and 9 | passes in both notebooks |
| Test partition obtained only in Section 9 of 04, by re-running Member 2's notebook (`load_test_partition`), after asserting the regenerated training partition and split are identical | 04, Section 9 | assertion passes |
| Final configurations frozen before the test partition is obtained, then re-read and checked | 04, Sections 8 and 9; `results/final_model_config.json` | assertion passes |
| Fair comparison: all-feature arm re-tuned with the identical procedure reproduces Member 3's parameters | 04, Section 14b; `tables/fair_comparison_identical_tuning.csv` | 6/6 identical |
| Category-count bias of Cramér's V: bias-corrected sensitivity analysis | 03, Sections 7 and 13; `tables/feature_selection_mi_sensitivity.csv` | primary-scenario conclusions unchanged |
| Every report table and number matches the exported CSVs | `verify_report.py` | all checks pass |

## Map from report to outputs

| Report item | File |
| --- | --- |
| Figure 5: feature ranking | `figures/fig_feature_ranking.png` |
| Figure 6: feature selection performance plot | `figures/fig_feature_selection_performance.png` |
| Table 6.1-1: ranking | `tables/feature_ranking_with_G1_G2.csv`, `..._without_G1_G2.csv` |
| Table 6.1-2: F1 by subset size | `tables/feature_selection_f1_by_k_*.csv`, `tables/feature_selection_all_subsets_cv.csv` |
| Table 6.1-3: feature subset comparison table | `tables/feature_selection_best_subsets_cv.csv` |
| Mutual-information sensitivity check | `tables/feature_selection_mi_sensitivity.csv` |
| Ranking stability across folds | `tables/fold_ranking_stability_*.csv` |
| Table 6.2-1: final hyperparameters | `tables/final_hyperparameters_retuned.csv` |
| Table 6.2-2: nested CV | `tables/nested_cv_summary.csv`, `nested_cv_folds.csv`, `nested_cv_selection_gain.csv` |
| Table 6.2-3: final model comparison table (test, with CIs) | `tables/final_model_comparison_test.csv`, `test_results_with_ci.csv` |
| Figure 7: three confusion matrices | `figures/fig_confusion_matrix_knn.png`, `..._decision_tree.png`, `..._random_forest.png` |
| Table 6.2-4: confusion counts | `tables/test_confusion_matrices.csv` |
| Figure 8: comparative ROC curve | `figures/fig_roc_with_G1_G2.png` |
| Pairwise model differences | `tables/test_pairwise_differences.csv` |
| Table 6.2-5: fair comparison under identical tuning | `tables/fair_comparison_identical_tuning.csv` (also `full_vs_selected_comparison.csv`) |
| Figure 9: all features vs selected subset, test F1 | `figures/fig_full_vs_selected_test_f1.png` |
| Table 6.2-6: without G1 and G2 | `tables/scenario_comparison_test.csv`, `figures/fig_confusion_matrices_without_G1_G2.png`, `figures/fig_roc_without_G1_G2.png` |
| Table 6.3-1: previous studies comparison (**pending verification**) | Restates Member 1's Section 2 and Table 1 summaries; not checked against the original papers |

## Items for other team members

* **Member 1 (blocking for 6.3.1):** no papers or reference entries for [1]–[8] exist in the repository or the uploads, and the template's References section is empty. Table 6.3-1 is therefore marked **pending verification**. It restates only the team's Section 2 summaries. Member 1 needs to supply the full texts and complete references and check every row. The gap table in Section 2.5 has a column "[9]" that matches no reviewed study.
* **Member 3 / all:** `requirements.txt` is saved in UTF-16 with Windows line endings and pins `pywinpty`, which only installs on Windows, so `pip install -r` fails on macOS and Linux. The versions in `README.md` (scikit-learn 1.8.0, pandas 2.2.3) and in `Member_3_Report_Sections.md` (Python 3.12.16) differ from those in the template's Section 5.2 and the notebook outputs (Python 3.14.3, pandas 2.3.3, scikit-learn 1.9.1). The documents should be brought into agreement.
* **Member 3:** Random Forest recall of 0.7125 appears as 0.712 in the template's Table 6.0-1 and as 0.713 in the Markdown sections. The Member 4 tables print 0.713.
* **Report integration:** the template's Section 5.2 workflow (Figure 1) already describes the Member 4 steps implemented here. The Introduction placeholder ("Insert a brief summary of the final experimental results…") can draw on the Abstract.
