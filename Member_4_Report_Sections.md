# Member 4 report sections

Sections: Abstract, 6.1, 6.2, 6.3 and 7.0, following the instructor's template numbering. Every number comes from the executed notebooks `03_Feature_Selection.ipynb` and `04_Final_Evaluation.ipynb` and the tables they write to `member4_outputs/tables/`. Values are rounded to three decimals from unrounded outputs, and differences are computed before rounding. Figures continue the numbering of Member 3's Figures 1–4. Tables use the template's section-based numbering. Citations [1]–[8] refer to the studies in Member 1's Section 2.

Notation: *V* is the number of eligible input features, and *k* is the number of features kept in a subset. To avoid confusion with *k*, KNN's number of neighbours is always written `n_neighbors`.

---

## Abstract

Identifying students who are likely to fail before final assessments take place allows schools to provide timely academic support. Earlier work on the Portuguese-language records of the UCI Student Performance dataset has shown that machine learning can predict academic outcomes. However, reported results depend heavily on the earlier-period grades. They are often summarised by accuracy, even though the classes are imbalanced. They also rarely show how progressively reducing the input features affects different classifiers under one common protocol. This project predicts whether a student will fail (final grade below 10 out of 20) or pass, using the 649 student records, with failure treated as the positive class. K-Nearest Neighbours, Decision Tree and Random Forest were trained on a stratified 80/20 split, and the 130 test records were kept untouched until the final evaluation. The hyperparameters were tuned by five-fold stratified cross-validation, using failure-class F1 as the selection criterion. Features were ranked by their correlation-type association with the outcome, recomputed inside every training fold. The feature set was then halved repeatedly from all eligible features down to one. The best subset for each classifier was chosen by cross-validation, and the hyperparameters were retuned on the training data. Nested cross-validation was used to estimate the bias introduced by these selection steps. Performance was measured with accuracy, failure precision, recall, F1-score, ROC-AUC, confusion matrices and bootstrap confidence intervals. When the first- and second-period grades were available, very small subsets performed best. On the test set, K-Nearest Neighbours using only the second-period grade reached a failure F1-score of 0.800 and an accuracy of 0.946. A Decision Tree using both earlier grades identified 15 of the 20 failing students (recall 0.750) with the highest ROC-AUC (0.974). Nested cross-validation confirmed a clear benefit of feature selection for K-Nearest Neighbours, but not for the tree-based models when grades were available. Without the earlier grades, the best test failure F1-score fell to 0.333 and no model exceeded the accuracy of predicting that every student passes. The results show that earlier grades carry most of the predictive information, that compact and interpretable models are sufficient once those grades exist, and that reliable prediction before any grades are available requires richer data. Predictions of this kind should support, not replace, the judgement of teachers and advisors.

---

## 6.1 Results of Investigating the Effect of Feature Selection on the Dataset

### 6.1.1 Procedure

The template's recursive feature-elimination procedure was applied separately to the 32-feature scenario with G1 and G2 (primary) and the 30-feature scenario without them (secondary). G3 was excluded in both scenarios because it defines the target. All steps used the 519 training records only.

**Feature ranking.** The template ranks features by their correlation with the target. Pearson correlation is defined only for numerical variables. In the 32-feature scenario, 15 inputs are numerical and 17 are nominal, so a correlation-family coefficient appropriate to each type was used:

* **Numerical feature:** the absolute point-biserial correlation, |r<sub>pb</sub>|. This is Pearson's *r* between the feature and the 0/1 target: r<sub>pb</sub> = ((x̄<sub>1</sub> − x̄<sub>0</sub>)/s<sub>x</sub>)·√(n<sub>1</sub>n<sub>0</sub>/n²), where x̄<sub>1</sub> and x̄<sub>0</sub> are the class means of the feature, s<sub>x</sub> is its standard deviation, and n<sub>1</sub> and n<sub>0</sub> are the class sizes.
* **Nominal feature:** Cramér's V from the feature-by-class contingency table. Here χ² = Σ(O − E)²/E, and V = √(χ²/(n·min(r − 1, c − 1))) = √(χ²/n) for a binary target.

Both coefficients lie between 0 and 1. For a two-level feature, Cramér's V equals |φ|, the absolute Pearson correlation of the feature's 0/1 indicator with the target, so the two measures agree wherever both apply. Absolute values were used because a strong negative association, such as that of `failures`, is as informative as a positive one. Ties were broken alphabetically so that the ranking is deterministic.

To keep Cramér's V numerically safe, categories or classes with no observations in a training fold are removed before χ² is computed. Every expected frequency E<sub>ij</sub> is therefore strictly positive. Any table with fewer than two non-empty rows or columns scores 0, and any non-finite result is also set to 0. On the real data, the implementation returned finite values in [0, 1] for all 85 combinations of the 17 categorical features and 5 training folds, and every value equals SciPy's reference Cramér's V.

**Choice of ranking method.** This correlation-based ranking is the only ranking used for every selection decision: the subset comparison, the final models and the nested cross-validation. It follows the template's instruction to rank by correlation with the target. Mutual information was considered during planning but not adopted, because it departs from the template and its estimator for continuous features depends on a random seed. It appears only as a separately reported sensitivity analysis (Section 6.1.4).

**Leakage control.** The ranking is supervised, so it was implemented as a scikit-learn transformer placed first in each pipeline: selector → Member 2's preprocessing → classifier. In every cross-validation split, the selector ranks features using only the four training folds. The imputation, one-hot encoding and (for KNN) scaling are fitted on the same folds, and the held-out fold is used only for scoring. The test partition was never used.

This was checked explicitly for all 60 selector fits (2 scenarios × 6 subset sizes × 5 folds). Each fold had its own fitted selector, built from exactly that fold's training rows (415 or 416). None of them saw a validation or test row, and each produced the same ranking as one computed from scratch on that fold alone (`fold_selection_audit.csv`). As a check that the inherited setup was reproduced exactly, the pipeline with all features kept gave every one of Member 3's tuned cross-validation scores (Table 6.0-1 and Table 6.0-2) unchanged.

**Recursive halving.** Subsets of size *V*, *V*/2, *V*/4 and so on down to one feature were formed from the ranking. When a size is odd, the next size is rounded up (⌈*k*/2⌉), so that no step removes more than half of the features and the sequence always ends at a single feature. This gives *k* = 32, 16, 8, 4, 2, 1 with grades, and *k* = 30, 15, 8, 4, 2, 1 without grades. Both sequences are asserted in the notebook and covered by unit tests. Each subset is the top-*k* of the ranking, so every smaller subset is contained in the larger ones.

**Cross-validation.** Each subset was evaluated for each classifier with Member 3's five stratified, shuffled folds (seed 42), scorers and tuned hyperparameters (Table 5.4-1). The template suggests 10-fold cross-validation, but the team's five-fold scheme was kept so that the results are directly comparable with Section 6.0. Holding the hyperparameters fixed isolates the effect of the number of features. Retuning for the chosen subsets is reported in Section 6.2.1. For each model, the subset with the highest mean validation failure F1 was selected, with exact ties resolved in favour of fewer features.

### 6.1.2 Feature ranking

Figure 5 shows the association of every feature with the target, computed on the full training partition. This is the ranking used by the final models, which are refitted on all 519 training records. The earlier grades dominate: G2 (|r<sub>pb</sub>| = 0.587) and G1 (0.574) are followed by `failures` (0.423), the wish to pursue higher education, `higher` (V = 0.367), and `school` (V = 0.332). Most remaining features have weak associations below 0.21. When G1 and G2 are removed, the order of the remaining features is unchanged and `failures` becomes the strongest predictor.

![Feature ranking](member4_outputs/figures/fig_feature_ranking.png)

*Figure 5. Association of each eligible feature with the target on the training partition (n = 519). Blue bars show |point-biserial r| for numerical features, and orange bars show Cramér's V for nominal features.*

Because ranking is repeated within each fold, the subsets used during cross-validation can differ slightly between folds. G2, G1 and `failures` were in the top four in all five training folds. G2 ranked first in four folds, and G1 ranked first in the remaining one (`fold_ranking_stability_with_G1_G2.csv`). Without grades, `failures`, `higher` and `school` were in the top four in all five folds.

| Rank | With G1 and G2 | Score | Without G1 and G2 | Score |
| --- | --- | --- | --- | --- |
| 1 | G2 | 0.587 | failures | 0.423 |
| 2 | G1 | 0.574 | higher | 0.367 |
| 3 | failures | 0.423 | school | 0.332 |
| 4 | higher | 0.367 | Medu | 0.203 |
| 5 | school | 0.332 | reason | 0.192 |
| 6 | Medu | 0.203 | Mjob | 0.188 |
| 7 | reason | 0.192 | studytime | 0.173 |
| 8 | Mjob | 0.188 | Fedu | 0.165 |

*Table 6.1-1. The eight most strongly associated features on the training partition. Complete rankings: `member4_outputs/tables/feature_ranking_*.csv`.*

### 6.1.3 Results of the different feature subsets

Table 6.1-2 reports the mean five-fold validation failure F1 for every subset size, and Figure 6 plots it with ±1 fold standard deviation.

| Features used | KNN | Decision Tree | Random Forest |
| --- | --- | --- | --- |
| **With G1 and G2** | | | |
| All (*k* = 32) | 0.543 | 0.704 | 0.772 |
| Best *V*/2 (*k* = 16) | 0.605 | 0.664 | **0.783** |
| Best *V*/4 (*k* = 8) | 0.633 | 0.678 | 0.755 |
| Best *V*/8 (*k* = 4) | 0.729 | 0.736 | 0.754 |
| Best *V*/16 (*k* = 2) | 0.736 | **0.773** | 0.739 |
| Best feature (*k* = 1) | **0.749** | 0.755 | 0.755 |
| **Without G1 and G2** | | | |
| All (*k* = 30) | 0.344 | 0.527 | 0.380 |
| Best 15 | 0.341 | 0.494 | **0.459** |
| Best 8 | 0.394 | 0.465 | 0.391 |
| Best 4 | 0.352 | **0.536** | 0.388 |
| Best 2 | 0.366 | 0.296 | 0.279 |
| Best feature (*k* = 1) | **0.396** | 0.299 | 0.299 |

*Table 6.1-2. Mean five-fold cross-validation failure F1 (training partition) for each subset size, using Member 3's tuned hyperparameters. Bold marks each model's selected subset. The other metrics are in `feature_selection_all_subsets_cv.csv`.*

![Feature selection performance](member4_outputs/figures/fig_feature_selection_performance.png)

*Figure 6. Validation failure F1 as the number of selected features is halved. Shaded bands show ±1 standard deviation across folds, and open circles mark the selected subset for each model.*

Table 6.1-3 summarises the selected subset for each model with all five validation metrics.

| Scenario | Model | *k* | Selected features | Accuracy | Precision | Recall | F1-score | F1 with all features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| With G1 and G2 | KNN | 1 | G2 | 0.927 | 0.820 | 0.700 | 0.749 | 0.543 |
| With G1 and G2 | Decision Tree | 2 | G2, G1 | 0.933 | 0.826 | 0.738 | 0.773 | 0.704 |
| With G1 and G2 | Random Forest | 16 | G2, G1, failures, higher, school, Medu, reason, Mjob, studytime, Fedu, Dalc, freetime, age, Walc, address, guardian | 0.938 | 0.858 | 0.738 | 0.783 | 0.772 |
| Without G1 and G2 | KNN | 1 | failures | 0.842 | 0.482 | 0.362 | 0.396 | 0.344 |
| Without G1 and G2 | Decision Tree | 4 | failures, higher, school, Medu | 0.879 | 0.709 | 0.487 | 0.536 | 0.527 |
| Without G1 and G2 | Random Forest | 15 | failures, higher, school, Medu, reason, Mjob, studytime, Fedu, Dalc, freetime, age, Walc, address, guardian, goout | 0.865 | 0.601 | 0.375 | 0.459 | 0.380 |

*Table 6.1-3. Feature selection comparison table: the best subset for each model, with five-fold cross-validation means on the training partition. Precision, recall and F1-score refer to the failure class.*

### 6.1.4 Discussion

**KNN benefited most from feature reduction.** With grades, its failure F1 rose every time features were removed, from 0.543 with all 32 features to 0.749 with G2 alone. Over the same steps, failure recall rose from 0.438 to 0.700. KNN weights every standardised input equally in its distance calculation. Features with little relation to the outcome, together with the many indicator columns created by one-hot encoding, dilute the distance contributed by the few informative variables. Removing them lets the neighbourhoods reflect academic performance more closely.

**Decision Tree peaked with the two earlier grades.** Its F1 dipped at 16 and 8 features (0.664 and 0.678), then rose to 0.773 with G2 and G1. Because a tree chooses its own splits, irrelevant features matter less than they do for KNN. Even so, with *max_depth* = None the full-feature tree can fit spurious splits on weak features, and restricting the inputs reduced this.

**Random Forest was largely insensitive to the subset size.** Its F1 stayed between 0.739 and 0.783 for every *k*. The best value, at *k* = 16, was only 0.011 above the all-feature score. This is far smaller than the fold-to-fold standard deviation (0.068–0.084), so it cannot be distinguished from noise. Averaging many trees built on random feature subsets already limits the influence of weak features. At *k* = 1, Decision Tree and Random Forest give identical scores, because both reduce to threshold rules on G2.

**Few features are enough when earlier grades are available.** For all three models with grades, the smallest subset whose mean F1 lay within one standard error of the best was *k* = 1. In other words, G2 alone performs statistically as well as any larger subset. This agrees with the ranking: G2 (0.587) and G1 (0.574) are well ahead of the next feature, `failures` (0.423), and roughly three times as strong as any feature from rank 6 onward (≤ 0.203).

**Without G1 and G2, the gains were smaller and less consistent.** The best subsets improved validation F1 by 0.009 (Decision Tree), 0.052 (KNN) and 0.080 (Random Forest). No subset raised failure F1 above 0.536, and keeping only one or two features generally hurt the tree models (F1 ≤ 0.299). Without grades, the information is spread over several weak predictors, so aggressive reduction removes useful signal.

**The conclusions are partly robust to the ranking measure.** The whole experiment was repeated with a mutual-information ranking. The two rankings agreed closely: the Spearman rank correlation was 0.755 with grades and 0.810 without. With grades, mutual information selected the same subsets for KNN (*k* = 1) and Decision Tree (*k* = 2). For Random Forest it selected all 32 features, consistent with that model's flat curve. Without grades, the selected sizes differed for all three models (`feature_selection_mi_sensitivity.csv`). The secondary-scenario subsets are therefore less stable.

**These validation scores are optimistic.** The subset was chosen on the same folds that scored it, so the selected-subset scores in Table 6.1-3 are biased upward. In Section 6.2.2, nested cross-validation measures this bias, and the final models are then checked on the untouched test set.

---

## 6.2 Discussion of Final Results

### 6.2.1 Construction of the final models

For each model, the selected feature subset from Section 6.1 was kept. Member 3's hyperparameters had been tuned with all features, while the selected subsets contain as few as one or two features. They were therefore retuned with **Member 3's grid, folds and failure-F1 criterion on the training partition only** (Table 6.2-1). Every final model was then refitted on all 519 training records. Its configuration was written to `final_model_config.json` before the test set was used.

| Scenario | Model | *k* | Member 3 parameters (CV F1) | Retuned parameters (CV F1) |
| --- | --- | --- | --- | --- |
| With G1 and G2 | KNN | 1 | n_neighbors = 3, distance, euclidean (0.749) | n_neighbors = 5, uniform, euclidean (0.755) |
| With G1 and G2 | Decision Tree | 2 | gini, depth None, min split 2 (0.773) | entropy, depth 8, min split 10 (0.787) |
| With G1 and G2 | Random Forest | 16 | 50 trees, depth None, min split 2 (0.783) | unchanged (0.783) |
| Without G1 and G2 | KNN | 1 | n_neighbors = 3, distance, manhattan (0.396) | n_neighbors = 3, uniform, euclidean (0.396) |
| Without G1 and G2 | Decision Tree | 4 | gini, depth 3, min split 2 (0.536) | entropy, depth 3, min split 2 (0.569) |
| Without G1 and G2 | Random Forest | 15 | 50 trees, depth None, min split 2 (0.459) | 100 trees, depth 10, min split 10 (0.469) |

*Table 6.2-1. Hyperparameters of the final models. CV F1 is the mean five-fold failure F1 on the training partition.*

Retuning changed five of the six configurations but raised validation F1 by at most 0.033. The final primary Decision Tree has depth 6 and 23 leaves. Its root split is G1 ≤ 9.5, which means a first-period grade below the pass mark. Its next splits are thresholds on G2 between 8.5 and 10.5, so its decisions read directly as rules on the two earlier grades. With only one feature, the KNN model's prediction depends solely on the student's G2 value. In the final 16-feature Random Forest, G2 and G1 together account for 0.503 of the total impurity-based importance (0.269 and 0.235), followed by `failures` (0.070) and `higher` (0.063).

### 6.2.2 Nested cross-validation

**Purpose.** Choosing a subset size and hyperparameters on the same folds that score them makes those scores optimistic. Nested cross-validation estimates the performance of the *whole* model-building procedure without this bias.

**Design.** The outer loop uses Member 3's five folds. Inside each outer training split, the procedure is repeated from scratch with an inner five-fold cross-validation:

1. tune the hyperparameters with all features;
2. run recursive halving with those hyperparameters and choose the best *k*;
3. retune the hyperparameters for that *k*;
4. predict the unseen outer fold.

Step 1 on its own gives an unbiased estimate for the *no-selection* procedure on the same outer folds, so the two procedures can be compared directly.

The procedure was executed in full. It produced 60 outer-fold evaluations (2 scenarios × 3 models × 2 procedures × 5 outer folds) from 7,600 inner cross-validation fits. The notebook asserts that the outer validation folds partition the 519 training records. It also asserts that every refit used only outer-training rows and that no test record entered any selection or tuning step (`nested_cv_folds.csv`).

| Scenario | Model | Nested F1, all features | Nested F1, with selection | Mean gain (folds improved) | *k* chosen per outer fold | Optimism of non-nested F1 |
| --- | --- | --- | --- | --- | --- | --- |
| With G1 and G2 | KNN | 0.448 | 0.734 | +0.286 (5/5) | 2, 2, 4, 4, 2 | 0.021 |
| With G1 and G2 | Decision Tree | 0.705 | 0.689 | −0.017 (1/5) | 2, 32, 16, 8, 16 | 0.099 |
| With G1 and G2 | Random Forest | 0.742 | 0.733 | −0.008 (1/5) | 32, 8, 8, 32, 2 | 0.050 |
| Without G1 and G2 | KNN | 0.292 | 0.436 | +0.144 (4/5) | 4, 4, 4, 4, 2 | −0.040 |
| Without G1 and G2 | Decision Tree | 0.405 | 0.406 | +0.000 (1/5) | 30, 4, 30, 1, 30 | 0.163 |
| Without G1 and G2 | Random Forest | 0.331 | 0.447 | +0.116 (5/5) | 8, 4, 4, 1, 4 | 0.022 |

*Table 6.2-2. Nested five-fold cross-validation (training partition). Optimism is the non-nested selected-subset F1 (Table 6.2-1, retuned) minus the nested F1 of the same procedure. Full results: `nested_cv_summary.csv` and `nested_cv_folds.csv`.*

Nested cross-validation separates real gains from selection bias:

* **KNN:** feature selection is a real improvement. The gain was +0.286 F1 with grades, positive in all five outer folds, and +0.144 without grades. The non-nested estimate was only slightly optimistic (0.021).
* **Decision Tree and Random Forest with grades:** the apparent benefit in Section 6.1 does not hold up. Nested F1 with selection (0.689 and 0.733) is marginally below that of tuning with all features (0.705 and 0.742). The non-nested estimates were optimistic by 0.099 and 0.050.
* **Random Forest without grades:** selection did help, by +0.116 in all five outer folds.
* **Stability:** the chosen *k* varied considerably between outer folds for the tree models, showing that their subset choice is unstable. KNN consistently preferred very small subsets.

### 6.2.3 Test-set results

All values in this section come from a single evaluation of the frozen models on the 130 test records (20 failures and 110 passes). They are separate from the cross-validation results above. The 95% confidence intervals come from a stratified percentile bootstrap (2,000 resamples, seed 42) that resamples failures and passes separately. Because there are only 20 failures, one more or one fewer detected failure changes recall by 0.05, so the intervals are wide. Predicting that every student passes gives a test accuracy of 0.846 and a failure recall of 0.

| Model (features) | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| KNN (G2) | **0.946** [0.915, 0.977] | **0.933** [0.800, 1.000] | 0.700 [0.500, 0.900] | **0.800** [0.629, 0.923] | 0.944 [0.898, 0.982] |
| Decision Tree (G2, G1) | 0.915 [0.869, 0.954] | 0.714 [0.560, 0.895] | **0.750** [0.550, 0.950] | 0.732 [0.585, 0.864] | **0.974** [0.946, 0.994] |
| Random Forest (16 features) | 0.869 [0.815, 0.923] | 0.571 [0.409, 0.765] | 0.600 [0.400, 0.800] | 0.585 [0.410, 0.744] | 0.928 [0.876, 0.971] |

*Table 6.2-3. Final model comparison table on the held-out test set (with G1 and G2). Precision, recall, F1-score and ROC-AUC treat failure as the positive class. Brackets give 95% stratified-bootstrap confidence intervals.*

![KNN confusion matrix](member4_outputs/figures/fig_confusion_matrix_knn.png) ![Decision Tree confusion matrix](member4_outputs/figures/fig_confusion_matrix_decision_tree.png) ![Random Forest confusion matrix](member4_outputs/figures/fig_confusion_matrix_random_forest.png)

*Figure 7. Test-set confusion matrices of the final (a) KNN, (b) Decision Tree and (c) Random Forest models. Rows are actual classes and columns are predicted classes, both ordered [Fail, Pass]. A combined panel is in `fig_confusion_matrices_with_G1_G2.png`.*

| Model | TP (failures flagged) | FN (failures missed) | FP (passes flagged) | TN (passes cleared) |
| --- | --- | --- | --- | --- |
| KNN | 14 | 6 | 1 | 109 |
| Decision Tree | 15 | 5 | 6 | 104 |
| Random Forest | 12 | 8 | 9 | 101 |

*Table 6.2-4. Confusion-matrix counts on the test set (with G1 and G2).*

**Reading the confusion matrices.**

* **True positive (TP):** a student who failed and was flagged, and so would be offered support.
* **True negative (TN):** a passing student who was correctly left unflagged.
* **False positive (FP):** a passing student who was flagged as at risk. The cost is an unnecessary intervention, such as extra tutoring or an advisor meeting. This is a modest cost in an educational setting, but too many false alerts reduce trust in the system and waste limited support resources.
* **False negative (FN):** a student who went on to fail but was predicted to pass. This is the most serious error, because the student receives no early support.

The Decision Tree missed the fewest failing students (5 of 20), at the cost of six false alerts. KNN missed one more failing student (6) but raised only one false alert, which explains its high precision. Random Forest missed 8 failing students and also raised 9 false alerts, the most errors of both kinds.

![ROC curves](member4_outputs/figures/fig_roc_with_G1_G2.png)

*Figure 8. Test-set ROC curves of the three final models (with G1 and G2). The true positive rate is failure recall, and the false positive rate is the share of passing students flagged.*

**Which model performed best?** It depends on the criterion:

1. **Accuracy and failure F1:** KNN using G2 alone was highest (0.946 and 0.800).
2. **Failure recall and ROC-AUC:** the Decision Tree using G2 and G1 was highest (0.750 and 0.974).
3. **Statistical significance:**
   * Paired bootstrap differences on the same resamples show that both models outperformed Random Forest on failure F1: KNN − RF = 0.215 [0.084, 0.346] and DT − RF = 0.146 [0.034, 0.283]. Both intervals exclude zero.
   * The F1 difference between Decision Tree and KNN (−0.068 [−0.159, 0.049]) and their recall difference (0.050 [0.000, 0.150]) are not distinguishable from zero.
   * The Decision Tree's ROC-AUC advantage over KNN (0.029 [0.004, 0.063]) is statistically distinguishable but small (`test_pairwise_differences.csv`).
4. **Shape of the ROC curves:** the Decision Tree reaches a true positive rate of 1.0 at a false positive rate of about 0.16, while KNN's curve has few distinct points because its scores depend on one integer-valued feature. The tree's failure probabilities therefore rank students better, and a lower decision threshold could raise its recall further, at the cost of more false alerts.

**How did feature selection affect test performance?** Table 6.2-5 compares the final models with full-feature models built with Member 3's tuned settings. The full-feature models were evaluated only for this comparison and played no part in any selection decision.

| Scenario | Model | CV F1 all (Member 3) | CV F1 selected | Test F1 all | Test F1 selected | Test change [95% CI] | Test recall all → selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| With G1 and G2 | KNN | 0.543 | 0.749 | 0.400 | 0.800 | +0.400 [0.207, 0.617] | 0.300 → 0.700 |
| With G1 and G2 | Decision Tree | 0.704 | 0.773 | 0.537 | 0.732 | +0.195 [0.051, 0.351] | 0.550 → 0.750 |
| With G1 and G2 | Random Forest | 0.772 | 0.783 | 0.650 | 0.585 | −0.065 [−0.161, 0.016] | 0.650 → 0.600 |
| Without G1 and G2 | KNN | 0.344 | 0.396 | 0.182 | 0.083 | −0.098 [−0.335, 0.167] | 0.150 → 0.050 |
| Without G1 and G2 | Decision Tree | 0.527 | 0.536 | 0.176 | 0.333 | +0.157 [0.006, 0.319] | 0.150 → 0.300 |
| Without G1 and G2 | Random Forest | 0.380 | 0.459 | 0.207 | 0.242 | +0.036 [−0.043, 0.168] | 0.150 → 0.200 |

*Table 6.2-5. All-feature compared with selected-feature models. The CV columns are training-partition five-fold means, and the test columns are held-out results. The change is selected minus all features, with a paired-bootstrap 95% CI.*

![Full vs selected](member4_outputs/figures/fig_full_vs_selected_test_f1.png)

*Figure 9. Test-set failure F1 with all eligible features and with the selected subset, with 95% bootstrap confidence intervals.*

With grades, feature selection improved KNN substantially on the test set: F1 doubled from 0.400 to 0.800 and recall rose from 0.300 to 0.700. This is consistent with the nested cross-validation evidence. It also improved the Decision Tree (+0.195, CI excluding zero), a larger gain than nested cross-validation predicted. For Random Forest, the selected model was slightly worse than the full-feature one (−0.065), but the interval includes zero. Taken together, the nested cross-validation and test results give a consistent picture:

* reducing the feature set clearly helps the distance-based KNN;
* it makes the single Decision Tree more compact and interpretable without loss, and possibly with some gain;
* it neither helps nor harms Random Forest, whose averaging over random feature subsets already limits the influence of weak features.

**Gap between cross-validation and test scores.** Every full-feature model scored lower on the test set than in cross-validation:

| Model (all features) | CV F1 | Test F1 |
| --- | --- | --- |
| KNN | 0.543 | 0.400 |
| Decision Tree | 0.704 | 0.537 |
| Random Forest | 0.772 | 0.650 |

The drop is therefore not caused by feature selection. Its likely sources are the optimism of tuned cross-validation scores and sampling variation in a test set with only 20 failures. The Random Forest's drop from 0.783 (validation) to 0.585 (test) is the largest. Its test interval [0.410, 0.744] shows how much a single 130-record evaluation can vary.

### 6.2.4 Secondary analysis: prediction without G1 and G2

| Model (features) | Accuracy | Precision | Recall | F1-score | ROC-AUC | TP / FN / FP / TN |
| --- | --- | --- | --- | --- | --- | --- |
| KNN (failures) | 0.831 | 0.250 | 0.050 | 0.083 | 0.614 | 1 / 19 / 3 / 107 |
| Decision Tree (failures, higher, school, Medu) | 0.815 | 0.375 | 0.300 | 0.333 | 0.689 | 6 / 14 / 10 / 100 |
| Random Forest (15 features) | 0.808 | 0.308 | 0.200 | 0.242 | 0.701 | 4 / 16 / 9 / 101 |

*Table 6.2-6. Final models without G1 and G2 on the held-out test set. Confidence intervals are in `test_results_with_ci.csv`, and confusion matrices are in `fig_confusion_matrices_without_G1_G2.png`; ROC curves are in `fig_roc_without_G1_G2.png`.*

Without the earlier grades, test performance fell sharply. Compared with the corresponding models with grades, failure F1 dropped by 0.717 (KNN), 0.398 (Decision Tree) and 0.343 (Random Forest).

* **Decision Tree** was again the most useful model. It identified 6 of the 20 failing students using four features: past failures, intention to pursue higher education, school and mother's education.
* **KNN**, which relied on the number of past failures alone, found only one failing student.
* **Accuracy:** all three models fell below the 0.846 accuracy of predicting that every student passes.
* **Ranking ability:** ROC-AUC values of 0.614–0.701 indicate only modest ranking ability.

This confirms Member 3's cross-validation finding that G1 and G2 carry most of the predictive information. Reliable early warning before any grades are available cannot be achieved with the remaining demographic and behavioural variables alone.

### 6.2.5 What-if considerations

Several design choices could change these results:

* **Decision threshold.** All models used the default threshold of 0.5. Lowering the failure threshold would trade false positives for fewer missed students. The Decision Tree's ROC curve shows that full recall is reachable with about 16% of passing students flagged. Any threshold change must be chosen on training data (for example, by cross-validation) and was not tested here.
* **Ranking measure.** Swapping correlation for mutual information leaves the primary-scenario conclusions unchanged for KNN and Decision Tree.
* **Selection rule.** A one-standard-error rule would have selected G2 alone for all three models with grades, giving an even simpler set of models.

---

## 6.3 Further Discussions

### 6.3.1 Comparison with previous studies

Table 6.3-1 places the final results beside the studies reviewed by Member 1 in Section 2. Study details are reproduced only as reported there. No additional values were introduced.

| Study | Dataset | Algorithms | Prediction task | Evaluation | Reported results |
| --- | --- | --- | --- | --- | --- |
| [1] | UCI Mathematics and Portuguese, evaluated separately | DT, RF, SVM, NN | Binary, five-level and regression, with and without G1/G2 | Accuracy | Portuguese binary: DT 93% with previous grades. Best without G1 and G2: RF 85%, against an 84.6% majority baseline |
| [2] | Combined Mathematics and Portuguese | SVM, NB, MLP | Binary, by feature group | 50–50 train/test split; accuracy | SVM 91% with grade history, 90% with all features, 77% background, 80% lifestyle |
| [3] | Several datasets incl. UCI (Portuguese: 649 records) | CNN with data augmentation | Performance estimation | Train/validation/test split; accuracy | 99.40% Portuguese, 99.67% combined |
| [4] | UCI Mathematics and Portuguese | SVM, RF, NN, GAN-generated data | Five-level grade prediction | Not stated in Section 2 | Regression outperformed direct classification |
| [5] | UCI Mathematics and Portuguese | DT, RF, KNN, SVM, NB, NN with Chi-square, Information Gain and correlation selection | Classification with 12 selected features | Precision | 95.3% precision (Portuguese) |
| [6] | UCI Mathematics and Portuguese (Portuguese: 30 → 13 features) | KNN, DT, NB, SVM, LDA with Harris Hawks + NSGA-III selection | Classification | Repeated 10-fold CV; accuracy, AUC | SVM 83.67% accuracy, AUC 0.8634. KNN 77.34% → 81.56%, DT 76.12% → 80.23% after selection |
| [7] | Combined (1,044 records) | LR, RF, XGBoost with oversampling | Binary (threshold 10) | Accuracy, F1, fairness | XGBoost 78.9% accuracy, 80.3% F1-score |
| [8] | UCI Mathematics and Portuguese (Portuguese: 549 pass, 100 fail) | Multiple classifiers | Pass/fail and above/below average, with and without G1/G2 | Repeated evaluations, feature importance | Performance decreased after excluding G1 and G2 |
| **This study** | UCI Portuguese only (649; test: 130 records with 20 failures) | KNN, DT, RF with correlation-based recursive halving | Binary pass/fail, with and without G1/G2 | Stratified 80/20 split; 5-fold CV and nested CV; held-out test; failure-class precision, recall, F1, ROC-AUC with bootstrap CIs | **With G1/G2:** KNN (G2) 94.6% accuracy, F1 0.800; DT (G1, G2) recall 0.750, AUC 0.974. **Without G1/G2:** best F1 0.333 (DT), all accuracies below the 84.6% baseline |

*Table 6.3-1. Comparison with previous studies on the UCI Student Performance dataset. Rows [1]–[8] are taken from Member 1's literature review (Section 2 and Table 1).*

**With earlier grades.** The test accuracies of 94.6% (KNN) and 91.5% (Decision Tree) are of the same order as the 93% reported for Decision Tree on the Portuguese data in [1] and the 91% reported with grade history in [2]. The comparison is indicative only:

* [1] reports accuracy under its own evaluation protocol, while ours is a single stratified 130-record test set. Our 95% interval for KNN accuracy, [0.915, 0.977], comfortably includes 93%.
* [2] combined the Mathematics and Portuguese records and used a 50–50 split.

What our results add is the failure-class view that accuracy hides. The KNN model with 94.6% accuracy still missed 6 of the 20 failing students. Reporting recall and F1 for the minority class, as recommended in the discussions of [7] and [8], is therefore essential.

**Without earlier grades.** Our results agree closely with [1] and [8]. In [1], the best accuracy without G1 and G2 (85%) was only slightly above the 84.6% majority baseline. In our test set, all three models fell slightly below that baseline (80.8%–83.1%) and recalled at most 30% of failing students. Our failure-class metrics make this limitation explicit, where accuracy alone could suggest moderate success.

**Feature selection.** Like [5] and [6], we found that strong performance does not require all available features. The mechanisms and sizes differ, however:

* [6] reported accuracy gains after selection for KNN and DT on the Portuguese data without grades.
* Our nested cross-validation shows a clear benefit for KNN in both scenarios. For Decision Tree, the benefit was absent in nested cross-validation and appeared only on the test set. For Random Forest, there was a benefit only without grades.
* With grades, our selected subsets are much smaller than the 12–13 features in [5] and [6], because G1 and G2 dominate the ranking. Without grades, our selected subsets contained 1–15 features, and the most frequently ranked predictors (`failures`, parental education, `studytime`) overlap with those reported as frequently selected in [6].

**Results that cannot be compared directly.** The 99.40% accuracy in [3] comes from a deep model trained on augmented data. The five-level task in [4] is a different prediction problem. Neither can be compared with our binary results.

**Methodological contribution.** Several features of this study are not reported together in the reviewed work: all three algorithms are evaluated under one identical protocol; feature ranking is performed inside the folds; the bias of selection is quantified with nested cross-validation; confidence intervals are reported for the minority class; and a single held-out test is used. This corresponds to the gap identified in Section 2.5.

### 6.3.2 Practical implications

The results suggest a realistic role for machine learning in student support. Once first- and second-period grades are available, very compact models can flag most students who will fail:

* a Decision Tree using only G1 and G2 found 15 of the 20 failing test students;
* KNN using G2 alone flagged 15 students, 14 of whom actually failed.

Because these models use so few inputs, they are transparent. The tree's splits can be read as rules that teachers can understand and question. For example, every one of the 55 training students with a first-period grade below 10 and a second-period grade below 9 is classified as at risk, and 91% of them did fail. Such a model could run automatically after each grading period and give advisors a short list of students to review.

Failure-class recall matters most in this setting. Each missed student (FN) loses the chance of early support, whereas an unnecessary flag (FP) costs a conversation or a tutoring session. An institution with spare support capacity could therefore prefer the Decision Tree, with its higher recall and ROC-AUC, or lower its decision threshold. An institution with scarce resources could prefer KNN, whose alerts were almost always correct (precision 0.933).

Predictions should support, not replace, human judgement. A flag should start a conversation with the student, not label them. The final decision about intervention should remain with teachers and advisors, who know the student's circumstances. Inputs such as school, parental education and family background raise fairness concerns, which [7] highlights. Any deployment should monitor whether particular groups of students are flagged disproportionately.

The secondary analysis also sets a clear limit on usefulness. Before any grades exist, the available demographic and behavioural information is not reliable enough to identify students at risk, so schools should not act on such predictions alone.

### 6.3.3 Limitations

The following limitations are supported by the experiments in this project:

* **Small, imbalanced test set.** The test set contains only 20 failing students, so each one shifts recall by 0.05. The confidence intervals are wide (for example, KNN failure F1 [0.629, 0.923]), and several model differences are not statistically distinguishable.
* **Instability of the tree models' subset choice.** Nested cross-validation chose different subset sizes in different outer folds for Decision Tree and Random Forest (for example, 2, 32, 16, 8 and 16 for the Decision Tree). Their selected subsets should therefore not be over-interpreted.
* **Gap between validation and test scores.** All full-feature models scored lower on the test set than in cross-validation. This suggests that tuned validation scores are optimistic and that single-split estimates vary.
* **Dependence on G1 and G2.** The strong primary-scenario results depend almost entirely on two earlier grades of the same course. Such predictions come only after part of the course has passed, which limits how early support can begin.
* **Dataset scope.** The data cover 649 students from two Portuguese secondary schools in one subject, with a specific 0–20 grading scale. The findings may not transfer to other countries, school systems, subjects or time periods.
* **Feature set and ranking method.** The study is limited to the 30 non-grade variables collected in the dataset, many of which are self-reported ordinal scales. The univariate ranking measures each feature separately, so it cannot detect features that are useful only in combination. It also ranks redundant features (such as G1 and G2, or Dalc and Walc) close together.
* **Fixed decision threshold and no class rebalancing.** The default threshold of 0.5 was used without threshold optimisation or resampling. The class imbalance (15.4% failures) was handled through the choice of evaluation metric only.

### 6.3.4 Future research

The following directions were not tested in this project:

* **Larger and more diverse datasets:** additional schools, subjects and years, to test generalisation and allow larger test sets with more failing students.
* **Earlier predictors:** attendance logs, assignment submissions and learning-platform activity, which could support prediction before the first grading period.
* **Threshold and imbalance handling:** cost-sensitive learning, class weighting, oversampling, or failure-probability thresholds chosen by cross-validation.
* **Explainable AI:** methods such as SHAP values or counterfactual explanations, to explain individual predictions to teachers and students, together with fairness audits across demographic groups.
* **Alternative techniques:** gradient boosting, logistic regression with regularisation, and multivariate or wrapper feature selection (for example, recursive feature elimination or stability selection).
* **Better evaluation of early prediction:** repeated or nested cross-validation across the whole dataset, together with prospective testing in a real school setting.

### 6.3.5 Pending item for Member 1

Table 6.3-1 uses only the study information in Member 1's Section 2 and Table 1. Before submission, Member 1 should confirm two things:

1. that each row matches the full-text paper;
2. that the reference list contains complete bibliographic entries for [1]–[8].

That list is not yet in the template. The gap table in Section 2.5 also includes a column "[9]" that does not correspond to any reviewed study and should be corrected or removed.

---

## 7.0 Conclusion and Recommendation

This project set out to predict whether a student of the Portuguese-language course will pass or fail, using the 649 records of the UCI Student Performance dataset. A final grade below 10 defined failure, which was treated as the positive class throughout. K-Nearest Neighbours, Decision Tree and Random Forest were developed under one common protocol:

* a stratified 80/20 split, with the test set held out until the end;
* five-fold stratified cross-validation, with failure-class F1 as the selection criterion;
* hyperparameter tuning;
* correlation-based recursive halving of the feature set, with ranking performed inside each training fold to prevent leakage;
* nested cross-validation to measure selection bias;
* a single final evaluation with bootstrap confidence intervals.

The experiments lead to four main conclusions.

**First, the earlier-period grades dominate the prediction.** G2 and G1 were the most strongly associated features. They accounted for about half of the Random Forest's importance, and models using only these two grades matched or exceeded models using all 32 features.

**Second, the effect of feature selection depends on the algorithm.** It reliably improved KNN, whose failure F1 rose in all five outer folds of nested cross-validation and doubled on the test set (0.400 to 0.800). It made the Decision Tree far simpler without loss, and gave a test gain of 0.195. It had no reliable effect on Random Forest.

**Third, the best model depends on the criterion.** On the test set, KNN using G2 alone achieved the highest accuracy (0.946) and failure F1 (0.800), with almost no false alerts. The Decision Tree using G1 and G2 achieved the highest failure recall (0.750) and ROC-AUC (0.974). Both clearly outperformed the final Random Forest, while their differences from each other were within the uncertainty of a 20-failure test set.

**Fourth, prediction without G1 and G2 is not yet reliable.** Without the earlier grades, the best failure F1 was 0.333, and no model beat the 84.6% accuracy of predicting that every student passes.

**Recommendations.** For identifying students at risk once the first two grading periods are complete, the Decision Tree using G1 and G2 is recommended. It missed the fewest failing students, ranked students best, and produces explicit rules that teachers can inspect and question. KNN with G2 is a suitable alternative when support resources are limited and false alerts must be minimised. Institutions adopting such a tool should:

* use its output as a prompt for review by teachers and advisors, never as an automatic decision;
* choose the decision threshold according to their capacity for intervention, using training data rather than the students being assessed;
* monitor the model's recall and its fairness across student groups over time;
* avoid relying on predictions made before any grades are available, until richer early-semester data can be collected.

**Future work** should focus on four areas: larger and multi-institution datasets; attendance and learning-activity data that become available before the first grades; cost-sensitive learning and threshold optimisation; and explainable, fairness-audited models evaluated prospectively in real schools.
