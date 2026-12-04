# Member 3 report sections

## 5.2 Experimental Setup

The experiments used the Portuguese student performance dataset, which contains 649 records and 33 source columns. A student was assigned to the failure class (0) when the final grade G3 was below 10 and to the pass class (1) otherwise. G3 was excluded from the predictors because it defines the target. The complete-feature experiment used the remaining 32 predictors, including the earlier grades G1 and G2.

Member 2’s preprocessing notebook divided the dataset into 519 training records and 130 held-out test records using a stratified 80/20 split with random seed 42. The training notebook runs `Data_Preprocessing.ipynb` and reads the 32 training features directly from `handover["with_G1_G2"]["X_train"]`. It takes the training labels and split indices from the same handover dictionary. For the supplementary comparison, the training notebook uses `handover["without_G1_G2"]["X_train"]` with 30 predictors. The training partition contained 80 failures and 439 passes. All three models used the same five stratified validation folds, shuffled with seed 42. The test partition was reserved for final evaluation after feature selection and model settings are fixed.

Numerical missing values were handled using median imputation and categorical missing values using the most frequent category. Categorical inputs were one-hot encoded, with unknown categories ignored during transformation. Numerical inputs were standardized for KNN because it uses distances. Decision Tree and Random Forest used the same imputation and encoding steps. The training notebook clones the KNN and tree preprocessing templates supplied in the handover. Each pipeline learns its preprocessing parameters from the training portion of its current cross-validation fold. Seed 42 was also used for the Decision Tree and Random Forest.

The experiments ran with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and Matplotlib 3.10.8. Reproduction also uses Jupyter with an IPython kernel and seaborn 0.13.2 for Member 2’s preprocessing notebook. To reproduce the experiment, place `02_Model_Training_and_Tuning.ipynb`, `Data_Preprocessing.ipynb`, and `student-por.csv` in the same folder and run all cells in the training notebook.

![Methodology from preprocessing to held-out evaluation](figures/methodology.png)

*Figure 1. Experimental workflow. The held-out partition is used after feature-subset and model decisions are complete.*

## 5.3 Performance Measures

Failure was treated as the positive class. TP denotes a failure correctly flagged by the model, FN a failure predicted to pass, FP a pass predicted to fail, and TN a pass correctly predicted to pass.

| Measure | Formula or definition | Interpretation |
| --- | --- | --- |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Share of all predictions that are correct. |
| Failure precision | TP / (TP + FP) | Share of flagged students who actually failed. |
| Failure recall | TP / (TP + FN) | Share of actual failures that were flagged. |
| Failure F1 | 2TP / (2TP + FP + FN) | Harmonic mean of failure precision and recall. |
| ROC-AUC | Area under the curve of TPR against FPR across all thresholds, with TPR = TP / (TP + FN) and FPR = FP / (FP + TN). | Measures how well predicted failure probabilities rank actual failures above passes. |
| Confusion matrix | First row [TP, FN], second row [FP, TN]. Rows are actual labels and columns are predicted labels, both ordered [Fail, Pass]. | Shows the counts of correct predictions, missed failures and false alerts. |

Undefined precision, recall and F1 were recorded as zero. ROC-AUC used the model probability for label 0. Failure F1 was the primary tuning metric because passes were more frequent and accuracy alone could hide missed failures.

## 5.4 Optimization Strategy

GridSearchCV evaluated 16 KNN, 24 Decision Tree and 27 Random Forest configurations. Each configuration was assessed on the same five validation folds. The configuration with the highest mean validation failure F1 for each algorithm and feature scenario was refitted on all 519 training records. The same grid was searched separately for the 32-feature and 30-feature scenarios using identical validation folds. The grid covered neighbor count, weighting and distance for KNN, depth, split criterion and minimum split size for Decision Tree, and tree count, depth and minimum split size for Random Forest.

**KNN**

| Parameter | Values tested | With G1 and G2 | Without G1 and G2 |
| --- | --- | --- | --- |
| n_neighbors | 3, 5, 9, 15 | 3 | 3 |
| weights | uniform, distance | distance | distance |
| metric | euclidean, manhattan | euclidean | manhattan |

![KNN validation curves](figures/knn.png)

*Figure 2. KNN validation failure F1 at each tested parameter value. Each point is the best mean score among configurations using that value. Larger markers show the selected values for each scenario.*

**Decision Tree**

| Parameter | Values tested | With G1 and G2 | Without G1 and G2 |
| --- | --- | --- | --- |
| max_depth | 3, 5, 8, None | None | 3 |
| criterion | gini, entropy | gini | gini |
| min_samples_split | 2, 5, 10 | 2 | 2 |

![Decision Tree validation curves](figures/decision_tree.png)

*Figure 3. Decision Tree validation failure F1 at each tested parameter value. Each point is the best mean score among configurations using that value. Larger markers show the selected values for each scenario.*

**Random Forest**

| Parameter | Values tested | With G1 and G2 | Without G1 and G2 |
| --- | --- | --- | --- |
| n_estimators | 50, 100, 200 | 50 | 50 |
| max_depth | 5, 10, None | None | None |
| min_samples_split | 2, 5, 10 | 2 | 2 |

![Random Forest validation curves](figures/random_forest.png)

*Figure 4. Random Forest validation failure F1 at each tested parameter value. Each point is the best mean score among configurations using that value. Larger markers show the selected values for each scenario.*

## 6.0 Results and Discussion — Complete Features

The table reports five-fold cross-validation means on the training partition for the default and tuned configurations. The last column is the standard deviation of failure F1 across the five folds. The always-pass reference predicts the majority class in each training fold.

| Model | Settings | Accuracy | Failure precision | Failure recall | Failure F1 | ROC-AUC | Failure F1 SD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Always pass | Default | 0.846 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 |
| KNN | Default | 0.881 | 0.763 | 0.350 | 0.475 | 0.874 | 0.058 |
| KNN | Tuned | 0.888 | 0.730 | 0.438 | 0.543 | 0.844 | 0.084 |
| Decision Tree | Default | 0.911 | 0.723 | 0.700 | 0.704 | 0.825 | 0.073 |
| Decision Tree | Tuned | 0.911 | 0.723 | 0.700 | 0.704 | 0.825 | 0.073 |
| Random Forest | Default | 0.936 | 0.862 | 0.713 | 0.770 | 0.976 | 0.087 |
| Random Forest | Tuned | 0.936 | 0.869 | 0.713 | 0.772 | 0.972 | 0.084 |

Random Forest led the tuned models on failure F1 (0.772), accuracy (0.936) and ROC-AUC (0.972). Its mean failure precision reached 0.869, compared with 0.723 for Decision Tree, while their recall was similar (0.713 and 0.700). The forest's stronger precision suggests fewer false alerts relative to the number of students it flagged. Tuning changed the forest's F1 only slightly, from 0.770 to 0.772, and the Decision Tree selected its default settings.

KNN showed the largest tuning gain, from 0.475 to 0.543 failure F1. Its recall rose from 0.350 to 0.438 while precision fell from 0.763 to 0.730. KNN still flagged the smallest share of actual failures among the tuned models. The always-pass baseline reached 0.846 accuracy with zero failure recall.

These scores describe prediction after G1 and G2 are available. They provide a full-feature reference for the feature-selection experiments. The tuned scores reuse the validation folds used to select the hyperparameters, so their estimates may be optimistic. Final model performance should be reported from the held-out evaluation once feature and model choices are fixed.

### Supplementary comparison without G1 and G2

The following table compares the tuned models on the same training rows and five validation folds. The F1 difference is the score without grades minus the score with grades.

| Model | Accuracy with grades | Accuracy without grades | Failure F1 with grades | Failure F1 without grades | F1 difference |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.888 | 0.859 | 0.543 | 0.344 | -0.200 |
| Decision Tree | 0.911 | 0.869 | 0.704 | 0.527 | -0.177 |
| Random Forest | 0.936 | 0.861 | 0.772 | 0.380 | -0.393 |

- KNN failure F1 went from 0.543 to 0.344 (-0.200).
- Decision Tree failure F1 went from 0.704 to 0.527 (-0.177).
- Random Forest failure F1 went from 0.772 to 0.380 (-0.393).

Decision Tree achieved the highest tuned failure F1 without the grades (0.527). These are training-partition cross-validation scores. The held-out set is reserved for Member 4’s final evaluation.
