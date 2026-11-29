# Machine Learning for Heart Disease Prediction
### Evaluating Missingness Indicators and Cross-Hospital Generalization

**Istanbul Arel University — Department of Computer Engineering**  
**Team:** Khaled Bowllah Moussa, Ahmed His Mohamed, Issa KONATE  
**Supervisor:** Pinar KARADAYI ATAŞ  

## Overview
This repository contains the datasets, Jupyter notebooks, and research report for our heart disease prediction study. Beyond replicating a single-site Cleveland Random Forest baseline, the project evaluates how explicit missingness indicators affect predictive performance under both pooled cross-validation and Leave-One-Cohort-Out (LOCO) cross-hospital validation.

## Datasets
* **Single-Site Baseline (`heart_disease_cleveland.csv`):** 303 Cleveland records (297 retained after complete-case deletion).
* **Four-Cohort Combined Study (`heart_disease_combined.csv`):** 920 records from Cleveland, Hungary, Switzerland, and VA Long Beach. Removing 2 exact duplicates leaves 918 unique records; 172 zero cholesterol values and 1 zero resting blood pressure value are recoded as missing (`NaN`). The `source` column is excluded from predictors and used strictly for cohort analysis and LOCO grouping.

## Methodology & Tools
* **Tools:** Python, `pandas`, `NumPy`, `scikit-learn`, `Matplotlib`, `Seaborn`
* **Leakage Prevention:** Median/mode imputation, standardization, one-hot encoding, and missingness indicators are fitted strictly inside `scikit-learn` pipelines on training folds only.
* **Validation:**
  1. Single-site 80/20 Cleveland split (`random_state=42`).
  2. Repeated stratified 5-fold cross-validation (3 repeats, 15 folds) across Logistic Regression, SVM (RBF), Random Forest, and Extra Trees.
  3. Leave-One-Cohort-Out (LOCO) external validation across the 4 hospital cohorts with 1,000-resample bootstrap confidence intervals.

## Key Results
* **Cleveland Baseline (Random Forest):** 88.33% accuracy (32 TN, 4 FP, 3 FN, 21 TP).
* **Pooled 4-Cohort CV (Effect of Missingness Indicators):**
  * **Logistic Regression:** ROC-AUC improved from `0.8797` to `0.9008`; Balanced Accuracy improved from `0.7976` to `0.8258`.
  * **Random Forest:** ROC-AUC improved from `0.8803` to `0.8934`; Balanced Accuracy improved from `0.8019` to `0.8166`.
* **LOCO Cross-Hospital Validation:** The impact of missingness indicators varied by hospital—improving discrimination and calibration in several comparisons while lowering balanced accuracy in Switzerland and VA Long Beach—highlighting the importance of site-level validation.

## How to Run
1. Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn`
2. Place the `.csv` files in the same folder as the notebooks and run all cells from top to bottom.
