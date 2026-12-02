import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
)

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

output_lines = []
def log(text=""):
    print(text)
    output_lines.append(str(text))

# =========================================================================
# 1. LOAD & AUDIT COMBINED 4-COHORT DATASET
# =========================================================================
df_raw = pd.read_csv("heart_disease_combined.csv")
raw_rows = len(df_raw)
df = df_raw.drop_duplicates().copy()
n_duplicates = raw_rows - len(df)

n_zero_chol = int((df["chol"] == 0).sum())
n_zero_bp = int((df["trestbps"] == 0).sum())
df.loc[df["chol"] == 0, "chol"] = np.nan
df.loc[df["trestbps"] == 0, "trestbps"] = np.nan

num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
all_cols = num_cols + cat_cols

y = (df["target"] > 0).astype(int).values
groups = df["source"].astype(str).values
X = df[all_cols].copy()

total_missing = int(X.isna().sum().sum())

log("=== 1. DATA INTEGRITY AUDIT ===")
log(f"Raw rows: {raw_rows} | Exact duplicates removed: {n_duplicates} | Unique patients: {len(df)}")
log(f"Zero chol recoded to NaN: {n_zero_chol} | Zero trestbps recoded to NaN: {n_zero_bp}")
log(f"Total missing predictor cells after cleaning: {total_missing}")
log("")

cohort_rows = []
for site, grp in df.groupby("source", sort=True):
    pos = int((grp["target"] > 0).sum())
    n_site = len(grp)
    cohort_rows.append({
        "Cohort": site,
        "N": n_site,
        "Positive": pos,
        "Negative": n_site - pos,
        "Prevalence (%)": round(100.0 * pos / n_site, 2),
    })
cohort_df = pd.DataFrame(cohort_rows)
log("=== 2. COHORT COUNTS & PREVALENCE ===")
log(cohort_df.to_string(index=False))
log("")

# Complete-case attrition check
cc_13 = df.dropna(subset=all_cols)
cols_10 = [c for c in all_cols if c not in ["ca", "thal", "slope"]]
cc_10 = df.dropna(subset=cols_10)
log("=== 3. COMPLETE-CASE DELETION CHECK ===")
log(f"All 13 features complete: {len(cc_13)}/{len(df)} -> {cc_13['source'].value_counts().to_dict()}")
log(f"10 features (no ca/thal/slope) complete: {len(cc_10)}/{len(df)} -> {cc_10['source'].value_counts().to_dict()}")
log("")

# =========================================================================
# 2. LEAKAGE-SAFE PIPELINE FACTORY
# =========================================================================
def build_pipeline(model, feature_cols, add_indicators=True):
    use_num = [c for c in num_cols if c in feature_cols]
    use_cat = [c for c in cat_cols if c in feature_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = [
        ("num", num_pipe, use_num),
        ("cat", cat_pipe, use_cat),
    ]
    if add_indicators:
        transformers.append((
            "miss",
            MissingIndicator(features="missing-only", error_on_new=False),
            feature_cols,
        ))

    prep = ColumnTransformer(transformers)
    return Pipeline([("prep", prep), ("clf", model)])

def evaluate_cv(model, X_data, y_data, feature_cols, add_indicators=True):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    accs, bas, aucs, briers = [], [], [], []
    for tr, te in rskf.split(X_data, y_data):
        pipe = build_pipeline(model, feature_cols, add_indicators=add_indicators)
        pipe.fit(X_data.iloc[tr], y_data[tr])
        prob = pipe.predict_proba(X_data.iloc[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        accs.append(accuracy_score(y_data[te], pred))
        bas.append(balanced_accuracy_score(y_data[te], pred))
        aucs.append(roc_auc_score(y_data[te], prob))
        briers.append(brier_score_loss(y_data[te], prob))
    return {
        "Accuracy": float(np.mean(accs)),
        "Balanced_Acc": float(np.mean(bas)),
        "ROC_AUC": float(np.mean(aucs)),
        "Brier": float(np.mean(briers)),
    }

def evaluate_loco(model, X_data, y_data, group_labels, feature_cols, add_indicators=True):
    loco = LeaveOneGroupOut()
    rows = []
    stored_preds = {}
    for tr, te in loco.split(X_data, y_data, group_labels):
        site = group_labels[te][0]
        pipe = build_pipeline(model, feature_cols, add_indicators=add_indicators)
        pipe.fit(X_data.iloc[tr], y_data[tr])
        prob = pipe.predict_proba(X_data.iloc[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        stored_preds[site] = (y_data[te], prob, pred)
        rows.append({
            "Cohort": site,
            "N": len(te),
            "Accuracy": accuracy_score(y_data[te], pred),
            "Balanced_Acc": balanced_accuracy_score(y_data[te], pred),
            "ROC_AUC": roc_auc_score(y_data[te], prob),
            "Brier": brier_score_loss(y_data[te], prob),
        })
    res_df = pd.DataFrame(rows).sort_values("Cohort").reset_index(drop=True)
    means = {
        "Accuracy": float(res_df["Accuracy"].mean()),
        "Balanced_Acc": float(res_df["Balanced_Acc"].mean()),
        "ROC_AUC": float(res_df["ROC_AUC"].mean()),
        "Brier": float(res_df["Brier"].mean()),
    }
    return res_df, means, stored_preds

# =========================================================================
# 3. POOLED 15-FOLD CV EXPERIMENTS
# =========================================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    "SVM-RBF": SVC(probability=True, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
}

pooled_rows = []
for name, clf in models.items():
    res = evaluate_cv(clf, X, y, all_cols, add_indicators=True)
    pooled_rows.append({"Model": name, **res})
pooled_df = pd.DataFrame(pooled_rows)

log("=== 4. POOLED 3x5 STRATIFIED CV (INDICATORS ON) ===")
log(pooled_df.round(4).to_string(index=False))
log("")

paired_cv_rows = []
for name in ["Logistic Regression", "Random Forest"]:
    for ind in [False, True]:
        res = evaluate_cv(models[name], X, y, all_cols, add_indicators=ind)
        paired_cv_rows.append({"Model": name, "Indicators": "On" if ind else "Off", **res})
paired_cv_df = pd.DataFrame(paired_cv_rows)

log("=== 5. POOLED CV: MISSINGNESS INDICATORS OFF VS ON ===")
log(paired_cv_df.round(4).to_string(index=False))
log("")

# =========================================================================
# 4. LEAVE-ONE-COHORT-OUT (LOCO) EXTERNAL VALIDATION
# =========================================================================
loco_summary_rows = []
loco_site_tables = {}
swiss_preds_lr = None

for name in ["Logistic Regression", "Random Forest"]:
    for ind in [False, True]:
        tag = "On" if ind else "Off"
        site_df, means, preds = evaluate_loco(models[name], X, y, groups, all_cols, add_indicators=ind)
        loco_site_tables[(name, tag)] = site_df
        loco_summary_rows.append({"Model": name, "Indicators": tag, **means})
        if name == "Logistic Regression" and ind:
            for k, v in preds.items():
                if "switz" in k.lower():
                    swiss_preds_lr = v

loco_summary_df = pd.DataFrame(loco_summary_rows)
log("=== 6. LOCO MEAN PERFORMANCE: INDICATORS OFF VS ON ===")
log(loco_summary_df.round(4).to_string(index=False))
log("")

log("=== 7. LOCO PER-HOSPITAL BREAKDOWN (INDICATORS ON) ===")
for name in ["Logistic Regression", "Random Forest"]:
    log(f"-- {name} (Indicators On) --")
    log(loco_site_tables[(name, "On")].round(4).to_string(index=False))
log("")

# =========================================================================
# 5. BOOTSTRAP 95% CI ON SWITZERLAND & 10-FEATURE ABLATION
# =========================================================================
if swiss_preds_lr is not None:
    y_sw, p_sw, pred_sw = swiss_preds_lr
    rng = np.random.default_rng(42)
    boot_ba, boot_auc = [], []
    n_sw = len(y_sw)
    for _ in range(1000):
        idx = rng.integers(0, n_sw, n_sw)
        if len(np.unique(y_sw[idx])) == 2:
            boot_ba.append(balanced_accuracy_score(y_sw[idx], pred_sw[idx]))
            boot_auc.append(roc_auc_score(y_sw[idx], p_sw[idx]))
    log("=== 8. SWITZERLAND 1,000-RESAMPLE BOOTSTRAP 95% CI (LR, INDICATORS ON) ===")
    log(f"Balanced Accuracy: {balanced_accuracy_score(y_sw, pred_sw):.4f} "
        f"[95% CI: {np.percentile(boot_ba, 2.5):.4f}, {np.percentile(boot_ba, 97.5):.4f}]")
    log(f"ROC-AUC:           {roc_auc_score(y_sw, p_sw):.4f} "
        f"[95% CI: {np.percentile(boot_auc, 2.5):.4f}, {np.percentile(boot_auc, 97.5):.4f}]")
    log("")

ablation_rows = []
for name in ["Logistic Regression", "Random Forest"]:
    _, m13, _ = evaluate_loco(models[name], X, y, groups, all_cols, add_indicators=True)
    _, m10, _ = evaluate_loco(models[name], X[cols_10], y, groups, cols_10, add_indicators=True)
    ablation_rows.append({"Model": name, "Features": "13 (Full)", **m13})
    ablation_rows.append({"Model": name, "Features": "10 (Drop ca/thal/slope)", **m10})
ablation_df = pd.DataFrame(ablation_rows)

log("=== 9. 10-FEATURE ABLATION UNDER LOCO (INDICATORS ON) ===")
log(ablation_df.round(4).to_string(index=False))

with open("results_summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

# =========================================================================
# 6. GENERATE PUBLICATION-READY FIGURES (300 DPI)
# =========================================================================
# Figure 1: Cohort Prevalence
plt.figure(figsize=(7, 4.2))
ax = sns.barplot(data=cohort_df, x="Cohort", y="Prevalence (%)", color="#2c5aa0", edgecolor="black")
for p, n_val in zip(ax.patches, cohort_df["N"]):
    ax.annotate(f"{p.get_height():.1f}%\n(n={n_val})",
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha="center", va="bottom", fontsize=9, xytext=(0, 4), textcoords="offset points")
plt.ylim(0, 112)
plt.title("Positive Heart Disease Prevalence Across Four UCI Hospital Cohorts")
plt.ylabel("Positive Diagnosis Prevalence (%)")
plt.xlabel("Hospital Cohort")
plt.savefig("figures/fig1_cohort_prevalence.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 2: Missingness Heatmap by Hospital
miss_pct = df.groupby("source")[all_cols].apply(lambda g: g.isna().mean() * 100.0)
plt.figure(figsize=(10.5, 4.0))
sns.heatmap(miss_pct, annot=True, fmt=".0f", cmap="YlOrRd", cbar_kws={"label": "Missing (%)"})
plt.title("Feature-Level Missingness (%) by Hospital Cohort After Zero-Value Recoding")
plt.ylabel("Hospital Cohort")
plt.xlabel("Clinical Predictor")
plt.savefig("figures/fig2_missingness_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 3: Pooled CV vs LOCO (Indicators Off vs On)
comp_rows = []
for _, r in paired_cv_df.iterrows():
    comp_rows.append({"Validation": "Pooled CV", "Label": f"{r['Model'].split()[0]} ({r['Indicators']})",
                      "ROC_AUC": r["ROC_AUC"], "Balanced_Acc": r["Balanced_Acc"]})
for _, r in loco_summary_df.iterrows():
    comp_rows.append({"Validation": "LOCO External", "Label": f"{r['Model'].split()[0]} ({r['Indicators']})",
                      "ROC_AUC": r["ROC_AUC"], "Balanced_Acc": r["Balanced_Acc"]})
comp_df = pd.DataFrame(comp_rows)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
sns.barplot(data=comp_df, x="Label", y="ROC_AUC", hue="Validation", ax=axes[0], palette=["#2c5aa0", "#c65a3c"])
axes[0].set_title("Discrimination (ROC-AUC)")
axes[0].set_ylim(0.60, 0.96)
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=20)

sns.barplot(data=comp_df, x="Label", y="Balanced_Acc", hue="Validation", ax=axes[1], palette=["#2c5aa0", "#c65a3c"])
axes[1].set_title("Balanced Accuracy (Threshold = 0.50)")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=20)
plt.suptitle("Pooled Cross-Validation vs. Leave-One-Cohort-Out Generalization", y=1.02)
plt.tight_layout()
plt.savefig("figures/fig3_pooled_vs_loco.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 4: Per-Hospital LOCO Performance
lr_loco = loco_site_tables[("Logistic Regression", "On")].copy()
lr_loco["Model"] = "Logistic Regression"
rf_loco = loco_site_tables[("Random Forest", "On")].copy()
rf_loco["Model"] = "Random Forest"
both_loco = pd.concat([lr_loco, rf_loco], ignore_index=True)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
sns.barplot(data=both_loco, x="Cohort", y="ROC_AUC", hue="Model", ax=axes[0], palette=["#2c5aa0", "#2e7d32"])
axes[0].set_title("LOCO ROC-AUC by Held-Out Hospital")
axes[0].set_ylim(0.50, 0.98)
axes[0].tick_params(axis="x", rotation=15)

sns.barplot(data=both_loco, x="Cohort", y="Balanced_Acc", hue="Model", ax=axes[1], palette=["#2c5aa0", "#2e7d32"])
axes[1].set_title("LOCO Balanced Accuracy by Held-Out Hospital")
axes[1].tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.savefig("figures/fig4_loco_by_hospital.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nDONE! Saved results_summary.txt and 4 figures inside the 'figures/' folder.")