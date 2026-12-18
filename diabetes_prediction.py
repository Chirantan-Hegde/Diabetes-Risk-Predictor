"""
Diabetes Risk Prediction Using Supervised Machine Learning
Author : Chirantan Ganesh Hegde (USN: 1JB24AI010)
Course : Machine Learning (23AII503) - Dept. of AI&ML, SJBIT (2026-27)

Run:
    pip install -r requirements.txt
    python diabetes_prediction.py
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Output directories
DATA_PATH = "data/diabetes.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Global plot style
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
})
PRIMARY = "#1e3a5f"
TEAL = "#0f766e"
AMBER = "#d97706"
CORAL = "#c2410c"
SLATE = "#64748b"

# 1. Load dataset
df_raw = pd.read_csv(DATA_PATH)
n_rows, n_cols = df_raw.shape
dup_count = int(df_raw.duplicated().sum())
null_count = int(df_raw.isnull().sum().sum())

zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
zero_counts = {col: int((df_raw[col] == 0).sum()) for col in zero_cols}
zero_pcts = {col: round(100.0 * zero_counts[col] / n_rows, 2) for col in zero_cols}
outcome_counts = df_raw["Outcome"].value_counts().sort_index().to_dict()

# Descriptive stats before imputation
desc_raw = df_raw.describe().round(2).to_dict()

# 2. Split BEFORE imputation to prevent data leakage
feature_cols = [c for c in df_raw.columns if c != "Outcome"]
X_raw = df_raw[feature_cols].copy()
y = df_raw["Outcome"].copy()

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, stratify=y, random_state=42
)

# Replace medically impossible zeros with NaN and impute with training median
X_train_clean = X_train_raw.copy()
X_test_clean = X_test_raw.copy()
train_medians = {}
for col in zero_cols:
    X_train_clean[col] = X_train_clean[col].replace(0, np.nan)
    X_test_clean[col] = X_test_clean[col].replace(0, np.nan)
    med = float(X_train_clean[col].median())
    train_medians[col] = round(med, 2)
    X_train_clean[col] = X_train_clean[col].fillna(med)
    X_test_clean[col] = X_test_clean[col].fillna(med)

# Full cleaned copy strictly for EDA correlation heatmap visualization
df_clean_viz = df_raw.copy()
for col in zero_cols:
    med_all = df_clean_viz[col].replace(0, np.nan).median()
    df_clean_viz[col] = df_clean_viz[col].replace(0, np.nan).fillna(med_all)

# 3. Feature Engineering: Glucose_BMI_Interaction and log-transformed Insulin
def add_engineered_features(df_in):
    d = df_in.copy()
    d["Glucose_BMI_Index"] = (d["Glucose"] * d["BMI"]) / 100.0
    return d

X_train_fe = add_engineered_features(X_train_clean)
X_test_fe = add_engineered_features(X_test_clean)
eng_feature_cols = list(X_train_fe.columns)

# Standardize features (fit ONLY on training set)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_fe)
X_test_scaled = scaler.transform(X_test_fe)

# 4. Figure 1: Class distribution & Zero (missing) counts
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), constrained_layout=True)
labels_cls = ["Non-Diabetic (0)", "Diabetic (1)"]
counts_cls = [outcome_counts[0], outcome_counts[1]]
bars = axes[0].bar(labels_cls, counts_cls, color=[PRIMARY, AMBER], width=0.55)
axes[0].set_title("Outcome Class Distribution (n=768)")
axes[0].set_ylabel("Number of Patients")
axes[0].set_ylim(0, max(counts_cls) * 1.18)
for b, c in zip(bars, counts_cls):
    pct = 100.0 * c / n_rows
    axes[0].text(b.get_x() + b.get_width()/2, c + 12, f"{c}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[0].grid(axis="y", alpha=0.25)
axes[0].spines[["top", "right"]].set_visible(False)

z_names = list(zero_counts.keys())
z_vals = [zero_counts[k] for k in z_names]
bars2 = axes[1].barh(z_names, z_vals, color=TEAL)
axes[1].set_title("Biologically Invalid Zero Values")
axes[1].set_xlabel("Zero Count (Treated as Missing)")
axes[1].set_xlim(0, max(z_vals) * 1.25)
for b, v, col in zip(bars2, z_vals, z_names):
    axes[1].text(v + 6, b.get_y() + b.get_height()/2, f"{v} ({zero_pcts[col]:.1f}%)", va="center", fontsize=8.5)
axes[1].grid(axis="x", alpha=0.25)
axes[1].spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig1_class_and_missing.png", bbox_inches="tight")
plt.close()

# 5. Figure 2: Feature distributions by Outcome
fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.8), constrained_layout=True)
key_feats = [("Glucose", "Plasma Glucose (mg/dL)"), ("BMI", "Body Mass Index (kg/m²)"),
             ("Age", "Age (years)"), ("Insulin", "Serum Insulin (µU/mL)")]
for ax, (col, xlabel) in zip(axes.flat, key_feats):
    d0 = df_clean_viz[df_clean_viz["Outcome"] == 0][col]
    d1 = df_clean_viz[df_clean_viz["Outcome"] == 1][col]
    ax.hist(d0, bins=22, alpha=0.6, color=PRIMARY, label="Non-Diabetic", density=True)
    ax.hist(d1, bins=22, alpha=0.6, color=AMBER, label="Diabetic", density=True)
    ax.set_title(f"{col} Distribution by Outcome")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
plt.savefig(f"{FIG_DIR}/fig2_feature_distributions.png", bbox_inches="tight")
plt.close()

# 6. Figure 3: Correlation Heatmap
fig, ax = plt.subplots(figsize=(6.8, 4.9), constrained_layout=True)
df_corr_viz = add_engineered_features(df_clean_viz.drop(columns=["Outcome"]))
df_corr_viz["Outcome"] = df_clean_viz["Outcome"]
corr = df_corr_viz.corr()
short_labels = ["Preg", "Gluc", "BP", "Skin", "Ins", "BMI", "DPF", "Age", "G*BMI", "Outcome"]
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.5, vmax=1.0,
    xticklabels=short_labels, yticklabels=short_labels,
    linewidths=0.5, cbar_kws={"shrink": 0.85}, annot_kws={"size": 8}, ax=ax
)
ax.set_title("Feature Correlation Matrix (After Median Imputation)")
plt.savefig(f"{FIG_DIR}/fig3_correlation_heatmap.png", bbox_inches="tight")
plt.close()

# 7. Figure 4: Glucose vs BMI scatter
fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
for val, lbl, col in [(0, "Non-Diabetic (0)", PRIMARY), (1, "Diabetic (1)", AMBER)]:
    sub = df_clean_viz[df_clean_viz["Outcome"] == val]
    ax.scatter(sub["Glucose"], sub["BMI"], c=col, label=lbl, alpha=0.6, s=28, edgecolors="white", linewidth=0.3)
ax.set_title("Plasma Glucose vs. BMI Colored by Diabetes Outcome")
ax.set_xlabel("Plasma Glucose Concentration (mg/dL)")
ax.set_ylabel("Body Mass Index (kg/m²)")
ax.legend(frameon=True, fontsize=9)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig4_glucose_bmi_scatter.png", bbox_inches="tight")
plt.close()

# 8. Helper to plot classification report heatmap
def save_cls_heatmap(y_true, y_pred, title, fname):
    rep = classification_report(y_true, y_pred, target_names=["Non-Diabetic", "Diabetic"], output_dict=True)
    acc = accuracy_score(y_true, y_pred) * 100
    rows = ["Non-Diabetic", "Diabetic"]
    data = np.array([
        [rep[r]["precision"], rep[r]["recall"], rep[r]["f1-score"]] for r in rows
    ])
    ylabels = [f"{r} (n={int(rep[r]['support'])})" for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 2.3), constrained_layout=True)
    sns.heatmap(
        data, annot=True, fmt=".2f", cmap="Blues", vmin=0.35, vmax=1.0,
        xticklabels=["Precision", "Recall", "F1-score"],
        yticklabels=ylabels, cbar_kws={"label": "Score"},
        linewidths=1.2, linecolor="white", annot_kws={"size": 11, "weight": "bold"}, ax=ax
    )
    ax.set_title(f"{title} — Test Accuracy: {acc:.2f}%")
    plt.savefig(f"{FIG_DIR}/{fname}", bbox_inches="tight")
    plt.close()
    return rep

def save_cm(y_true, y_pred, title, fname, cmap="Blues"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap, cbar=True,
        xticklabels=["Predicted Non-Diabetic", "Predicted Diabetic"],
        yticklabels=["Actual Non-Diabetic", "Actual Diabetic"],
        annot_kws={"size": 13, "weight": "bold"}, linewidths=1, linecolor="white", ax=ax
    )
    ax.set_title(title)
    plt.savefig(f"{FIG_DIR}/{fname}", bbox_inches="tight")
    plt.close()
    return cm.tolist()

# 9. Tune KNN k values first (uniform vs distance)
k_range = list(range(1, 22, 2))
uniform_accs, weighted_accs = [], []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for k in k_range:
    m_u = KNeighborsClassifier(n_neighbors=k, weights="uniform")
    m_w = KNeighborsClassifier(n_neighbors=k, weights="distance")
    uniform_accs.append(float(cross_val_score(m_u, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()))
    weighted_accs.append(float(cross_val_score(m_w, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()))

best_k_u = k_range[int(np.argmax(uniform_accs))]
best_k_w = k_range[int(np.argmax(weighted_accs))]
# Use k=9 or best_k_w for both if clear
k_selected = best_k_w

fig, ax = plt.subplots(figsize=(6.8, 3.3), constrained_layout=True)
ax.plot(k_range, [a*100 for a in uniform_accs], marker="o", color=PRIMARY, label="Uniform KNN", linewidth=2)
ax.plot(k_range, [a*100 for a in weighted_accs], marker="s", color=AMBER, label="Weighted KNN (distance)", linewidth=2)
ax.axvline(k_selected, color=TEAL, linestyle="--", alpha=0.8, label=f"Selected k = {k_selected}")
ax.set_title("5-Fold CV Accuracy vs. Number of Neighbors (k)")
ax.set_xlabel("Number of Neighbors (k)")
ax.set_ylabel("Mean CV Accuracy (%)")
ax.set_xticks(k_range)
ax.legend(frameon=True, fontsize=9)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig5_knn_k_tuning.png", bbox_inches="tight")
plt.close()

# 10. Train and evaluate all 6 models
models = [
    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), True),
    ("Decision Tree", DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=8, random_state=42), False),
    (f"KNN (k={k_selected})", KNeighborsClassifier(n_neighbors=k_selected, weights="uniform"), True),
    (f"Weighted KNN (k={k_selected})", KNeighborsClassifier(n_neighbors=k_selected, weights="distance"), True),
    ("Gaussian Naive Bayes", GaussianNB(), True),
    ("ANN (MLP)", MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", max_iter=1000, random_state=42, early_stopping=True, n_iter_no_change=25), True),
]

results = {}
roc_data = {}

for name, clf, use_scaled in models:
    Xtr = X_train_scaled if use_scaled else X_train_fe.values
    Xte = X_test_scaled if use_scaled else X_test_fe.values
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)
    y_prob = clf.predict_proba(Xte)[:, 1]
    cv_scores = cross_val_score(clf, Xtr, y_train, cv=cv, scoring="accuracy")
    cm = confusion_matrix(y_test, y_pred)
    rep = classification_report(y_test, y_pred, target_names=["Non-Diabetic", "Diabetic"], output_dict=True)
    auc = float(roc_auc_score(y_test, y_prob))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    results[name] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "macro_precision": round(float(rep["macro avg"]["precision"]), 4),
        "macro_recall": round(float(rep["macro avg"]["recall"]), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "roc_auc": round(auc, 4),
        "cv_mean": round(float(cv_scores.mean()) * 100, 2),
        "cv_std": round(float(cv_scores.std()) * 100, 2),
        "cm": cm.tolist(),
        "report": rep,
        "correct": int((y_pred == y_test).sum()),
        "incorrect": int((y_pred != y_test).sum()),
    }

# Save per-model heatmaps & CMs
save_cls_heatmap(y_test, models[0][1].predict(X_test_scaled), "Logistic Regression", "fig6_logreg_heatmap.png")
save_cm(y_test, models[1][1].predict(X_test_fe.values), "Decision Tree Confusion Matrix", "fig7_dt_cm.png")
save_cls_heatmap(y_test, models[1][1].predict(X_test_fe.values), "Decision Tree", "fig8_dt_heatmap.png")
save_cls_heatmap(y_test, models[3][1].predict(X_test_scaled), f"Weighted KNN (k={k_selected})", "fig9_wknn_heatmap.png")
save_cls_heatmap(y_test, models[4][1].predict(X_test_scaled), "Gaussian Naive Bayes", "fig10_nb_heatmap.png")

# ANN loss curve + heatmap
ann_model = models[5][1]
fig, ax = plt.subplots(figsize=(6.4, 2.8), constrained_layout=True)
ax.plot(ann_model.loss_curve_, color=PRIMARY, linewidth=2)
ax.set_title("ANN (MLPClassifier) Training Loss Curve")
ax.set_xlabel("Training Epoch")
ax.set_ylabel("Cross-Entropy Loss")
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig11_ann_loss.png", bbox_inches="tight")
plt.close()
save_cls_heatmap(y_test, ann_model.predict(X_test_scaled), "ANN (MLPClassifier)", "fig12_ann_heatmap.png")

# Feature importance from Decision Tree
dt_model = models[1][1]
fi = pd.Series(dt_model.feature_importances_, index=eng_feature_cols).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(6.6, 3.3), constrained_layout=True)
bars = ax.barh(fi.index, fi.values, color=TEAL)
ax.set_title("Decision Tree Feature Importance (Gini Reduction)")
ax.set_xlabel("Relative Importance")
for b, v in zip(bars, fi.values):
    ax.text(v + 0.008, b.get_y() + b.get_height()/2, f"{v:.3f}", va="center", fontsize=8.5)
ax.set_xlim(0, max(fi.values) * 1.18)
ax.grid(axis="x", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig13_feature_importance.png", bbox_inches="tight")
plt.close()

# ROC Curves for all 6 models
fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
palette = [PRIMARY, TEAL, "#6366f1", AMBER, CORAL, "#0ea5e9"]
for (name, (fpr, tpr, auc)), col in zip(roc_data.items(), palette):
    ax.plot(fpr, tpr, color=col, linewidth=1.9, label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.45, linewidth=1.2, label="Random Chance (AUC = 0.500)")
ax.set_title("ROC Curves Comparison Across All Six Classifiers")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
ax.legend(loc="lower right", fontsize=8.5, frameon=True)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig14_roc_curves.png", bbox_inches="tight")
plt.close()

# Overall Comparison Bar Chart (Accuracy, F1, ROC-AUC)
names_short = ["LogReg", "Decision\nTree", f"KNN\n(k={k_selected})", f"Weighted\nKNN", "Gaussian\nNB", "ANN\n(MLP)"]
model_keys = [m[0] for m in models]
accs = [results[k]["accuracy"] for k in model_keys]
f1s = [results[k]["f1"] * 100 for k in model_keys]
recs = [results[k]["recall"] * 100 for k in model_keys]
aucs = [results[k]["roc_auc"] * 100 for k in model_keys]

x = np.arange(len(names_short))
w = 0.25
fig, ax = plt.subplots(figsize=(6.9, 3.6), constrained_layout=True)
b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color=PRIMARY)
b2 = ax.bar(x, f1s, w, label="F1-Score (×100)", color=TEAL)
b3 = ax.bar(x + w, aucs, w, label="ROC-AUC (×100)", color=AMBER)
ax.set_title("Comparative Model Performance on Held-Out Test Set (n=154)")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(names_short, fontsize=8.8)
ax.set_ylim(45, 95)
ax.legend(loc="upper right", fontsize=8.5, ncol=3, frameon=True)
for bars in [b1, b2, b3]:
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig15_model_comparison.png", bbox_inches="tight")
plt.close()

# Best model selection (by ROC-AUC, breaking ties by F1)
best_name = max(results.keys(), key=lambda k: (results[k]["roc_auc"], results[k]["f1"], results[k]["accuracy"]))
best_idx = model_keys.index(best_name)
best_clf, best_scaled = models[best_idx][1], models[best_idx][2]
save_cm(
    y_test,
    best_clf.predict(X_test_scaled if best_scaled else X_test_fe.values),
    f"Best Model ({best_name}) Confusion Matrix",
    "fig16_best_cm.png",
    cmap="Teal" if False else "Blues"
)

# Sample single-patient inference demo
sample_patient = pd.DataFrame([{
    "Pregnancies": 4,
    "Glucose": 158,
    "BloodPressure": 80,
    "SkinThickness": 32,
    "Insulin": 160,
    "BMI": 34.2,
    "DiabetesPedigreeFunction": 0.68,
    "Age": 45
}])
sample_fe = add_engineered_features(sample_patient)
sample_in = scaler.transform(sample_fe) if best_scaled else sample_fe.values
sample_pred = int(best_clf.predict(sample_in)[0])
sample_prob = round(float(best_clf.predict_proba(sample_in)[0][1]) * 100, 2)

# Save Logistic Regression coefficients
lr_model = models[0][1]
lr_coefs = {col: round(float(c), 4) for col, c in zip(eng_feature_cols, lr_model.coef_[0])}

# Persist all metrics JSON
summary = {
    "dataset": {
        "rows": n_rows,
        "cols": n_cols,
        "duplicates": dup_count,
        "explicit_nulls": null_count,
        "outcome_counts": outcome_counts,
        "zero_counts": zero_counts,
        "zero_pcts": zero_pcts,
        "train_medians": train_medians,
        "train_size": int(len(X_train_raw)),
        "test_size": int(len(X_test_raw)),
        "train_pos": int(y_train.sum()),
        "train_neg": int((y_train == 0).sum()),
        "test_pos": int(y_test.sum()),
        "test_neg": int((y_test == 0).sum()),
    },
    "desc_raw": desc_raw,
    "k_tuning": {
        "k_range": k_range,
        "uniform_accs": [round(a*100, 2) for a in uniform_accs],
        "weighted_accs": [round(a*100, 2) for a in weighted_accs],
        "best_k_uniform": best_k_u,
        "best_k_weighted": best_k_w,
        "k_selected": k_selected,
    },
    "models": results,
    "best_model": best_name,
    "lr_coefs": lr_coefs,
    "lr_intercept": round(float(lr_model.intercept_[0]), 4),
    "dt_feature_importance": {k: round(float(v), 4) for k, v in fi.items()},
    "ann_epochs": int(ann_model.n_iter_),
    "ann_final_loss": round(float(ann_model.loss_curve_[-1]), 4),
    "sample_patient": sample_patient.iloc[0].to_dict(),
    "sample_prediction": sample_pred,
    "sample_prob_pct": sample_prob,
    "sample_glucose_bmi_index": round(float(sample_fe["Glucose_BMI_Index"].iloc[0]), 2),
}

with open("results/metrics_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("=== SUMMARY RESULTS ===")
for name, r in results.items():
    print(f"{name:22s} | Acc: {r['accuracy']:5.2f}% | Prec: {r['precision']:.4f} | Rec: {r['recall']:.4f} | F1: {r['f1']:.4f} | AUC: {r['roc_auc']:.4f} | CV: {r['cv_mean']:.2f}%±{r['cv_std']:.2f}%")
print("BEST MODEL:", best_name)
print(f"Sample patient pred={sample_pred}, prob={sample_prob}%")
print(f"ANN stopped at epoch {ann_model.n_iter_}, final loss={ann_model.loss_curve_[-1]:.4f}")
