"""Reproducible PDAC multi-omics visualization pipeline.

This script generates the figures and summary metrics used in the final
Scientific Visualization presentation. It intentionally keeps one canonical
analysis path: data quality -> multi-view PCA -> integrated similarity network
-> spectral clustering -> clinical interpretation -> exploratory outcome model.

The predictive section uses repeated stratified cross-validation. Feature
selection is recomputed inside each training fold, so the held-out folds are
not used to choose candidate biomarkers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    pairwise_distances,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "results_summary.json"

MODALITIES = [
    ("mRNA", "mRNA.csv"),
    ("miRNA", "miRNA.csv"),
    ("circRNA", "circRNA.csv"),
    ("Proteome", "proteome_gene.csv"),
    ("Phosphoproteome", "phosphoproteome_gene.csv"),
    ("SCNA", "SCNA_gene.csv"),
]

PALETTE = ["#2563eb", "#16a34a", "#f97316", "#9333ea", "#dc2626", "#0891b2", "#a16207", "#db2777"]
OUTCOME_COLORS = {"Living": "#16a34a", "Deceased": "#f97316", "Uncertain": "#94a3b8"}


def savefig(name: str, w: float = 9.2, h: float = 4.8) -> None:
    path = FIG_DIR / name
    plt.gcf().set_size_inches(w, h)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


def load_clinical(patient_ids: list[str]) -> pd.DataFrame:
    clinical = pd.read_csv(DATA_DIR / "clinical_data.csv").set_index("case_id")
    return clinical.loc[patient_ids].reset_index()


def load_modality(name: str, filename: str, patient_ids: list[str], top_n: int = 500):
    raw = pd.read_csv(DATA_DIR / filename).set_index("Unnamed: 0")
    X = raw[patient_ids].T
    X = X.loc[:, X.notna().any(axis=0)]
    X = X.loc[:, X.nunique(dropna=True) > 1]
    temp = X.fillna(X.median(axis=0))
    top = temp.var(axis=0).sort_values(ascending=False).index[: min(top_n, X.shape[1])]
    X = X[top]
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    X_std = StandardScaler().fit_transform(X_imp)
    return X, X_std


def affinity_matrix(X: np.ndarray, K: int = 20) -> np.ndarray:
    D = pairwise_distances(X, metric="euclidean")
    n = D.shape[0]
    D_no_diag = D + np.eye(n) * 1e9
    sigma = np.mean(np.sort(D_no_diag, axis=1)[:, :K], axis=1) + 1e-8
    W = np.exp(-(D**2) / (np.outer(sigma, sigma) + 1e-8))
    np.fill_diagonal(W, 0)
    nn = np.argsort(D, axis=1)[:, 1 : K + 1]
    mask = np.zeros_like(W, dtype=bool)
    mask[np.arange(n)[:, None], nn] = True
    W = np.where(mask | mask.T, W, 0)
    W = (W + W.T) / 2
    return W


def row_normalize(W: np.ndarray) -> np.ndarray:
    return W / (W.sum(axis=1, keepdims=True) + 1e-12)


def snf(Ws: list[np.ndarray], K: int = 20, T: int = 20) -> np.ndarray:
    # compact SNF implementation for small patient cohorts
    Ps, Ss = [], []
    n = Ws[0].shape[0]
    for W in Ws:
        W = (W + W.T) / 2
        np.fill_diagonal(W, 0)
        P = row_normalize(W)
        Ps.append((P + P.T) / 2)
        idx = np.argsort(-W, axis=1)[:, :K]
        S = np.zeros_like(W)
        S[np.arange(n)[:, None], idx] = W[np.arange(n)[:, None], idx]
        S = row_normalize((S + S.T) / 2)
        Ss.append(S)
    for _ in range(T):
        new = []
        for i, S in enumerate(Ss):
            others = sum(P for j, P in enumerate(Ps) if j != i) / (len(Ps) - 1)
            P = S @ others @ S.T
            P = (P + P.T) / 2
            new.append(row_normalize(P))
        Ps = new
    W = sum(Ps) / len(Ps)
    W = (W + W.T) / 2
    W -= W.min()
    W /= W.max() + 1e-12
    np.fill_diagonal(W, 1)
    return W


def cluster_metrics(W: np.ndarray, k_values=range(2, 9)):
    D = 1 - W
    np.fill_diagonal(D, 0)
    embedding8 = SpectralEmbedding(n_components=8, affinity="precomputed", random_state=42).fit_transform(W)
    rows = []
    labels_by_k = {}
    for k in k_values:
        labels = SpectralClustering(
            n_clusters=k, affinity="precomputed", assign_labels="kmeans", n_init=20, random_state=42
        ).fit_predict(W)
        labels_by_k[k] = labels
        rng = np.random.default_rng(100 + k)
        aris = []
        for b in range(60):
            idx = np.sort(rng.choice(len(labels), size=int(0.8 * len(labels)), replace=False))
            sub = W[np.ix_(idx, idx)]
            sub_labels = SpectralClustering(
                n_clusters=k, affinity="precomputed", assign_labels="kmeans", n_init=10, random_state=1000 + b
            ).fit_predict(sub)
            aris.append(adjusted_rand_score(labels[idx], sub_labels))
        sizes = np.bincount(labels)
        rows.append(
            dict(
                k=k,
                silhouette=float(silhouette_score(D, labels, metric="precomputed")),
                davies_bouldin=float(davies_bouldin_score(embedding8, labels)),
                calinski_harabasz=float(calinski_harabasz_score(embedding8, labels)),
                stability_ari=float(np.mean(aris)),
                min_size=int(sizes.min()),
                sizes=[int(x) for x in sizes],
            )
        )
    return pd.DataFrame(rows), labels_by_k


def outcome_label(row) -> str:
    if row["vital_status"] == "Deceased":
        return "Deceased"
    if row["vital_status"] == "Living" and row["follow_up_days"] >= 365:
        return "Living"
    return "Uncertain"


def make_figures():
    FIG_DIR.mkdir(exist_ok=True)
    patient_ids = list(pd.read_csv(DATA_DIR / "mRNA.csv", nrows=0).columns[1:])
    clinical = load_clinical(patient_ids)
    clinical["outcome_label"] = clinical.apply(outcome_label, axis=1)

    raw, Xs, coverages = {}, {}, {}
    for name, filename in MODALITIES:
        top_n = 700 if name in {"mRNA", "Proteome", "SCNA"} else 500
        raw[name], Xs[name] = load_modality(name, filename, patient_ids, top_n=top_n)
        full = pd.read_csv(DATA_DIR / filename).iloc[:, 1:]
        coverages[name] = float(full.notna().values.mean())

    # Slide 4 demographic overview
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    ax[0].hist(clinical["age"].dropna(), bins=12, color="#2563eb", alpha=0.88)
    ax[0].axvline(clinical["age"].median(), color="#0f172a", lw=2, ls="--")
    ax[0].set_title("Età")
    ax[0].set_xlabel("anni")
    ax[0].set_ylabel("pazienti")
    sex_counts = clinical["sex"].value_counts()
    ax[1].bar(sex_counts.index, sex_counts.values, color=["#2563eb", "#f97316"])
    ax[1].set_title("Sesso")
    ax[1].set_ylabel("pazienti")
    pn_counts = clinical["pathologic_staging_regiol_lymph_nodes_pn"].value_counts().sort_index()
    ax[2].bar(pn_counts.index, pn_counts.values, color="#16a34a")
    ax[2].set_title("Stadio linfonodale")
    ax[2].set_ylabel("pazienti")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    savefig("fig04_dataset.png", 10, 3.6)

    # Slide 5 data quality
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    clinical_vars = ["age", "sex", "tumor_size_cm", "bmi", "vital_status", "follow_up_days", "pathologic_staging_regiol_lymph_nodes_pn"]
    miss = clinical[clinical_vars].isna().mean().sort_values(ascending=True) * 100
    ax[0].barh(miss.index, miss.values, color="#2563eb")
    ax[0].set_title("Missing clinici")
    ax[0].set_xlabel("% valori mancanti")
    cov = pd.Series(coverages).sort_values()
    ax[1].barh(cov.index, cov.values * 100, color="#16a34a")
    ax[1].set_title("Copertura omica")
    ax[1].set_xlabel("% valori disponibili")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    savefig("fig05_quality.png", 10, 3.8)

    # Slide 6 outcome labels
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    living = clinical[clinical["vital_status"] == "Living"]
    deceased = clinical[clinical["vital_status"] == "Deceased"]
    ax[0].hist(living["follow_up_days"].dropna(), bins=18, color="#16a34a", alpha=0.75, label="Living")
    ax[0].hist(deceased["follow_up_days"].dropna(), bins=18, color="#f97316", alpha=0.55, label="Deceased")
    ax[0].axvline(365, color="#0f172a", lw=2, ls="--")
    ax[0].set_xlabel("follow-up days")
    ax[0].set_ylabel("patients")
    ax[0].set_title("Soglia di follow-up")
    ax[0].legend(frameon=False)
    counts = clinical["outcome_label"].value_counts().reindex(["Living", "Deceased", "Uncertain"]).fillna(0)
    ax[1].bar(counts.index, counts.values, color=[OUTCOME_COLORS[x] for x in counts.index])
    ax[1].set_title("Coorte per predizione")
    ax[1].set_ylabel("pazienti")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    savefig("fig06_outcome.png", 10, 3.8)

    # Slide 7 PCA grid
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    labels = clinical["outcome_label"].values
    for ax, (name, _) in zip(axes.flat, MODALITIES):
        emb = PCA(n_components=2, random_state=42).fit_transform(Xs[name])
        for lab in ["Living", "Deceased", "Uncertain"]:
            idx = labels == lab
            ax.scatter(emb[idx, 0], emb[idx, 1], s=18, color=OUTCOME_COLORS[lab], alpha=0.78, label=lab)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    plt.subplots_adjust(bottom=0.12)
    savefig("fig07_pca.png", 10, 5.6)

    # SNF
    Ws = [affinity_matrix(Xs[name], K=20) for name, _ in MODALITIES]
    Wf = snf(Ws, K=20, T=20)
    metrics, labels_by_k = cluster_metrics(Wf)
    final_k = 3
    labels3 = labels_by_k[final_k]
    clinical["cluster"] = labels3

    # ARI single modalities vs final clustering
    ari_single = []
    for (name, _), W in zip(MODALITIES, Ws):
        lab = SpectralClustering(n_clusters=final_k, affinity="precomputed", assign_labels="kmeans", n_init=20, random_state=42).fit_predict(W)
        ari_single.append(adjusted_rand_score(labels3, lab))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar([m[0] for m in MODALITIES], ari_single, color="#2563eb")
    ax.axhline(0, color="#0f172a", lw=1)
    ax.set_ylim(0, max(0.35, max(ari_single) + 0.05))
    ax.set_ylabel("ARI vs clustering integrato")
    ax.set_title("Ogni omica cattura solo una parte della struttura integrata")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=20, ha="right")
    savefig("fig08_ari.png", 9, 3.8)

    # Heatmap sorted by cluster
    order = np.argsort(labels3)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(Wf[np.ix_(order, order)], cmap="viridis", aspect="auto")
    ax.set_title("Matrice di similarità SNF ordinata per cluster")
    ax.set_xlabel("pazienti")
    ax.set_ylabel("pazienti")
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("similarità")
    savefig("fig09_heatmap.png", 6.4, 5.2)

    # Similarity distributions
    fig, ax = plt.subplots(figsize=(9, 4.2))
    triu = np.triu_indices_from(Wf, k=1)
    for i, ((name, _), W) in enumerate(zip(MODALITIES, Ws)):
        ax.hist(W[triu], bins=40, density=True, histtype="step", lw=1.6, color=PALETTE[i], alpha=0.9, label=name)
    ax.hist(Wf[triu], bins=40, density=True, histtype="step", lw=2.7, color="#0f172a", ls="--", label="SNF integrata")
    ax.set_xlabel("similarità paziente-paziente")
    ax.set_ylabel("densità")
    ax.set_title("La fusione sposta e compatta la distribuzione delle similarità")
    ax.legend(ncol=3, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    savefig("fig10_similarity.png", 9, 4.2)

    # Metrics for k
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    ax[0].plot(metrics["k"], metrics["silhouette"], marker="o", lw=2, color="#2563eb", label="Silhouette")
    ax[0].plot(metrics["k"], metrics["stability_ari"], marker="o", lw=2, color="#16a34a", label="Stability ARI")
    ax[0].axvline(final_k, color="#0f172a", ls="--")
    ax[0].set_xlabel("numero di cluster k")
    ax[0].set_ylabel("score")
    ax[0].set_title("Scelta di k")
    ax[0].legend(frameon=False)
    ax[1].bar(metrics["k"], metrics["min_size"], color="#f97316")
    ax[1].axvline(final_k, color="#0f172a", ls="--")
    ax[1].set_title("Dimensione minima dei cluster")
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("pazienti")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    savefig("fig11_kselection.png", 10, 4.0)

    # Separation and stability
    within, between = [], []
    for i in range(len(labels3)):
        for j in range(i + 1, len(labels3)):
            if labels3[i] == labels3[j]:
                within.append(Wf[i, j])
            else:
                between.append(Wf[i, j])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    ax[0].boxplot([within, between], labels=["entro-cluster", "tra-cluster"], patch_artist=True,
                  boxprops=dict(facecolor="#dbeafe"), medianprops=dict(color="#0f172a", lw=2))
    ax[0].set_ylabel("similarità SNF")
    ax[0].set_title("Separazione")
    final_row = metrics[metrics["k"] == final_k].iloc[0]
    ax[1].bar(["subsampling ARI"], [final_row["stability_ari"]], color="#16a34a")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Stabilità")
    ax[1].text(0, final_row["stability_ari"] + 0.04, f"{final_row['stability_ari']:.2f}", ha="center", fontsize=14, weight="bold")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    savefig("fig12_validation.png", 10, 4.0)

    # Spectral embedding 2D
    emb2 = SpectralEmbedding(n_components=2, affinity="precomputed", random_state=42).fit_transform(Wf)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for c in sorted(np.unique(labels3)):
        idx = labels3 == c
        ax.scatter(emb2[idx, 0], emb2[idx, 1], s=46, color=PALETTE[c], alpha=0.82, label=f"C{c+1} (n={idx.sum()})")
        center = emb2[idx].mean(axis=0)
        ax.scatter(center[0], center[1], s=150, color="white", marker="X", edgecolor="#0f172a", linewidth=1.6, zorder=4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Embedding spettrale della rete integrata")
    ax.legend(frameon=False, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    savefig("fig13_embedding.png", 7, 5.2)

    # BMI boxplot k=3
    groups = [clinical.loc[clinical["cluster"] == c, "bmi"].dropna().values for c in sorted(np.unique(labels3))]
    p_bmi = float(kruskal(*groups).pvalue)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bp = ax.boxplot(groups, labels=[f"C{c+1}\n(n={len(groups[c])})" for c in range(len(groups))], patch_artist=True)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    ax.set_ylabel("BMI")
    ax.set_title(f"BMI tra sottotipi: segnale non significativo (Kruskal-Wallis p={p_bmi:.3f})")
    ax.spines[["top", "right"]].set_visible(False)
    savefig("fig14_bmi.png", 8, 4.2)

    # Predictive section: repeated CV with fold-internal feature selection.
    # The only pre-screening before CV is unsupervised variance filtering already used for visualization;
    # label-dependent feature ranking, imputation and scaling are fitted inside each training fold.
    definite = clinical[clinical["outcome_label"].isin(["Living", "Deceased"])].copy()
    pred_ids = definite["case_id"].tolist()
    y = (definite["outcome_label"] == "Deceased").astype(int).values

    feature_blocks, feature_names = [], []
    for name, _ in MODALITIES:
        Xmod = raw[name].loc[pred_ids]
        feature_blocks.append(Xmod.values.astype(float))
        feature_names.extend([f"{name}:{col}" for col in Xmod.columns])
    Xall = np.concatenate(feature_blocks, axis=1)
    feature_names = np.array(feature_names, dtype=object)

    n_select = 4
    C_pred = 1.0
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    proba = np.zeros(len(y))
    pred_count = np.zeros(len(y))
    fold_aucs = []
    selection_counts = {}

    for fold, (tr, te) in enumerate(rskf.split(Xall, y)):
        imputer = SimpleImputer(strategy="median").fit(Xall[tr])
        Xtr = imputer.transform(Xall[tr])
        Xte = imputer.transform(Xall[te])
        scaler = StandardScaler().fit(Xtr)
        Xtr = scaler.transform(Xtr)
        Xte = scaler.transform(Xte)

        # Transparent univariate screening inside the training fold only.
        m_liv = Xtr[y[tr] == 0].mean(axis=0)
        m_dec = Xtr[y[tr] == 1].mean(axis=0)
        score = np.abs(m_dec - m_liv) / (Xtr.std(axis=0) + 1e-8)
        idx = np.argsort(-score)[:n_select]

        for feat in feature_names[idx]:
            selection_counts[str(feat)] = selection_counts.get(str(feat), 0) + 1

        clf = LogisticRegression(
            solver="liblinear",
            C=C_pred,
            class_weight="balanced",
            max_iter=3000,
            random_state=fold,
        )
        clf.fit(Xtr[:, idx], y[tr])
        fold_proba = clf.predict_proba(Xte[:, idx])[:, 1]
        proba[te] += fold_proba
        pred_count[te] += 1
        fold_aucs.append(float(roc_auc_score(y[te], fold_proba)))

    proba /= pred_count
    auc = float(roc_auc_score(y, proba))
    ypred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y, ypred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = float(tp / (tp + fn))
    specificity = float(tn / (tn + fp))
    fpr, tpr, _ = roc_curve(y, proba)

    total_folds = rskf.get_n_splits()
    ranked = sorted(selection_counts.items(), key=lambda kv: kv[1], reverse=True)
    top_ranked = ranked[:12]

    def display_feature_name(full_name: str) -> str:
        modality, feature = full_name.split(":", 1)
        if feature.startswith("circ_chr"):
            gene = feature.rsplit("_", 1)[-1]
            return f"circRNA:{gene}"
        if len(feature) > 18:
            return feature[:15] + "..."
        return feature

    top_names = [display_feature_name(name) for name, _ in top_ranked]
    top_stability = np.array([count / total_folds for _, count in top_ranked], dtype=float)
    top_features = [name for name, _ in ranked[:n_select]]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].bar(range(len(top_stability)), top_stability, color="#2563eb")
    ax[0].set_title("Stabilità fold-internal")
    ax[0].set_xlabel("rank")
    ax[0].set_ylabel("frazione dei fold")
    ax[0].set_ylim(0, 1)
    ax[1].barh(top_names[::-1], top_stability[::-1], color="#16a34a")
    ax[1].set_xlim(0, 1)
    ax[1].set_title("Top candidate biomarkers")
    ax[1].set_xlabel("stabilità")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    savefig("fig15_stability.png", 10, 4.2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot(fpr, tpr, lw=2.4, color="#2563eb", label=f"Repeated CV AUC = {auc:.3f}")
    ax[0].plot([0, 1], [0, 1], ls="--", color="#94a3b8")
    ax[0].set_xlabel("False positive rate")
    ax[0].set_ylabel("True positive rate")
    ax[0].set_title("ROC cross-validata")
    ax[0].legend(frameon=False)
    im = ax[1].imshow(cm, cmap="Blues")
    ax[1].set_xticks([0, 1], ["Living", "Deceased"])
    ax[1].set_yticks([0, 1], ["Living", "Deceased"])
    ax[1].set_xlabel("predetto")
    ax[1].set_ylabel("vero")
    ax[1].set_title(f"SENS {sensitivity:.2f} · SPEC {specificity:.2f}")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, cm[i, j], ha="center", va="center", fontsize=16, weight="bold")
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)
    savefig("fig16_prediction.png", 10, 4.2)

    Xdf = pd.DataFrame(Xall, index=pred_ids, columns=feature_names)
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.8))
    feat_stats = []
    for ax, col in zip(axes, top_features[:4]):
        vals = SimpleImputer(strategy="median").fit_transform(Xdf[[col]]).ravel()
        vals = (vals - np.mean(vals)) / (np.std(vals) + 1e-8)
        dec = vals[y == 1]
        liv = vals[y == 0]
        U, pval = mannwhitneyu(dec, liv, alternative="two-sided")
        r = 2 * U / (len(dec) * len(liv)) - 1
        feat_stats.append(dict(feature=str(col), p=float(pval), rank_biserial=float(r)))
        bp = ax.boxplot([liv, dec], labels=["Living", "Deceased"], patch_artist=True)
        for patch, color in zip(bp["boxes"], ["#16a34a", "#f97316"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        ax.set_title(f"{col.split(':', 1)[1]}\nr={r:.2f}", fontsize=10)
        ax.tick_params(axis="x", rotation=35)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("z-score nella coorte")
    savefig("fig17_biomarkers.png", 10, 3.8)

    # Save metrics
    final_metrics = metrics[metrics["k"] == final_k].iloc[0].to_dict()
    results = {
        "n_molecular_patients": len(patient_ids),
        "n_definite_outcome": int((clinical["outcome_label"] != "Uncertain").sum()),
        "n_living_definite": int((clinical["outcome_label"] == "Living").sum()),
        "n_deceased": int((clinical["outcome_label"] == "Deceased").sum()),
        "coverage": coverages,
        "final_k": final_k,
        "cluster_sizes": [int(x) for x in np.bincount(labels3)],
        "ari_single_vs_integrated": {m[0]: float(v) for m, v in zip(MODALITIES, ari_single)},
        "metrics_by_k": metrics.to_dict(orient="records"),
        "final_clustering_metrics": final_metrics,
        "within_similarity_mean": float(np.mean(within)),
        "between_similarity_mean": float(np.mean(between)),
        "bmi_kruskal_p": p_bmi,
        "prediction_auc_repeated_cv": auc,
        "prediction_confusion_matrix_rows_true_living_deceased_cols_pred_living_deceased": cm.tolist(),
        "prediction_sensitivity_deceased": sensitivity,
        "prediction_specificity_living": specificity,
        "top_candidate_biomarkers": top_features,
        "top_biomarker_stats": feat_stats,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    results = make_figures()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
