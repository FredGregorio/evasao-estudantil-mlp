"""Fair benchmark of EVERY model covered in the course (Linear Regression -> CNN) for student dropout.

Models follow the course syllabus (github.com/pedrothiag/intelligent-systems): Linear Regression,
Logistic Regression, kNN, Decision Tree, K-Means, Perceptron, Adaline, MLP and CNN.

Identical protocol for every model:
1. Same stratified 70/15/15 split (SEED = 42) and the same leakage-free preprocessing used by
   train_and_evaluate.py (ColumnTransformer fit on Train only).
2. Hyperparameters chosen by Validation ROC-AUC (neural networks: mean of 3 seeds) and decision
   threshold tuned on Validation (max F1). The Test set is touched once, at the very end.
3. Robustness: repeated stratified 5-fold CV (x2) on Train+Validation with the chosen hyperparameters,
   plus the Nadeau-Bengio corrected paired t-test against the best CV model.
4. Early detection: the whole protocol repeated at the 3 horizons (enrollment, 1st and 2nd semester).
5. CNN sanity check: retraining with shuffled column orders, since convolutions assume a spatial order
   that tabular columns do not have.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
    Perceptron,
    Ridge,
    SGDClassifier,
)
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, roc_auc_score, silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    FIGURES_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    STAGE_ENROLLMENT_COLS,
    STAGE_FULL_COLS,
    STAGE_SEM1_COLS,
    TEST_SIZE,
    VAL_SIZE,
)
from src.train_and_evaluate import (
    StudentDropoutMLP,
    build_preprocessor,
    eval_binary,
    predict_proba_binary,
    set_seed,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*memory leak.*")

GROUP_CLASSIC = "Clássicos (sem rede neural)"
GROUP_NEURON = "Rede de 1 neurônio (linear)"
GROUP_DEEP = "Redes multicamada / convolucional"
# Reference categorical slots 1-3 (validated all-pairs for colorblind safety on a light surface)
GROUP_COLORS = {GROUP_DEEP: "#2a78d6", GROUP_CLASSIC: "#eb6834", GROUP_NEURON: "#1baf7a"}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

TORCH_KEYS = {"mlp", "cnn"}
SELECTION_SEEDS = (42, 102, 202)
FULL_STAGE = "Após 2º semestre (completo)"
RESULTS_PATH = REPORTS_DIR / "model_comparison_results.json"
# matplotlib >= 3.10 replaced boxplot(vert=False) by orientation="horizontal"
_MPL_VERSION = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
HORIZONTAL_BOX = {"orientation": "horizontal"} if _MPL_VERSION >= (3, 10) else {"vert": False}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    group: str
    grid: tuple[dict, ...]


SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "linreg",
        "Regressão Linear",
        GROUP_CLASSIC,
        tuple({"alpha": a} for a in (0.0, 1.0, 10.0, 100.0)),
    ),
    ModelSpec(
        "logreg",
        "Regressão Logística",
        GROUP_CLASSIC,
        tuple(
            {"C": c, "class_weight": cw}
            for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
            for cw in (None, "balanced")
        ),
    ),
    ModelSpec(
        "knn",
        "kNN",
        GROUP_CLASSIC,
        tuple(
            {"n_neighbors": k, "weights": w}
            for k in (3, 5, 9, 15, 21, 31, 51, 75, 101)
            for w in ("uniform", "distance")
        ),
    ),
    ModelSpec(
        "tree",
        "Árvore de Decisão",
        GROUP_CLASSIC,
        tuple(
            {"criterion": c, "max_depth": d, "min_samples_leaf": m, "class_weight": cw}
            for c in ("gini", "entropy")
            for d in (3, 4, 5, 6, 8, 10, None)
            for m in (1, 10, 30)
            for cw in (None, "balanced")
        ),
    ),
    ModelSpec(
        "kmeans",
        "K-Means",
        GROUP_CLASSIC,
        tuple({"n_clusters": k} for k in (2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 60)),
    ),
    ModelSpec(
        "perceptron",
        "Perceptron",
        GROUP_NEURON,
        tuple(
            {"eta0": e, "penalty": p, "class_weight": cw}
            for e in (0.001, 0.01, 0.1, 1.0)
            for p in (None, "l2")
            for cw in (None, "balanced")
        ),
    ),
    ModelSpec(
        "adaline",
        "Adaline",
        GROUP_NEURON,
        tuple({"eta0": e, "class_weight": cw} for e in (1e-4, 3e-4, 1e-3) for cw in (None, "balanced")),
    ),
    ModelSpec(
        "mlp",
        "MLP",
        GROUP_DEEP,
        # Same architecture grid as the main pipeline (train_and_evaluate.py), so both reports agree.
        tuple({"hidden": h} for h in ((32,), (64,), (64, 32), (128, 64, 32))),
    ),
    ModelSpec(
        "cnn",
        "CNN 1D",
        GROUP_DEEP,
        tuple({"channels": c, "kernel": k} for c in ((8, 16), (16, 32)) for k in (3, 5)),
    ),
)
SPEC_BY_KEY = {s.key: s for s in SPECS}


def _pt_int(n: int) -> str:
    """Integer with PT-BR thousands separator (15.361)."""
    return f"{n:,}".replace(",", ".")


@dataclass
class Fitted:
    """A trained model exposed through a single continuous risk-score function."""

    scores: Callable[[np.ndarray], np.ndarray]
    complexity: str
    fit_seconds: float
    extra: dict = field(default_factory=dict)


class KMeansRisk:
    """Unsupervised K-Means; each cluster's (Laplace-smoothed) Train dropout rate is the risk score.

    The clusters are formed WITHOUT the label. The label is only used afterwards to name each cluster
    (cluster-then-label), which is the standard way to turn a clustering into a classifier.
    """

    def __init__(self, n_clusters: int, seed: int = SEED) -> None:
        self.km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KMeansRisk":
        labels = self.km.fit_predict(X)
        k = self.km.n_clusters
        n = np.bincount(labels, minlength=k).astype(float)
        pos = np.bincount(labels, weights=y.astype(float), minlength=k)
        self.rate_ = (pos + 1.0) / (n + 2.0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        r = self.rate_[self.km.predict(X)]
        return np.column_stack([1.0 - r, r])


class TabularCNN1D(nn.Module):
    """LeNet-style 1D CNN (Conv -> ReLU -> MaxPool, twice) reading the encoded row as a 1-channel signal."""

    def __init__(
        self,
        input_dim: int,
        channels: tuple[int, int] = (16, 32),
        kernel_size: int = 3,
        hidden: int = 64,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        c1, c2 = channels
        pad = kernel_size // 2
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        with torch.no_grad():
            flat = self.feature_extractor(torch.zeros(1, 1, input_dim)).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.feature_extractor(x.unsqueeze(1))).squeeze(-1)


def train_torch_binary(
    build: Callable[[], nn.Module],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    max_epochs: int = 120,
    patience: int = 18,
) -> tuple[nn.Module, dict]:
    """Same recipe as train_and_evaluate.train_binary_mlp: AdamW + weighted BCE + early stopping on Val AUC."""
    set_seed(seed)
    model = build()
    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    best_auc, best_epoch, best_state, no_improve = -1.0, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_auc = float(roc_auc_score(y_va, torch.sigmoid(model(X_va_t)).numpy()))
        if val_auc > best_auc + 1e-4:
            best_auc, best_epoch, no_improve = val_auc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"best_epoch": best_epoch, "best_val_auc": round(best_auc, 4), "num_parameters": n_params}


def fit_model(
    key: str,
    params: dict,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = SEED,
) -> Fitted:
    """Train one model of the course with the given hyperparameters and return its risk-score function."""
    t0 = time.perf_counter()
    d = X_tr.shape[1]

    if key == "linreg":
        # Linear Probability Model: least squares on y in {0, 1}; the continuous output is the risk score.
        m = LinearRegression() if params["alpha"] == 0 else Ridge(alpha=params["alpha"])
        m.fit(X_tr, y_tr)
        return Fitted(m.predict, f"{d + 1} parâmetros", time.perf_counter() - t0)

    if key == "logreg":
        m = LogisticRegression(C=params["C"], class_weight=params["class_weight"], max_iter=5000)
        m.fit(X_tr, y_tr)
        return Fitted(lambda X: m.predict_proba(X)[:, 1], f"{d + 1} parâmetros", time.perf_counter() - t0)

    if key == "knn":
        m = KNeighborsClassifier(**params).fit(X_tr, y_tr)
        return Fitted(
            lambda X: m.predict_proba(X)[:, 1], f"memoriza {_pt_int(len(X_tr))} alunos", time.perf_counter() - t0
        )

    if key == "tree":
        m = DecisionTreeClassifier(random_state=SEED, **params).fit(X_tr, y_tr)
        return Fitted(
            lambda X: m.predict_proba(X)[:, 1],
            f"{m.tree_.node_count} nós (profundidade {m.get_depth()})",
            time.perf_counter() - t0,
        )

    if key == "kmeans":
        m = KMeansRisk(params["n_clusters"], seed=SEED).fit(X_tr, y_tr)
        return Fitted(
            lambda X: m.predict_proba(X)[:, 1], f"{params['n_clusters']} centróides", time.perf_counter() - t0
        )

    if key == "perceptron":
        m = Perceptron(
            eta0=params["eta0"],
            penalty=params["penalty"],
            class_weight=params["class_weight"],
            max_iter=1000,
            random_state=SEED,
        ).fit(X_tr, y_tr)
        return Fitted(m.decision_function, f"{d + 1} parâmetros", time.perf_counter() - t0)

    if key == "adaline":
        # scikit-learn's Adaline (as in the course notebook): linear output + MSE minimized by SGD.
        m = SGDClassifier(
            loss="squared_error",
            learning_rate="constant",
            eta0=params["eta0"],
            class_weight=params["class_weight"],
            max_iter=100,
            shuffle=True,
            random_state=SEED,
        ).fit(X_tr, y_tr)
        return Fitted(m.decision_function, f"{d + 1} parâmetros", time.perf_counter() - t0)

    if key == "mlp":
        hidden = tuple(params["hidden"])
        model, info = train_torch_binary(
            lambda: StudentDropoutMLP(d, hidden_layers=hidden, dropout=0.30), X_tr, y_tr, X_va, y_va, seed
        )
        return Fitted(
            lambda X: predict_proba_binary(model, X),
            f"{_pt_int(info['num_parameters'])} parâmetros",
            time.perf_counter() - t0,
            info,
        )

    if key == "cnn":
        channels, kernel = tuple(params["channels"]), params["kernel"]
        model, info = train_torch_binary(
            lambda: TabularCNN1D(d, channels=channels, kernel_size=kernel), X_tr, y_tr, X_va, y_va, seed
        )
        return Fitted(
            lambda X: predict_proba_binary(model, X),
            f"{_pt_int(info['num_parameters'])} parâmetros",
            time.perf_counter() - t0,
            info,
        )

    raise ValueError(f"Unknown model key: {key}")


def tune_threshold(y_val: np.ndarray, s_val: np.ndarray) -> float:
    """F1-maximizing cut on Validation, searched over score quantiles (works for any score scale)."""
    candidates = np.unique(np.quantile(s_val, np.linspace(0.05, 0.95, 91)))
    f1s = [f1_score(y_val, (s_val >= t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def select_on_validation(
    spec: ModelSpec,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seeds: tuple[int, ...],
) -> dict:
    """Grid search on Validation ROC-AUC. Neural networks average several seeds (keeps the first seed's model)."""
    best: dict | None = None
    n_tried = 0
    run_seeds = seeds if spec.key in TORCH_KEYS else (SEED,)
    for params in spec.grid:
        aucs: list[float] = []
        primary: Fitted | None = None
        for s in run_seeds:
            try:
                fitted = fit_model(spec.key, params, X_tr, y_tr, X_va, y_va, seed=s)
                s_va = fitted.scores(X_va)
            except (ValueError, FloatingPointError, OverflowError):
                aucs = []
                break
            if not np.all(np.isfinite(s_va)):
                aucs = []
                break
            aucs.append(float(roc_auc_score(y_va, s_va)))
            if primary is None:
                primary = fitted
        if not aucs or primary is None:
            continue
        n_tried += 1
        mean_auc = float(np.mean(aucs))
        if best is None or mean_auc > best["val_auc"] + 1e-9:
            best = {
                "params": params,
                "val_auc": mean_auc,
                "val_auc_std": float(np.std(aucs)),
                "fitted": primary,
            }
    if best is None:
        raise RuntimeError(f"No valid configuration for {spec.key}")
    best["n_configs_tried"] = n_tried
    return best


def encode_split(cols: list[str], df: pd.DataFrame, idx_fit: np.ndarray, *other: np.ndarray) -> list[np.ndarray]:
    prep = build_preprocessor(cols)
    out = [prep.fit_transform(df.iloc[idx_fit][cols])]
    out += [prep.transform(df.iloc[idx][cols]) for idx in other]
    return out


def run_stage(
    cols: list[str],
    df: pd.DataFrame,
    y: np.ndarray,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    idx_te: np.ndarray,
    seeds: tuple[int, ...],
    keep_arrays: bool = False,
) -> dict:
    """Select every model on Validation and evaluate it once on Test, for one set of input columns."""
    X_tr, X_va, X_te = encode_split(cols, df, idx_tr, idx_va, idx_te)
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]
    stage: dict = {"raw_cols": len(cols), "encoded_dim": int(X_tr.shape[1]), "models": {}}

    for spec in SPECS:
        t0 = time.perf_counter()
        best = select_on_validation(spec, X_tr, y_tr, X_va, y_va, seeds)
        fitted: Fitted = best["fitted"]
        s_va, s_te = fitted.scores(X_va), fitted.scores(X_te)
        thr = tune_threshold(y_va, s_va)
        stage["models"][spec.key] = {
            "label": spec.label,
            "group": spec.group,
            "params": best["params"],
            "n_configs_tried": best["n_configs_tried"],
            "val_auc": round(best["val_auc"], 4),
            "val_auc_std": round(best["val_auc_std"], 4),
            "threshold": thr,
            "complexity": fitted.complexity,
            "fit_seconds": round(fitted.fit_seconds, 2),
            "extra": fitted.extra,
            "test": eval_binary(y_te, (s_te >= thr).astype(int), s_te),
            "test_scores": s_te,
        }
        print(
            f"    {spec.label:20s} | Val AUC={best['val_auc']:.4f} | Test AUC={stage['models'][spec.key]['test']['roc_auc']:.4f}"
            f" | {best['params']} ({time.perf_counter() - t0:.1f}s)"
        )

    if keep_arrays:
        stage["arrays"] = (X_tr, X_va, X_te, y_tr, y_va, y_te)
    return stage


def corrected_paired_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV (k-1 degrees of freedom)."""
    k = len(diffs)
    var = float(np.var(diffs, ddof=1))
    if var <= 0.0:
        return float("nan"), 1.0
    t = float(np.mean(diffs)) / np.sqrt((1.0 / k + n_test / n_train) * var)
    return float(t), float(2.0 * stats.t.sf(abs(t), df=k - 1))


def paired_bootstrap_delta_auc(y: np.ndarray, s_ref: np.ndarray, s_other: np.ndarray, n_boot: int = 2000) -> dict:
    """Paired bootstrap on the Test set for AUC(reference) - AUC(other)."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        deltas.append(roc_auc_score(y[idx], s_ref[idx]) - roc_auc_score(y[idx], s_other[idx]))
    deltas_arr = np.asarray(deltas)
    lo, hi = np.percentile(deltas_arr, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((deltas_arr <= 0).mean()), float((deltas_arr >= 0).mean())))
    return {
        "delta_auc": round(float(roc_auc_score(y, s_ref) - roc_auc_score(y, s_other)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_value": round(p, 4),
    }


def cross_validate(
    chosen: dict[str, dict],
    cols: list[str],
    df: pd.DataFrame,
    y: np.ndarray,
    idx_dev: np.ndarray,
    n_splits: int,
    n_repeats: int,
) -> pd.DataFrame:
    """Repeated stratified k-fold on Train+Validation with fixed hyperparameters (inner split for thresholds/early stop)."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    rows = []
    for fold, (a, b) in enumerate(rskf.split(idx_dev, y[idx_dev])):
        t0 = time.perf_counter()
        out_tr, out_te = idx_dev[a], idx_dev[b]
        in_tr, in_va = train_test_split(
            out_tr, test_size=VAL_SIZE / (1.0 - TEST_SIZE), stratify=y[out_tr], random_state=SEED + fold
        )
        X_in_tr, X_in_va, X_out_te = encode_split(cols, df, in_tr, in_va, out_te)
        for spec in SPECS:
            fitted = fit_model(spec.key, chosen[spec.key], X_in_tr, y[in_tr], X_in_va, y[in_va], seed=SEED)
            s_va, s_te = fitted.scores(X_in_va), fitted.scores(X_out_te)
            pred = (s_te >= tune_threshold(y[in_va], s_va)).astype(int)
            rows.append(
                {
                    "fold": fold,
                    "model": spec.key,
                    "auc": float(roc_auc_score(y[out_te], s_te)),
                    "f1": float(f1_score(y[out_te], pred, zero_division=0)),
                    "accuracy": float(accuracy_score(y[out_te], pred)),
                    "n_train": int(len(out_tr)),
                    "n_test": int(len(out_te)),
                }
            )
        print(f"    fold {fold + 1:2d}/{n_splits * n_repeats} ok ({time.perf_counter() - t0:.1f}s)")
    return pd.DataFrame(rows)


def column_order_check(
    chosen: dict[str, dict],
    arrays: tuple[np.ndarray, ...],
    n_variants: int,
) -> pd.DataFrame:
    """Retrain CNN and MLP with (a) different seeds on the original order and (b) shuffled column orders."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = arrays
    d = X_tr.shape[1]
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(d) for _ in range(n_variants)]
    rows = []
    for key in ("cnn", "mlp"):
        for i in range(n_variants):
            for variant, perm, seed in (
                ("semente", np.arange(d), SEED + 1000 * (i + 1)),
                ("ordem das colunas", perms[i], SEED),
            ):
                fitted = fit_model(key, chosen[key], X_tr[:, perm], y_tr, X_va[:, perm], y_va, seed=seed)
                rows.append(
                    {
                        "model": key,
                        "variant": variant,
                        "run": i,
                        "val_auc": float(roc_auc_score(y_va, fitted.scores(X_va[:, perm]))),
                        "test_auc": float(roc_auc_score(y_te, fitted.scores(X_te[:, perm]))),
                    }
                )
    return pd.DataFrame(rows)


def kmeans_diagnostics(X_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Does the natural 2-group partition of the students match Dropout vs Graduate?"""
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X_tr)
    labels = km.labels_
    return {
        "k2_silhouette": round(float(silhouette_score(X_tr, labels, sample_size=2000, random_state=SEED)), 4),
        "k2_adjusted_rand_index_vs_label": round(float(adjusted_rand_score(y_tr, labels)), 4),
        "k2_cluster_sizes": np.bincount(labels).tolist(),
        "k2_cluster_dropout_rate_pct": [round(float(y_tr[labels == c].mean() * 100), 1) for c in range(2)],
    }


# --- Figures (PT-BR, light surface for slides) ---


def _model_order(cv_summary: pd.DataFrame) -> list[str]:
    """Models from worst to best CV AUC (barh draws the last one on top).

    Ties at 4 decimals are broken by the lower CV standard deviation, then by syllabus order, so the
    order is identical whether it comes from a full run or from the rounded JSON (--plots-only).
    """
    syllabus = {s.key: i for i, s in enumerate(SPECS)}
    ranked = sorted(
        cv_summary.index,
        key=lambda k: (
            -round(float(cv_summary.loc[k, "auc_mean"]), 4),
            round(float(cv_summary.loc[k, "auc_std"]), 4),
            syllabus[k],
        ),
    )
    return ranked[::-1]


def plot_comparison(full: dict, cv_df: pd.DataFrame, cv_summary: pd.DataFrame, out_path) -> None:
    order = _model_order(cv_summary)
    labels = [SPEC_BY_KEY[k].label for k in order]
    colors = [GROUP_COLORS[SPEC_BY_KEY[k].group] for k in order]
    y_pos = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)

    ax = axes[0]
    aucs = np.array([full["models"][k]["test"]["roc_auc"] for k in order])
    lo = np.array([full["models"][k]["test"]["auc_ci95"][0] for k in order])
    hi = np.array([full["models"][k]["test"]["auc_ci95"][1] for k in order])
    for i in range(len(order)):
        ax.plot([lo[i], hi[i]], [y_pos[i], y_pos[i]], color=colors[i], linewidth=2.0, solid_capstyle="round")
        ax.scatter(aucs[i], y_pos[i], s=70, color=colors[i], edgecolor="white", linewidth=2.0, zorder=3)
        ax.text(hi[i] + 0.004, y_pos[i], f"{aucs[i]:.3f}", va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlabel("ROC-AUC no teste hold-out (n = 545) com IC 95%")
    ax.set_title("Teste final (cada modelo ajustado na validação)")
    ax.set_xlim(min(lo.min() - 0.01, 0.80), 1.0)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    data = [cv_df.loc[cv_df["model"] == k, "auc"].values for k in order]
    bp = ax.boxplot(
        data,
        positions=y_pos,
        widths=0.55,
        **HORIZONTAL_BOX,
        patch_artist=True,
        showfliers=True,
        medianprops={"color": "#0b0b0b", "linewidth": 1.6},
        whiskerprops={"color": "#52514e"},
        capprops={"color": "#52514e"},
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "#52514e", "markeredgecolor": "white"},
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    label_x = max(d.max() for d in data) + 0.008
    for i, k in enumerate(order):
        m = cv_summary.loc[k, "auc_mean"]
        ax.text(label_x, y_pos[i], f"{m:.3f}", va="center", fontsize=9)
    n_folds = int(cv_df["fold"].nunique())
    ax.set_xlabel(f"ROC-AUC por fold (validação cruzada, {n_folds} folds) — média à direita")
    ax.set_title("Robustez: validação cruzada repetida")
    ax.set_xlim(min(min(d.min() for d in data) - 0.01, 0.80), 1.0)
    ax.grid(axis="y", visible=False)

    # Shared y-axis: set the model names last, otherwise boxplot() overwrites them with positions.
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=10)

    handles =[plt.Line2D([0], [0], marker="o", linestyle="", markersize=9, color=c, label=g) for g, c in GROUP_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Todos os modelos da disciplina na mesma tarefa: Evadido vs. Formado", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _heatmap(ax, matrix: np.ndarray, row_labels: list[str], col_labels: list[str], vmin: float, vmax: float, fmt: str) -> None:
    ax.imshow(matrix, cmap=SEQ_BLUE, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            shade = (min(max(v, vmin), vmax) - vmin) / (vmax - vmin)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9, color="white" if shade > 0.55 else "#0b0b0b")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9.5)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)


def plot_metrics_and_stages(full: dict, stages: dict, cv_summary: pd.DataFrame, out_path) -> None:
    order = _model_order(cv_summary)[::-1]  # best first (top row)
    labels = [SPEC_BY_KEY[k].label for k in order]

    metric_cols = [("accuracy", "Acurácia"), ("precision", "Precisão"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    m1 = np.array([[full["models"][k]["test"][c] for c, _ in metric_cols] for k in order])

    stage_keys = list(stages.keys())
    m2 = np.array([[stages[s]["models"][k]["test"]["roc_auc"] for s in stage_keys] for k in order])

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    _heatmap(axes[0], m1, labels, [lbl for _, lbl in metric_cols], vmin=0.76, vmax=0.98, fmt="{:.3f}")
    axes[0].set_title("Métricas no teste hold-out (limiar ajustado na validação)")
    _heatmap(axes[1], m2, labels, [s.replace(" (", "\n(") for s in stage_keys], vmin=0.62, vmax=0.98, fmt="{:.3f}")
    axes[1].set_title("Detecção precoce: ROC-AUC no teste por momento")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_column_order(order_df: pd.DataFrame, out_path) -> None:
    rows = [("cnn", "semente"), ("cnn", "ordem das colunas"), ("mlp", "semente"), ("mlp", "ordem das colunas")]
    names = {"cnn": "CNN 1D", "mlp": "MLP"}
    row_labels = {"semente": "5 sementes", "ordem das colunas": "5 ordens de colunas embaralhadas"}
    colors = {"mlp": GROUP_COLORS[GROUP_DEEP], "cnn": "#eb6834"}

    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    best_cnn = order_df.loc[order_df["model"] == "cnn", "test_auc"].max()
    worst_mlp = order_df.loc[order_df["model"] == "mlp", "test_auc"].min()
    for i, (model, variant) in enumerate(rows):
        vals = order_df.loc[(order_df["model"] == model) & (order_df["variant"] == variant), "test_auc"].values
        ax.scatter(vals, np.full(len(vals), i), s=64, color=colors[model], edgecolor="white", linewidth=2.0, zorder=3)
        ax.text(
            vals.max() + 0.0008, i, f"média {vals.mean():.4f} · amplitude {vals.max() - vals.min():.4f}",
            va="center", fontsize=8.8, color="#52514e",
        )
    ax.axvline(best_cnn, color="#eb6834", linestyle="--", linewidth=1.2, zorder=1)
    ax.axvline(worst_mlp, color=GROUP_COLORS[GROUP_DEEP], linestyle="--", linewidth=1.2, zorder=1)
    ax.text(best_cnn - 0.0004, -0.75, f"melhor CNN {best_cnn:.4f}", ha="right", va="center", fontsize=8.5, color="#52514e")
    ax.text(worst_mlp + 0.0004, -0.75, f"pior MLP {worst_mlp:.4f}", ha="left", va="center", fontsize=8.5, color="#52514e")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{names[m]} — {row_labels[v]}" for m, v in rows], fontsize=9.5)
    ax.set_ylim(len(rows) - 0.5, -1.2)
    lo = order_df["test_auc"].min() - 0.002
    hi = order_df["test_auc"].max() + 0.0125
    ax.set_xlim(lo, hi)
    ax.set_xlabel("ROC-AUC no teste hold-out (n = 545)")
    ax.set_title("CNN 1D vs. MLP em 10 treinos cada: embaralhar as colunas não muda a CNN", fontsize=11.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def summarize_cv(cv_df: pd.DataFrame) -> pd.DataFrame:
    return cv_df.groupby("model").agg(
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        acc_mean=("accuracy", "mean"),
    )


def make_figures(stages: dict, cv_df: pd.DataFrame, order_df: pd.DataFrame | None) -> None:
    cv_summary = summarize_cv(cv_df)
    full = stages[FULL_STAGE]
    plot_comparison(full, cv_df, cv_summary, FIGURES_DIR / "06_comparacao_todos_modelos.png")
    plot_metrics_and_stages(full, stages, cv_summary, FIGURES_DIR / "07_metricas_e_deteccao_precoce_todos_modelos.png")
    if order_df is not None:
        plot_column_order(order_df, FIGURES_DIR / "08_cnn_sensibilidade_ordem_colunas.png")


def _fmt_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def main() -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="1 seed, 3 folds and no column-order check (smoke test)")
    parser.add_argument("--plots-only", action="store_true", help="redraw figures 06-08 from the saved JSON (no training)")
    args = parser.parse_args()

    if args.plots_only:
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        order_rows = saved.get("column_order_check")
        make_figures(saved["stages"], pd.DataFrame(saved["cv_folds"]), pd.DataFrame(order_rows) if order_rows else None)
        print(f"Figuras 06–08 redesenhadas a partir de {RESULTS_PATH.name}")
        return saved

    seeds = (SEED,) if args.quick else SELECTION_SEEDS
    n_splits, n_repeats = (3, 1) if args.quick else (5, 2)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    df = pd.read_csv(PROCESSED_DIR / "student_dropout_binary.csv")
    y = df["target_dropout"].values
    idx_all = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=VAL_SIZE + TEST_SIZE, stratify=y, random_state=SEED)
    idx_va, idx_te = train_test_split(
        idx_tmp, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE), stratify=y[idx_tmp], random_state=SEED
    )
    y_te = y[idx_te]

    stage_defs = {
        "Na matrícula (dia 1)": STAGE_ENROLLMENT_COLS,
        "Após 1º semestre": STAGE_SEM1_COLS,
        "Após 2º semestre (completo)": STAGE_FULL_COLS,
    }
    stages: dict[str, dict] = {}
    for name, cols in stage_defs.items():
        print(f"\n[Estágio] {name} ({len(cols)} colunas)")
        stages[name] = run_stage(cols, df, y, idx_tr, idx_va, idx_te, seeds, keep_arrays=(cols is STAGE_FULL_COLS))
    full = stages[FULL_STAGE]
    chosen = {k: v["params"] for k, v in full["models"].items()}

    print(f"\n[Validação cruzada] {n_splits} folds x {n_repeats} repetições em treino+validação")
    idx_dev = np.concatenate([idx_tr, idx_va])
    cv_df = cross_validate(chosen, STAGE_FULL_COLS, df, y, idx_dev, n_splits, n_repeats)
    cv_summary = summarize_cv(cv_df)
    best_key = _model_order(cv_summary)[-1]

    pivot = cv_df.pivot(index="fold", columns="model", values="auc")
    n_train, n_test = int(cv_df["n_train"].iloc[0]), int(cv_df["n_test"].iloc[0])
    stats_rows = {}
    for spec in SPECS:
        if spec.key == best_key:
            continue
        diffs = (pivot[best_key] - pivot[spec.key]).values
        t, p = corrected_paired_ttest(diffs, n_train, n_test)
        stats_rows[spec.key] = {
            "cv_mean_delta_auc": round(float(diffs.mean()), 4),
            "cv_wins_of_best": int((diffs > 0).sum()),
            "cv_folds": int(len(diffs)),
            "cv_corrected_t": round(t, 3) if np.isfinite(t) else None,
            "cv_corrected_p": round(p, 4),
            "test_paired_bootstrap": paired_bootstrap_delta_auc(
                y_te, full["models"][best_key]["test_scores"], full["models"][spec.key]["test_scores"]
            ),
        }

    km_diag = kmeans_diagnostics(full["arrays"][0], full["arrays"][3])

    order_df = None
    if not args.quick:
        print("\n[Checagem CNN] sementes vs. ordem das colunas")
        order_df = column_order_check(chosen, full["arrays"], n_variants=5)

    make_figures(stages, cv_df, order_df)

    # --- JSON export (without raw score arrays) ---
    def clean_stage(st: dict) -> dict:
        return {
            "raw_cols": st["raw_cols"],
            "encoded_dim": st["encoded_dim"],
            "models": {k: {kk: vv for kk, vv in m.items() if kk != "test_scores"} for k, m in st["models"].items()},
        }

    results = {
        "protocol": {
            "task": "Evasão (1) vs. Formado (0) — 3.630 estudantes com desfecho final conhecido",
            "split": {"train": int(len(idx_tr)), "val": int(len(idx_va)), "test": int(len(idx_te))},
            "selection": "ROC-AUC na validação (redes neurais: média de %d sementes)" % len(seeds),
            "threshold": "máximo F1 na validação (busca nos quantis 5%–95% dos escores)",
            "cv": f"RepeatedStratifiedKFold({n_splits} folds x {n_repeats}) em treino+validação",
            "dummy_majority_test": {"accuracy": round(float((y_te == 0).mean()), 4), "f1": 0.0, "roc_auc": 0.5},
        },
        "best_model_by_cv_auc": best_key,
        "stages": {name: clean_stage(st) for name, st in stages.items()},
        "cv_summary": cv_summary.round(4).reset_index().to_dict(orient="records"),
        "cv_folds": cv_df.round(6).to_dict(orient="records"),
        "significance_vs_best": stats_rows,
        "kmeans_diagnostics": km_diag,
        "column_order_check": None if order_df is None else order_df.round(4).to_dict(orient="records"),
        "runtime_minutes": round((time.perf_counter() - t_start) / 60, 1),
    }
    out_path = RESULTS_PATH
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # --- Console tables (Markdown, ready for the report) ---
    order = _model_order(cv_summary)[::-1]
    print("\n" + "=" * 100)
    print(f"MELHOR MODELO NA VALIDAÇÃO CRUZADA: {SPEC_BY_KEY[best_key].label}")
    print("=" * 100)
    print("\n| # | Modelo | Hiperparâmetros (validação) | Complexidade | Val AUC | CV AUC (média ± dp) | CV F1 | Teste Acc | Teste Prec | Teste Rec | Teste F1 | Teste AUC [IC 95%] | Teste PR-AUC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rank, k in enumerate(order, 1):
        m = full["models"][k]
        t = m["test"]
        cs = cv_summary.loc[k]
        print(
            f"| {rank} | {m['label']} | {_fmt_params(m['params'])} | {m['complexity']} | {m['val_auc']:.4f} | "
            f"{cs['auc_mean']:.4f} ± {cs['auc_std']:.4f} | {cs['f1_mean']:.4f} | {t['accuracy']:.4f} | {t['precision']:.4f} | "
            f"{t['recall']:.4f} | {t['f1']:.4f} | {t['roc_auc']:.4f} [{t['auc_ci95'][0]:.4f}; {t['auc_ci95'][1]:.4f}] | {t['pr_auc']:.4f} |"
        )
    print(f"| — | Dummy (classe majoritária) | — | — | — | — | — | {results['protocol']['dummy_majority_test']['accuracy']:.4f} | 0 | 0 | 0 | 0.5000 | — |")

    print(f"\n| Modelo | ΔAUC CV ({SPEC_BY_KEY[best_key].label} − modelo) | Vitórias do melhor | p (t corrigido) | ΔAUC teste [IC 95%] | p (bootstrap) |")
    print("|---|---|---|---|---|---|")
    for k in order:
        if k == best_key:
            continue
        s = stats_rows[k]
        b = s["test_paired_bootstrap"]
        print(
            f"| {SPEC_BY_KEY[k].label} | {s['cv_mean_delta_auc']:+.4f} | {s['cv_wins_of_best']}/{s['cv_folds']} | {s['cv_corrected_p']:.4f} | "
            f"{b['delta_auc']:+.4f} [{b['ci95'][0]:+.4f}; {b['ci95'][1]:+.4f}] | {b['p_value']:.4f} |"
        )

    print("\n| Modelo | " + " | ".join(stage_defs.keys()) + " |")
    print("|---|" + "---|" * len(stage_defs))
    for k in order:
        vals = " | ".join(f"{stages[s]['models'][k]['test']['roc_auc']:.4f}" for s in stage_defs)
        print(f"| {SPEC_BY_KEY[k].label} | {vals} |")

    print(f"\nK-Means k=2: {km_diag}")
    if order_df is not None:
        print("\nChecagem CNN/MLP (AUC no teste):")
        print(order_df.groupby(["model", "variant"])["test_auc"].agg(["mean", "std", "min", "max"]).round(4).to_string())
    print(f"\nSalvos: {out_path.name} + figuras 06–08 em {FIGURES_DIR} | tempo total {results['runtime_minutes']} min")
    return results


if __name__ == "__main__":
    main()
