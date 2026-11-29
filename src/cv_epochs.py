"""5-fold CV of the selected MLP (1 hidden layer, 64 units) trained up to 400 epochs: does training longer help?

For each (fold, seed) the network is trained ONCE for 400 epochs and evaluated after every epoch. From that
single trajectory three strategies are read, with no extra training:
(a) the pipeline's early stopping (max 120 epochs, patience 18, best Validation epoch restored);
(b) a longer early stopping (max 400 epochs, patience 60);
(c) fixed budgets WITHOUT early stopping (60, 120, 200 and 400 epochs, last weights).
Evaluation consumes no random numbers, so the trajectory up to any epoch is exactly the one a shorter run
would follow and the simulated early stopping equals the real one.

Folds = the first repetition of compare_models' 5x2 CV (5 stratified folds over Train+Validation, each with
an inner Validation split for early stopping). The hold-out Test set is never touched.
In a terminal, a live progress line shows every epoch.
"""

from __future__ import annotations

import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, SEED, STAGE_FULL_COLS, TEST_SIZE, VAL_SIZE
from src.train_and_evaluate import StudentDropoutMLP, build_preprocessor, set_seed

HIDDEN = (64,)
MAX_EPOCHS = 400
SEEDS = (42, 102, 202)
FIXED_BUDGETS = (60, 120, 200, 400)
STRATEGIES = {  # name -> (patience, max epochs); "atual" = train_and_evaluate.train_binary_mlp defaults
    "es_atual": (18, 120),
    "es_longa": (60, 400),
}
BAR_WIDTH = 12
LIVE = sys.stdout.isatty()
BLUE, ORANGE, INK_2 = "#2a78d6", "#eb6834", "#52514e"


def fmt_time(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m}m{s:02d}s"


def long_run(X_tr, y_tr, X_va, y_va, X_fo, y_fo, seed: int) -> dict:
    """Same recipe as train_binary_mlp (AdamW + weighted BCE), logging every epoch up to MAX_EPOCHS."""
    set_seed(seed)
    model = StudentDropoutMLP(X_tr.shape[1], hidden_layers=HIDDEN, dropout=0.30)
    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=64,
        shuffle=True,
    )
    Xv, Xf = torch.tensor(X_va, dtype=torch.float32), torch.tensor(X_fo, dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)
    h = {"train_loss": [], "val_loss": [], "val_auc": [], "fold_auc": []}
    best_val, best_ep = -1.0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(xb)
        model.eval()
        with torch.no_grad():
            logits_va = model(Xv)
            h["val_loss"].append(float(crit(logits_va, yv).item()))
            h["val_auc"].append(float(roc_auc_score(y_va, torch.sigmoid(logits_va).numpy())))
            h["fold_auc"].append(float(roc_auc_score(y_fo, torch.sigmoid(model(Xf)).numpy())))
        h["train_loss"].append(total / len(X_tr))
        if h["val_auc"][-1] > best_val + 1e-4:
            best_val, best_ep = h["val_auc"][-1], ep
        if LIVE:
            filled = int(BAR_WIDTH * ep / MAX_EPOCHS)
            bar = "█" * filled + "░" * (BAR_WIDTH - filled)
            print(
                f"\r  época {ep:3d}/{MAX_EPOCHS} {bar} perda {h['train_loss'][-1]:.3f} | val {h['val_auc'][-1]:.4f}"
                f" | fold {h['fold_auc'][-1]:.4f} | melhor: {best_ep:3d}",
                end="",
                flush=True,
            )
    if LIVE:
        print()
    return h


def early_stop(val_auc: list[float], patience: int, max_epochs: int) -> tuple[int, int]:
    """Replay the early-stopping rule of train_binary_mlp: returns (best epoch, epoch where training stops)."""
    best, best_ep, bad = -1.0, 0, 0
    for ep in range(1, max_epochs + 1):
        if val_auc[ep - 1] > best + 1e-4:
            best, best_ep, bad = val_auc[ep - 1], ep, 0
        else:
            bad += 1
            if bad >= patience:
                return best_ep, ep
    return best_ep, max_epochs


def plot_curves(curves: list[dict], mean_best_epoch: float, out_path) -> None:
    fa = np.array([c["fold_auc"] for c in curves])
    va = np.array([c["val_auc"] for c in curves])
    tl = np.array([c["train_loss"] for c in curves])
    vl = np.array([c["val_loss"] for c in curves])
    ep = np.arange(1, MAX_EPOCHS + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    ax = axes[0]
    for arr, color, label in (
        (fa, BLUE, "Fold da VC (alunos nunca usados no treino)"),
        (va, ORANGE, "Validação interna (decide a parada)"),
    ):
        m, s = arr.mean(0), arr.std(0)
        ax.plot(ep, m, color=color, linewidth=2, label=label)
        ax.fill_between(ep, m - s, m + s, color=color, alpha=0.15, linewidth=0)
    ax.axvline(mean_best_epoch, color=INK_2, linestyle="--", linewidth=1.2)
    ax.text(
        mean_best_epoch + 5, fa.mean(0).min() + 0.002,
        f"parada antecipada\n(melhor época média: {mean_best_epoch:.0f})", fontsize=9, color=INK_2,
    )
    ax.set_xlabel("Época")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("AUC por época (média ± dp)")
    ax.legend(loc="lower right", fontsize=9)

    ax = axes[1]
    ax.plot(ep, tl.mean(0), color=BLUE, linewidth=2, label="Perda no treino")
    ax.plot(ep, vl.mean(0), color=ORANGE, linewidth=2, label="Perda na validação interna")
    ax.axvline(mean_best_epoch, color=INK_2, linestyle="--", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Época")
    ax.set_ylabel("BCE ponderada (escala log)")
    ax.set_title("Depois da parada, o treino melhora e a validação piora")
    ax.legend(loc="lower left", fontsize=9)

    fig.suptitle(
        f"MLP (64) — validação cruzada de 5 folds × {len(SEEDS)} sementes ({len(curves)} treinos de {MAX_EPOCHS} épocas)",
        fontweight="bold", fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> dict:
    t0 = time.perf_counter()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "student_dropout_binary.csv")
    y = df["target_dropout"].values
    idx_tr, idx_tmp = train_test_split(np.arange(len(df)), test_size=VAL_SIZE + TEST_SIZE, stratify=y, random_state=SEED)
    idx_va, _ = train_test_split(
        idx_tmp, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE), stratify=y[idx_tmp], random_state=SEED
    )
    idx_dev = np.concatenate([idx_tr, idx_va])  # the hold-out Test set stays untouched
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(idx_dev, y[idx_dev]))[:5]
    n_runs = len(folds) * len(SEEDS)

    print("=" * 78)
    print(f"MLP {HIDDEN} — validação cruzada de 5 folds × {len(SEEDS)} sementes, até {MAX_EPOCHS} épocas por treino")
    print("val  = validação interna (decide a parada antecipada)")
    print("fold = alunos do fold que o modelo nunca viu (é a nota que importa)")
    print("=" * 78, flush=True)

    rows, curves = [], []
    for f, (a, b) in enumerate(folds):
        out_tr, out_fo = idx_dev[a], idx_dev[b]
        in_tr, in_va = train_test_split(
            out_tr, test_size=VAL_SIZE / (1.0 - TEST_SIZE), stratify=y[out_tr], random_state=SEED + f
        )
        prep = build_preprocessor(STAGE_FULL_COLS)
        X_tr = prep.fit_transform(df.iloc[in_tr][STAGE_FULL_COLS])
        X_va = prep.transform(df.iloc[in_va][STAGE_FULL_COLS])
        X_fo = prep.transform(df.iloc[out_fo][STAGE_FULL_COLS])
        for s in SEEDS:
            i = len(rows) + 1
            elapsed = time.perf_counter() - t0
            eta = f" · faltam ~{fmt_time(elapsed / (i - 1) * (n_runs - i + 1))}" if i > 1 else ""
            print(f"\n[treino {i:2d}/{n_runs}] fold {f + 1}/5 · semente {s} · decorrido {fmt_time(elapsed)}{eta}", flush=True)
            h = long_run(X_tr, y[in_tr], X_va, y[in_va], X_fo, y[out_fo], s)
            curves.append(h)
            row: dict = {"fold": f, "seed": s}
            for name, (patience, max_ep) in STRATEGIES.items():
                best_ep, stop_ep = early_stop(h["val_auc"], patience, max_ep)
                row[f"{name}_auc"] = round(h["fold_auc"][best_ep - 1], 6)
                row[f"{name}_best_epoch"] = best_ep
                row[f"{name}_stop_epoch"] = stop_ep
            for n in FIXED_BUDGETS:
                row[f"fixo_{n}_auc"] = round(h["fold_auc"][n - 1], 6)
            row["teto_auc"] = round(float(np.max(h["fold_auc"])), 6)
            row["teto_best_epoch"] = int(np.argmax(h["fold_auc"])) + 1
            row["train_loss_final"] = round(h["train_loss"][-1], 6)
            rows.append(row)
            print(
                f"  → parada atual (paciência 18): época {row['es_atual_best_epoch']} = AUC {row['es_atual_auc']:.4f}"
                f" | paciência 60: época {row['es_longa_best_epoch']} = {row['es_longa_auc']:.4f}"
                f" | {MAX_EPOCHS} épocas sem parar = {row[f'fixo_{MAX_EPOCHS}_auc']:.4f}",
                flush=True,
            )

    res = pd.DataFrame(rows)
    labels = {
        "es_atual_auc": "Parada antecipada atual (máx. 120 épocas, paciência 18)",
        "es_longa_auc": "Mais paciência (máx. 400 épocas, paciência 60)",
        **{f"fixo_{n}_auc": f"Sem parada antecipada: {n} épocas fixas" for n in FIXED_BUDGETS},
        "teto_auc": "Teto teórico (melhor época vista no próprio fold)*",
    }
    summary = {
        col: {"label": lbl, "auc_mean": round(float(res[col].mean()), 4), "auc_std": round(float(res[col].std()), 4)}
        for col, lbl in labels.items()
    }
    comparisons = {
        "es_longa_vs_atual": {
            "mean_delta_auc": round(float((res["es_longa_auc"] - res["es_atual_auc"]).mean()), 4),
            "wins_longa": int((res["es_longa_auc"] > res["es_atual_auc"]).sum()),
            "ties": int((res["es_longa_auc"] == res["es_atual_auc"]).sum()),
            "losses_longa": int((res["es_longa_auc"] < res["es_atual_auc"]).sum()),
        },
        f"fixo_{MAX_EPOCHS}_vs_atual": {
            "mean_delta_auc": round(float((res[f"fixo_{MAX_EPOCHS}_auc"] - res["es_atual_auc"]).mean()), 4),
            "runs_where_atual_wins": int((res["es_atual_auc"] > res[f"fixo_{MAX_EPOCHS}_auc"]).sum()),
        },
        "teto_vs_atual_mean_gap": round(float((res["teto_auc"] - res["es_atual_auc"]).mean()), 4),
        "es_atual_mean_best_epoch": round(float(res["es_atual_best_epoch"].mean()), 1),
        "es_atual_mean_stop_epoch": round(float(res["es_atual_stop_epoch"].mean()), 1),
        "es_atual_max_stop_epoch": int(res["es_atual_stop_epoch"].max()),
        "train_loss_epoch_1_mean": round(float(np.mean([c["train_loss"][0] for c in curves])), 4),
        f"train_loss_epoch_{MAX_EPOCHS}_mean": round(float(res["train_loss_final"].mean()), 4),
        "val_loss_min_mean_curve": round(float(np.array([c["val_loss"] for c in curves]).mean(0).min()), 4),
        f"val_loss_epoch_{MAX_EPOCHS}_mean": round(float(np.mean([c["val_loss"][-1] for c in curves])), 4),
    }
    runtime = round((time.perf_counter() - t0) / 60, 1)
    results = {
        "protocol": {
            "model": f"MLP {list(HIDDEN)} (StudentDropoutMLP, AdamW lr=1e-3, weight_decay=1e-2, batch 64, dropout 0.30)",
            "cv": "5 folds estratificados = 1ª repetição da VC 5x2 de compare_models (treino + validação; teste intocado)",
            "seeds": list(SEEDS),
            "max_epochs": MAX_EPOCHS,
            "note": "* o teto escolhe a época olhando o próprio fold avaliado; não é utilizável na prática",
        },
        "summary": summary,
        "comparisons": comparisons,
        "runs": res.to_dict(orient="records"),
        "runtime_minutes": runtime,
    }
    out_json = REPORTS_DIR / "cv_epochs_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_curves(curves, float(res["es_atual_best_epoch"].mean()), FIGURES_DIR / "09_validacao_cruzada_epocas.png")

    print("\n" + "=" * 78)
    print(f"RESUMO — média ± dp em {n_runs} treinos · tempo total {fmt_time(time.perf_counter() - t0)}")
    print("=" * 78)
    for item in summary.values():
        print(f"  {item['label']:58s} AUC {item['auc_mean']:.4f} ± {item['auc_std']:.4f}")
    print("  * escolhe a época olhando o fold avaliado; não vale na prática")
    print(f"\n{json.dumps(comparisons, indent=1, ensure_ascii=False)}")
    print(f"\nSalvos: {out_json.name} e figures/09_validacao_cruzada_epocas.png")
    return results


if __name__ == "__main__":
    main()
