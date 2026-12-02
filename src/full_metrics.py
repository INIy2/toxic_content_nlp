import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from src.config import FIGURES, LABEL_NAMES_RU, LABELS
from src.ensemble import apply_offsets, doubtful_curve
from src.evaluate import METRICS, load_predictions, load_split

GROUPS = {
    "tfidf_logreg": "классика",
    "tfidf_svm": "классика",
    "tfidf_nb": "классика",
    "textcnn_navec": "нейросеть",
    "bigru_navec": "нейросеть",
    "rubert_tiny2": "трансформер",
    "rubert_base": "трансформер",
    "ensemble": "ансамбль",
}


def ensemble_probs(split):
    stages = json.loads((METRICS / "ensemble.json").read_text(encoding="utf-8"))["stages"]
    offsets = np.array([0.0, stages["offsets"]["insult"], stages["offsets"]["toxic"]])
    blend = sum(w * load_predictions(name)[split] for name, w in stages["weights"].items() if w > 0)
    return apply_offsets(blend, offsets)


def test_probs(name):
    return ensemble_probs("test") if name == "ensemble" else load_predictions(name)["test"]


def scores(y, probs):
    pred = probs.argmax(1)
    onehot = np.eye(len(LABELS))[y]
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "roc_auc": roc_auc_score(onehot, probs, average="macro"),
        "pr_auc": average_precision_score(onehot, probs, average="macro"),
        "roc_auc_per_class": {l: roc_auc_score(onehot[:, i], probs[:, i]) for i, l in enumerate(LABELS)},
        "pr_auc_per_class": {l: average_precision_score(onehot[:, i], probs[:, i]) for i, l in enumerate(LABELS)},
    }


def plot_curves(y, probs, title, path):
    onehot = np.eye(len(LABELS))[y]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, label in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(onehot[:, i], probs[:, i])
        prec, rec, _ = precision_recall_curve(onehot[:, i], probs[:, i])
        axes[0].plot(fpr, tpr, label=f"{LABEL_NAMES_RU[label]} {roc_auc_score(onehot[:, i], probs[:, i]):.3f}")
        axes[1].plot(rec, prec, label=f"{LABEL_NAMES_RU[label]} {average_precision_score(onehot[:, i], probs[:, i]):.3f}")
    axes[0].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-Recall")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "lower left")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def scale(probs, temperature):
    logits = np.log(probs + 1e-12) / temperature
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)


def fit_temperature(probs, y):
    grid = np.round(np.arange(0.5, 10.01, 0.05), 2)
    nll = [-np.log(scale(probs, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def bert_doubtful(name="rubert_base", share=0.05):
    preds = load_predictions(name)
    y_val = load_split("val")["label_id"].to_numpy()
    y_test = load_split("test")["label_id"].to_numpy()
    temperature = fit_temperature(preds["val"], y_val)
    tau = float(np.quantile(scale(preds["val"], temperature).max(1), share))
    test = scale(preds["test"], temperature)
    result = {"temperature": temperature, "target_share_val": share, "threshold": round(tau, 4),
              "test": doubtful_curve(test, y_test, [tau])[0]}
    (METRICS / f"{name}_doubtful.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    print("сомнительно rubert_base:", bert_doubtful())
    y = load_split("test")["label_id"].to_numpy()
    rows, full = [], {}
    for name, group in GROUPS.items():
        probs = test_probs(name)
        s = scores(y, probs)
        full[name] = {k: (round(float(v), 4) if not isinstance(v, dict) else {a: round(float(b), 4) for a, b in v.items()}) for k, v in s.items()}
        rows.append({"модель": name, "группа": group, **{k: round(float(v), 4) for k, v in s.items() if not isinstance(v, dict)}})
        plot_curves(y, probs, name, FIGURES / f"curves_{name}.png")
    (METRICS / "summary_test.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
