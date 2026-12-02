import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.config import FIGURES, LABEL_NAMES_RU, LABELS, ROOT, SEED
from src.evaluate import METRICS, load_predictions, load_split
from src.full_metrics import test_probs
from src.models.linear import features

STOPWORDS = ROOT / "resources" / "stopwords_ru.txt"
BINS = [0, 2, 5, 10, 20, 40, 10_000]
BIN_NAMES = ["1-2", "3-5", "6-10", "11-20", "21-40", "40+"]
LENGTH_MODELS = ["tfidf_logreg", "bigru_navec", "rubert_base"]


def by_length(test, y):
    words = test["text"].str.split().str.len()
    bins = pd.cut(words, BINS, labels=BIN_NAMES)
    rows = {}
    for name in LENGTH_MODELS:
        wrong = pd.Series(test_probs(name).argmax(1) != y)
        rows[name] = (wrong.groupby(bins.values, observed=False).mean() * 100).round(2)
    table = pd.DataFrame(rows)
    table["messages"] = bins.value_counts().reindex(BIN_NAMES).values
    table["share_not_neutral"] = (pd.Series(y > 0).groupby(bins.values, observed=False).mean() * 100).round(2).values
    lost = {}
    for name in ("rubert_base",):
        long = words > 100
        lost[name] = {"messages_over_100_words": int(long.sum()),
                      "error_rate_over_100_words": round(float((test_probs(name).argmax(1) != y)[long.values].mean() * 100), 2)}
    return table, lost


def scores(y, pred):
    return {
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        **{f"f1_{l}": round(float(f), 4) for l, f in zip(LABELS, f1_score(y, pred, average=None))},
        **{f"recall_{l}": round(float(r), 4) for l, r in zip(LABELS, recall_score(y, pred, average=None))},
    }


def stopwords_experiment(train, test):
    stop = STOPWORDS.read_text(encoding="utf-8").split()
    out = {}
    for title, stop_words in (("keep", None), ("remove", stop)):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000, sublinear_tf=True, stop_words=stop_words)
        clf = LogisticRegression(C=2, class_weight="balanced", max_iter=3000, random_state=SEED)
        clf.fit(vec.fit_transform(train["text"]), train["label_id"])
        out[title] = scores(test["label_id"], clf.predict(vec.transform(test["text"])))
        print("стоп-слова", title, out[title], flush=True)
    out["stopwords_count"] = len(stop)
    out["pronouns_in_list"] = sorted(set(stop) & {"ты", "тебя", "тебе", "вы", "вас", "вам", "я", "мы"})
    return out


def class_weight_experiment(train, test):
    tfidf = features()
    x_train = tfidf.fit_transform(train["text"])
    x_test = tfidf.transform(test["text"])
    out = {}
    for title, cw in (("none", None), ("balanced", "balanced")):
        start = time.time()
        clf = LogisticRegression(C=2, class_weight=cw, max_iter=3000, random_state=SEED).fit(x_train, train["label_id"])
        out[title] = scores(test["label_id"], clf.predict(x_test))
        print("class_weight", title, out[title], f"{time.time() - start:.0f} с", flush=True)
    return out


def plot_length(table):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in LENGTH_MODELS:
        ax.plot(BIN_NAMES, table[name], "o-", label=name)
    ax2 = ax.twinx()
    ax2.bar(BIN_NAMES, table["share_not_neutral"], alpha=0.15, color="grey")
    ax2.set_ylabel("доля оскорбительных и токсичных, %")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set(xlabel="длина сообщения, слов", ylabel="доля ошибок, %", title="Ошибки в зависимости от длины текста (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "errors_by_length.png", dpi=120)
    plt.close(fig)


def main():
    train, test = load_split("train"), load_split("test")
    y = test["label_id"].to_numpy()
    table, lost = by_length(test, y)
    print(table.to_string())
    plot_length(table)
    result = {
        "by_length": table.reset_index(names="words").to_dict(orient="records"),
        "long_messages": lost,
        "stopwords": stopwords_experiment(train, test),
        "class_weight": class_weight_experiment(train, test),
    }
    (METRICS / "error_factors.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
