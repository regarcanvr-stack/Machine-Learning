"""
CNN 1D (NumPy) untuk klasifikasi headline berita:
No Crime (0) vs Crime (1), menggunakan dataset Kaggle.
"""
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix as sk_cm
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "hasil")
os.makedirs(OUT, exist_ok=True)

data_args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
default_candidates = [
    os.path.join(BASE, "CrimeVsNoCrimeArticles.csv"),
    os.path.join(BASE, "Downloads", "CrimeVsNoCrimeArticles (1).csv"),
    os.path.join(BASE, "Downloads", "CrimeVsNoCrimeArticles (2).csv"),
]
CSV = data_args[0] if data_args else next(
    (path for path in default_candidates if os.path.isfile(path)),
    default_candidates[0],
)

SEED = 42
MAXLEN, EMB, NF, KS = 20, 64, 64, (2, 3, 4)
BATCH, EPOCHS, LR, PATIENCE = 64, 30, 2e-3, 4
CLASSES = ["No Crime (0)", "Crime (1)"]
K = len(CLASSES)
rng = np.random.default_rng(SEED)


# ---------- 1. Data ----------
if not os.path.isfile(CSV):
    sys.exit(
        f"[ERROR] File CSV tidak ditemukan: {CSV}\n"
        "Unduh CrimeVsNoCrimeArticles.csv dari Kaggle dan letakkan di folder "
        "yang sama dengan script, atau berikan path CSV saat menjalankan."
    )

try:
    df = pd.read_csv(CSV)
except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
    sys.exit(
        f"[ERROR] CSV tidak dapat dibaca: {CSV}\n"
        "Gunakan CSV Kaggle yang kolomnya 'title' dan 'is_crime_report'.\n"
        f"Detail: {exc}"
    )

required = {"title", "is_crime_report"}
if not required.issubset(df.columns):
    sys.exit(
        f"[ERROR] Kolom CSV tidak sesuai. Wajib ada {sorted(required)}; "
        f"yang ditemukan: {list(df.columns)}"
    )

df = df.dropna(subset=["title", "is_crime_report"]).copy()
df["title"] = df["title"].astype(str)
labels = pd.to_numeric(df["is_crime_report"], errors="coerce")
valid = labels.isin([0, 1])
df = df.loc[valid].reset_index(drop=True)
y = labels.loc[valid].astype(int).to_numpy()
if len(df) == 0 or set(np.unique(y)) != {0, 1}:
    sys.exit("[ERROR] Kolom 'is_crime_report' harus berisi label 0 dan 1.")

texts = df["title"].tolist()
idx = np.arange(len(df))
i_tr, i_tmp = train_test_split(
    idx, test_size=0.30, stratify=y, random_state=SEED
)
i_va, i_te = train_test_split(
    i_tmp, test_size=0.50, stratify=y[i_tmp], random_state=SEED
)

tokenize = lambda text: re.findall(r"[a-z0-9']+", text.lower())
tokenized = [tokenize(text) for text in texts]
word_counts = Counter(word for i in i_tr for word in tokenized[i])
vocab = {}
for word, count in word_counts.most_common():
    if count >= 2:
        vocab[word] = len(vocab) + 2  # 0=padding, 1=unknown
V = len(vocab) + 2


def encode(words):
    ids = [vocab.get(word, 1) for word in words[:MAXLEN]]
    ids.extend([0] * (MAXLEN - len(ids)))
    # Keep at least one valid window for the widest convolution.
    for pos in range(min(len(words), MAXLEN), min(KS[-1], MAXLEN)):
        ids[pos] = 1
    return ids


X = np.asarray([encode(words) for words in tokenized], dtype=np.int64)
lengths = np.maximum((X != 0).sum(axis=1), KS[-1])
Xtr, ytr = X[i_tr], y[i_tr]
Xva, yva = X[i_va], y[i_va]
Xte, yte = X[i_te], y[i_te]
length_tr, length_va, length_te = lengths[i_tr], lengths[i_va], lengths[i_te]
print(
    f"Sampel={len(df)} | fitur=teks headline | per kelas: "
    + ", ".join(
        f"{name}={int((y == i).sum())}" for i, name in enumerate(CLASSES)
    )
)
print(f"train={len(i_tr)} val={len(i_va)} test={len(i_te)} | vocab={V}")


# ---------- 2. Layer CNN 1D ----------
def windows(Xe, k):
    batch_size, seq_len, emb = Xe.shape
    steps = seq_len - k + 1
    return np.stack(
        [Xe[:, start : start + steps, :] for start in range(k)], axis=2
    ).reshape(batch_size, steps, k * emb)


def init():
    params = {"E": rng.normal(0, 0.1, (V, EMB))}
    params["E"][0] = 0
    for k in KS:
        params[f"W{k}"] = rng.normal(0, np.sqrt(2 / (k * EMB)), (k * EMB, NF))
        params[f"b{k}"] = np.zeros(NF)
    params["Wd"] = rng.normal(0, np.sqrt(1 / (NF * len(KS))), (NF * len(KS), 1))
    params["bd"] = np.zeros(1)
    return params


def forward(params, ids, seq_lengths, drop=0.0, train=False):
    embedded = params["E"][ids]
    cache = {"ids": ids, "embedded_shape": embedded.shape, "features": []}
    pooled = []

    for k in KS:
        win = windows(embedded, k)
        pre = win @ params[f"W{k}"] + params[f"b{k}"]
        act = np.maximum(pre, 0)
        valid_steps = np.arange(pre.shape[1])[None, :] < (
            seq_lengths[:, None] - k + 1
        )
        masked_act = np.where(valid_steps[:, :, None], act, -np.inf)
        argmax = masked_act.argmax(axis=1)
        pooled.append(masked_act.max(axis=1))
        cache["features"].append((k, win, pre, argmax))

    hidden = np.concatenate(pooled, axis=1)
    mask = (
        (rng.random(hidden.shape) > drop) / (1 - drop)
        if train and drop > 0
        else np.ones_like(hidden)
    )
    hidden_drop = hidden * mask
    logits = (hidden_drop @ params["Wd"] + params["bd"]).ravel()
    probabilities = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
    cache.update(hidden_drop=hidden_drop, mask=mask)
    return probabilities, cache


def backward(params, cache, probabilities, labels):
    batch_size = len(labels)
    grads = {}
    dlogits = ((probabilities - labels) / batch_size)[:, None]
    grads["Wd"] = cache["hidden_drop"].T @ dlogits
    grads["bd"] = dlogits.sum(axis=0)
    dhidden = (dlogits @ params["Wd"].T) * cache["mask"]
    dembedded = np.zeros(cache["embedded_shape"])

    for index, (k, win, pre, argmax) in enumerate(cache["features"]):
        pooled_grad = dhidden[:, index * NF : (index + 1) * NF]
        steps = pre.shape[1]
        dpre = np.zeros_like(pre)
        batch_idx, feature_idx = np.meshgrid(
            np.arange(batch_size), np.arange(NF), indexing="ij"
        )
        chosen = pre[batch_idx, argmax, feature_idx]
        dpre[batch_idx, argmax, feature_idx] = pooled_grad * (chosen > 0)
        grads[f"W{k}"] = win.reshape(-1, k * EMB).T @ dpre.reshape(-1, NF)
        grads[f"b{k}"] = dpre.sum(axis=(0, 1))
        dwin = (dpre @ params[f"W{k}"].T).reshape(batch_size, steps, k, EMB)
        for offset in range(k):
            dembedded[:, offset : offset + steps, :] += dwin[:, :, offset, :]

    d_embedding = np.zeros_like(params["E"])
    np.add.at(d_embedding, cache["ids"], dembedded)
    d_embedding[0] = 0
    grads["E"] = d_embedding
    return grads


def loss_fn(probabilities, labels):
    eps = 1e-9
    return -np.mean(
        labels * np.log(probabilities + eps)
        + (1 - labels) * np.log(1 - probabilities + eps)
    )


if "--check" in sys.argv:
    params = init()
    ids, batch_y, batch_len = Xtr[:8], ytr[:8], length_tr[:8]
    probs, cache = forward(params, ids, batch_len)
    grads = backward(params, cache, probs, batch_y)
    for name in ("Wd", "W3"):
        flat, analytic = params[name].ravel(), grads[name].ravel()
        for pos in rng.choice(len(flat), 3, replace=False):
            original = flat[pos]
            flat[pos] = original + 1e-5
            loss_plus = loss_fn(forward(params, ids, batch_len)[0], batch_y)
            flat[pos] = original - 1e-5
            loss_minus = loss_fn(forward(params, ids, batch_len)[0], batch_y)
            flat[pos] = original
            numeric = (loss_plus - loss_minus) / 2e-5
            print(f"{name}[{pos}] analitik={analytic[pos]:+.3e} numerik={numeric:+.3e}")
    sys.exit()


# ---------- 3. Training ----------
def train(drop, tag):
    params = init()
    first_moment = {key: np.zeros_like(value) for key, value in params.items()}
    second_moment = {key: np.zeros_like(value) for key, value in params.items()}
    step = 0
    best_loss, best_params, best_epoch = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(Xtr))
        for start in range(0, len(order), BATCH):
            batch_idx = order[start : start + BATCH]
            probs, cache = forward(
                params, Xtr[batch_idx], length_tr[batch_idx], drop, train=True
            )
            grads = backward(params, cache, probs, ytr[batch_idx])
            step += 1
            for key in params:
                first_moment[key] = 0.9 * first_moment[key] + 0.1 * grads[key]
                second_moment[key] = (
                    0.999 * second_moment[key] + 0.001 * grads[key] ** 2
                )
                corrected_m = first_moment[key] / (1 - 0.9**step)
                corrected_v = second_moment[key] / (1 - 0.999**step)
                params[key] -= LR * corrected_m / (np.sqrt(corrected_v) + 1e-8)
            params["E"][0] = 0

        train_probs, _ = forward(params, Xtr, length_tr)
        val_probs, _ = forward(params, Xva, length_va)
        train_loss = loss_fn(train_probs, ytr)
        val_loss = loss_fn(val_probs, yva)
        train_acc = ((train_probs >= 0.5) == ytr).mean()
        val_acc = ((val_probs >= 0.5) == yva).mean()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"[{tag}] epoch {epoch:2d} | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} | train_acc={train_acc:.4f} "
            f"val_acc={val_acc:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_params = {key: value.copy() for key, value in params.items()}
            best_epoch = epoch
        elif epoch - best_epoch >= PATIENCE:
            break

    print(
        f"[{tag}] berhenti di epoch {epoch}, bobot terbaik epoch {best_epoch} "
        f"| val_loss={best_loss:.4f}"
    )
    return best_params, history


params_base, hist_base = train(0.0, "Baseline (tanpa dropout)")
params_drop, hist_drop = train(0.5, "CNN + Dropout 0.5")


# ---------- 4. Evaluasi ----------
def predict(params):
    probabilities, _ = forward(params, Xte, length_te)
    return probabilities, (probabilities >= 0.5).astype(int)


def report_metrics(cm, name):
    total = cm.sum()
    precisions, recalls, f1s, supports = [], [], [], []
    print(f"\n===== {name} =====")
    print(f"Confusion Matrix (baris=aktual, kolom=prediksi):\n{cm}")
    print(
        f"\n{'Kelas':<15}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>6}"
        f"{'Prec':>8}{'Rec':>8}{'F1':>8}{'Support':>9}"
    )
    for class_id, class_name in enumerate(CLASSES):
        tp = cm[class_id, class_id]
        fp = cm[:, class_id].sum() - tp
        fn = cm[class_id, :].sum() - tp
        tn = total - tp - fp - fn
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0
        )
        support = cm[class_id, :].sum()
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
        print(
            f"{class_name:<15}{tp:>5}{fp:>5}{fn:>5}{tn:>6}"
            f"{precision:>8.4f}{recall:>8.4f}{f1:>8.4f}{support:>9}"
        )
    accuracy = np.trace(cm) / total
    print(f"\nAccuracy = {np.trace(cm)}/{total} = {accuracy:.4f}")
    print(
        f"Macro P/R/F1 = {np.mean(precisions):.4f} / "
        f"{np.mean(recalls):.4f} / {np.mean(f1s):.4f}"
    )
    print(
        f"Weighted P/R/F1 = {np.average(precisions, weights=supports):.4f} / "
        f"{np.average(recalls, weights=supports):.4f} / "
        f"{np.average(f1s, weights=supports):.4f}"
    )
    return accuracy, np.mean(f1s)


prob_base, pred_base = predict(params_base)
prob_drop, pred_drop = predict(params_drop)
cm_base = sk_cm(yte, pred_base, labels=range(K))
cm_drop = sk_cm(yte, pred_drop, labels=range(K))
acc_base, f1_base = report_metrics(cm_base, "Baseline (tanpa dropout)")
acc_drop, f1_drop = report_metrics(cm_drop, "CNN + Dropout 0.5")

print("\n--- Verifikasi scikit-learn (CNN + dropout) ---")
print("CM sama dengan manual:", np.array_equal(sk_cm(yte, pred_drop, labels=range(K)), cm_drop))
print(classification_report(yte, pred_drop, target_names=CLASSES, digits=4, zero_division=0))

vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)
Xtr_tfidf = vectorizer.fit_transform([texts[i] for i in i_tr])
Xte_tfidf = vectorizer.transform([texts[i] for i in i_te])
logistic = LogisticRegression(max_iter=2000).fit(Xtr_tfidf, ytr)
majority_acc = np.bincount(yte).max() / len(yte)
print(
    f"Referensi: Logistic Regression acc={logistic.score(Xte_tfidf, yte):.4f} | "
    f"tebak kelas mayoritas acc={majority_acc:.4f}"
)
print(
    f"\nRingkasan: akurasi baseline={acc_base:.4f} vs dropout={acc_drop:.4f} | "
    f"macro-F1 baseline={f1_base:.4f} vs dropout={f1_drop:.4f}"
)


# ---------- 5. Plot ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax[0, 0].plot(hist_base["val_loss"], label="val baseline")
ax[0, 0].plot(hist_drop["val_loss"], label="val dropout")
ax[0, 0].plot(hist_base["train_loss"], "--", label="train baseline")
ax[0, 0].plot(hist_drop["train_loss"], "--", label="train dropout")
ax[0, 0].set_title("Loss")
ax[0, 0].legend(fontsize=8)

ax[0, 1].plot(hist_base["val_acc"], label="val baseline")
ax[0, 1].plot(hist_drop["val_acc"], label="val dropout")
ax[0, 1].set_title("Validation Accuracy")
ax[0, 1].legend()

for axis, cm, title in (
    (ax[1, 0], cm_base, "Confusion Matrix - Baseline"),
    (ax[1, 1], cm_drop, "Confusion Matrix - Dropout"),
):
    axis.imshow(cm, cmap="Blues")
    axis.set_title(title)
    axis.set_xticks(range(K), CLASSES, rotation=20)
    axis.set_yticks(range(K), CLASSES)
    axis.set_xlabel("Prediksi")
    axis.set_ylabel("Aktual")
    for row in range(K):
        for col in range(K):
            axis.text(
                col,
                row,
                cm[row, col],
                ha="center",
                va="center",
                color="white" if cm[row, col] > cm.max() / 2 else "black",
            )

plt.tight_layout()
plot_path = os.path.join(OUT, "hasil_cnn_crime.png")
plt.savefig(plot_path, dpi=120)
print(f"\nGambar tersimpan di: {plot_path}")
