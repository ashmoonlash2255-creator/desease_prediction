"""Verification: pure-NumPy Bernoulli Naive Bayes on the generated dataset.
Confirms the dataset is learnable and estimates expected accuracy."""
import numpy as np
import pandas as pd

df = pd.read_csv("dataset/disease_dataset.csv")
X = df.drop(columns=["disease"]).values.astype(float)
classes, y = np.unique(df["disease"], return_inverse=True)

# Stratified-ish split via shuffle (dataset is already shuffled & balanced)
rng = np.random.default_rng(42)
idx = rng.permutation(len(X))
split = int(0.8 * len(X))
tr, te = idx[:split], idx[split:]
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

n_classes = len(classes)
n_feat = X.shape[1]
alpha = 1.0  # Laplace smoothing

log_prior = np.zeros(n_classes)
log_p = np.zeros((n_classes, n_feat))    # log P(feature=1 | class)
log_np = np.zeros((n_classes, n_feat))   # log P(feature=0 | class)
for c in range(n_classes):
    Xc = Xtr[ytr == c]
    log_prior[c] = np.log(len(Xc) / len(Xtr))
    p = (Xc.sum(axis=0) + alpha) / (len(Xc) + 2 * alpha)
    log_p[c] = np.log(p)
    log_np[c] = np.log(1 - p)

scores = log_prior + Xte @ log_p.T + (1 - Xte) @ log_np.T
pred = scores.argmax(axis=1)
acc = (pred == yte).mean()
print(f"Verification (NumPy Bernoulli Naive Bayes)")
print(f"  Train samples: {len(Xtr)}, Test samples: {len(Xte)}")
print(f"  Test accuracy: {acc:.4f}")

# Sanity-check a manual prediction: dengue-like symptoms
sym_cols = list(df.drop(columns=["disease"]).columns)
test_syms = ["high_fever", "headache", "pain_behind_eyes", "joint_pain", "skin_rash", "muscle_pain"]
x = np.array([[1.0 if s in test_syms else 0.0 for s in sym_cols]])
s = log_prior + x @ log_p.T + (1 - x) @ log_np.T
top3 = np.argsort(s[0])[::-1][:3]
print("  Sample input (dengue-like symptoms) top-3:", [classes[i] for i in top3])
