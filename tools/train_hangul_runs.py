"""Train the Hangul ink-run classifier (fine_ocr/models/hangul_runs.npz). Windows only (GDI rendering).

Data: random tables rendered with GDI ClearType (tests' renderer) in many fonts / sizes / weights, run through the
app's own table and line detection; each ink run is labelled by its cell's text (Hangul syllables vs Latin).
Fonts in HOLD_OUT are never trained on: they measure how well it generalises to unseen fonts.
usage: python train_hangul.py [--final]   (--final also trains on the held-out fonts and writes the model)
"""
import os, sys, random, tempfile, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
from test_multifont_korean import render_synthetic_table_png
from fine_ocr.grid_detector import detect_tables
from fine_ocr.font_detector import ink_run_features
from fine_ocr.font_backend import enumerate_system_fonts

KO_FONTS = ["맑은 고딕", "굴림", "새굴림", "돋움", "바탕", "궁서", "나눔고딕", "Noto Sans KR", "Noto Serif KR"]
LA_FONTS = ["Arial", "Calibri", "Segoe UI", "Times New Roman", "Verdana", "Tahoma", "Consolas", "Cambria", "Georgia",
            "Trebuchet MS", "Courier New", "Arial Narrow"]
HOLD_OUT = {"돋움", "궁서", "Noto Serif KR", "Tahoma", "Georgia", "Trebuchet MS", "Arial Narrow"}
SYL = [bytes([a, b]).decode("cp949") for a in range(0xB0, 0xC9) for b in range(0xA1, 0xFF)]
LAT = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
SYM = ".-_=()%/+~:,"


def ko_text(rng):
    return " ".join("".join(rng.choice(SYL) for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(1, 3)))


def la_text(rng):
    words = []
    for _ in range(rng.randint(1, 3)):
        k = rng.random()
        if k < 0.3:
            words.append(f"{rng.uniform(-99, 999):.{rng.randint(0, 3)}f}" + rng.choice(["", "V", "mA", "uA", "ns", "%"]))
        else:
            words.append("".join(rng.choice(LAT + SYM if k < 0.6 else LAT) for _ in range(rng.randint(2, 9))))
    return " ".join(words)


def tables(fonts, n_per, seed):
    rng = random.Random(seed)
    installed = set(enumerate_system_fonts())
    for face in fonts:
        if face not in installed:
            print("  not installed:", face)
            continue
        korean = face in KO_FONTS
        for i in range(n_per):
            fh = -rng.randint(12, 26)
            wt = rng.choice([400, 400, 700])
            rows = [[(ko_text(rng) if korean and rng.random() < 0.5 else la_text(rng)) for _ in range(3)] for _ in range(4)]
            widths = [max(60, max(len(r[c]) for r in rows) * abs(fh) + 30) for c in range(3)]
            yield face, fh, wt, rows, widths


def featurize(spec):
    face, fh, wt, rows, widths = spec
    try:
        grids = detect_tables(render_synthetic_table_png(rows, face, fh, wt, widths))
    except Exception:
        return None
    if len(grids) != 1 or len(grids[0].rows) != len(rows) or any(len(r) != 3 for r in grids[0].rows):
        return None
    X, y = [], []
    for grow, trow in zip(grids[0].rows, rows):
        for cell, text in zip(grow, trow):
            lab = 1.0 if any("\uac00" <= ch <= "\ud7a3" for ch in text) else 0.0
            for st in cell.lines:
                f = ink_run_features(st)
                X.append(f); y.append(np.full(len(f), lab, np.float32))
    return (np.concatenate(X), np.concatenate(y)) if X else None


def build(fonts, n_per, seed):
    Xs, ys, groups = [], [], []
    for spec in tables(fonts, n_per, seed):
        r = featurize(spec)
        if r is None:
            continue
        Xs.append(r[0]); ys.append(r[1]); groups.append(spec[0])
    return np.concatenate(Xs), np.concatenate(ys)


def train(X, y, hidden=32, epochs=1500, lr=0.01, l2=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    Z = (X - mu) / sd
    pos_w = (len(y) - y.sum()) / max(1.0, y.sum())  # balance classes
    w = np.where(y > 0.5, pos_w, 1.0).astype(np.float32); w /= w.mean()
    W1 = rng.normal(0, 1 / np.sqrt(Z.shape[1]), (Z.shape[1], hidden)).astype(np.float32); b1 = np.zeros(hidden, np.float32)
    W2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1)).astype(np.float32); b2 = np.zeros(1, np.float32)
    params = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for t in range(1, epochs + 1):  # full-batch Adam on weighted log loss
        H = np.tanh(Z @ W1 + b1)
        p = 1 / (1 + np.exp(-(H @ W2 + b2).ravel()))
        g = (w * (p - y) / len(y))[:, None]
        gW2 = H.T @ g + l2 * W2; gb2 = g.sum(0)
        gH = (g @ W2.T) * (1 - H * H)
        gW1 = Z.T @ gH + l2 * W1; gb1 = gH.sum(0)
        for i, gr in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr * gr
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), W1=W1, b1=b1, W2=W2, b2=b2)


def predict(mdl, X):
    H = np.tanh((X - mdl["mu"]) / mdl["sd"] @ mdl["W1"] + mdl["b1"])
    return 1 / (1 + np.exp(-(H @ mdl["W2"] + mdl["b2"]).ravel()))


if __name__ == "__main__":
    t0 = time.time()
    final = "--final" in sys.argv
    tr_fonts = [f for f in KO_FONTS + LA_FONTS if final or f not in HOLD_OUT]
    Xtr, ytr = build(tr_fonts, 40, 1)
    Xte, yte = build([f for f in KO_FONTS + LA_FONTS if f in HOLD_OUT], 25, 2)
    print(f"train runs {len(ytr)} (hangul {int(ytr.sum())}), held-out runs {len(yte)} (hangul {int(yte.sum())}) {time.time()-t0:.0f}s")
    mdl = train(Xtr, ytr)
    for name, X, y in (("train", Xtr, ytr), ("held-out fonts", Xte, yte)):
        p = predict(mdl, X)
        for th in (0.5, 0.9):
            tp = ((p > th) & (y > 0.5)).sum(); fp = ((p > th) & (y < 0.5)).sum()
            print(f"  {name} th={th}: hangul runs found {tp}/{int(y.sum())} ({tp/max(1,y.sum()):.1%}), "
                  f"latin runs called hangul {fp}/{int((y<0.5).sum())} ({fp/max(1,(y<0.5).sum()):.2%})")
    np.savez_compressed(os.path.join(tempfile.gettempdir(), "hangul_heldout.npz"), **mdl)
    if final:
        out = os.path.join(ROOT, "fine_ocr", "models")
        os.makedirs(out, exist_ok=True)
        np.savez_compressed(os.path.join(out, "hangul_runs.npz"), **mdl)
        print("wrote", os.path.join(out, "hangul_runs.npz"))
    print(f"{time.time()-t0:.0f}s")
