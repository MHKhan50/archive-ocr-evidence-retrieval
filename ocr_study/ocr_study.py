"""How much does OCR noise hurt evidence retrieval in a historical newspaper archive?

The archive retrieval agent in this repository looks up passages for a claim in digitised text. In real archives that
text is machine OCR, not a clean transcription. This study measures what the OCR costs, using BLN600 (Booth, Thomas and
Gaizauskas, LREC-COLING 2024): 600 nineteenth-century British Library newspaper excerpts with Gale's OCR and a human
gold transcription, aligned line by line (sequence CSV from Thomas et al., EMNLP Findings 2026, code under MIT).
Data are downloaded at run time and not redistributed.

Setup
  passages   windows of 5 consecutive lines of one article, built twice: from the OCR and from the gold transcription
  queries    a researcher's lookup, taken from the gold side so it is clean:
               quote    one gold line of at least 8 words
               keywords the 4 rarest content words of that line (corpus document frequency)
  task       find the passage that contains the line; the same passage ids exist in both corpora
  retrievers BM25 on words; TF-IDF on words; TF-IDF on character 3-5-grams; exact phrase match (normalised);
             a dense sentence encoder (all-MiniLM-L6-v2) when sentence-transformers is available
  scores     recall@1, recall@5 and MRR on the gold corpus vs the OCR corpus, overall and by the character error rate
             (CER) of the target passage; 95% intervals from resampling articles
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/Shef-AIRE/vlms_post-ocr_correction/main/data/dataset.csv"
WIN = 5
STOP = set(
    """a an the and or of to in on at by for with from as is was were be been are it its this that these those he she
they them his her their we our you your i me my not no but so if then than there here which who whom whose what when where
why how all any each said upon into out up down over under after before about against between had has have do did done
would could should shall will may might must can one two mr mrs""".split()
)


def norm(s: str) -> str:
    s = str(s).lower().replace("-\n", "").replace("ſ", "s")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def toks(s: str):
    return norm(s).split()


def load(path: str | None) -> pd.DataFrame:
    return load_frame(pd.read_csv(path or URL))


def load_frame(d: pd.DataFrame) -> pd.DataFrame:
    d = d.rename(columns={"OCR Text": "ocr", "Ground Truth": "gold", "Sample": "doc"})
    d["ocr"] = d.ocr.fillna("").astype(str)
    d["gold"] = d.gold.fillna("").astype(str)
    d["line"] = d.groupby("doc").cumcount()
    return d


def passages(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["pid"] = d.doc.astype(str) + "_" + (d.line // WIN).astype(str)
    d["glen"] = d.gold.str.len().clip(lower=1)
    d["errs"] = pd.to_numeric(d.get("CER", 0), errors="coerce").fillna(0) * d.glen
    p = (
        d.groupby("pid", sort=False)
        .agg(
            doc=("doc", "first"),
            ocr=("ocr", " ".join),
            gold=("gold", " ".join),
            errs=("errs", "sum"),
            glen=("glen", "sum"),
        )
        .reset_index()
    )
    p["cer"] = p.errs / p.glen  # passage CER: the source's line CERs weighted by gold length
    return p.drop(columns=["errs", "glen"]), d


def queries(lines: pd.DataFrame, P: pd.DataFrame, per_doc: int, seed: int = 0) -> pd.DataFrame:
    df = Counter(w for t in P.gold for w in set(toks(t)))
    rng = np.random.default_rng(seed)
    out = []
    ok = lines[lines.gold.map(lambda s: len(toks(s)) >= 8)]
    for doc, g in ok.groupby("doc"):
        for _, r in g.sample(min(per_doc, len(g)), random_state=int(rng.integers(1e9))).iterrows():
            w = [x for x in dict.fromkeys(toks(r.gold)) if x not in STOP and len(x) > 2 and not x.isdigit()]
            kw = sorted(w, key=lambda x: (df.get(x, 0), x))[:4]
            if len(kw) < 3:
                continue
            out.append({"doc": doc, "pid": r.pid, "quote": r.gold, "keywords": " ".join(kw)})
    return pd.DataFrame(out)


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(toks(t)) for t in texts]
        self.len = np.array([sum(c.values()) for c in self.docs], float)
        self.avg = self.len.mean()
        n = len(texts)
        df = Counter(w for c in self.docs for w in c)
        self.idf = {w: math.log(1 + (n - v + 0.5) / (v + 0.5)) for w, v in df.items()}
        self.k1, self.b = k1, b
        self.post = {}
        for i, c in enumerate(self.docs):
            for w, f in c.items():
                self.post.setdefault(w, []).append((i, f))

    def scores(self, q):
        s = np.zeros(len(self.docs))
        for w in set(toks(q)):
            for i, f in self.post.get(w, ()):
                s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


def retrievers(dense: bool):
    from sklearn.feature_extraction.text import TfidfVectorizer

    def tfidf(**kw):
        def build(texts):
            v = TfidfVectorizer(preprocessor=norm, sublinear_tf=True, **kw)
            X = v.fit_transform(texts)
            return lambda qs: (v.transform(qs) @ X.T).toarray()

        return build

    def bm25(texts):
        m = BM25(texts)
        return lambda qs: np.vstack([m.scores(q) for q in qs])

    R = {"bm25": bm25, "tfidf_word": tfidf(), "tfidf_char": tfidf(analyzer="char_wb", ngram_range=(3, 5), min_df=2)}
    if dense:
        try:
            from sentence_transformers import SentenceTransformer

            enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

            def dn(texts):
                X = enc.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
                return lambda qs: (
                    enc.encode(list(qs), batch_size=64, normalize_embeddings=True, show_progress_bar=False) @ X.T
                )

            R["dense_minilm"] = dn
        except Exception as e:  # noqa: BLE001
            print("dense encoder unavailable:", repr(e), flush=True)
    return R


def ranks(S: np.ndarray, target: np.ndarray) -> np.ndarray:
    t = S[np.arange(len(target)), target][:, None]
    return 1 + (S > t).sum(1) + 0.5 * ((S == t).sum(1) - 1)  # ties count half, so an all-zero row is not a hit


def run(d: pd.DataFrame, out: str, per_doc: int = 4, n_boot: int = 1000, dense: bool = True) -> dict:
    os.makedirs(out, exist_ok=True)
    P, lines = passages(d)
    Q = queries(lines, P, per_doc)
    pid_ix = {p: i for i, p in enumerate(P.pid)}
    tgt = Q.pid.map(pid_ix).to_numpy()
    R = retrievers(dense)
    res = {
        "articles": int(P.doc.nunique()),
        "passages": int(len(P)),
        "lines": int(len(lines)),
        "queries": int(len(Q)),
        "passage_cer": {
            "median": float(P.cer.median()),
            "mean": float(P.cer.mean()),
            "quartiles": [float(x) for x in P.cer.quantile([0.25, 0.5, 0.75])],
        },
        "results": {},
    }
    qcer = P.cer.to_numpy()[tgt]
    bins = np.quantile(qcer, [0, 0.25, 0.5, 0.75, 1])
    band = np.clip(np.searchsorted(bins, qcer, side="right") - 1, 0, 3)
    res["cer_bands"] = [[float(bins[i]), float(bins[i + 1])] for i in range(4)]
    docs = Q.doc.to_numpy()
    ud, inv = np.unique(docs, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(ud))]
    rng = np.random.default_rng(1)
    boots = [np.concatenate([rows_of[i] for i in rng.integers(0, len(ud), len(ud))]) for _ in range(n_boot)]
    ci = lambda f: (
        [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v := [f(b) for b in boots]) else None
    )  # noqa: E731
    RK = {}
    for qt in ("quote", "keywords"):
        for corpus in ("gold", "ocr"):
            texts = P[corpus].tolist()
            for name, build in R.items():
                rk = ranks(build(texts)(Q[qt].tolist()), tgt)
                RK[(qt, corpus, name)] = rk
                r1, r5, mrr = (rk <= 1), (rk <= 5), 1 / rk
                res["results"][f"{qt}|{corpus}|{name}"] = {
                    "recall@1": float(r1.mean()),
                    "recall@5": float(r5.mean()),
                    "mrr": float(mrr.mean()),
                    "recall@1_ci95": ci(lambda b: r1[b].mean()),
                    "recall@5_ci95": ci(lambda b: r5[b].mean()),
                    "recall@1_by_cer_band": [float(r1[band == i].mean()) for i in range(4)],
                }
                print(qt, corpus, name, round(r1.mean(), 3), round(r5.mean(), 3), flush=True)
        # exact phrase search, the default in many archive interfaces
        for corpus in ("gold", "ocr"):
            hit = (
                np.array([(" " + norm(q) + " ") in (" " + norm(P[corpus].iat[t]) + " ") for q, t in zip(Q[qt], tgt)])
                if qt == "quote"
                else np.array([all(w in set(toks(P[corpus].iat[t])) for w in q.split()) for q, t in zip(Q[qt], tgt)])
            )
            res["results"][f"{qt}|{corpus}|exact"] = {
                "found_in_target": float(hit.mean()),
                "found_ci95": ci(lambda b: hit[b].mean()),
                "found_by_cer_band": [float(hit[band == i].mean()) for i in range(4)],
            }
    # paired drop gold -> ocr, with intervals
    res["drop_recall@1"] = {}
    for (qt, corpus, name), rk in RK.items():
        if corpus == "gold":
            a, b_ = (rk <= 1).astype(float), (RK[(qt, "ocr", name)] <= 1).astype(float)
            res["drop_recall@1"][f"{qt}|{name}"] = {
                "drop": float(a.mean() - b_.mean()),
                "ci95": ci(lambda b: a[b].mean() - b_[b].mean()),
            }
    res["bootstrap"] = {"resamples": n_boot, "unit": "article"}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    Q.assign(cer=qcer).to_csv(os.path.join(out, "queries.csv"), index=False)
    return res


COL = {
    "bm25": "#1f5fbf",
    "tfidf_word": "#f2c12e",
    "tfidf_char": "#7cc47c",
    "dense_minilm": "#d62728",
    "exact": "#9e9e9e",
}


def figure(res: dict, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = res["results"]
    names = [n for n in COL if f"quote|gold|{n}" in R]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.4))
    for j, qt in enumerate(("quote", "keywords")):
        a = ax[0, j]
        x = np.arange(len(names))
        w = 0.38
        for k, (corpus, alpha) in enumerate((("gold", 1.0), ("ocr", 0.55))):
            v = [R[f"{qt}|{corpus}|{n}"].get("recall@1", R[f"{qt}|{corpus}|{n}"].get("found_in_target")) for n in names]
            lo = [
                R[f"{qt}|{corpus}|{n}"].get("recall@1_ci95") or R[f"{qt}|{corpus}|{n}"].get("found_ci95") for n in names
            ]
            a.bar(
                x + (k - 0.5) * w,
                v,
                w,
                color=[COL[n] for n in names],
                alpha=alpha,
                edgecolor="black",
                lw=0.4,
                hatch=None if corpus == "gold" else "//",
            )
            a.errorbar(
                x + (k - 0.5) * w,
                v,
                yerr=np.array([[vi - l[0], l[1] - vi] for vi, l in zip(v, lo)]).T,
                fmt="none",
                ecolor="black",
                capsize=2,
                lw=0.8,
            )
        a.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
        a.set_ylim(0, 1.02)
        a.set_title(f"{qt.capitalize()} queries: recall@1 (exact: found), solid = gold text, hatched = OCR", fontsize=9)
        b = ax[1, j]
        for n in names:
            key = "recall@1_by_cer_band" if n != "exact" else "found_by_cer_band"
            b.plot(range(4), R[f"{qt}|ocr|{n}"][key], marker="o", color=COL[n], lw=2, label=n)
        b.set_xticks(range(4), [f"{lo:.0%}-{hi:.0%}" for lo, hi in res["cer_bands"]], fontsize=8)
        b.set_ylim(0, 1.02)
        b.set_xlabel("character error rate of the target passage (quartiles)")
        b.set_title(f"{qt.capitalize()} queries on OCR text, by OCR quality", fontsize=9)
        b.legend(fontsize=8, frameon=False)
    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"BLN600: {res['queries']} lookups over {res['passages']} passages from {res['articles']} nineteenth-century newspaper articles"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ocr_study/results")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--per-doc", type=int, default=4)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    res = run(load(a.csv), a.out, a.per_doc, a.boot, not a.no_dense)
    figure(res, os.path.join(a.out, "ocr_retrieval.png"))
    print(json.dumps({k: v for k, v in res.items() if k not in ("results",)}, indent=1))


if __name__ == "__main__":
    main()
