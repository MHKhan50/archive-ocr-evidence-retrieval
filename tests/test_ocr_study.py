import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ocr_study"))
import ocr_study as o  # noqa: E402

WORDS = (
    "magistrate prisoner constable robbery warehouse lantern carriage witness parish inquest coroner "
    "sovereign pocket watch burglary cellar tavern servant lodger chimney widow sergeant"
).split()


def noisy(s, rng, p):
    return "".join(("c" if ch == "e" else "rn" if ch == "m" else ch) if rng.random() < p else ch for ch in s)


def test_run(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for doc in range(30):
        for line in range(10):
            g = " ".join(rng.choice(WORDS, 10)) + f" number{doc}x{line}"
            rows.append(
                {
                    "Sample": doc,
                    "OCR Text": noisy(g, rng, 0.3 if doc % 2 else 0.0),
                    "Ground Truth": g,
                    "CER": 0.1 if doc % 2 else 0.0,
                }
            )
    res = o.run(o.load_frame(pd.DataFrame(rows)), str(tmp_path), per_doc=3, n_boot=20, dense=False)
    R = res["results"]
    assert R["quote|gold|exact"]["found_in_target"] == 1.0
    assert R["quote|ocr|exact"]["found_in_target"] < 1.0
    assert R["quote|gold|bm25"]["recall@1"] >= R["quote|ocr|bm25"]["recall@1"]
    o.figure(res, str(tmp_path / "f.png"))
