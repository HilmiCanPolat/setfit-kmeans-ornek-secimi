"""K3.5 hata analizi — egitim-oncesi govde gommeleri (paraphrase-mpnet-base-v2, sabit revizyon).

Her veri seti icin: havuzun 2000'lik sabit-seed (1234) alt orneklemi (referans), baseline koşumlarinin
sectigi tum havuz ornekleri (birlesim), val. L2-normalize gommeler -> sonuclar/analiz_cache/gomme_<veri>.npz
TEST'e dokunmaz.
Kullanim: python analiz_gomme.py [veri ...]
"""
import json, sys, re
from pathlib import Path
import numpy as np, pandas as pd

WS = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/paraphrase-mpnet-base-v2"
MODEL_REV = "6cc9279c672dc57f94445ef259b28a1b736fec8f"
REF_N, REF_SEED = 2000, 1234
OUT = WS / "sonuclar" / "analiz_cache"; OUT.mkdir(parents=True, exist_ok=True)


def baseline_runs(veri):
    runs = {}
    for d in sorted((WS / "runs").glob(f"*_baseline_{veri}_s*")):
        m = re.search(r"_s(\d+)$", d.name)
        if m and (d / "secim.json").exists():
            runs[int(m.group(1))] = d  # son (en yeni) koşum kazanir
    return runs


def main(veriler):
    from sentence_transformers import SentenceTransformer
    import torch
    model = SentenceTransformer(MODEL, revision=MODEL_REV, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = 256
    for veri in veriler:
        pool = pd.read_parquet(WS / "data" / veri / "pool.parquet")
        val = pd.read_parquet(WS / "data" / veri / "val.parquet")
        rng = np.random.RandomState(REF_SEED)
        ref_idx = np.sort(rng.choice(len(pool), size=min(REF_N, len(pool)), replace=False))
        sel = set()
        for s, d in baseline_runs(veri).items():
            sel.update(json.loads((d / "secim.json").read_text(encoding="utf-8"))["havuz_idx"])
        sel_idx = np.array(sorted(sel))
        enc = lambda t: model.encode(list(t), batch_size=32, normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        np.savez_compressed(OUT / f"gomme_{veri}.npz",
                            ref_idx=ref_idx, ref_emb=enc(pool.text.values[ref_idx]),
                            sel_idx=sel_idx, sel_emb=enc(pool.text.values[sel_idx]),
                            val_emb=enc(val.text.values))
        print(f"[gomme] {veri}: ref {len(ref_idx)} sel {len(sel_idx)} val {len(val)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["sst2", "cr", "trec", "agnews"])
