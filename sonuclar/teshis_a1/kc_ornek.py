# -*- coding: utf-8 -*-
"""Scratch: ng20/emotion kcenter seçim örnekleri, kısa metin oranı, sınıf dağılımı, ilk-nokta vs uç-nokta payı."""
import json, glob, os, re, sys
import numpy as np, pandas as pd
DW = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
v = sys.argv[1] if len(sys.argv) > 1 else "ng20"
pool = pd.read_parquet(os.path.join(DW, "data", v, "pool.parquet"))
txt = pool["text"].fillna("").astype(str); nw = txt.str.split().str.len()
print("havuz <20 kelime:", f"{np.mean(nw<20):.3f}")
for kol in ["baseline", "kmeans", "kcenter"]:
    ps = sorted(p for p in glob.glob(os.path.join(DW, "runs", f"*_{kol}_{v}_s*")) if "duman" not in p and os.path.exists(os.path.join(p, ".done")))
    sh, cls_ok, pos_short = [], [], np.zeros(8)
    for p in ps:
        sj = json.load(open(os.path.join(p, "secim.json"), encoding="utf-8"))
        idx = np.array(sj["havuz_idx"]); w = nw.values[idx]
        sh.append(np.mean(w < 20))
        lab = np.array(sj["etiketler"]); cls_ok.append(np.all(np.bincount(lab) == sj["n_shot"]) and np.all(pool["label"].values[idx] == lab))
        if kol == "kcenter":  # seçim sırası sınıf içi: 0 = merkez, 1..7 uç noktalar (sıralı varsayım)
            for c in np.unique(lab):
                ww = w[lab == c]
                if len(ww) == 8: pos_short += (ww < 20)
    print(f"{kol}: n={len(ps)} <20kel={np.mean(sh):.3f} sinif_dengeli&etiket_tutarli={all(cls_ok)}" + (f" sira_bazli_<20kel_sayisi={pos_short.astype(int).tolist()}" if kol=='kcenter' else ""))
p = sorted(glob.glob(os.path.join(DW, "runs", f"*_kcenter_{v}_s0")))[-1]
sj = json.load(open(os.path.join(p, "secim.json"), encoding="utf-8"))
idx = np.array(sj["havuz_idx"]); lab = np.array(sj["etiketler"])
for c in [0, 1, 2]:
    print(f"--- sinif {c}")
    for i in idx[lab == c]:
        print(f"  [{nw[i]:4d}] {txt[i][:110]!r}")
