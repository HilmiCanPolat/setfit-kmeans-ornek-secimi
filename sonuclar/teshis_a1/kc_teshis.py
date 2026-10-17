# -*- coding: utf-8 -*-
"""Scratch teşhis (a1 bayrakları): kcenter seçim niteliği + val tahmin çöküşü. Yalnız havuz/val + preds_val; test dosyası açılmaz."""
import json, glob, os, re, sys
import numpy as np, pandas as pd
DW = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VERI = sys.argv[1:] or ["ng20", "emotion", "banking77", "clinc150", "ttc4900", "dbpedia14"]
KOLLAR = ["baseline", "kmeans", "typiclust", "kcenter"]

def runs(kol, v):
    out = {}
    for p in glob.glob(os.path.join(DW, "runs", f"*_{kol}_{v}_s*")):
        b = os.path.basename(p)
        if "duman" in b or "onucus" in b: continue
        m = re.search(r"_s(\d+)$", b)
        if m and os.path.exists(os.path.join(p, ".done")): out[int(m.group(1))] = p  # son koşum kazanır
    return out

for v in VERI:
    pool = pd.read_parquet(os.path.join(DW, "data", v, "pool.parquet"))
    tc = "text" if "text" in pool.columns else pool.columns[0]
    txt = pool[tc].fillna("").astype(str)
    nw = txt.str.split().str.len()
    print(f"\n=== {v}  havuz n={len(pool)} kelime ort={nw.mean():.1f} med={nw.median():.0f} bos={np.mean(txt.str.strip()=='')*100:.2f}% <=3kel={np.mean(nw<=3)*100:.2f}%")
    for kol in KOLLAR:
        R = runs(kol, v)
        if not R: continue
        L, E, K3, P90, MAJ, ENT, NPC, ACC = [], [], [], [], [], [], [], []
        for s, p in sorted(R.items()):
            sj = json.load(open(os.path.join(p, "secim.json"), encoding="utf-8"))
            idx = np.array(sj["havuz_idx"])
            w = nw.values[idx]; t = txt.values[idx]
            L.append(w.mean()); E.append(np.mean([x.strip() == "" for x in t])); K3.append(np.mean(w <= 3))
            P90.append(np.mean(w > np.percentile(nw, 90)))
            pv = pd.read_csv(os.path.join(p, "preds_val.csv"), usecols=["label", "pred"])
            vc = pv["pred"].value_counts(normalize=True)
            MAJ.append(vc.iloc[0]); NPC.append(pv["pred"].nunique())
            q = vc.values; ENT.append(-(q * np.log(q)).sum() / np.log(pv["label"].nunique()))
            ACC.append((pv.label == pv.pred).mean())
        f = lambda a: f"{np.mean(a):.3f}"
        print(f"{kol:9s} n={len(R):2d} kel_ort={np.mean(L):6.1f} bos={f(E)} <=3kel={f(K3)} >p90={f(P90)} | val_acc={f(ACC)} tahmin_maks_pay={f(MAJ)} (maks {np.max(MAJ):.3f}) norm_ent={f(ENT)} sinif_sayisi_min={min(NPC)}")
