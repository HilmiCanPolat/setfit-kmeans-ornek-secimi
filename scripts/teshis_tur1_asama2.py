# -*- coding: utf-8 -*-
"""Tur 1 aşama 2 beklenti ihlallerinin teşhisi (şef, 2026-10-03). Test dosyalarına bakmaz.
1) plasebo: onucus_vekil8_trec_s0 vs onucus_kmeans_trec_s0 — seçilen kümeler ve val tahminleri aynı mı?
2) K0 CR s10 = 0.929 (> 0.924 tavanı): seçilen örnekler val ile örtüşüyor mu (normalize metin), kod yolu baseline mı?
"""
import json, re, sys
from pathlib import Path
import pandas as pd

WS = Path(__file__).resolve().parents[1]
R = WS / "runs"


def run(pat):
    c = sorted(d for d in R.iterdir() if d.is_dir() and d.name.endswith(pat))
    assert len(c) == 1, (pat, [x.name for x in c])
    return c[0]


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


print("== 1) plasebo: vekil8_trec_s0 vs kmeans_trec_s0")
a, b = run("onucus_vekil8_trec_s0"), run("onucus_kmeans_trec_s0")
sa = json.loads((a / "secim.json").read_text(encoding="utf-8"))
sb = json.loads((b / "secim.json").read_text(encoding="utf-8"))
A, B = set(sa["havuz_idx"]), set(sb["havuz_idx"])
print(f"  secim: |A|={len(A)} |B|={len(B)} ortak={len(A & B)} jaccard={len(A & B) / len(A | B):.3f}")
pa, pb = pd.read_csv(a / "preds_val.csv"), pd.read_csv(b / "preds_val.csv")
pc = [c for c in pa.columns if c.lower().startswith("pred")][0]
print(f"  val tahmin sütunu={pc}; n={len(pa)}; farklı tahmin={int((pa[pc] != pb[pc]).sum())}")
ma = json.loads((a / "metrics.json").read_text(encoding="utf-8"))
mb = json.loads((b / "metrics.json").read_text(encoding="utf-8"))
for k in ("val_accuracy", "val_macro_f1"):
    print(f"  {k}: vekil8={ma[k]!r} kmeans={mb[k]!r}")
print(f"  config komut farkı: vekil8 --secim {sa['secim']} / kmeans --secim {sb['secim']}")

print("== 2) K0 CR s10")
k = run("onucus_rastgele_taze_cr_s10")
sk = json.loads((k / "secim.json").read_text(encoding="utf-8"))
havuz = pd.read_parquet(WS / "data" / "cr" / "pool.parquet")
val = pd.read_parquet(WS / "data" / "cr" / "val.parquet")
vset = set(val["text"].map(norm))
sec = havuz.loc[sk["havuz_idx"]]
print(f"  secim={sk['secim']} n={len(sec)} sınıf_basina={sk.get('sinif_basina')}")
print(f"  seçilen ∩ val (normalize tam eşleşme) = {int(sec['text'].map(norm).isin(vset).sum())}")
print(f"  havuz ∩ val (tüm havuz) = {int(havuz['text'].map(norm).isin(vset).sum())}")
mk = json.loads((k / "metrics.json").read_text(encoding="utf-8"))
print(f"  val_accuracy={mk['val_accuracy']:.4f} ({round(mk['val_accuracy'] * len(val))}/{len(val)}) macro_f1={mk['val_macro_f1']:.4f} alt_grup={mk.get('alt_grup')}")
cfg = json.loads((k / "config.json").read_text(encoding="utf-8"))
print("  komut:", " ".join(str(x) for x in cfg.get("komut", []))[-160:])
bl = []
for d in sorted(R.iterdir()):
    if d.is_dir() and "_baseline_cr_s" in d.name and (d / "metrics.json").exists():
        bl.append(json.loads((d / "metrics.json").read_text(encoding="utf-8"))["val_accuracy"])
import statistics as st
print(f"  baseline_cr n={len(bl)} ort={st.mean(bl):.4f} std={st.stdev(bl):.4f} max={max(bl):.4f}; "
      f"s8 hariç ort={st.mean(sorted(bl)[1:]):.4f} std={st.stdev(sorted(bl)[1:]):.4f}")
z = (mk["val_accuracy"] - st.mean(sorted(bl)[1:])) / st.stdev(sorted(bl)[1:])
print(f"  s10'un s8-hariç baseline dağılımına göre z={z:.2f}")
