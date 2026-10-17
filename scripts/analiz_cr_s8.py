"""K3.5 — CR seed 8 tanisi + veri seti ici siralama (hata-kirilim.csv + gomme onbellegi). TEST'e dokunmaz."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

WS = Path(__file__).resolve().parents[1]
df = pd.read_csv(WS / "sonuclar" / "hata-kirilim.csv")
pd.set_option("display.width", 250)
kol = ["seed", "val_acc", "auc", "tani_oracle_esik_acc", "pozitif_tahmin_orani", "acc_s0_negative", "acc_s1_positive",
       "marj_ort", "n_marj_negatif", "n_knn_uyumsuz", "merkez_hiza", "merkez_ayrim", "vekil_ncm_havuz", "vekil_lr_havuz", "tani_lr_val"]
cr = df[df.veri == "cr"].sort_values("val_acc")
print("== CR seed tablosu =="); print(cr[kol].round(4).to_string(index=False))
for k in ["marj_ort", "merkez_hiza", "vekil_lr_havuz", "vekil_ncm_havuz", "auc", "tani_oracle_esik_acc"]:
    r = cr[k].rank(ascending=True)
    print(f"  s8 {k}: {cr.loc[cr.seed == 8, k].item():.4f} sira(kucukten)={int(r[cr.seed == 8].item())}/10; digerleri ort={cr.loc[cr.seed != 8, k].mean():.4f}")
s8 = cr[cr.seed == 8].iloc[0]
print(f"  s8 val_acc kaybi (digerleri ort - s8) = {cr.loc[cr.seed != 8, 'val_acc'].mean() - s8.val_acc:.4f}; "
      f"oracle esikle geri kazanilan = {s8.tani_oracle_esik_acc - s8.val_acc:.4f}; oracle-esik s8 vs digerleri ort = {s8.tani_oracle_esik_acc:.4f} vs {cr.loc[cr.seed != 8, 'tani_oracle_esik_acc'].mean():.4f}")

# Secilen sinif merkezlerinin havuz merkezlerine gore konumu: negatif merkezi pozitife ne kadar kaymis
pool = pd.read_parquet(WS / "data" / "cr" / "pool.parquet")
G = np.load(WS / "sonuclar" / "analiz_cache" / "gomme_cr.npz")
ref_y = pool.label.values[G["ref_idx"]]
mer = np.stack([G["ref_emb"][ref_y == c].mean(0) for c in range(2)]); mer /= np.linalg.norm(mer, axis=1, keepdims=True)
pos = {int(p): i for i, p in enumerate(G["sel_idx"])}
print("\n== CR: secilen sinif merkezi -> havuz merkezlerine kosinus (neg->negM, neg->posM, pos->posM, pos->negM) ==")
for d in sorted((WS / "runs").glob("*_baseline_cr_s*")):
    S = json.loads((d / "secim.json").read_text(encoding="utf-8"))
    E = np.stack([G["sel_emb"][pos[p]] for p in S["havuz_idx"]]); y = np.array(S["etiketler"])
    m = [E[y == c].mean(0) for c in range(2)]; m = [v / np.linalg.norm(v) for v in m]
    print(f"  s{S['seed']}: neg {m[0] @ mer[0]:.3f}/{m[0] @ mer[1]:.3f} (fark {m[0] @ mer[0] - m[0] @ mer[1]:+.3f})  "
          f"pos {m[1] @ mer[1]:.3f}/{m[1] @ mer[0]:.3f} (fark {m[1] @ mer[1] - m[1] @ mer[0]:+.3f})")

# vekil (pool-only) ile val_acc: veri ici siralama ve 'en kotu seed'i yakalama'
print("\n== vekil_lr_havuz: her veri setinde en dusuk vekil degerine sahip seed ve val siralamasi ==")
for v in ["sst2", "cr", "trec", "agnews"]:
    d = df[df.veri == v]
    lo = d.loc[d.vekil_lr_havuz.idxmin()]
    rk = int(d.val_acc.rank()[d.vekil_lr_havuz.idxmin()])
    print(f"  {v}: en dusuk vekil s{int(lo.seed)} ({lo.vekil_lr_havuz:.4f}) -> val_acc siralamasi {rk}/10 (1=en kotu); "
          f"Pearson r={np.corrcoef(d.vekil_lr_havuz, d.val_acc)[0, 1]:+.2f}, Spearman={spearmanr(d.vekil_lr_havuz, d.val_acc)[0]:+.2f}")
    # s8 haric CR
    if v == "cr":
        dd = d[d.seed != 8]
        print(f"     CR s8 haric: Spearman(vekil_lr_havuz,val)={spearmanr(dd.vekil_lr_havuz, dd.val_acc)[0]:+.2f}, "
              f"Spearman(tani_lr_val,val)={spearmanr(dd.tani_lr_val, dd.val_acc)[0]:+.2f}")
# varyans payi: secim varyansinin egitim-oncesi gorunen kismi
print("\n== Egitim-oncesi (frozen LR) vs SetFit: ortalama kazanc ve seed std ==")
g = df.groupby("veri")
print(pd.DataFrame(dict(setfit_ort=g.val_acc.mean(), setfit_std=g.val_acc.std(), frozenLR_val_ort=g.tani_lr_val.mean(),
                        frozenLR_val_std=g.tani_lr_val.std(), vekil_havuz_std=g.vekil_lr_havuz.std())).round(4).to_string())

# TREC: ABBR val n=8 -> 1 ornek = 12.5 puan; sinif bazinda std'nin ne kadari ornekleme gurultusu
val = pd.read_parquet(WS / "data" / "trec" / "val.parquet")
print("\n== TREC val sinif sayilari ve binom SE (p=sinif ort acc) ==")
t = df[df.veri == "trec"]
for c, ad in enumerate(["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"]):
    n = int((val.label == c).sum()); p = t[f"acc_s{c}_{ad}"].mean()
    print(f"  {ad}: n_val={n} ort={p:.4f} seed_std={t[f'acc_s{c}_{ad}'].std():.4f} binomSE={np.sqrt(p * (1 - p) / n):.4f}")
# TREC DESC zayifligi: secilen DESC orneklerinin marj<0 / knn uyumsuz orani (sinif bazinda)
OZp = pool
print("\n== TREC/AG News: secilen orneklerde sinif bazinda marj<0 orani (gomme uzayinda baska sinifa daha yakin) ==")
for v, ads in [("trec", ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"]), ("agnews", ["World", "Sports", "Business", "Sci/Tech"])]:
    p = pd.read_parquet(WS / "data" / v / "pool.parquet"); G = np.load(WS / "sonuclar" / "analiz_cache" / f"gomme_{v}.npz")
    ry = p.label.values[G["ref_idx"]]; C = len(ads)
    M = np.stack([G["ref_emb"][ry == c].mean(0) for c in range(C)]); M /= np.linalg.norm(M, axis=1, keepdims=True)
    sy = p.label.values[G["sel_idx"]]; cm = G["sel_emb"] @ M.T
    marj = cm[np.arange(len(sy)), sy] - np.array([np.max(np.delete(cm[i], sy[i])) for i in range(len(sy))])
    # havuz referansinda ayni olcu (dogal sinif ortusmesi)
    cr_ = G["ref_emb"] @ M.T
    rmarj = cr_[np.arange(len(ry)), ry] - np.array([np.max(np.delete(cr_[i], ry[i])) for i in range(len(ry))])
    print(f"  {v}: " + "; ".join(f"{ads[c]} secilen {np.mean(marj[sy == c] < 0):.2f} / havuz {np.mean(rmarj[ry == c] < 0):.2f}" for c in range(C)))

# Sinif-dengeli N=8 -> esit oncul: nadir/azinlik sinifin asiri tahmini (preds_val'den)
print("\n== Tahmin edilen sinif payi vs gercek pay (10 seed toplam) + sinif kesinligi ==")
for v, ads in [("trec", ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"]), ("cr", ["neg", "pos"]), ("sst2", ["neg", "pos"]), ("agnews", ["World", "Sports", "Business", "Sci/Tech"])]:
    P = pd.concat([pd.read_csv(d / "preds_val.csv") for d in sorted((WS / "runs").glob(f"*_baseline_{v}_s*"))])
    pp = P.pred.value_counts(normalize=True).sort_index(); gp = P.label.value_counts(normalize=True).sort_index()
    prec = {c: ((P.pred == c) & (P.label == c)).sum() / max((P.pred == c).sum(), 1) for c in range(len(ads))}
    print(f"  {v}: " + "; ".join(f"{ads[c]} tahmin {pp.get(c, 0):.3f} / gercek {gp[c]:.3f} kesinlik {prec[c]:.3f}" for c in range(len(ads))))
