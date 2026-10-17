# -*- coding: utf-8 -*-
"""Tur 6 tek-koşum İHLAL teşhisi: kcenter_cr s11 (val 0.6361 < alt sınır 0.7169).
Eğitimsiz, CPU, model YÜKLENMEZ (yalnız varyantlar/_ortak/cache MPNet havuz önbelleği).
Test dosyaları (test.parquet, preds_test_kilitli.csv, test_kilitli.json) OKUNMAZ. val.parquet yalnız ∩val metin kesişimi için.
Sorular: (a) seçim doğru mu (8/sınıf, tekrarsız, etiket, ∩val, kart tanımı yeniden hesap), (b) sabit tahmin / NaN,
(c) seçilen örnekler uç mu (merkez kosinüsü, sınıflar arası marj, uzunluk) ve s11 diğer seed'lerden ne kadar uç,
(d) seçilen prototiplerle eğitimsiz en-yakın-merkez vekil doğruluğu (havuz R'de; val değil) — seçim kalitesinin eğitim öncesi göstergesi.
Çıktı: sonuclar/analiz_cache/teshis_tur6_kcenter_cr.json + stdout."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
sys.path.insert(0, str(WS / "varyantlar" / "_ortak"))
import gomme  # noqa: E402

S = list(range(10, 20)); V = "cr"


def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = [x for x in d if (Path(x) / "metrics.json").exists()]
    return Path(sorted(d)[-1])


def jl(p): return json.load(open(p, encoding="utf-8"))


havuz = pd.read_parquet(WS / "data" / V / "pool.parquet").reset_index(drop=True)
val = pd.read_parquet(WS / "data" / V / "val.parquet")
valset = set(val.text.str.strip().str.lower())
M, sin, ER, yR = gomme.sinif_merkezleri(V, havuz)
z = gomme.yukle(V)
rid = z["ref_idx"]
lens_all = havuz.text.str.split().str.len()


def analiz(var, s):
    d = run(var, s); m = jl(d / "metrics.json"); sj = jl(d / "secim.json")
    idx = np.array(sj["havuz_idx"]); y = np.array(sj["etiketler"])
    E, _ = gomme.gom(V, havuz, idx)
    own = np.array([E[i] @ M[y[i]] for i in range(len(idx))]); oth = np.array([E[i] @ M[1 - y[i]] for i in range(len(idx))])
    marj = own - oth
    pv = pd.read_csv(d / "preds_val.csv"); pc = pv[[c for c in pv.columns if c.startswith("proba_")]].to_numpy()
    # eğitimsiz en-yakın-merkez vekil: seçilen sınıf ortalamaları ile R (seçilenler hariç) sınıflandırma
    pm = np.stack([E[y == c].mean(0) for c in (0, 1)]); pm /= np.linalg.norm(pm, axis=1, keepdims=True)
    mask = ~np.isin(rid, idx)
    vek = float(((ER[mask] @ pm.T).argmax(1) == yR[mask]).mean())
    # seçilen sınıf merkezlerinin havuz merkezine hizası
    hiza = [float(pm[c] @ M[c]) for c in (0, 1)]
    etiket_ok = bool(np.all(havuz.label.values[idx] == y))
    return dict(run=d.name, val=m["val_accuracy"], f1=m["val_macro_f1"], alt=m["alt_grup"],
                sinif_basina=sj["sinif_basina"], tekrarsiz=len(set(idx)) == len(idx), etiket_ok=etiket_ok,
                val_kesisim=int(sum(havuz.text[i].strip().lower() in valset for i in idx)),
                nan=int(np.isnan(pc).sum()), poz_oran=float((pv.pred == 1).mean()), tek_sinif=pv.pred.nunique() == 1,
                proba_std=float(pc[:, 1].std()), merkez_cos_ort=float(own.mean()), merkez_cos_min=float(own.min()),
                marj_ort=float(marj.mean()), marj_negatif=int((marj < 0).sum()),
                marj_neg_sinif=[int((marj[y == c] < 0).sum()) for c in (0, 1)],
                uzunluk_ort=float(lens_all[idx].mean()), uzunluk_min=int(lens_all[idx].min()),
                vekil_ncm=vek, hiza=hiza, metin=[(int(y[i]), round(float(own[i]), 3), round(float(marj[i]), 3), havuz.text[idx[i]][:110]) for i in range(len(idx))])


out = {k: {s: analiz(f"{k}_{V}", s) for s in S} for k in ("kcenter", "kmeans", "rastgele_taze")}
print(f"havuz uzunluk ortalaması {lens_all.mean():.1f} kelime; R merkez cos ortalaması (kendi sınıfı) "
      f"{np.mean([ER[i] @ M[yR[i]] for i in range(len(yR))]):.3f}; R marj<0 oranı {np.mean([(ER[i] @ M[yR[i]] - ER[i] @ M[1-yR[i]]) < 0 for i in range(len(yR))]):.3f}")
for k in out:
    print(f"\n== {k}_cr ==")
    print(" s   val    f1    acc0  acc1  pozT  nan tek  mcos  mcosmin marj  marj<0(n,p) uzun umin vekil hiza0 hiza1 ∩val 8/s etk")
    for s in S:
        o = out[k][s]
        print(f" {s} {o['val']:.4f} {o['f1']:.3f} {o['alt']['sinif_0']:.3f} {o['alt']['sinif_1']:.3f} {o['poz_oran']:.3f} {o['nan']} {int(o['tek_sinif'])} "
              f"{o['merkez_cos_ort']:.3f} {o['merkez_cos_min']:.3f} {o['marj_ort']:+.3f} {o['marj_negatif']}{o['marj_neg_sinif']} "
              f"{o['uzunluk_ort']:5.1f} {o['uzunluk_min']:3d} {o['vekil_ncm']:.3f} {o['hiza'][0]:.3f} {o['hiza'][1]:.3f} {o['val_kesisim']} "
              f"{sorted(set(o['sinif_basina'].values()))} {int(o['etiket_ok'])}")
kc = out["kcenter"]
vals = np.array([kc[s]["val"] for s in S])
for key in ("vekil_ncm", "marj_ort", "marj_negatif", "merkez_cos_ort", "uzunluk_ort"):
    x = np.array([kc[s][key] for s in S])
    print(f"kcenter_cr Spearman({key}, val) = {spearmanr(x, vals)[0]:+.2f}; s11 sırası (küçükten) {int(pd.Series(x).rank()[1])}/10")
print("\n== kcenter_cr s11 seçilen metinler (etiket, merkez_cos, marj) ==")
for t in kc[11]["metin"]: print("  ", t)
print("\n== kcenter_cr s11 en kötü/ en iyi vekil karşılaştırması; kmeans/K0 s11 ==")
for k in out: print(f"  {k} s11 val {out[k][11]['val']:.4f} vekil {out[k][11]['vekil_ncm']:.3f} marj {out[k][11]['marj_ort']:+.3f}")
(WS / "sonuclar" / "analiz_cache" / "teshis_tur6_kcenter_cr.json").write_text(
    json.dumps({k: {str(s): v for s, v in d.items()} for k, d in out.items()}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
