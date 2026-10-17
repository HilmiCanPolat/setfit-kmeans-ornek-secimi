"""H12 kart "Yan etkiler" GPU'suz bulgusu: vekil skoru (H02 tanımı; LogReg C=1, max_iter=1000, dondurulmuş MPNet
önbellek gömmesi, R \\ S doğruluğu) — kmeans / kmeansrast / tipik8 / K0 kümelerinin s10–19 skoru, rastgele aday dağılımındaki
yüzdeliği (vekil8 s0–9 tani.skorlar) ve τ_v (esik.json) altındaki oran; skor ↔ val ilişkisi (yalnız analiz; seçimde val yok).
Önbellek dışı örneği olan küme (AG K0) atlanır. Test OKUNMAZ. Çıktı: analiz_cache/tahlil_tur4_h12_vekil.json."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = [x for x in d if (Path(x) / "metrics.json").exists()]
    return Path(sorted(d)[-1]) if d else None
esik = json.load(open(WS / "varyantlar" / "kmeansvret" / "esik.json", encoding="utf-8"))["esik"]
out = {}
for v in ["sst2", "cr", "trec", "agnews"]:
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet", columns=["label"]).reset_index(drop=True)
    z = np.load(WS / "varyantlar" / "_ortak" / "cache" / f"gomme_havuz_{v}.npz"); konum = {int(i): k for k, i in enumerate(z["idx"])}
    r = z["ref_idx"]; RE = z["emb"][[konum[int(i)] for i in r]]; ry = havuz.label.values[r]
    rast = np.concatenate([json.load(open(run(f"vekil8_{v}", s) / "secim.json", encoding="utf-8"))["tani"]["skorlar"] for s in range(10)])
    tau = esik[v]["tau"]; out[v] = {"tau": tau}
    for kol in ["kmeans", "kmeansrast", "tipik8", "rastgele_taze"]:
        sk, va, atla = [], [], 0
        for s in range(10, 20):
            p = run(f"{kol}_{v}", s)
            if p is None: break
            A = json.load(open(p / "secim.json", encoding="utf-8"))["havuz_idx"]
            if any(int(i) not in konum for i in A): atla += 1; continue
            E = z["emb"][[konum[int(i)] for i in A]]; y = havuz.label.values[A]; m = ~np.isin(r, A)
            sk.append(float(np.mean(LogisticRegression(max_iter=1000).fit(E, y).predict(RE[m]) == ry[m])))
            va.append(json.load(open(p / "metrics.json", encoding="utf-8"))["val_accuracy"])
        if not sk: continue
        sk = np.array(sk); yuz = [float((rast < x).mean() * 100) for x in sk]
        out[v][kol] = dict(n=len(sk), atlanan=atla, skor_ort=sk.mean(), skor_min=sk.min(), yuzdelik_medyan=float(np.median(yuz)),
                           yuzdelik_min=float(np.min(yuz)), tau_alti=int((sk < tau).sum()), val_ort=float(np.mean(va)),
                           rho_val=(float(spearmanr(sk, va).correlation) if len(sk) > 3 else None))
    # 2×2 hücre düzeyi: hücre ortalaması vekil ↔ val
(WS / "sonuclar" / "analiz_cache" / "tahlil_tur4_h12_vekil.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
for v, d in out.items():
    print(v, "tau %.4f" % d["tau"])
    for kol, e in d.items():
        if kol == "tau": continue
        print("  %-14s n=%d atla=%d skor %.4f (min %.4f) yüzdelik med %.1f min %.1f τ-altı %d | val %.4f ρ %s" % (
            kol, e["n"], e["atlanan"], e["skor_ort"], e["skor_min"], e["yuzdelik_medyan"], e["yuzdelik_min"], e["tau_alti"], e["val_ort"],
            "—" if e["rho_val"] is None else "%.2f" % e["rho_val"]))
