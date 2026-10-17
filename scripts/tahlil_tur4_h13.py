"""H13 (tur4b) ön-kayıtlı karar hesabı + TREC tavan kırılımı + sızıntı teyidi. Yalnız val; test OKUNMAZ."""
import json, glob, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, ttest_rel
WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
V = ["sst2", "cr", "trec", "agnews"]; S = range(10, 20)
def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = sorted(d)[-1]; return Path(d)
def met(p): return json.load(open(p / "metrics.json", encoding="utf-8"))
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); cur = 0
    for k, i in enumerate(o): cur = max(cur, min(1, (m - k) * ps[i])); adj[i] = cur
    return adj
out = {}; zall = []; pt = []; pw = []
for v in V:
    mr, mk, k0, kp = {}, {}, {}, {}
    for s in S:
        a = run(f"minilm_rastgele_{v}", s); b = run(f"minilm_kmeans_{v}", s)
        ca = json.load(open(a / "config.json", encoding="utf-8"))["ebeveyn"]; cb = json.load(open(b / "config.json", encoding="utf-8"))["ebeveyn"]
        mr[s], mk[s] = met(a), met(b); k0[s], kp[s] = met(R / ca), met(R / cb)
        # sızıntı teyidi (metin düzeyi): seçilen ∩ val
    acc = lambda d: np.array([d[s]["val_accuracy"] for s in S])
    r, k, r0, kk = acc(mr), acc(mk), acc(k0), acc(kp)
    G = k - r; Gm = kk - r0; zs = r.std(ddof=1)
    zall += list(G / zs)
    t = ttest_rel(k, r).pvalue; w = wilcoxon(k, r).pvalue; pt.append(t); pw.append(w)
    sinif = {c: (float(np.mean([mr[s]["alt_grup"][c] for s in S])), float(np.mean([mk[s]["alt_grup"][c] for s in S])),
                 float(np.mean([k0[s]["alt_grup"][c] for s in S])), float(np.mean([kp[s]["alt_grup"][c] for s in S]))) for c in mr[10]["alt_grup"]}
    out[v] = dict(minilm_rastgele=r.mean(), minilm_kmeans=k.mean(), K0=r0.mean(), mpnet_kmeans=kk.mean(),
                  Gm=G.mean(), G_mpnet=Gm.mean(), I=G.mean() - Gm.mean(), B=(r - r0).mean(), B_kmeans=(k - kk).mean(),
                  std_r=r.std(ddof=1), std_k=k.std(ddof=1), std_K0=r0.std(ddof=1), std_kmp=kk.std(ddof=1),
                  oran=k.std(ddof=1) / r.std(ddof=1), min_r=r.min(), min_k=k.min(), min_K0=r0.min(),
                  G_ciftler=list(np.round(G, 4)), kazanan=int((G > 0).sum()), p_t=t, p_w=w,
                  sure_minilm=float(np.mean([mr[s]["toplam_sure_sn"] for s in S])), sure_mpnet=float(np.mean([k0[s]["toplam_sure_sn"] for s in S])),
                  f1_r=float(np.mean([mr[s]["val_macro_f1"] for s in S])), f1_k=float(np.mean([mk[s]["val_macro_f1"] for s in S])),
                  sinif_r_k_K0_kmp=sinif)
ht, hw = holm(np.array(pt)), holm(np.array(pw))
for i, v in enumerate(V): out[v]["p_t_holm"], out[v]["p_w_holm"] = ht[i], hw[i]
Gbar = np.mean([out[v]["Gm"] for v in V])
zp = wilcoxon(zall).pvalue
out["_toplu"] = dict(Gbar_m=Gbar, Gbar_mpnet=np.mean([out[v]["G_mpnet"] for v in V]), z_wilcoxon_p=zp, n_cift=len(zall))
# sızıntı teyidi: seçilen metin ∩ val metin (TREC + hepsi)
lk = {}
for v in V:
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
    vt = set(pd.read_parquet(WS / "data" / v / "val.parquet")["text"].str.strip().str.lower())
    n = 0; tot = 0
    for kol in ["rastgele", "kmeans"]:
        for s in S:
            idx = json.load(open(run(f"minilm_{kol}_{v}", s) / "secim.json", encoding="utf-8"))["havuz_idx"]
            tx = havuz.loc[idx, "text"].str.strip().str.lower(); n += int(tx.isin(vt).sum()); tot += len(tx)
    lk[v] = (n, tot)
out["_sizinti_secilen_val_metin"] = lk
# karar (kart: Öldürme kuralı)
ihlal_tavan = [v for v in V if out[v]["Gm"] > (0.05 if v in ("cr", "agnews") else 0.04)]
tut = Gbar >= 0.005 and all(out[v]["Gm"] > -0.01 for v in V) and zp < 0.05
olu = Gbar < 0.0025
out["_karar_mekanik"] = dict(tavan_ihlal=ihlal_tavan, TUT_kosulu=bool(tut), OLDUR_kosulu=bool(olu))
def j(o):
    if isinstance(o, dict): return {k: j(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)): return [j(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
(WS / "sonuclar" / "analiz_cache" / "tahlil_tur4_h13.json").write_text(json.dumps(j(out), indent=1, ensure_ascii=False), encoding="utf-8")
for v in V:
    o = out[v]
    print(f"{v}: r {o['minilm_rastgele']:.4f} k {o['minilm_kmeans']:.4f} | K0 {o['K0']:.4f} kmp {o['mpnet_kmeans']:.4f} | G^m {100*o['Gm']:+.2f} G {100*o['G_mpnet']:+.2f} I {100*o['I']:+.2f} B {100*o['B']:+.2f} Bk {100*o['B_kmeans']:+.2f} | std r {o['std_r']:.4f} k {o['std_k']:.4f} K0 {o['std_K0']:.4f} kmp {o['std_kmp']:.4f} oran {o['oran']:.2f} | min r {o['min_r']:.4f} k {o['min_k']:.4f} K0 {o['min_K0']:.4f} | {o['kazanan']}/10 p_t {o['p_t']:.4f} (Holm {o['p_t_holm']:.4f}) p_w {o['p_w']:.4f} (Holm {o['p_w_holm']:.4f}) | f1 {o['f1_r']:.4f}/{o['f1_k']:.4f} | süre {o['sure_minilm']:.1f}/{o['sure_mpnet']:.1f}")
    print("   G çiftleri", o["G_ciftler"])
    for c, t in o["sinif_r_k_K0_kmp"].items(): print("   ", c, "r %.3f k %.3f | K0 %.3f kmp %.3f" % t)
print("TOPLU", out["_toplu"]); print("SIZINTI", lk); print("KARAR", out["_karar_mekanik"])
