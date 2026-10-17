"""Tur 5 kapanış tahlili: H11 (kmeanstam = alt örneklemsiz k-means, tur5c) ↔ ebeveyn kmeans s10–19.
Ön-kayıtlı karar kuralı kart H11 "Öldürme kuralı" ile birebir. Yalnız val; test dosyaları
(preds_test_kilitli.csv, test_kilitli.json, test.parquet) OKUNMAZ. GPU kullanılmaz.
Çıktı: sonuclar/analiz_cache/tahlil_tur5_h11.json + stdout."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, glob
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, ttest_rel, levene

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
S = list(range(10, 20)); S0 = list(range(10))
V = ["cr", "trec", "agnews"]
SINIF = {"cr": ["neg", "poz"], "trec": ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"],
         "agnews": ["World", "Sports", "Business", "Sci/Tech"]}


def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = [x for x in d if (Path(x) / "metrics.json").exists()]
    return Path(sorted(d)[-1])


def jl(p): return json.load(open(p, encoding="utf-8"))
def met(p): return jl(p / "metrics.json")
def cfg(p): return jl(p / "config.json")
def sec(p): return jl(p / "secim.json")
def jacc(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); cur = 0
    for k, i in enumerate(o): cur = max(cur, min(1, (m - k) * ps[i])); adj[i] = cur
    return adj


def boot(d, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ece(p, bins=15):
    df = pd.read_csv(p / "preds_val.csv")
    pc = df[[c for c in df.columns if c.startswith("proba_")]].to_numpy()
    conf = pc.max(1); acc = (df.pred.to_numpy() == df.label.to_numpy()).astype(float)
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def j(o):
    if isinstance(o, dict): return {str(k): j(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)): return [j(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    return o


out = {}; zall = []; pt = []; pw = []
for v in V:
    kt = {s: run(f"kmeanstam_{v}", s) for s in S}
    km = {s: R / cfg(kt[s])["ebeveyn"] for s in S}
    ebeveyn_ok = all(km[s].name.split("_", 1)[1] == f"kmeans_{v}_s{s}" for s in S)
    a_t = np.array([met(kt[s])["val_accuracy"] for s in S]); a_k = np.array([met(km[s])["val_accuracy"] for s in S])
    r20 = np.array([met(run(f"baseline_{v}", s))["val_accuracy"] for s in S0] +
                   [met(run(f"rastgele_taze_{v}", s))["val_accuracy"] for s in S])
    H = a_t - a_k; zs = a_k.std(ddof=1); zall += list(H / zs)
    p_t = ttest_rel(a_t, a_k).pvalue; p_w = wilcoxon(a_t, a_k).pvalue if np.any(H != 0) else 1.0
    pt.append(p_t); pw.append(p_w)
    # (0b) tek değişken: m == P, k == 8 ; kmeans tarafında P aynı mı
    ob = []
    for s in S:
        tt, tk = sec(kt[s])["tani"], sec(km[s])["tani"]
        ob.append(dict(seed=s, k=tt.get("k"), oran=tt.get("alt_orneklem_orani"),
                       m_eq_P=all(c["m"] == c["P"] for c in tt["sinif"].values()),
                       P_ayni_kmeans=all(tt["sinif"][c]["P"] == tk["sinif"][c]["P"] for c in tt["sinif"]),
                       m_kmeans=[tk["sinif"][c]["m"] for c in tk["sinif"]], m_tam=[tt["sinif"][c]["m"] for c in tt["sinif"]],
                       sinif_basina=sorted(set(sec(kt[s])["sinif_basina"].values())),
                       tekrarsiz=len(set(sec(kt[s])["havuz_idx"])) == len(sec(kt[s])["havuz_idx"])))
    sel = {s: sec(kt[s])["havuz_idx"] for s in S}; selk = {s: sec(km[s])["havuz_idx"] for s in S}
    jac = [jacc(sel[a], sel[b]) for a, b in combinations(S, 2)]
    jac_k = [jacc(selk[a], selk[b]) for a, b in combinations(S, 2)]
    ayni_ikili = sum(set(sel[a]) == set(sel[b]) for a, b in combinations(S, 2))
    kes = [len(set(sel[s]) & set(selk[s])) for s in S]
    # tüm seed'lerde seçilen benzersiz örnek sayısı
    benz = len(set().union(*[set(x) for x in sel.values()])); benz_k = len(set().union(*[set(x) for x in selk.values()]))
    sin = {}
    for i, ad in enumerate(SINIF[v]):
        g = lambda rr: np.array([met(rr[s])["alt_grup"][f"sinif_{i}"] for s in S])
        d = g(kt) - g(km)
        sin[ad] = dict(tam=g(kt).mean(), kmeans=g(km).mean(), fark=d.mean(),
                       p_w=(wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
    mc = lambda rr: float(np.mean([np.mean([np.mean(x["merkez_cos"]) for x in sec(rr[s])["tani"]["sinif"].values()]) for s in S]))
    mean_m = lambda rr, k: float(np.mean([met(rr[s])[k] for s in S]))
    out[v] = dict(tam=a_t.mean(), kmeans=a_k.mean(), R20=r20.mean(), H=H.mean(), H_ga=boot(H), H_ciftler=list(np.round(H, 4)),
                  tam_kazanir=int((H > 0).sum()), esit=int((H == 0).sum()), p_t=p_t, p_w=p_w,
                  tam_eksi_R20=a_t.mean() - r20.mean(),
                  std=dict(tam=a_t.std(ddof=1), kmeans=zs, R20=r20.std(ddof=1)),
                  std_oran_k=a_t.std(ddof=1) / zs, std_oran_R20=a_t.std(ddof=1) / r20.std(ddof=1),
                  brown_forsythe_p=levene(a_t, a_k, center="median").pvalue,
                  min=dict(tam=a_t.min(), kmeans=a_k.min()), max=dict(tam=a_t.max(), kmeans=a_k.max()),
                  jaccard_tam=float(np.mean(jac)), jaccard_tam_max=float(np.max(jac)), jaccard_kmeans=float(np.mean(jac_k)),
                  ayni_ikili_kume=int(ayni_ikili), ayni_seed_kesisim=kes, ayni_seed_kesisim_ort=float(np.mean(kes)),
                  n_sec=len(sel[10]), benzersiz_10seed=dict(tam=benz, kmeans=benz_k),
                  merkez_cos=dict(tam=mc(kt), kmeans=mc(km)),
                  f1=dict(tam=mean_m(kt, "val_macro_f1"), kmeans=mean_m(km, "val_macro_f1")),
                  ece=dict(tam=float(np.mean([ece(kt[s]) for s in S])), kmeans=float(np.mean([ece(km[s]) for s in S]))),
                  sinif=sin, secim_sn=dict(tam=mean_m(kt, "secim_sure_sn"), kmeans=mean_m(km, "secim_sure_sn")),
                  egitim_sn=dict(tam=mean_m(kt, "egitim_sure_sn"), kmeans=mean_m(km, "egitim_sure_sn")),
                  toplam_sn=float(np.sum([met(kt[s])["toplam_sure_sn"] for s in S])),
                  vram_max=max(met(kt[s])["max_vram_mb"] for s in S), ebeveyn_ok=ebeveyn_ok,
                  ob_ozet=dict(k=sorted({o["k"] for o in ob}), oran=sorted({o["oran"] for o in ob}),
                               m_eq_P=sum(o["m_eq_P"] for o in ob), P_ayni=sum(o["P_ayni_kmeans"] for o in ob),
                               tekrarsiz=sum(o["tekrarsiz"] for o in ob), sinif_basina=sorted({x for o in ob for x in o["sinif_basina"]}),
                               m_kmeans=ob[0]["m_kmeans"], m_tam=ob[0]["m_tam"]),
                  runlar=[kt[s].name for s in S])
ht, hw = holm(pt), holm(pw)
for i, v in enumerate(V): out[v]["p_t_holm"], out[v]["p_w_holm"] = ht[i], hw[i]
Hbar = float(np.mean([out[v]["H"] for v in V]))
zp = wilcoxon(zall).pvalue
out["_toplu"] = dict(Hbar=Hbar, z_wilcoxon_p=zp, n=len(zall), z_ort=float(np.mean(zall)))
tavan = [f"{v}:H>3" for v in V if out[v]["H"] > 0.03] + (["CR>=0.909"] if out["cr"]["tam"] >= 0.909 else []) + \
        (["AG>=0.880"] if out["agnews"]["tam"] >= 0.880 else []) + (["TREC-R20>4"] if out["trec"]["tam_eksi_R20"] > 0.04 else []) + \
        [f"{v}:std/R20<0.30" + ("(yari-deterministik)" if out[v]["jaccard_tam"] > 0.25 else "") for v in V if out[v]["std_oran_R20"] < 0.30]
out["_karar"] = dict(tavan=tavan,
                     BEDELLI=bool(Hbar >= 0.005 and zp < 0.05 and all(out[v]["H"] > -0.01 for v in V)),
                     BEDELSIZ=bool(-0.005 < Hbar < 0.005),
                     YARARLI=bool(Hbar <= -0.005 and zp < 0.05))
(WS / "sonuclar" / "analiz_cache" / "tahlil_tur5_h11.json").write_text(json.dumps(j(out), ensure_ascii=False, indent=1), encoding="utf-8")
for v in V:
    o = out[v]
    print(f"{v}: tam {o['tam']:.4f} km {o['kmeans']:.4f} R20 {o['R20']:.4f} H {100*o['H']:+.2f} GA[{100*o['H_ga'][0]:+.2f},{100*o['H_ga'][1]:+.2f}] "
          f"t>k {o['tam_kazanir']}/10 (esit {o['esit']}) p_t {o['p_t']:.3g} (Holm {o['p_t_holm']:.3g}) p_w {o['p_w']:.3g} (Holm {o['p_w_holm']:.3g})")
    print(f"   std tam {100*o['std']['tam']:.2f} km {100*o['std']['kmeans']:.2f} R20 {100*o['std']['R20']:.2f} oran_k {o['std_oran_k']:.2f} oran_R20 {o['std_oran_R20']:.2f} BF p {o['brown_forsythe_p']:.3g} "
          f"min tam {o['min']['tam']:.4f} km {o['min']['kmeans']:.4f}")
    print(f"   Jaccard tam {o['jaccard_tam']:.3f} (maks {o['jaccard_tam_max']:.3f}) km {o['jaccard_kmeans']:.3f}; ayni ikili {o['ayni_ikili_kume']}; ayni-seed kesisim ort {o['ayni_seed_kesisim_ort']:.2f}/{o['n_sec']} {o['ayni_seed_kesisim']}; benzersiz {o['benzersiz_10seed']}")
    print(f"   merkez_cos {o['merkez_cos']}; f1 {o['f1']}; ece {o['ece']}; secim_sn {o['secim_sn']}; egitim_sn {o['egitim_sn']}; vram {o['vram_max']}; toplam_sn {o['toplam_sn']:.0f}")
    print(f"   ob {o['ob_ozet']}; ebeveyn_ok {o['ebeveyn_ok']}; R20-fark {100*o['tam_eksi_R20']:+.2f}")
    print("   sinif " + "; ".join(f"{k}: {x['tam']:.3f}/{x['kmeans']:.3f} ({100*x['fark']:+.1f}, p {x['p_w']:.2g})" for k, x in o["sinif"].items()))
print("TOPLU", out["_toplu"]); print("KARAR", out["_karar"])
