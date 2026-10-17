# -*- coding: utf-8 -*-
"""Tur 6 tahlili (dış baseline, hakem M7): H17 typiclust ↔ kmeans / K0, H18 kcenter ↔ K0 / kmeans. s10–19, eşli, n = 10.
Ön-kayıtlı karar kuralları kart H17/H18 "Öldürme kuralı" ile birebir. Yalnız val; test dosyaları
(preds_test_kilitli.csv, test_kilitli.json, test.parquet) OKUNMAZ. GPU kullanılmaz.
Seçim doğruluğu (alt_hash/kume_hash yeniden hesap, ∩val, açgözlü adım) varyantlar/_ortak/denetim/secim_denetimi_tur6_<v>.json'dan okunur.
Çıktı: sonuclar/analiz_cache/tahlil_tur6.json + stdout."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob, json, re
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, ttest_rel

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
S = list(range(10, 20)); V = ["sst2", "cr", "trec", "agnews"]
SINIF = {"sst2": ["neg", "poz"], "cr": ["neg", "poz"], "trec": ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"],
         "agnews": ["World", "Sports", "Business", "Sci/Tech"]}


def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = [x for x in d if (Path(x) / "metrics.json").exists() and (Path(x) / ".done").exists()
         and json.load(open(Path(x) / ".done", encoding="utf-8")).get("rc") == 0]
    return Path(sorted(d)[-1]) if d else None


def jl(p): return json.load(open(p, encoding="utf-8"))
def met(p): return jl(p / "metrics.json")
def sec(p): return jl(p / "secim.json")
def jacc(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)
def wil(d): d = np.asarray(d); return float(wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0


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


TREC_SABLON = re.compile(r"^(how many|what is|what are|who is|who was|when did|where is)\b", re.I)
havuz = {v: pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True) for v in V}
KOL = ["typiclust", "kcenter", "kmeans", "rastgele_taze", "kmeansrast", "tipik8"]
runs = {v: {k: {s: run(f"{k}_{v}", s) for s in S} for k in KOL} for v in V}
acc = {v: {k: np.array([met(runs[v][k][s])["val_accuracy"] if runs[v][k][s] else np.nan for s in S]) for k in KOL} for v in V}


def secim_ozet(v, k):
    rr = runs[v][k]; out = dict(uzunluk=[], merkez_cos=[], sablon=[])
    for s in S:
        sj = sec(rr[s]); idx = sj["havuz_idx"]; t = havuz[v].text.values[idx]
        out["uzunluk"].append(np.mean([len(x.split()) for x in t]))
        if v == "trec": out["sablon"].append(np.mean([bool(TREC_SABLON.match(x.strip())) for x in t]))
        mc = [np.mean(c["merkez_cos"]) for c in ((sj.get("tani") or {}).get("sinif") or {}).values() if "merkez_cos" in c]
        if mc: out["merkez_cos"].append(np.mean(mc))
    return {kk: (float(np.mean(x)) if x else None) for kk, x in out.items()}


res = {"H17": {}, "H18": {}}
den = {v: jl(WS / "varyantlar" / "_ortak" / "denetim" / f"secim_denetimi_tur6_{v}.json") for v in V}
for kart, kol, ana, ikinci in [("H17", "typiclust", "kmeans", "rastgele_taze"), ("H18", "kcenter", "rastgele_taze", "kmeans")]:
    zall = []; fam = {"ana": dict(pt=[], pw=[]), "ikinci": dict(pt=[], pw=[])}
    for v in V:
        a = acc[v]; n = int(np.sum(~np.isnan(a[kol])))
        d_ana = a[kol] - a[ana]                       # H17: Y_v = typ - kmeans ; H18: K_v = kc - K0
        d_ik = (a[kol] - a[ikinci]) if kart == "H17" else (a[ikinci] - a[kol])   # H17: D_v = typ - K0 ; H18: M_v = kmeans - kc
        zs = np.nanstd(a[ana], ddof=1); zall += list(d_ana / zs)
        o = dict(n=n, ort=dict((k, float(np.mean(a[k]))) for k in KOL), std=float(np.std(a[kol], ddof=1)),
                 min=float(a[kol].min()), ana=float(d_ana.mean()), ana_ga=boot(d_ana), ana_kazanir=int((d_ana > 1e-12).sum()),
                 ana_esit=int((np.abs(d_ana) <= 1e-12).sum()), ana_pt=float(ttest_rel(a[kol], a[ana]).pvalue), ana_pw=wil(d_ana),
                 ik=float(d_ik.mean()), ik_ga=boot(d_ik), ik_pt=float(ttest_rel(a[kol], a[ikinci]).pvalue), ik_pw=wil(d_ik),
                 ciftler=list(np.round(100 * d_ana, 2)))
        for f, key in (("ana", "ana"), ("ikinci", "ik")):
            fam[f]["pt"].append(o[f"{key}_pt"]); fam[f]["pw"].append(o[f"{key}_pw"])
        # sınıf kırılımı (kol vs ana, kol vs ikinci)
        sin = {}
        for i, ad in enumerate(SINIF[v]):
            g = lambda k: np.array([met(runs[v][k][s])["alt_grup"][f"sinif_{i}"] for s in S])
            sin[ad] = dict(kol=float(g(kol).mean()), ana=float(g(ana).mean()), ikinci=float(g(ikinci).mean()),
                           fark_ana=float((g(kol) - g(ana)).mean()), p_w_ana=wil(g(kol) - g(ana)),
                           fark_ik=float((g(kol) - g(ikinci)).mean()))
        o["sinif"] = sin
        mm = lambda k, key: float(np.mean([met(runs[v][k][s])[key] for s in S]))
        o["f1"] = {k: mm(k, "val_macro_f1") for k in (kol, ana, ikinci)}
        o["ece"] = {k: float(np.mean([ece(runs[v][k][s]) for s in S])) for k in (kol, ana, ikinci)}
        o["sure"] = dict(secim=mm(kol, "secim_sure_sn"), egitim=mm(kol, "egitim_sure_sn"), egitim_kmeans=mm("kmeans", "egitim_sure_sn"),
                         toplam=float(np.sum([met(runs[v][kol][s])["toplam_sure_sn"] for s in S])),
                         vram=max(met(runs[v][kol][s])["max_vram_mb"] for s in S),
                         grad_ckpt=sorted({met(runs[v][kol][s]).get("grad_ckpt") for s in S}))
        o["secim"] = {k: secim_ozet(v, k) for k in (kol, "kmeans", "rastgele_taze")}
        sel = {s: sec(runs[v][kol][s])["havuz_idx"] for s in S}
        o["jaccard"] = float(np.mean([jacc(sel[x], sel[y]) for x, y in combinations(S, 2)]))
        o["ayni_ikili"] = int(sum(set(sel[x]) == set(sel[y]) for x, y in combinations(S, 2)))
        o["kmeans_ortak"] = den[v][kol]["kmeans_ortak"]
        o["kmeans_birebir"] = den[v][kol]["kmeans_ile_birebir"]
        o["denetim"] = [b for b in den[v]["bulgular"] if b[1].startswith(kol)]
        o["denetim_ihlal"] = sum(b[0] != "OK" for b in den[v]["bulgular"])
        # (0b) alt_hash typiclust == kcenter (aynı alt örneklem kod yolu); kume_boylari typiclust == kmeans
        ab = []
        for s in S:
            tt = sec(runs[v]["typiclust"][s])["tani"]["sinif"]; tk = sec(runs[v]["kcenter"][s])["tani"]["sinif"]
            tm = sec(runs[v]["kmeans"][s])["tani"]["sinif"]
            ab.append(all(tt[c]["alt_hash"] == tk[c]["alt_hash"] for c in tt) and
                      all(tt[c].get("kume_boylari") == tm[c].get("kume_boylari") for c in tt))
        o["ob_tutarli"] = int(sum(ab))
        o["bitbit_ebeveyn"] = int(np.sum(np.abs(a[kol] - a[ana]) <= 1e-12))
        res[kart][v] = o
    for f, key in (("ana", "ana"), ("ikinci", "ik")):
        ht, hw = holm(fam[f]["pt"]), holm(fam[f]["pw"])
        for i, v in enumerate(V): res[kart][v][f"{key}_pt_holm"], res[kart][v][f"{key}_pw_holm"] = ht[i], hw[i]
    bar = float(np.mean([res[kart][v]["ana"] for v in V])); zall = np.array(zall)
    zp = float(wilcoxon(zall).pvalue)
    ikbar = float(np.mean([res[kart][v]["ik"] for v in V]))
    # toplu ikincil (z: H17 D ailesi kmeans std'si yerine K0 std; H18 M ailesi kmeans std) — bilgi amaçlı
    zik = []
    for v in V:
        a = acc[v]; d_ik = (a[kol] - a[ikinci]) if kart == "H17" else (a[ikinci] - a[kol]); zik += list(d_ik / np.std(a[ikinci], ddof=1))
    res[kart]["_toplu"] = dict(bar=bar, z_ort=float(zall.mean()), z_wilcoxon_p=zp, n=len(zall),
                              ik_bar=ikbar, ik_z_wilcoxon_p=float(wilcoxon(zik).pvalue), n_min=min(res[kart][v]["n"] for v in V))

# --- ön-kayıtlı kararlar ---
h = res["H17"]; T = h["_toplu"]; Y = {v: h[v]["ana"] for v in V}
tav17 = [f"{v}:Y>3" for v in V if Y[v] > 0.03] + (["CR>=0.909"] if h["cr"]["ort"]["typiclust"] >= 0.909 else []) + \
        (["AG>=0.880"] if h["agnews"]["ort"]["typiclust"] >= 0.880 else []) + (["TREC>0.8238"] if h["trec"]["ort"]["typiclust"] > 0.8238 else []) + \
        (["SST2>0.9156"] if h["sst2"]["ort"]["typiclust"] > 0.9156 else [])
holm_any_t = any(h[v]["ana_pt_holm"] < 0.05 for v in V); holm_any_w = any(h[v]["ana_pw_holm"] < 0.05 for v in V)
k17 = dict(tavan=tav17, yetersiz=T["n_min"] < 10,
           TYPICLUST_USTUN=bool(T["bar"] >= 0.005 and T["z_wilcoxon_p"] < 0.05 and T["z_ort"] > 0 and all(Y[v] > -0.01 for v in V)),
           DENK_t=bool(abs(T["bar"]) < 0.005 and not holm_any_t), DENK_w=bool(abs(T["bar"]) < 0.005 and not holm_any_w),
           KMEANS_USTUN=bool(T["bar"] <= -0.005 and T["z_wilcoxon_p"] < 0.05 and T["z_ort"] < 0))
k17["karar"] = ("İNCELE (görülmemiş)" if tav17 else "YETERSİZ" if k17["yetersiz"] else "TYPICLUST ÜSTÜN" if k17["TYPICLUST_USTUN"]
                else "DENK" if (k17["DENK_t"] and k17["DENK_w"]) else "KMEANS ÜSTÜN" if k17["KMEANS_USTUN"] else "KARMA")
h["_karar"] = k17

h = res["H18"]; T = h["_toplu"]; K = {v: h[v]["ana"] for v in V}
tav18 = [f"{v}:K>4" for v in V if K[v] > 0.04] + (["CR>=0.909"] if h["cr"]["ort"]["kcenter"] >= 0.909 else []) + \
        (["AG>=0.880"] if h["agnews"]["ort"]["kcenter"] >= 0.880 else []) + (["TREC>0.8210"] if h["trec"]["ort"]["kcenter"] > 0.8210 else []) + \
        (["SST2>0.9258"] if h["sst2"]["ort"]["kcenter"] > 0.9258 else [])
neg_t = sum(h[v]["ana_pt_holm"] < 0.05 and K[v] < 0 for v in V); neg_w = sum(h[v]["ana_pw_holm"] < 0.05 and K[v] < 0 for v in V)
k18 = dict(tavan=tav18, yetersiz=T["n_min"] < 10, holm_neg_t=neg_t, holm_neg_w=neg_w,
           DOGRULANDI_t=bool(T["bar"] <= -0.01 and T["z_wilcoxon_p"] < 0.05 and T["z_ort"] < 0 and neg_t >= 2),
           DOGRULANDI_w=bool(T["bar"] <= -0.01 and T["z_wilcoxon_p"] < 0.05 and T["z_ort"] < 0 and neg_w >= 2),
           NOTR=bool(abs(T["bar"]) < 0.01), YANLISLANDI=bool(T["bar"] >= 0.01 and T["z_wilcoxon_p"] < 0.05 and T["z_ort"] > 0),
           kmeans_gecer=bool(T["ik_bar"] > 0 and T["ik_z_wilcoxon_p"] < 0.05))
k18["karar"] = ("İNCELE (görülmemiş)" if tav18 else "YETERSİZ" if k18["yetersiz"] else
                "DOĞRULANDI" if (k18["DOGRULANDI_t"] and k18["DOGRULANDI_w"]) else "NÖTR" if k18["NOTR"] else
                "YANLIŞLANDI" if k18["YANLISLANDI"] else "KARMA")
h["_karar"] = k18

# 2x2 bağlam (cr/trec/agnews; sst2'de kmeansrast/tipik8 yok): K0 / kmeansrast / tipik8 / kmeans / typiclust / kcenter
res["ablasyon_2x2"] = {v: {k: (float(np.mean(acc[v][k])) if not np.any(np.isnan(acc[v][k])) else None) for k in KOL} for v in V}
(WS / "sonuclar" / "analiz_cache" / "tahlil_tur6.json").write_text(json.dumps(j(res), ensure_ascii=False, indent=1), encoding="utf-8")

for kart, kol, ana, ikinci, ad1, ad2 in [("H17", "typiclust", "kmeans", "rastgele_taze", "Y", "D"), ("H18", "kcenter", "rastgele_taze", "kmeans", "K", "M")]:
    print(f"\n===== {kart} {kol}: {ad1} = {kol}-{ana}, {ad2} = " + (f"{kol}-K0" if kart == "H17" else "kmeans-kcenter"))
    for v in V:
        o = res[kart][v]
        print(f"{v}: n {o['n']} ort {kol} {o['ort'][kol]:.4f} (std {100*o['std']:.2f}, min {o['min']:.4f}) km {o['ort']['kmeans']:.4f} K0 {o['ort']['rastgele_taze']:.4f} | "
              f"{ad1} {100*o['ana']:+.2f} GA[{100*o['ana_ga'][0]:+.2f},{100*o['ana_ga'][1]:+.2f}] kazanır {o['ana_kazanir']}/10 eşit {o['ana_esit']} "
              f"p_t {o['ana_pt']:.3g} (Holm {o['ana_pt_holm']:.3g}) p_w {o['ana_pw']:.3g} (Holm {o['ana_pw_holm']:.3g}) | "
              f"{ad2} {100*o['ik']:+.2f} GA[{100*o['ik_ga'][0]:+.2f},{100*o['ik_ga'][1]:+.2f}] p_t {o['ik_pt']:.3g} (Holm {o['ik_pt_holm']:.3g}) p_w {o['ik_pw']:.3g} (Holm {o['ik_pw_holm']:.3g})")
        print(f"   çiftler(puan) {o['ciftler']}; jaccard {o['jaccard']:.3f} aynı-ikili {o['ayni_ikili']}; kmeans ortak {o['kmeans_ortak']} birebir {o['kmeans_birebir']}; "
              f"0b tutarlı {o['ob_tutarli']}/10; denetim ihlal {o['denetim_ihlal']}; bit-bit ebeveyn {o['bitbit_ebeveyn']}")
        print(f"   f1 {{{', '.join(f'{k}: {x:.4f}' for k, x in o['f1'].items())}}} ece {{{', '.join(f'{k}: {x:.4f}' for k, x in o['ece'].items())}}}")
        print(f"   seçim {o['secim']}; süre {o['sure']}")
        print("   sınıf " + "; ".join(f"{k}: {x['kol']:.3f} vs {ana} {x['ana']:.3f} ({100*x['fark_ana']:+.1f}, p {x['p_w_ana']:.2g}) / {ikinci} {x['ikinci']:.3f} ({100*x['fark_ik']:+.1f})" for k, x in o["sinif"].items()))
    print("TOPLU", res[kart]["_toplu"]); print("KARAR", res[kart]["_karar"])
print("\n2x2 bağlam:", json.dumps(res["ablasyon_2x2"], indent=0))
