# -*- coding: utf-8 -*-
"""Tur 2 tahlili (K4c, deney-tahlilci) — H03b (kmeans s10–19), H04 (kmeansrast), H05 (temizrast10).

Yalnız runs/*/{config.json,.done,metrics.json,secim.json,preds_val.csv} ve data/<v>/{pool,val}.parquet okunur.
TEST KİLİTLİ: test.parquet, preds_test_kilitli.csv, test_kilitli.json OKUNMAZ.
Ön-uçuş/duman (onucus_*, duman_*) varyant adı tam eşleşmesiyle dışlanır. Ağır gömme hesabı yok (CPU, hafif).
Çıktı: sonuclar/analiz_cache/tahlil_tur2_cikti.txt + tahlil_tur2.json
Koşum: env/.venv/Scripts/python.exe scripts/tahlil_tur2.py
"""
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
OUT = WS / "sonuclar" / "analiz_cache"
VERI = ["sst2", "cr", "trec", "agnews"]
SINIF_AD = {"trec": {0: "DESC", 1: "ENTY", 2: "ABBR", 3: "HUM", 4: "NUM", 5: "LOC"},
            "agnews": {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"},
            "cr": {0: "neg", 1: "pos"}, "sst2": {0: "neg", 1: "pos"}}
R20_DONUK = {"sst2": 0.8858, "cr": 0.8901, "trec": 0.7838, "agnews": 0.8290}  # tur 1'de dondurulmuş (kart)
TAVAN = {"cr": 0.909, "agnews": 0.880}  # val-kalibre (CR kullanıcı onaylı)
satirlar = []
J = {}


def yaz(*a):
    s = " ".join(str(x) for x in a)
    satirlar.append(s)
    print(s, flush=True)


# ── envanter
kayit = []
for d in sorted(RUNS.iterdir()):
    if not d.is_dir() or not (d / "config.json").exists():
        continue
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    done = json.loads((d / ".done").read_text(encoding="utf-8")) if (d / ".done").exists() else None
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else None
    kayit.append(dict(run=d.name, varyant=cfg["varyant"], seed=int(cfg["seed"]), kuyruk=cfg.get("kuyruk"),
                      asama=cfg.get("asama"), rc=None if done is None else done.get("rc"),
                      sure=None if done is None else done.get("sure_sn"), m=m, dir=d))
yaz(f"toplam koşum dizini: {len(kayit)}")
yaz(f"metrics.json'da test_* anahtarı olan koşum: {sum(1 for k in kayit if k['m'] and any(x.startswith('test') for x in k['m']))}")


def gecerli(var, seeds):
    r = {}
    for k in kayit:
        if k["varyant"] == var and k["seed"] in seeds and k["rc"] == 0 and k["m"] is not None:
            if k["seed"] in r:
                yaz(f"  UYARI: {var} s{k['seed']} birden çok geçerli koşum: {r[k['seed']]['run']} / {k['run']}")
            r[k["seed"]] = k
    if len(r) != len(seeds):
        yaz(f"  UYARI n≠{len(seeds)}: {var} n={len(r)}")
    return r


S0, S1 = list(range(10)), list(range(10, 20))
D = {}
for v in VERI:
    D[("baseline", v)] = gecerli(f"baseline_{v}", S0)
    D[("K0", v)] = gecerli(f"rastgele_taze_{v}", S1)
    D[("kmeans0", v)] = gecerli(f"kmeans_{v}", S0)
    D[("kmeans1", v)] = gecerli(f"kmeans_{v}", S1)
    D[("temiz10", v)] = gecerli(f"temiz10_{v}", S0)
for v in ["cr", "trec", "agnews"]:
    D[("kmeansrast", v)] = gecerli(f"kmeansrast_{v}", S1)
for v in ["cr", "agnews"]:
    D[("temizrast10", v)] = gecerli(f"temizrast10_{v}", S0)
yaz("kmeans s10–19 kuyrukları: " + str(sorted({D[('kmeans1', v)][s]['kuyruk'] for v in VERI for s in S1})))
yaz("kmeansrast/temizrast10 kuyrukları: " + str(sorted({D[(c, v)][s]['kuyruk'] for (c, v) in D if c in ('kmeansrast', 'temizrast10') for s in D[(c, v)]})))


def acc(key, seeds):
    return np.array([D[key][s]["m"]["val_accuracy"] for s in seeds])


def sec(key, s):
    return json.loads((D[key][s]["dir"] / "secim.json").read_text(encoding="utf-8"))


def holm(pd_):
    ks = sorted(pd_, key=lambda k: pd_[k]); m = len(ks); out = {}; run = 0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * pd_[k])); out[k] = run
    return out


def wil(d):
    nz = d[np.abs(d) > 1e-12]
    return float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0


def boot_oran(x, ref, eslesik, B=10000, seed=0):
    rng = np.random.default_rng(seed); o = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x)); j = i if eslesik else rng.integers(0, len(ref), len(ref))
        sr = ref[j].std(ddof=1)
        if sr > 0:
            o.append(x[i].std(ddof=1) / sr)
    return np.percentile(o, [2.5, 97.5]).tolist()


def boot_ci_ort(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)], [2.5, 97.5]).tolist()


# R20 = baseline s0–9 ∪ K0 s10–19 ; alt-küme dağılımı
R20, alt = {}, {}
for v in VERI:
    R20[v] = np.concatenate([acc(("baseline", v), S0), acc(("K0", v), S1)])
    combs = np.array(list(itertools.combinations(range(20), 10)), dtype=np.int8)
    X = R20[v][combs]
    alt[v] = dict(std=X.std(axis=1, ddof=1), min=X.min(axis=1), ort=X.mean(axis=1))
    yaz(f"R20 {v}: {R20[v].mean():.4f}±{R20[v].std(ddof=1):.4f} min {R20[v].min():.4f} (dondurulmuş {R20_DONUK[v]})")

# ══ H03b
yaz("\n══ H03b kmeans s10–19 ↔ K0 s10–19 (eşli) ve R20")
H3 = {}
for v in VERI:
    x = acc(("kmeans1", v), S1); k0 = acc(("K0", v), S1); d = x - k0
    t = stats.ttest_rel(x, k0)
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), D=d.mean() * 100, t_p=t.pvalue, w_p=wil(d),
             K=int((d > 1e-12).sum()), E=int((np.abs(d) <= 1e-12).sum()), L=int((d < -1e-12).sum()),
             dR=(x.mean() - R20_DONUK[v]) * 100, rR=x.std(ddof=1) / R20[v].std(ddof=1), rK0=x.std(ddof=1) / k0.std(ddof=1),
             rK0_ci=boot_oran(x, k0, True), p_std=float(np.mean(alt[v]["std"] <= x.std(ddof=1))),
             p_min=float(np.mean(alt[v]["min"] >= x.min())), min_fark_R20=(x.min() - R20[v].min()) * 100,
             ci_D=[c * 100 for c in boot_ci_ort(d)], runs=[D[("kmeans1", v)][s]["run"] for s in S1])
    H3[v] = r
h4t = holm({v: H3[v]["t_p"] for v in VERI}); h4w = holm({v: H3[v]["w_p"] for v in VERI})
for v in VERI:
    r = H3[v]; r["t_p_h4"] = h4t[v]; r["w_p_h4"] = h4w[v]
    yaz(f"  {v:7s} ort {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} | D̄ {r['D']:+.2f} [GA {r['ci_D'][0]:+.2f},{r['ci_D'][1]:+.2f}] t p={r['t_p']:.4f} (Holm4 {r['t_p_h4']:.4f}) "
        f"W p={r['w_p']:.4f} (Holm4 {r['w_p_h4']:.4f}) K/E/K {r['K']}/{r['E']}/{r['L']} | Δ^R {r['dR']:+.2f} | std/R20 {r['rR']:.2f} std/K0 {r['rK0']:.2f} "
        f"GA{[round(c, 2) for c in r['rK0_ci']]} | p_std {r['p_std']:.3f} p_min {r['p_min']:.3f} | min−R20min {r['min_fark_R20']:+.2f}")
Dt = np.mean([H3[v]["D"] for v in VERI]); DR = np.mean([H3[v]["dR"] for v in VERI])
zf = np.concatenate([(acc(("kmeans1", v), S1) - acc(("K0", v), S1)) / acc(("K0", v), S1).std(ddof=1) for v in VERI])
zp = wil(zf)
# alternatif z ölçeği (R20 std) — duyarlılık
zf2 = np.concatenate([(acc(("kmeans1", v), S1) - acc(("K0", v), S1)) / R20[v].std(ddof=1) for v in VERI])
yaz(f"  Δ̄_taze {Dt:+.3f} · Δ̄^R {DR:+.3f} · toplu z-Wilcoxon (K0 std ölçek) p={zp:.4f} · (R20 std ölçek) p={wil(zf2):.4f} · kazanılan {sum(H3[v]['K'] for v in VERI)}/40")
# Jaccard
jac = {}
for v in VERI:
    A = [set(sec(("kmeans1", v), s)["havuz_idx"]) for s in S1]
    B = [set(sec(("kmeans0", v), s)["havuz_idx"]) for s in S0]
    ji = [len(a & b) / len(a | b) for a, b in itertools.combinations(A, 2)]
    jc = [len(a & b) / len(a | b) for a in A for b in B]
    jac[v] = dict(ic=float(np.mean(ji)), ic_max=float(np.max(ji)), capraz=float(np.mean(jc)), capraz_max=float(np.max(jc)))
    yaz(f"  Jaccard {v}: s10–19 iç ort {jac[v]['ic']:.3f} (max {jac[v]['ic_max']:.3f}) · s0–9×s10–19 çapraz ort {jac[v]['capraz']:.3f} (max {jac[v]['capraz_max']:.3f})")
# Tavan tetikleri
yaz("  Tavan: " + "; ".join([f"CR ort {H3['cr']['ort']:.4f} vs 0.909", f"AG ort {H3['agnews']['ort']:.4f} vs 0.880",
                             f"SST-2 Δ^R {H3['sst2']['dR']:+.2f}", f"TREC Δ^R {H3['trec']['dR']:+.2f} (>+4?)",
                             "min std/R20 " + f"{min(H3[v]['rR'] for v in VERI):.2f} (<0.30?)"]))
# B yolu
b_ok = [v for v in ["cr", "trec", "agnews"] if H3[v]["p_std"] <= 0.10 and H3[v]["p_min"] <= 0.10]
yaz(f"  B yolu (p_std≤0.10 ve p_min≤0.10) sağlayan veriler: {b_ok}")
# sızıntı: seçilen ∩ val (normalize)
yaz("  Sızıntı: seçilen ∩ val (s10–19, normalize tam + alfanümerik)")


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def norm_sert(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


siz = {}
for v in VERI:
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
    val = pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True)
    vs1, vs2 = set(val.text.map(norm)), set(val.text.map(norm_sert))
    for kol, keys in [("kmeans1", S1), ("kmeansrast", S1), ("temizrast10", S0)]:
        if (kol, v) not in D:
            continue
        idx = set(); et_ok = True
        for s in keys:
            sj = sec((kol, v), s); idx |= set(sj["havuz_idx"])
            et_ok &= list(havuz.label.values[sj["havuz_idx"]]) == list(sj["etiketler"])
        st_ = havuz.iloc[sorted(idx)]
        e1 = int(st_.text.map(norm).isin(vs1).sum()); e2 = int(st_.text.map(norm_sert).isin(vs2).sum())
        siz[f"{kol}|{v}"] = (len(idx), e1, e2, et_ok)
        yaz(f"    {v:7s} {kol:11s} tekil {len(idx):4d} ∩val tam={e1} alnum={e2} etiket=havuz:{et_ok}")

# makale ana tablosu: kmeans s0–19 ↔ rastgele s0–19 (seed-eşli)
yaz("\n══ Makale ana tablosu (rapor): kmeans s0–19 (n=20) ↔ R20 (baseline s0–9 ∪ K0 s10–19), seed-eşli")
ANA = {}
for v in VERI:
    x = np.concatenate([acc(("kmeans0", v), S0), acc(("kmeans1", v), S1)]); d = x - R20[v]
    t = stats.ttest_rel(x, R20[v])
    ANA[v] = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), r20=R20[v].mean(), r20_std=R20[v].std(ddof=1), r20_min=R20[v].min(),
                  D=d.mean() * 100, ci=[c * 100 for c in boot_ci_ort(d)], t_p=t.pvalue, w_p=wil(d), K=int((d > 1e-12).sum()),
                  oran=x.std(ddof=1) / R20[v].std(ddof=1), bf=stats.levene(x, R20[v], center="median").pvalue)
hh = holm({v: ANA[v]["t_p"] for v in VERI})
for v in VERI:
    a = ANA[v]; a["t_p_h4"] = hh[v]
    yaz(f"  {v:7s} kmeans {a['ort']:.4f}±{a['std']:.4f} (min {a['min']:.4f}) | R20 {a['r20']:.4f}±{a['r20_std']:.4f} (min {a['r20_min']:.4f}) | Δ {a['D']:+.2f} "
        f"GA[{a['ci'][0]:+.2f},{a['ci'][1]:+.2f}] t p={a['t_p']:.4f} (Holm4 {a['t_p_h4']:.4f}) W p={a['w_p']:.4f} kazanç {a['K']}/20 | std oranı {a['oran']:.2f} BF p={a['bf']:.3f}")
zf80 = np.concatenate([(np.concatenate([acc(("kmeans0", v), S0), acc(("kmeans1", v), S1)]) - R20[v]) / R20[v].std(ddof=1) for v in VERI])
yaz(f"  Δ̄ (4 veri) {np.mean([ANA[v]['D'] for v in VERI]):+.2f} · 80 çift z-Wilcoxon p={wil(zf80):.2e} · kazanç {sum(ANA[v]['K'] for v in VERI)}/80")
# s0–9 vs s10–19 tutarlılığı
for v in VERI:
    a0 = acc(("kmeans0", v), S0); a1 = acc(("kmeans1", v), S1)
    yaz(f"  {v}: kmeans s0–9 {a0.mean():.4f} vs s10–19 {a1.mean():.4f} (Welch p={stats.ttest_ind(a0, a1, equal_var=False).pvalue:.3f})")

# ══ H04
yaz("\n══ H04 kmeansrast ↔ kmeans s10–19 (eşli)")
H4 = {}
V3 = ["cr", "trec", "agnews"]
for v in V3:
    x = acc(("kmeansrast", v), S1); p = acc(("kmeans1", v), S1); k0 = acc(("K0", v), S1); d = x - p
    # (0b) küme boyları
    kb_ok = True; uye_ok = True; mc_r, mc_k = [], []
    for s in S1:
        tr = sec(("kmeansrast", v), s)["tani"]["sinif"]; tk = sec(("kmeans1", v), s)["tani"]["sinif"]
        for c in tr:
            kb_ok &= tr[c]["kume_boylari"] == tk[c]["kume_boylari"]
            mc_r += tr[c]["merkez_cos"]; mc_k += tk[c]["merkez_cos"]
        uye_ok &= sec(("kmeansrast", v), s)["tani"].get("bos_kume", 0) == 0
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), A=d.mean() * 100, t_p=stats.ttest_rel(x, p).pvalue, w_p=wil(d),
             K=int((d > 1e-12).sum()), L=int((d < -1e-12).sum()), R=(x - k0).mean() * 100, G=(p - k0).mean() * 100,
             oran=x.std(ddof=1) / p.std(ddof=1), oran_ci=boot_oran(x, p, True), bf=stats.levene(x, p, center="median").pvalue,
             oranR20=x.std(ddof=1) / R20[v].std(ddof=1), min_fark=(x.min() - p.min()) * 100, dR20=(x.mean() - R20_DONUK[v]) * 100,
             kb_ok=kb_ok, bos_kume_yok=uye_ok, mc_r=float(np.mean(mc_r)), mc_k=float(np.mean(mc_k)),
             ci_A=[c * 100 for c in boot_ci_ort(d)], runs=[D[("kmeansrast", v)][s]["run"] for s in S1])
    H4[v] = r
h3t = holm({v: H4[v]["t_p"] for v in V3}); h3w = holm({v: H4[v]["w_p"] for v in V3})
for v in V3:
    r = H4[v]; r["t_p_h3"] = h3t[v]; r["w_p_h3"] = h3w[v]
    yaz(f"  {v:7s} ort {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} | A {r['A']:+.2f} GA[{r['ci_A'][0]:+.2f},{r['ci_A'][1]:+.2f}] t p={r['t_p']:.4f} (Holm3 {r['t_p_h3']:.4f}) "
        f"W p={r['w_p']:.4f} (Holm3 {r['w_p_h3']:.4f}) K/K {r['K']}/{r['L']} | R {r['R']:+.2f} G {r['G']:+.2f} | std oranı {r['oran']:.2f} GA{[round(c, 2) for c in r['oran_ci']]} "
        f"BF p={r['bf']:.3f} | std/R20 {r['oranR20']:.2f} | min farkı {r['min_fark']:+.2f} | −R20 {r['dR20']:+.2f} | küme boyları aynı {r['kb_ok']} boş küme yok {r['bos_kume_yok']} "
        f"| merkez_cos ort rast {r['mc_r']:.3f} vs kmeans {r['mc_k']:.3f}")
Abar = np.mean([H4[v]["A"] for v in V3]); sumR = sum(H4[v]["R"] for v in V3); sumG = sum(H4[v]["G"] for v in V3)
zf30 = np.concatenate([(acc(("kmeansrast", v), S1) - acc(("kmeans1", v), S1)) / acc(("kmeans1", v), S1).std(ddof=1) for v in V3])
zf30b = np.concatenate([(acc(("kmeansrast", v), S1) - acc(("kmeans1", v), S1)) / R20[v].std(ddof=1) for v in V3])
yaz(f"  Ā {Abar:+.3f} · ΣG/3 {sumG / 3:+.3f} · π̄ = ΣR/ΣG = {sumR / sumG:+.3f} · toplu 30-çift z-Wilcoxon (kmeans std ölçek) p={wil(zf30):.4f} · (R20 ölçek) p={wil(zf30b):.4f} "
    f"· kmeans kazanır {sum(H4[v]['L'] for v in V3)}/30")
# π bootstrap (seed yeniden örnekleme, veri içi)
rng = np.random.default_rng(1); pis = []
for _ in range(10000):
    sr = sg = 0
    for v in V3:
        i = rng.integers(0, 10, 10)
        x = acc(("kmeansrast", v), S1)[i]; p = acc(("kmeans1", v), S1)[i]; k0 = acc(("K0", v), S1)[i]
        sr += (x - k0).mean(); sg += (p - k0).mean()
    if abs(sg) > 1e-9:
        pis.append(sr / sg)
pi_ci = np.percentile(pis, [2.5, 97.5]).tolist()
yaz(f"  π̄ bootstrap %95 GA [{pi_ci[0]:+.2f}, {pi_ci[1]:+.2f}]")

# ══ H05
yaz("\n══ H05 temizrast10 ↔ temiz10 / baseline (s0–9, eşli)")
H5 = {}
for v in ["cr", "agnews"]:
    x = acc(("temizrast10", v), S0); t10 = acc(("temiz10", v), S0); b = acc(("baseline", v), S0)
    d = t10 - x
    # (0b) işaretli=0 seed'lerde birebir
    b0 = []
    tani_ok = True
    nd_esit = True
    for s in S0:
        tr = sec(("temizrast10", v), s)["tani"]; tt = sec(("temiz10", v), s)["tani"]
        nd_esit &= tr["n_degisen"] == tt["n_degisen"]
        tani_ok &= not (set(tr["degisen_konumlar"]) & set(tr["isaretli_konumlar"]))
        if tr["n_isaretli"] == 0:
            pr = pd.read_csv(D[("temizrast10", v)][s]["dir"] / "preds_val.csv")
            pb = pd.read_csv(D[("baseline", v)][s]["dir"] / "preds_val.csv")
            pt = pd.read_csv(D[("temiz10", v)][s]["dir"] / "preds_val.csv")
            mr, mb, mt = (D[(k, v)][s]["m"] for k in ("temizrast10", "baseline", "temiz10"))
            b0.append(dict(seed=s, dval_b=mr["val_accuracy"] - mb["val_accuracy"], dval_t=mr["val_accuracy"] - mt["val_accuracy"],
                           df1_b=mr["val_macro_f1"] - mb["val_macro_f1"], pred_b=int((pr.pred != pb.pred).sum()), pred_t=int((pr.pred != pt.pred).sum())))
    nz_mask = np.array([sec(("temizrast10", v), s)["tani"]["n_isaretli"] > 0 for s in S0])
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), min_seed=int(np.argmin(x)), t10_min=t10.min(), b_min=b.min(),
             m=(t10.min() - x.min()) * 100, B=d.mean() * 100, t_p=stats.ttest_rel(t10, x).pvalue, w_p=wil(d),
             K=int((d > 1e-12).sum()), E=int((np.abs(d) <= 1e-12).sum()), L=int((d < -1e-12).sum()),
             vs_b=(x - b).mean() * 100, vs_b_p=stats.ttest_rel(x, b).pvalue, vs_b_w=wil(x - b),
             paydad=(t10 - b).mean() * 100, oran_t10=x.std(ddof=1) / t10.std(ddof=1), oran_t10_ci=boot_oran(x, t10, True),
             oran_b=x.std(ddof=1) / b.std(ddof=1), b0=b0, nd_esit=nd_esit, tani_ok=tani_ok, n_isaretli0=int((~nz_mask).sum()),
             degerler=x.tolist(), runs=[D[("temizrast10", v)][s]["run"] for s in S0])
    r["phi"] = r["vs_b"] / r["paydad"] if r["paydad"] >= 0.5 else None
    H5[v] = r
h2t = holm({v: H5[v]["t_p"] for v in H5}); h2w = holm({v: H5[v]["w_p"] for v in H5})
for v in H5:
    r = H5[v]; r["t_p_h2"] = h2t[v]; r["w_p_h2"] = h2w[v]
    yaz(f"  {v:7s} ort {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} (s{r['min_seed']}) | temiz10 min {r['t10_min']:.4f} baseline min {r['b_min']:.4f} | m {r['m']:+.2f} "
        f"| B {r['B']:+.2f} t p={r['t_p']:.4f} (Holm2 {r['t_p_h2']:.4f}) W p={r['w_p']:.4f} (Holm2 {r['w_p_h2']:.4f}) K/E/K {r['K']}/{r['E']}/{r['L']} "
        f"| vs baseline {r['vs_b']:+.2f} (t p={r['vs_b_p']:.3f}, W p={r['vs_b_w']:.3f}) | φ {r['phi'] if r['phi'] is None else round(r['phi'], 2)} (payda {r['paydad']:+.2f}) "
        f"| std/temiz10 {r['oran_t10']:.2f} GA{[round(c, 2) for c in r['oran_t10_ci']]} std/baseline {r['oran_b']:.2f} | n_degisen eşit {r['nd_esit']} ∩işaretli=∅ {r['tani_ok']}")
    yaz(f"           işaretli=0 seed'ler (0b): {r['b0']}")
    yaz(f"           değerler: {[round(a, 4) for a in r['degerler']]}")
Bbar = np.mean([H5[v]["B"] for v in H5])
zf20 = np.concatenate([(acc(("temiz10", v), S0) - acc(("temizrast10", v), S0)) / acc(("baseline", v), S0).std(ddof=1) for v in H5])
yaz(f"  B̄ {Bbar:+.3f} · 20-çift z-Wilcoxon p={wil(zf20):.4f} · m_CR {H5['cr']['m']:+.2f}")
# CR s8 imzası
for kol in ["baseline", "temiz10", "temizrast10"]:
    m = D[(kol, "cr")][8]["m"]; pr = pd.read_csv(D[(kol, "cr")][8]["dir"] / "preds_val.csv")
    yaz(f"  CR s8 {kol:11s} val {m['val_accuracy']:.4f} pos acc {m['alt_grup']['sinif_1']:.3f} neg {m['alt_grup']['sinif_0']:.3f} pozitif tahmin oranı {(pr.pred == 1).mean():.3f}")
for s in S0:
    tr = sec(("temizrast10", "agnews"), s)["tani"]
yaz("  AG n_isaretli/seed: " + str([sec(("temizrast10", "agnews"), s)["tani"]["n_isaretli"] for s in S0])
    + " CR: " + str([sec(("temizrast10", "cr"), s)["tani"]["n_isaretli"] for s in S0]))

# ══ sınıf kırılımı
yaz("\n══ Sınıf kırılımı (alt_grup ort±std; eşli fark)")
SK = {}


def sinif(key, seeds, v):
    return pd.DataFrame([D[key][s]["m"]["alt_grup"] for s in seeds])


for v in VERI:
    for kol, seeds in [("K0", S1), ("kmeans1", S1), ("kmeansrast", S1), ("baseline", S0), ("temiz10", S0), ("temizrast10", S0)]:
        if (kol, v) not in D:
            continue
        A = sinif((kol, v), seeds, v)
        f1 = np.mean([D[(kol, v)][s]["m"]["val_macro_f1"] for s in seeds])
        SK[f"{kol}|{v}"] = {SINIF_AD[v][int(c.split('_')[1])]: [float(A[c].mean()), float(A[c].std(ddof=1))] for c in A.columns}
        SK[f"{kol}|{v}"]["macroF1"] = float(f1)
        yaz(f"  {v:7s} {kol:11s} " + " ".join(f"{SINIF_AD[v][int(c.split('_')[1])]} {A[c].mean():.3f}±{A[c].std(ddof=1):.3f}" for c in A.columns) + f" | mF1 {f1:.4f}")
for v, c in [("trec", "sinif_0"), ("trec", "sinif_1"), ("trec", "sinif_3"), ("agnews", "sinif_3"), ("agnews", "sinif_2"), ("sst2", "sinif_1"), ("cr", "sinif_0")]:
    k0 = np.array([D[("K0", v)][s]["m"]["alt_grup"][c] for s in S1]); km = np.array([D[("kmeans1", v)][s]["m"]["alt_grup"][c] for s in S1])
    yaz(f"  {v} {SINIF_AD[v][int(c[-1])]}: kmeans−K0 {100 * (km - k0).mean():+.1f} (t p={stats.ttest_rel(km, k0).pvalue:.4f})"
        + (f" · kmeansrast−kmeans {100 * (np.array([D[('kmeansrast', v)][s]['m']['alt_grup'][c] for s in S1]) - km).mean():+.1f} "
           f"(t p={stats.ttest_rel(np.array([D[('kmeansrast', v)][s]['m']['alt_grup'][c] for s in S1]), km).pvalue:.4f})" if ("kmeansrast", v) in D else ""))
# TREC macro-F1 eşli
for v in VERI:
    k0 = np.array([D[("K0", v)][s]["m"]["val_macro_f1"] for s in S1]); km = np.array([D[("kmeans1", v)][s]["m"]["val_macro_f1"] for s in S1])
    yaz(f"  {v} macro-F1 kmeans−K0 {100 * (km - k0).mean():+.2f} (t p={stats.ttest_rel(km, k0).pvalue:.4f})")

# ══ süre / bütçe
yaz("\n══ Süre / bütçe")
for v in VERI:
    yaz(f"  {v}: eğitim sn K0 {np.mean([D[('K0', v)][s]['m']['egitim_sure_sn'] for s in S1]):.0f} · kmeans s10–19 {np.mean([D[('kmeans1', v)][s]['m']['egitim_sure_sn'] for s in S1]):.0f}"
        + (f" · kmeansrast {np.mean([D[('kmeansrast', v)][s]['m']['egitim_sure_sn'] for s in S1]):.0f}" if ("kmeansrast", v) in D else "")
        + f" · VRAM max kmeans {max(D[('kmeans1', v)][s]['m']['max_vram_mb'] for s in S1):.0f}")
kuy = {}
for k in kayit:
    if k["kuyruk"] and k["kuyruk"].startswith("tur2"):
        kuy.setdefault(k["kuyruk"], dict(n=0, sure=0.0, tsure=0.0, rc0=0))
        q = kuy[k["kuyruk"]]; q["n"] += 1; q["sure"] += k["sure"] or 0; q["tsure"] += (k["m"] or {}).get("toplam_sure_sn", 0) or 0
        q["rc0"] += int(k["rc"] == 0)
for q, a in sorted(kuy.items()):
    yaz(f"  kuyruk {q}: {a['n']} koşum (rc=0 {a['rc0']}), .done sure {a['sure'] / 3600:.3f} sa · metrics toplam_sure {a['tsure'] / 3600:.3f} sa")
duman2 = [k for k in kayit if k["varyant"].startswith("duman_") and k["run"] >= "20261004-12"]
yaz(f"  tur 2 kuyruksuz dumanları: {len(duman2)} koşum, {sum((k['sure'] or 0) for k in duman2 if not (k['kuyruk'] or '').startswith('tur2')) / 3600:.3f} sa (kuyruksuz olanlar)")
yaz("  duman listesi: " + ", ".join(f"{k['run']}[{k['kuyruk']}]" for k in duman2))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tahlil_tur2_cikti.txt").write_text("\n".join(satirlar), encoding="utf-8")
(OUT / "tahlil_tur2.json").write_text(json.dumps(dict(H03b=H3, ANA=ANA, H04=H4, H05=H5, jaccard=jac, sinif=SK, sizinti=siz,
                                                      ozet=dict(Dt=Dt, DR=DR, zp=zp, Abar=Abar, pi=sumR / sumG, pi_ci=pi_ci, Bbar=Bbar)),
                                                 ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("yazıldı:", OUT / "tahlil_tur2_cikti.txt")
