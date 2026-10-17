# -*- coding: utf-8 -*-
"""Tur 2 tahlili ek — H06 (vekil8min, anti-vekil) ↔ vekil8 (H02) ve R20. deney-tahlilci K4c.

tahlil_tur2.py ile aynı envanter/test yardımcıları (kopya; o betiğin çıktısını bozmamak için ayrı dosya).
Yalnız runs/*/{config.json,.done,metrics.json,secim.json,preds_val.csv} ve data/<v>/{pool,val}.parquet okunur.
TEST KİLİTLİ: test.parquet, preds_test_kilitli.csv, test_kilitli.json OKUNMAZ.
Ön-uçuş/duman (onucus_*, duman_*) varyant adı tam eşleşmesiyle dışlanır. GPU yok, gömme yok.
Çıktı: sonuclar/analiz_cache/tahlil_tur2_h06_cikti.txt + tahlil_tur2_h06.json
Koşum: env/.venv/Scripts/python.exe scripts/tahlil_tur2_h06.py
"""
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
R20_DONUK = {"sst2": 0.8858, "cr": 0.8901, "trec": 0.7838, "agnews": 0.8290}
satirlar = []


def yaz(*a):
    s = " ".join(str(x) for x in a)
    satirlar.append(s)
    print(s, flush=True)


kayit = []
for d in sorted(RUNS.iterdir()):
    if not d.is_dir() or not (d / "config.json").exists():
        continue
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    done = json.loads((d / ".done").read_text(encoding="utf-8")) if (d / ".done").exists() else None
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else None
    kayit.append(dict(run=d.name, varyant=cfg["varyant"], seed=int(cfg["seed"]), kuyruk=cfg.get("kuyruk"),
                      rc=None if done is None else done.get("rc"), sure=None if done is None else done.get("sure_sn"),
                      m=m, dir=d, baslangic=cfg.get("baslangic")))
yaz(f"toplam koşum dizini: {len(kayit)} · metrics.json'da test_* anahtarı olan: "
    f"{sum(1 for k in kayit if k['m'] and any(x.startswith('test') for x in k['m']))}")


def gecerli(var, seeds):
    r = {}
    for k in kayit:
        if k["varyant"] == var and k["seed"] in seeds and k["rc"] == 0 and k["m"] is not None:
            if k["seed"] in r:
                yaz(f"  UYARI: {var} s{k['seed']} çift geçerli koşum")
            r[k["seed"]] = k
    if len(r) != len(seeds):
        yaz(f"  UYARI n≠{len(seeds)}: {var} n={len(r)}")
    return r


S0, S1 = list(range(10)), list(range(10, 20))
D = {}
for v in VERI:
    D[("baseline", v)] = gecerli(f"baseline_{v}", S0)
    D[("K0", v)] = gecerli(f"rastgele_taze_{v}", S1)
    D[("vekil8", v)] = gecerli(f"vekil8_{v}", S0)
    D[("vekil8min", v)] = gecerli(f"vekil8min_{v}", S0)
yaz("vekil8min kuyrukları: " + str(sorted({D[('vekil8min', v)][s]['kuyruk'] for v in VERI for s in S0}))
    + " · vekil8 kuyrukları: " + str(sorted({D[('vekil8', v)][s]['kuyruk'] for v in VERI for s in S0})))
ilk = min(k["run"] for k in kayit if "vekil8min" in k["varyant"])
yaz(f"ilk vekil8min* koşum dizini (duman dahil): {ilk}")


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


def boot_ci_ort(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)], [2.5, 97.5]).tolist()


def ece(dir_, nb=15):
    p = pd.read_csv(dir_ / "preds_val.csv")
    P = p[[c for c in p.columns if c.startswith("proba_")]].values
    conf = P.max(1); dogru = (p.pred.values == p.label.values).astype(float)
    b = np.minimum((conf * nb).astype(int), nb - 1); e = 0.0
    for i in range(nb):
        mk = b == i
        if mk.any():
            e += mk.mean() * abs(dogru[mk].mean() - conf[mk].mean())
    return e


R20 = {v: np.concatenate([acc(("baseline", v), S0), acc(("K0", v), S1)]) for v in VERI}
for v in VERI:
    yaz(f"R20 {v}: {R20[v].mean():.4f}±{R20[v].std(ddof=1):.4f} min {R20[v].min():.4f} (dondurulmuş {R20_DONUK[v]})")

# ══ (0b) uygulama denetimi
yaz("\n══ (0b) tani.skorlar birebir + secilen_k = argmin")
ob = {}
for v in VERI:
    esit = argmin_ok = farkli_k = True; kes = []; tie = 0
    for s in S0:
        a = sec(("vekil8min", v), s)["tani"]; b = sec(("vekil8", v), s)["tani"]
        esit &= a["skorlar"] == b["skorlar"] and a["aday_seedleri"] == b["aday_seedleri"]
        sk = np.array(a["skorlar"]); argmin_ok &= a["secilen_k"] == int(np.argmin(sk))
        tie += int((sk == sk.min()).sum() > 1)
        farkli_k &= a["secilen_k"] != b["secilen_k"]
        A = set(sec(("vekil8min", v), s)["havuz_idx"]); B = set(sec(("vekil8", v), s)["havuz_idx"])
        kes.append(len(A & B))
    ob[v] = dict(esit=esit, argmin=argmin_ok, farkli_k=farkli_k, min_esitlik=tie, kesisim=kes)
    yaz(f"  {v:7s} skorlar=vekil8 {esit} · secilen_k=argmin {argmin_ok} · secilen_k≠vekil8 {farkli_k} · min-eşitliği {tie} · vekil8min∩vekil8 kesişim {kes}")

# ══ Ölçüm
yaz("\n══ H06 ölçüm: D_v = vekil8 − vekil8min (s0–9 eşli) · Q_v = vekil8min − R20 (Welch, n=10 ↔ 20)")
H = {}
for v in VERI:
    x = acc(("vekil8min", v), S0); p = acc(("vekil8", v), S0); b = acc(("baseline", v), S0); d = p - x
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), max=x.max(), v8=p.mean(), v8_std=p.std(ddof=1),
             D=d.mean() * 100, D_ci=[c * 100 for c in boot_ci_ort(d)], D_t=stats.ttest_rel(p, x).pvalue, D_w=wil(d),
             K=int((d > 1e-12).sum()), E=int((np.abs(d) <= 1e-12).sum()), L=int((d < -1e-12).sum()),
             Q=(x.mean() - R20_DONUK[v]) * 100, Q_p=stats.ttest_ind(x, R20[v], equal_var=False).pvalue,
             Q_p1=stats.ttest_ind(x, R20[v], equal_var=False, alternative="less").pvalue,
             Q_mw=stats.mannwhitneyu(x, R20[v], alternative="two-sided").pvalue,
             P=(p.mean() - R20_DONUK[v]) * 100, P_p=stats.ttest_ind(p, R20[v], equal_var=False).pvalue,
             vs_b=(x - b).mean() * 100, vs_b_p=stats.ttest_rel(x, b).pvalue,
             oranR20=x.std(ddof=1) / R20[v].std(ddof=1), p_min_R20=float(np.mean(R20[v] <= x.min())),
             alt_R20_min=int((x < R20[v].min()).sum()), alt_R20_q10=int((x < np.quantile(R20[v], 0.10)).sum()),
             degerler=x.tolist(), d=d.tolist(), runs=[D[("vekil8min", v)][s]["run"] for s in S0])
    H[v] = r
hD = holm({v: H[v]["D_t"] for v in VERI}); hDw = holm({v: H[v]["D_w"] for v in VERI}); hQ = holm({v: H[v]["Q_p"] for v in VERI})
for v in VERI:
    r = H[v]; r["D_t_h"] = hD[v]; r["D_w_h"] = hDw[v]; r["Q_p_h"] = hQ[v]
    yaz(f"  {v:7s} vekil8min {r['ort']:.4f}±{r['std']:.4f} (min {r['min']:.4f}) · vekil8 {r['v8']:.4f}±{r['v8_std']:.4f} | D {r['D']:+.2f} GA[{r['D_ci'][0]:+.2f},{r['D_ci'][1]:+.2f}] "
        f"t p={r['D_t']:.4f} (Holm4 {r['D_t_h']:.4f}) W p={r['D_w']:.4f} (Holm4 {r['D_w_h']:.4f}) K/E/K {r['K']}/{r['E']}/{r['L']} "
        f"| Q {r['Q']:+.2f} Welch p={r['Q_p']:.4f} (Holm4 {r['Q_p_h']:.4f}; tek yönlü {r['Q_p1']:.4f}) MW p={r['Q_mw']:.4f} "
        f"| P=vekil8−R20 {r['P']:+.2f} (p={r['P_p']:.3f}) | vs baseline {r['vs_b']:+.2f} (p={r['vs_b_p']:.3f}) "
        f"| std/R20 {r['oranR20']:.2f} | R20 min altı {r['alt_R20_min']}/10, R20 %10-kantil altı {r['alt_R20_q10']}/10")
    yaz(f"           değerler {[round(a, 4) for a in r['degerler']]}")
Dbar = np.mean([H[v]["D"] for v in VERI]); Qbar = np.mean([H[v]["Q"] for v in VERI]); Pbar = np.mean([H[v]["P"] for v in VERI])
SEQ = np.sqrt(np.mean([(np.std(acc(("vekil8min", v), S0), ddof=1) ** 2 / 10 + R20[v].std(ddof=1) ** 2 / 20) for v in VERI]) / 4) * 100
zD = {}
for ad, olc in [("vekil8 std", lambda v: acc(("vekil8", v), S0).std(ddof=1)), ("R20 std", lambda v: R20[v].std(ddof=1)),
                ("fark std", lambda v: (acc(("vekil8", v), S0) - acc(("vekil8min", v), S0)).std(ddof=1)), ("ölçeksiz", lambda v: 1.0)]:
    z = np.concatenate([(acc(("vekil8", v), S0) - acc(("vekil8min", v), S0)) / olc(v) for v in VERI]); zD[ad] = wil(z)
yaz(f"  D̄ {Dbar:+.3f} · Q̄ {Qbar:+.3f} (SE≈{SEQ:.2f}) · P̄=vekil8−R20 {Pbar:+.3f} · D̄−(P̄−Q̄) kontrol {Dbar - (Pbar - Qbar):+.3f}")
yaz("  toplu 40-çift z-Wilcoxon (D): " + " · ".join(f"{k} p={p:.2e}" for k, p in zD.items()) + f" · vekil8 kazanır {sum(H[v]['K'] for v in VERI)}/40")
# Q̄ için toplu: 4 verinin z'li ortalaması, permütasyon (vekil8min ∪ R20 etiket karıştırma, veri içi)
rng = np.random.default_rng(2); obs = Qbar; null = []
for _ in range(20000):
    q = []
    for v in VERI:
        allv = np.concatenate([acc(("vekil8min", v), S0), R20[v]]); pr = rng.permutation(allv)
        q.append((pr[:10].mean() - pr[10:].mean()) * 100)
    null.append(np.mean(q))
null = np.array(null)
obs_perm = np.mean([(acc(("vekil8min", v), S0).mean() - R20[v].mean()) * 100 for v in VERI])
yaz(f"  Q̄ permütasyon testi (veri içi etiket karıştırma, 20k): tek yönlü p={np.mean(null <= obs_perm):.5f} · iki yönlü p={np.mean(np.abs(null) >= abs(obs_perm)):.5f}")

# ══ tavan
yaz("\n══ (1) tavan / görülmemiş")
yaz(f"  min D_v {min(H[v]['D'] for v in VERI):+.2f} (< −3.0?) · CR ort {H['cr']['ort']:.4f} (≥0.909?) · AG ort {H['agnews']['ort']:.4f} (≥0.880?) "
    f"· SST-2 Q {H['sst2']['Q']:+.2f} · TREC Q {H['trec']['Q']:+.2f} (> +3?) · min std/R20 {min(H[v]['oranR20'] for v in VERI):.2f} (<0.30?)")

# ══ tanı: vekil skoru ↔ val (80 küme, veri içi)
yaz("\n══ Tanı: vekil skoru ↔ val Spearman (veri içi)")
TANI = {}
for v in VERI:
    sk, va, kol = [], [], []
    rng_, Ds, smax, smin, sort = [], [], [], [], []
    for s in S0:
        t = sec(("vekil8", v), s)["tani"]
        sk += [t["skor_maks"], t["skor_min"]]
        va += [D[("vekil8", v)][s]["m"]["val_accuracy"], D[("vekil8min", v)][s]["m"]["val_accuracy"]]
        kol += [1, 0]
        rng_.append((t["skor_maks"] - t["skor_min"]) * 100); smax.append(t["skor_maks"]); smin.append(t["skor_min"])
        Ds.append((D[("vekil8", v)][s]["m"]["val_accuracy"] - D[("vekil8min", v)][s]["m"]["val_accuracy"]) * 100)
    sk, va = np.array(sk), np.array(va); kol = np.array(kol)
    r80 = stats.spearmanr(sk, va); r_max = stats.spearmanr(np.array(smax), va[kol == 1]); r_min = stats.spearmanr(np.array(smin), va[kol == 0])
    r_rng = stats.spearmanr(rng_, Ds)
    TANI[v] = dict(rho80=r80.correlation, p80=r80.pvalue, rho_max=r_max.correlation, p_max=r_max.pvalue,
                   rho_min=r_min.correlation, p_min=r_min.pvalue, aralik_ort=float(np.mean(rng_)), rho_aralik_D=r_rng.correlation,
                   p_aralik_D=r_rng.pvalue, smax_ort=float(np.mean(smax)), smin_ort=float(np.mean(smin)))
    yaz(f"  {v:7s} ρ(20 küme: maks+min) {r80.correlation:+.3f} (p={r80.pvalue:.4f}) · seçilen-maks içi ρ {r_max.correlation:+.2f} (p={r_max.pvalue:.2f}) "
        f"· seçilen-min içi ρ {r_min.correlation:+.2f} (p={r_min.pvalue:.2f}) · skor aralığı ort {np.mean(rng_):.2f} puan, ρ(aralık, D_s) {r_rng.correlation:+.2f} (p={r_rng.pvalue:.2f}) "
        f"· skor maks ort {np.mean(smax):.4f} min ort {np.mean(smin):.4f}")
# havuzlanmış (veri içi merkezleme)
zsk, zva = [], []
for v in VERI:
    sk = np.concatenate([[sec(("vekil8", v), s)["tani"]["skor_maks"] for s in S0], [sec(("vekil8", v), s)["tani"]["skor_min"] for s in S0]])
    va = np.concatenate([acc(("vekil8", v), S0), acc(("vekil8min", v), S0)])
    zsk += list(stats.rankdata(sk)); zva += list(stats.rankdata(va))
rp = stats.spearmanr(zsk, zva)
yaz(f"  havuzlanmış (veri içi sıra) 80 küme ρ {rp.correlation:+.3f} (p={rp.pvalue:.2e})")

# ══ asimetri: üst kuyruk (vekil8 − R20) ↔ alt kuyruk (R20 − vekil8min)
yaz("\n══ Asimetri: kazanç (P = vekil8 − R20) ↔ kayıp (−Q = R20 − vekil8min); sıra istatistiği beklentisi simetrik")
for v in VERI:
    yaz(f"  {v:7s} P {H[v]['P']:+.2f} · −Q {-H[v]['Q']:+.2f} · oran −Q/P {(-H[v]['Q'] / H[v]['P']) if abs(H[v]['P']) > 1e-9 else float('nan'):.2f}")
yaz(f"  4 veri: P̄ {Pbar:+.2f} · −Q̄ {-Qbar:+.2f}")
# asimetri testi: (P + Q) = (vekil8 + vekil8min)/2·2 − 2·R20  → simetrikse 0
for v in VERI:
    m = (acc(("vekil8", v), S0) + acc(("vekil8min", v), S0)) / 2
    t = stats.ttest_ind(m, R20[v], equal_var=False)
    H[v]["orta"] = (m.mean() - R20[v].mean()) * 100; H[v]["orta_p"] = t.pvalue
    yaz(f"  {v:7s} orta nokta (vekil8+vekil8min)/2 − R20 = {(m.mean() - R20[v].mean()) * 100:+.2f} (Welch p={t.pvalue:.4f}); simetride 0")
yaz(f"  4 veri orta nokta ort {np.mean([H[v]['orta'] for v in VERI]):+.2f}")
# Kusursuz-vekil referansı: R20 ampirik dağılımından 8 çekiliş, max/min beklentisi (dağılım çarpıklığı payı)
yaz("  Kusursuz vekil (R20'den 8'li çekiliş, 200k) → E[max]−ort ve ort−E[min]; verim = gözlenen/kusursuz")
rng = np.random.default_rng(3); VERIM = {}
for v in VERI:
    X = rng.choice(R20[v], size=(200000, 8), replace=True)
    up = (X.max(1).mean() - R20[v].mean()) * 100; dn = (R20[v].mean() - X.min(1).mean()) * 100
    VERIM[v] = dict(up=up, dn=dn, ef_up=H[v]["P"] / up, ef_dn=-H[v]["Q"] / dn, carp=float(stats.skew(R20[v])))
    yaz(f"  {v:7s} R20 çarpıklık {stats.skew(R20[v]):+.2f} · kusursuz üst +{up:.2f} alt −{dn:.2f} · verim üst {VERIM[v]['ef_up']:.2f} alt {VERIM[v]['ef_dn']:.2f}")
yaz(f"  4 veri: kusursuz üst ort +{np.mean([VERIM[v]['up'] for v in VERI]):.2f} alt −{np.mean([VERIM[v]['dn'] for v in VERI]):.2f} · "
    f"verim üst {Pbar / np.mean([VERIM[v]['up'] for v in VERI]):.2f} alt {-Qbar / np.mean([VERIM[v]['dn'] for v in VERI]):.2f}")

# ══ sınıf kırılımı + macro-F1 + ECE
yaz("\n══ Sınıf kırılımı (alt_grup ort; vekil8min − vekil8 eşli; vekil8min − R20)")
SK = {}
for v in VERI:
    for kol, seeds in [("vekil8min", S0), ("vekil8", S0)]:
        A = pd.DataFrame([D[(kol, v)][s]["m"]["alt_grup"] for s in seeds])
        SK[f"{kol}|{v}"] = {SINIF_AD[v][int(c.split('_')[1])]: float(A[c].mean()) for c in A.columns}
    Ar = pd.DataFrame([D[("baseline", v)][s]["m"]["alt_grup"] for s in S0] + [D[("K0", v)][s]["m"]["alt_grup"] for s in S1])
    Am = pd.DataFrame([D[("vekil8min", v)][s]["m"]["alt_grup"] for s in S0]); Ap = pd.DataFrame([D[("vekil8", v)][s]["m"]["alt_grup"] for s in S0])
    for c in Am.columns:
        ad = SINIF_AD[v][int(c.split('_')[1])]
        pt = stats.ttest_rel(Am[c], Ap[c]).pvalue; pq = stats.ttest_ind(Am[c], Ar[c], equal_var=False).pvalue
        SK.setdefault(f"fark|{v}", {})[ad] = dict(min_v8=float((Am[c] - Ap[c]).mean() * 100), p=float(pt), min_R20=float((Am[c].mean() - Ar[c].mean()) * 100), pR=float(pq),
                                                  v8_R20=float((Ap[c].mean() - Ar[c].mean()) * 100), vekil8min=float(Am[c].mean()), R20=float(Ar[c].mean()),
                                                  std_min=float(Am[c].std(ddof=1)), std_R20=float(Ar[c].std(ddof=1)))
        f = SK[f"fark|{v}"][ad]
        yaz(f"  {v:7s} {ad:8s} vekil8min {Am[c].mean():.3f}±{Am[c].std(ddof=1):.3f} · vekil8 {Ap[c].mean():.3f} · R20 {Ar[c].mean():.3f}±{Ar[c].std(ddof=1):.3f} "
            f"| min−v8 {f['min_v8']:+.1f} (p={pt:.4f}) · min−R20 {f['min_R20']:+.1f} (Welch p={pq:.4f}) · v8−R20 {f['v8_R20']:+.1f}")
    f1m = np.array([D[("vekil8min", v)][s]["m"]["val_macro_f1"] for s in S0]); f1p = np.array([D[("vekil8", v)][s]["m"]["val_macro_f1"] for s in S0])
    f1r = np.array([D[("baseline", v)][s]["m"]["val_macro_f1"] for s in S0] + [D[("K0", v)][s]["m"]["val_macro_f1"] for s in S1])
    em = np.array([ece(D[("vekil8min", v)][s]["dir"]) for s in S0]); ep = np.array([ece(D[("vekil8", v)][s]["dir"]) for s in S0])
    er = np.array([ece(D[("baseline", v)][s]["dir"]) for s in S0] + [ece(D[("K0", v)][s]["dir"]) for s in S1])
    SK[f"genel|{v}"] = dict(f1_min=f1m.mean(), f1_v8=f1p.mean(), f1_R20=f1r.mean(), f1_p=stats.ttest_rel(f1p, f1m).pvalue,
                            ece_min=em.mean(), ece_v8=ep.mean(), ece_R20=er.mean(), ece_p=stats.ttest_rel(em, ep).pvalue)
    g = SK[f"genel|{v}"]
    yaz(f"  {v:7s} macro-F1 vekil8min {g['f1_min']:.4f} · vekil8 {g['f1_v8']:.4f} · R20 {g['f1_R20']:.4f} (v8−min t p={g['f1_p']:.4f}) "
        f"| ECE(15) vekil8min {g['ece_min']:.4f} · vekil8 {g['ece_v8']:.4f} · R20 {g['ece_R20']:.4f} (eşli p={g['ece_p']:.3f})")
    # tahmin oranı (çöküş tespiti): en çok tahmin edilen sınıfın payı
    pm = [pd.read_csv(D[("vekil8min", v)][s]["dir"] / "preds_val.csv").pred.value_counts(normalize=True).max() for s in S0]
    yaz(f"           vekil8min baskın-sınıf tahmin payı ort {np.mean(pm):.3f} max {np.max(pm):.3f}")
    SK[f"genel|{v}"]["baskin_max"] = float(np.max(pm))

# ══ sızıntı
yaz("\n══ Sızıntı: seçilen ∩ val (normalize tam + alfanümerik), etiket = havuz")


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def norm_sert(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


siz = {}
for v in VERI:
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
    val = pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True)
    vs1, vs2 = set(val.text.map(norm)), set(val.text.map(norm_sert))
    idx = set(); et_ok = True
    for s in S0:
        sj = sec(("vekil8min", v), s); idx |= set(sj["havuz_idx"])
        et_ok &= list(havuz.label.values[sj["havuz_idx"]]) == list(sj["etiketler"])
    st_ = havuz.iloc[sorted(idx)]
    e1 = int(st_.text.map(norm).isin(vs1).sum()); e2 = int(st_.text.map(norm_sert).isin(vs2).sum())
    siz[v] = (len(idx), e1, e2, et_ok)
    yaz(f"  {v:7s} tekil {len(idx)} ∩val tam={e1} alnum={e2} etiket=havuz {et_ok}")

# ══ süre / bütçe
yaz("\n══ Süre / bütçe (tur2c, tur2c-v2, kuyruksuz H06 dumanı)")
kuy = {}
for k in kayit:
    if k["kuyruk"] in ("tur2c", "tur2c-v2"):
        q = kuy.setdefault(k["kuyruk"], dict(n=0, sure=0.0, rc0=0)); q["n"] += 1; q["sure"] += k["sure"] or 0; q["rc0"] += int(k["rc"] == 0)
for q, a in sorted(kuy.items()):
    yaz(f"  kuyruk {q}: {a['n']} koşum (rc=0 {a['rc0']}), .done sure {a['sure'] / 3600:.3f} sa")
dum = [k for k in kayit if k["varyant"].startswith("duman_vekil8min") and not k["kuyruk"]]
yaz(f"  kuyruksuz vekil8min dumanı: {[k['run'] for k in dum]} {sum(k['sure'] or 0 for k in dum) / 3600:.3f} sa (tahlil-tur2 §7 'kuyruksuz tur 2 dumanları'nda zaten sayıldı)")
for v in VERI:
    yaz(f"  {v}: eğitim sn vekil8min {np.mean([D[('vekil8min', v)][s]['m']['egitim_sure_sn'] for s in S0]):.0f} · vekil8 {np.mean([D[('vekil8', v)][s]['m']['egitim_sure_sn'] for s in S0]):.0f} "
        f"· VRAM max {max(D[('vekil8min', v)][s]['m']['max_vram_mb'] for s in S0):.0f} · seçim sn ort {np.mean([D[('vekil8min', v)][s]['m']['secim_sure_sn'] for s in S0]):.2f}")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tahlil_tur2_h06_cikti.txt").write_text("\n".join(satirlar), encoding="utf-8")
(OUT / "tahlil_tur2_h06.json").write_text(json.dumps(dict(H06=H, ob=ob, tani=TANI, sinif=SK, sizinti=siz, kuyruk=kuy,
                                                          verim=VERIM, ozet=dict(Dbar=Dbar, Qbar=Qbar, Pbar=Pbar, SEQ=SEQ, zD=zD, rho80_havuz=rp.correlation)),
                                                     ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("yazıldı:", OUT / "tahlil_tur2_h06_cikti.txt")
