# -*- coding: utf-8 -*-
"""Tur 3 tahlili — H08 ek betiği (kmeanstemiz s10–19, kuyruk tur3c) ↔ ebeveyn kmeans s10–19 (kuyruk tur2a).

Okunan: runs/*/{config.json,.done,metrics.json,secim.json,preds_val.csv}, data/<v>/{pool,val}.parquet,
varyantlar/_ortak/cache/gomme_havuz_<v>.npz (önbellek; YENİ GÖMME YOK),
varyantlar/_ortak/denetim/secim_denetimi_tur3_<v>.json (koşum öncesi ön-tanı, H08_kmeanstemiz_s10_19).
TEST KİLİTLİ: test.parquet, preds_test_kilitli.csv, test_kilitli.json OKUNMAZ. GPU kullanılmaz.
duman_*/onucus_* varyant adı tam eşleşmesiyle dışlanır; kmeanstemiz yalnız kuyruk tur3c, kmeans s10–19 yalnız tur2a.
Çıktı: sonuclar/analiz_cache/tahlil_tur3_h08_cikti.txt + tahlil_tur3_h08.json
Koşum: CUDA_VISIBLE_DEVICES="" env/.venv/Scripts/python.exe scripts/tahlil_tur3_h08.py
"""
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
OUT = WS / "sonuclar" / "analiz_cache"
CACHE = WS / "varyantlar" / "_ortak" / "cache"
DENETIM = WS / "varyantlar" / "_ortak" / "denetim"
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
    kayit.append(dict(run=d.name, varyant=cfg["varyant"], seed=int(cfg["seed"]), kuyruk=cfg.get("kuyruk"), cfg=cfg,
                      rc=None if done is None else done.get("rc"), sure=None if done is None else done.get("sure_sn"), m=m, dir=d))
yaz(f"toplam koşum dizini: {len(kayit)} · test_* anahtarlı metrics: "
    f"{sum(1 for k in kayit if k['m'] and any(x.startswith('test') for x in k['m']))}")


def gecerli(var, seeds, kuyruk=None):
    r = {}
    for k in kayit:
        if k["varyant"] == var and k["seed"] in seeds and k["rc"] == 0 and k["m"] is not None:
            if kuyruk is not None and k["kuyruk"] != kuyruk:
                continue
            if k["seed"] in r:
                yaz(f"  UYARI: {var} s{k['seed']} birden çok geçerli koşum")
            r[k["seed"]] = k
    if len(r) != len(seeds):
        yaz(f"  UYARI n≠{len(seeds)}: {var} n={len(r)}")
    return r


S0, S1 = list(range(10)), list(range(10, 20))
D = {}
for v in VERI:
    D[("baseline", v)] = gecerli(f"baseline_{v}", S0)
    D[("K0", v)] = gecerli(f"rastgele_taze_{v}", S1)
    D[("kmeans", v)] = gecerli(f"kmeans_{v}", S1, kuyruk="tur2a")
    D[("temiz10", v)] = gecerli(f"temiz10_{v}", S1, kuyruk="tur3a")
    D[("kmt", v)] = gecerli(f"kmeanstemiz_{v}", S1, kuyruk="tur3c")
yaz("tur3c dışı kmeanstemiz_* (duman/onucus hariç) koşum: "
    + str([k["run"] for k in kayit if k["varyant"].startswith("kmeanstemiz_") and k["kuyruk"] != "tur3c"]))


def acc(key, seeds=S1):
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
    if len(nz) == 0:
        return 1.0
    return float(stats.wilcoxon(nz).pvalue)


def tt(x, y):
    d = x - y
    if np.sum(np.abs(d) > 1e-12) < 2 or np.std(d) == 0:
        return 1.0
    return float(stats.ttest_rel(x, y).pvalue)


def boot_ci_ort(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)], [2.5, 97.5]).tolist()


def boot_oran(x, ref, B=10000, seed=0):
    rng = np.random.default_rng(seed); o = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x)); sr = ref[i].std(ddof=1)
        if sr > 0:
            o.append(x[i].std(ddof=1) / sr)
    return np.percentile(o, [2.5, 97.5]).tolist()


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


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def norm_sert(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


R20 = {v: np.concatenate([acc(("baseline", v), S0), acc(("K0", v), S1)]) for v in VERI}
HAVUZ = {v: pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True) for v in VERI}
VAL = {v: pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True) for v in VERI}
DEN = {}
for v in VERI:
    j = json.loads((DENETIM / f"secim_denetimi_tur3_{v}.json").read_text(encoding="utf-8"))
    DEN[v] = j.get(v, j)["H08_kmeanstemiz_s10_19"]


# önbellekli gömme + temiz10 marj (varyantlar/temiz10/secim.py ile aynı formül)
def gomme_yukle(v):
    z = dict(np.load(CACHE / f"gomme_havuz_{v}.npz"))
    z["konum"] = {int(i): k for k, i in enumerate(z["idx"])}
    return z


Z = {v: gomme_yukle(v) for v in VERI}


def marj(E, y, M, sn):
    S = E @ M.T
    pos = np.array([sn.index(int(c)) for c in y])
    kendi = S[np.arange(len(y)), pos]
    S2 = S.copy(); S2[np.arange(len(y)), pos] = -np.inf
    return kendi - S2.max(1)


MRK = {}
for v in VERI:
    z = Z[v]; r = z["ref_idx"]
    E = z["emb"][[z["konum"][int(i)] for i in r]]; y = HAVUZ[v].label.values[r]
    sn = sorted(int(c) for c in np.unique(HAVUZ[v].label.values))
    M = np.stack([E[y == c].mean(0) for c in sn]); M = M / np.linalg.norm(M, axis=1, keepdims=True)
    rm = marj(E, y, M, sn)
    MRK[v] = dict(M=M, sn=sn, tau={c: float(np.percentile(rm[y == c], 10)) for c in sn})

# ══ 0. Uygulama ve tek-değişken denetimi (kart (0b)/(0c)) — koşum sonrası secim.json ile
yaz("\n══ 0. Uygulama denetimi (koşum sonrası secim.json; kart (0c))")
UYG, DEGISEN, YEDEKSIZ, DEGISIM = {}, {}, {}, {}
for v in VERI:
    y = HAVUZ[v].label.values
    sayac = dict(ebeveyn_cfg=0, ebeveyn_idx=0, kume_boylari=0, fark_eq_degisen=0, degisen_eq_isr_eksi_yedeksiz=0,
                 isr_kayit=0, isr_yeniden=0, isr_yeniden_n=0, yeni_ayni_kume=0, yeni_isaretsiz=0, yeni_marj_yeniden=0,
                 onden_n_isr=0, onden_n_deg=0, etiket=0, sinif8=0, tekrarsiz=0, merkez_cos_ayni=0, tau_ok=0)
    DEGISEN[v], YEDEKSIZ[v], DEGISIM[v] = [], [], []
    marj_maxfark = 0.0
    for i_s, s in enumerate(S1):
        sj = sec(("kmt", v), s); t = sj["tani"]; ks = sec(("kmeans", v), s); kt = ks["tani"]
        sel, eb = sj["havuz_idx"], t["ebeveyn_havuz_idx"]
        sayac["ebeveyn_cfg"] += D[("kmt", v)][s]["cfg"].get("ebeveyn") == D[("kmeans", v)][s]["run"]
        sayac["ebeveyn_idx"] += eb == ks["havuz_idx"]
        sayac["kume_boylari"] += all(t["kume_boylari"][c] == kt["sinif"][c]["kume_boylari"] for c in kt["sinif"])
        sayac["merkez_cos_ayni"] += all(np.allclose(t["ebeveyn_merkez_cos"][c], kt["sinif"][c]["merkez_cos"]) for c in kt["sinif"])
        fark = [i for i in range(len(sel)) if sel[i] != eb[i]]
        yeds = sorted(t["yedeksiz"]) if isinstance(t["yedeksiz"], list) else []
        sayac["fark_eq_degisen"] += fark == sorted(t["degisen_konumlar"])
        sayac["degisen_eq_isr_eksi_yedeksiz"] += sorted(t["degisen_konumlar"]) == sorted(set(t["isaretli_konumlar"]) - set(
            (d_ if isinstance(d_, int) else d_.get("konum")) for d_ in yeds))
        tau = {int(c): x for c, x in t["tau"].items()}
        sayac["tau_ok"] += max(abs(tau[c] - MRK[v]["tau"][c]) for c in tau) < 1e-5
        isr_k = [i for i, mm in enumerate(t["ebeveyn_marj"]) if mm < tau[int(y[eb[i]])]]
        sayac["isr_kayit"] += isr_k == sorted(t["isaretli_konumlar"])
        z = Z[v]; bk = [z["konum"].get(int(i)) for i in eb]
        if all(b is not None for b in bk):
            mm = marj(z["emb"][bk], y[eb], MRK[v]["M"], MRK[v]["sn"])
            sayac["isr_yeniden_n"] += 1
            sayac["isr_yeniden"] += [i for i in range(len(eb)) if mm[i] < MRK[v]["tau"][int(y[eb[i]])]] == sorted(t["isaretli_konumlar"])
            marj_maxfark = max(marj_maxfark, float(np.max(np.abs(mm - np.array(t["ebeveyn_marj"])))))
        ok_k = ok_i = ok_r = True
        for d_ in t["degisim"]:
            ok_k &= d_["yeni_kume"] == d_["kume"] == d_["eski_kume"] and int(y[d_["yeni_idx"]]) == int(d_["sinif"])
            ok_i &= d_["yeni_marj"] >= tau[int(d_["sinif"])]
            b = z["konum"].get(int(d_["yeni_idx"]))
            if b is not None:
                mr = marj(z["emb"][[b]], y[[d_["yeni_idx"]]], MRK[v]["M"], MRK[v]["sn"])[0]
                ok_r &= abs(mr - d_["yeni_marj"]) < 1e-5
            DEGISIM[v].append(dict(s=s, **d_))
        sayac["yeni_ayni_kume"] += ok_k; sayac["yeni_isaretsiz"] += ok_i; sayac["yeni_marj_yeniden"] += ok_r
        sayac["onden_n_isr"] += t["n_isaretli"] == DEN[v]["n_isaretli"][i_s]
        sayac["onden_n_deg"] += t["n_degisen"] == DEN[v]["n_degisen"][i_s]
        sayac["etiket"] += list(y[sel]) == list(sj["etiketler"])
        sayac["sinif8"] += all(x == 8 for x in sj["sinif_basina"].values())
        sayac["tekrarsiz"] += len(set(sel)) == len(sel)
        if t["n_degisen"] > 0:
            DEGISEN[v].append(s)
        for d_ in yeds:
            YEDEKSIZ[v].append(dict(s=s, kayit=d_, sinif=int(y[eb[d_]]) if isinstance(d_, int) else d_))
    UYG[v] = dict(sayac=sayac, marj_maxfark=marj_maxfark)
    yaz(f"  {v}: " + " · ".join(f"{a} {b}" for a, b in sayac.items()) + f" · marj max fark {marj_maxfark:.1e}")
    yaz(f"     değişen seed'ler {DEGISEN[v]} (ön-tanı {DEN[v]['degisen_seedler']}) · n_isaretli {[sec(('kmt', v), s)['tani']['n_isaretli'] for s in S1]} "
        f"· n_degisen {[sec(('kmt', v), s)['tani']['n_degisen'] for s in S1]} · işaret oranı ort {np.mean([sec(('kmt', v), s)['tani']['isaret_orani'] for s in S1]):.4f}")
    if YEDEKSIZ[v]:
        yaz(f"     yedeksiz ({len(YEDEKSIZ[v])}): {YEDEKSIZ[v]}")

# yedeksiz konumların sınıf/küme boyu (TREC)
for v in VERI:
    for yk in YEDEKSIZ[v]:
        s = yk["s"]; t = sec(("kmt", v), s)["tani"]; eb = t["ebeveyn_havuz_idx"]; p = yk["kayit"]
        if isinstance(p, int):
            c = int(HAVUZ[v].label.values[eb[p]]); j = p % 8
            yk.update(sinif_ad=SINIF_AD[v][c], kume=j, kume_boyu=t["kume_boylari"][str(c)][j])
    if YEDEKSIZ[v]:
        yaz(f"  {v} yedeksiz ayrıntı: " + "; ".join(f"s{a['s']} konum {a['kayit']} {a.get('sinif_ad')} küme {a.get('kume')} (boy {a.get('kume_boyu')})" for a in YEDEKSIZ[v]))

# değişim nitelikleri
for v in VERI:
    if DEGISIM[v]:
        dm = pd.DataFrame(DEGISIM[v])
        yaz(f"  {v} değişim n={len(dm)}: eski marj ort {dm.eski_marj.mean():+.3f} → yeni {dm.yeni_marj.mean():+.3f} · merkez_cos {dm.eski_merkez_cos.mean():.3f} → {dm.yeni_merkez_cos.mean():.3f} "
            f"(Δ {(dm.yeni_merkez_cos - dm.eski_merkez_cos).mean():+.3f}) · sınıflar {dm.sinif.map(lambda c: SINIF_AD[v][int(c)]).value_counts().to_dict()}")

# ══ (0b) plasebo determinizmi: n_degisen=0 seed'ler kmeans ile bit-bit aynı mı
yaz("\n══ (0b) Plasebo (değişmeyen) seed'ler ↔ kmeans s10–19")
PLAS = []
for v in VERI:
    for s in S1:
        t = sec(("kmt", v), s)["tani"]
        if t["n_degisen"] == 0:
            a, b = D[("kmt", v)][s], D[("kmeans", v)][s]
            pa = pd.read_csv(a["dir"] / "preds_val.csv"); pb = pd.read_csv(b["dir"] / "preds_val.csv")
            pc = [c for c in pa.columns if c.startswith("proba_")]
            PLAS.append(dict(v=v, s=s, n_isaretli=t["n_isaretli"], idx_ayni=sec(("kmt", v), s)["havuz_idx"] == sec(("kmeans", v), s)["havuz_idx"],
                             dval=a["m"]["val_accuracy"] - b["m"]["val_accuracy"], df1=a["m"]["val_macro_f1"] - b["m"]["val_macro_f1"],
                             pred_fark=int((pa.pred != pb.pred).sum()), proba_max=float(np.max(np.abs(pa[pc].values - pb[pc].values)))))
pl = pd.DataFrame(PLAS)
yaz(f"  plasebo seed sayısı {len(pl)} (veri: {pl.v.value_counts().to_dict()}) · idx aynı {int(pl.idx_ayni.sum())}/{len(pl)} · |Δval| max {pl.dval.abs().max():.2e} "
    f"· |ΔF1| max {pl.df1.abs().max():.2e} · tahmin farkı toplam {int(pl.pred_fark.sum())} · olasılık farkı max {pl.proba_max.max():.2e}")
bit_bit = bool(pl.idx_ayni.all() and (pl.dval.abs().max() == 0) and (pl.df1.abs().max() == 0) and pl.pred_fark.sum() == 0 and pl.proba_max.max() == 0)
yaz(f"  bit-bit aynı: {bit_bit}")
# değişen seed'lerde val farkı sıfır olan var mı (değişiklik devreye girdi mi?)
for v in VERI:
    for s in DEGISEN[v]:
        a, b = D[("kmt", v)][s], D[("kmeans", v)][s]
        pa = pd.read_csv(a["dir"] / "preds_val.csv"); pb = pd.read_csv(b["dir"] / "preds_val.csv")
        yaz(f"    değişen {v} s{s}: n_degisen {sec(('kmt', v), s)['tani']['n_degisen']} · Δval {100 * (a['m']['val_accuracy'] - b['m']['val_accuracy']):+.2f} · tahmin farkı {int((pa.pred != pb.pred).sum())}")

# ══ Ölçüm: C_v
yaz("\n══ H08 kmeanstemiz s10–19 ↔ kmeans s10–19 (eşli)")
H8 = {}
for v in VERI:
    x = acc(("kmt", v)); k = acc(("kmeans", v)); k0 = acc(("K0", v)); t10 = acc(("temiz10", v)); d = x - k
    mk = np.array([s in DEGISEN[v] for s in S1])
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), min_seed=S1[int(np.argmin(x))], km_ort=k.mean(), km_std=k.std(ddof=1),
             km_min=k.min(), km_min_seed=S1[int(np.argmin(k))], C=d.mean() * 100, ci_C=[c * 100 for c in boot_ci_ort(d)],
             t_p=tt(x, k), w_p=wil(d), K=int((d > 1e-12).sum()), E=int((np.abs(d) <= 1e-12).sum()), L=int((d < -1e-12).sum()),
             n_deg=int(mk.sum()), C_deg=(d[mk].mean() * 100) if mk.any() else 0.0,
             C_deg_t=tt(x[mk], k[mk]) if mk.sum() >= 2 else None,
             farklar=(d * 100).round(2).tolist(),
             vsK0=(x - k0).mean() * 100, vsK0_p=tt(x, k0), vsR=(x.mean() - R20_DONUK[v]) * 100,
             km_vsK0=(k - k0).mean() * 100, t10_vsK0=(t10 - k0).mean() * 100,
             I=((x - k) - (t10 - k0)).mean() * 100, I_p=tt(x - k, t10 - k0),
             m=(x.min() - k.min()) * 100, std_oran=x.std(ddof=1) / k.std(ddof=1), std_oran_ci=boot_oran(x, k),
             std_R20=x.std(ddof=1) / R20[v].std(ddof=1), runs=[D[("kmt", v)][s]["run"] for s in S1])
    H8[v] = r
ht = holm({v: H8[v]["t_p"] for v in VERI}); hw = holm({v: H8[v]["w_p"] for v in VERI})
for v in VERI:
    r = H8[v]; r["t_p_h4"] = ht[v]; r["w_p_h4"] = hw[v]
    yaz(f"  {v:7s} kmt {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} (s{r['min_seed']}) | kmeans {r['km_ort']:.4f}±{r['km_std']:.4f} min {r['km_min']:.4f} (s{r['km_min_seed']}) "
        f"| C_v {r['C']:+.3f} GA[{r['ci_C'][0]:+.2f},{r['ci_C'][1]:+.2f}] t p={r['t_p']:.4f} (Holm4 {r['t_p_h4']:.4f}) W p={r['w_p']:.4f} (Holm4 {r['w_p_h4']:.4f}) "
        f"K/E/K {r['K']}/{r['E']}/{r['L']} | değişen n={r['n_deg']} C_deg {r['C_deg']:+.2f} (t p={r['C_deg_t']})")
    yaz(f"           farklar (puan, s10..19): {r['farklar']}")
    yaz(f"           vs K0 {r['vsK0']:+.2f} (p={r['vsK0_p']:.4f}) · vs R20 {r['vsR']:+.2f} · 2×2: kmeans−K0 {r['km_vsK0']:+.2f}, temiz10−K0 {r['t10_vsK0']:+.2f}, "
        f"kmt−kmeans {r['C']:+.2f} → I_v {r['I']:+.2f} (p={r['I_p']:.3f}) · m_v {r['m']:+.2f} · std oranı {r['std_oran']:.2f} GA{[round(c, 2) for c in r['std_oran_ci']]} · std/R20 {r['std_R20']:.2f}")
Cbar = float(np.mean([H8[v]["C"] for v in VERI]))
zf = np.concatenate([(acc(("kmt", v)) - acc(("kmeans", v))) / acc(("kmeans", v)).std(ddof=1) for v in VERI])
zp = wil(zf); n_nz = int(np.sum(np.abs(zf) > 1e-12))
zalt = {"R20 std": wil(np.concatenate([(acc(("kmt", v)) - acc(("kmeans", v))) / R20[v].std(ddof=1) for v in VERI])),
        "ölçeksiz": wil(np.concatenate([(acc(("kmt", v)) - acc(("kmeans", v))) for v in VERI]))}
Ibar = float(np.mean([H8[v]["I"] for v in VERI]))
yaz(f"  C̄ {Cbar:+.3f} · toplu z-Wilcoxon (kmeans std; sıfırlar düşer, n_sıfırdışı={n_nz}) p={zp:.4f} · duyarlılık {', '.join(f'{a} {b:.4f}' for a, b in zalt.items())} "
    f"· K/E/K {sum(H8[v]['K'] for v in VERI)}/{sum(H8[v]['E'] for v in VERI)}/{sum(H8[v]['L'] for v in VERI)} · Ī {Ibar:+.2f}")
dgs = np.concatenate([(acc(("kmt", v)) - acc(("kmeans", v)))[[s in DEGISEN[v] for s in S1]] * 100 for v in VERI])
yaz(f"  değişen seed'lerin hepsi (n={len(dgs)}): ort {dgs.mean():+.2f} · kazanç {int((dgs > 1e-9).sum())} eşit {int((np.abs(dgs) <= 1e-9).sum())} kayıp {int((dgs < -1e-9).sum())} "
    f"· Wilcoxon p={wil(dgs):.4f}")
# kmeans 2×2 tablo ortalamaları
yaz("  2×2 (s10–19 ort): " + " ; ".join(f"{v}: K0 {acc(('K0', v)).mean():.4f} | temiz10 {acc(('temiz10', v)).mean():.4f} | kmeans {acc(('kmeans', v)).mean():.4f} | kmt {acc(('kmt', v)).mean():.4f}" for v in VERI))

# Jaccard + sızıntı
JAC, SIZ = {}, {}
for v in VERI:
    A = [set(sec(("kmt", v), s)["havuz_idx"]) for s in S1]
    ji = [len(a & b) / len(a | b) for a, b in itertools.combinations(A, 2)]
    JAC[v] = (float(np.mean(ji)), float(np.max(ji)))
    idx = set().union(*A); st_ = HAVUZ[v].iloc[sorted(idx)]
    SIZ[v] = (len(idx), int(st_.text.map(norm).isin(set(VAL[v].text.map(norm))).sum()), int(st_.text.map(norm_sert).isin(set(VAL[v].text.map(norm_sert))).sum()))
yaz("  Jaccard (ort/max): " + ", ".join(f"{v} {a:.3f}/{b:.3f}" for v, (a, b) in JAC.items()))
yaz("  Sızıntı seçilen∩val (tekil, tam, alnum): " + "; ".join(f"{v} {a}" for v, a in SIZ.items()))

# ══ Ön-kayıtlı kural (birebir)
yaz("\n══ Ön-kayıtlı kural")
n_ok = all(len(D[("kmt", v)]) == 10 and len(D[("kmeans", v)]) == 10 for v in VERI)
uygulanamaz = [v for v in VERI if not DEGISEN[v]]
tek_deg_ok = all(UYG[v]["sayac"][a] == 10 for v in VERI for a in ["kume_boylari", "fark_eq_degisen", "degisen_eq_isr_eksi_yedeksiz", "yeni_ayni_kume", "yeni_isaretsiz", "ebeveyn_idx"])
tav = dict(C3=max(H8[v]["C"] for v in VERI) > 3.0, CR=H8["cr"]["ort"] >= 0.909, AG=H8["agnews"]["ort"] >= 0.880,
           R4=any((H8[v]["ort"] - R20_DONUK[v]) * 100 > 4.0 for v in ["sst2", "trec"]), std03=min(H8[v]["std_R20"] for v in VERI) < 0.30)
TUT = Cbar >= 0.5 and all(H8[v]["C"] > -1.0 for v in VERI) and zp < 0.05
OLD = Cbar < 0.25
yaz(f"  (0) n=10×4 {n_ok} · (0a) UYGULANAMAZ {uygulanamaz} · (0b) plasebo bit-bit {bit_bit} · (0c) tek-değişken {tek_deg_ok} · (1) tavan {tav}")
yaz(f"  (2) TUT {TUT} [C̄≥0.5 {Cbar >= 0.5}, ∀C_v>−1 {all(H8[v]['C'] > -1.0 for v in VERI)}, z p<0.05 {zp < 0.05}] · (3) ÖLDÜR {OLD} · (4) ZAYIF {not TUT and not OLD}")

# ══ İkincil: sınıf kırılımı, macro-F1, ECE, süre (vs kmeans, eşli)
yaz("\n══ İkincil (vs kmeans, eşli)")
SK = {}
for v in VERI:
    A = pd.DataFrame([D[("kmt", v)][s]["m"]["alt_grup"] for s in S1]); B = pd.DataFrame([D[("kmeans", v)][s]["m"]["alt_grup"] for s in S1])
    par = []
    for c in A.columns:
        dd = (A[c] - B[c]).values; p = tt(A[c].values, B[c].values)
        ad = SINIF_AD[v][int(c.split("_")[1])]
        par.append(f"{ad} {A[c].mean():.3f} ({100 * dd.mean():+.2f}, p={p:.3f})"); SK[f"{v}|{ad}"] = [float(A[c].mean()), float(100 * dd.mean()), p]
    f1 = np.array([D[("kmt", v)][s]["m"]["val_macro_f1"] for s in S1]); f0 = np.array([D[("kmeans", v)][s]["m"]["val_macro_f1"] for s in S1])
    e1 = np.array([ece(D[("kmt", v)][s]["dir"]) for s in S1]); e0 = np.array([ece(D[("kmeans", v)][s]["dir"]) for s in S1])
    t1 = np.array([D[("kmt", v)][s]["m"]["egitim_sure_sn"] for s in S1]); t0 = np.array([D[("kmeans", v)][s]["m"]["egitim_sure_sn"] for s in S1])
    vr = max(D[("kmt", v)][s]["m"]["max_vram_mb"] for s in S1); ss = max(D[("kmt", v)][s]["m"].get("secim_sure_sn", 0) for s in S1)
    SK[f"{v}|mF1"] = [float(f1.mean()), float(100 * (f1 - f0).mean()), tt(f1, f0)]; SK[f"{v}|ECE"] = [float(e1.mean()), float(e0.mean()), tt(e1, e0)]
    yaz(f"  {v:7s} " + " · ".join(par) + f" | mF1 {f1.mean():.4f} ({100 * (f1 - f0).mean():+.2f}, p={tt(f1, f0):.3f}) | ECE {e1.mean():.4f} vs {e0.mean():.4f} "
        f"| eğitim {t1.mean():.0f}s vs {t0.mean():.0f}s | VRAM max {vr:.0f} | seçim max {ss:.2f}s")

# ══ Bütçe
yaz("\n══ Süre / bütçe")
kuy = {}
for k in kayit:
    q = k["kuyruk"] or ""
    if q.startswith(("tur3", "tur4", "tur5")):
        a = kuy.setdefault(q, dict(n=0, sure=0.0, rc0=0, bitmemis=0))
        a["n"] += 1; a["sure"] += k["sure"] or 0; a["rc0"] += int(k["rc"] == 0); a["bitmemis"] += int(k["rc"] is None)
for q, a in sorted(kuy.items()):
    yaz(f"  kuyruk {q}: {a['n']} koşum (rc=0 {a['rc0']}, bitmemiş {a['bitmemis']}) · .done sure {a['sure'] / 3600:.3f} sa")
diger = [k for k in kayit if k["run"] >= "20261004-1628" and not (k["kuyruk"] or "").startswith(("tur2", "tur3", "tur4", "tur5"))]
yaz(f"  16:28 sonrası kuyruksuz/diğer koşum: {len(diger)} · {sum((k['sure'] or 0) for k in diger) / 3600:.3f} sa")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tahlil_tur3_h08_cikti.txt").write_text("\n".join(satirlar), encoding="utf-8")
(OUT / "tahlil_tur3_h08.json").write_text(json.dumps(dict(uygulama=UYG, degisen=DEGISEN, yedeksiz=YEDEKSIZ, plasebo=PLAS, H08=H8, sinif=SK, jaccard=JAC, sizinti=SIZ,
                                                          ozet=dict(Cbar=Cbar, zp=zp, Ibar=Ibar, TUT=TUT, OLD=OLD, tavan=tav, bit_bit=bit_bit, tek_deg=tek_deg_ok)),
                                                     ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
print("yazıldı:", OUT / "tahlil_tur3_h08_cikti.txt")
