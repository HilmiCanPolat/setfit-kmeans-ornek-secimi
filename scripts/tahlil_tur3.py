# -*- coding: utf-8 -*-
"""Tur 3 tahlili (K4c, deney-tahlilci) — H07 (temiz10 s10–19, kuyruk tur3a) ve H09 (belirsiz4 s10–19, kuyruk tur3b).
H08 (kmeanstemiz, tur3c) bu betikte YOK (koşuyor; ayrı ek betik).

Yalnız runs/*/{config.json,.done,metrics.json,secim.json,preds_val.csv}, data/<v>/{pool,val}.parquet,
varyantlar/_ortak/cache/gomme_havuz_<v>.npz (önbellekteki gömmeler; YENİ GÖMME HESABI YOK) ve
varyantlar/_ortak/denetim/secim_denetimi_tur3_<v>.json (koşum öncesi seçim denetimi) okunur.
TEST KİLİTLİ: test.parquet, preds_test_kilitli.csv, test_kilitli.json OKUNMAZ. GPU kullanılmaz.
Ön-uçuş/duman (onucus_*, duman_*) varyant adı tam eşleşmesiyle dışlanır.
`temiz10_<v>` adı tur 1 ile ortak → seed aralığıyla (s10–19) ve kuyrukla (tur3a) süzülür.
Çıktı: sonuclar/analiz_cache/tahlil_tur3_cikti.txt + tahlil_tur3.json
Koşum: env/.venv/Scripts/python.exe scripts/tahlil_tur3.py
"""
import itertools
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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
TAVAN = {"cr": 0.909, "agnews": 0.880}
SIZINTI = {"cr": 0.924, "agnews": 0.938}
satirlar = []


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
                      asama=cfg.get("asama"), rc=None if done is None else done.get("rc"), cfg=cfg,
                      sure=None if done is None else done.get("sure_sn"), m=m, dir=d))
yaz(f"toplam koşum dizini: {len(kayit)}")
yaz(f"metrics.json'da test_* anahtarı olan koşum: {sum(1 for k in kayit if k['m'] and any(x.startswith('test') for x in k['m']))}")


def gecerli(var, seeds, kuyruk=None):
    r = {}
    for k in kayit:
        if k["varyant"] == var and k["seed"] in seeds and k["rc"] == 0 and k["m"] is not None:
            if kuyruk is not None and k["kuyruk"] != kuyruk:
                continue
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
    D[("kmeans1", v)] = gecerli(f"kmeans_{v}", S1)
    D[("temiz10_0", v)] = gecerli(f"temiz10_{v}", S0)
    D[("temiz10", v)] = gecerli(f"temiz10_{v}", S1, kuyruk="tur3a")
    D[("belirsiz4", v)] = gecerli(f"belirsiz4_{v}", S1, kuyruk="tur3b")
# s10–19 temiz10'un tur3a dışında koşumu var mı?
ek = [k["run"] for k in kayit if k["varyant"].startswith("temiz10_") and k["seed"] >= 10 and k["kuyruk"] != "tur3a"]
yaz(f"tur3a dışı temiz10 s10–19 koşumu: {ek}")
ek = [k["run"] for k in kayit if k["varyant"].startswith("belirsiz4_") and k["kuyruk"] != "tur3b"]
yaz(f"tur3b dışı belirsiz4_* koşumu: {ek}")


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


R20, alt = {}, {}
for v in VERI:
    R20[v] = np.concatenate([acc(("baseline", v), S0), acc(("K0", v), S1)])
    combs = np.array(list(itertools.combinations(range(20), 10)), dtype=np.int8)
    X = R20[v][combs]
    alt[v] = dict(std=X.std(axis=1, ddof=1), min=X.min(axis=1))
    yaz(f"R20 {v}: {R20[v].mean():.4f}±{R20[v].std(ddof=1):.4f} min {R20[v].min():.4f} (dondurulmuş {R20_DONUK[v]})")

HAVUZ = {v: pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True) for v in VERI}
VAL = {v: pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True) for v in VERI}
DEN = {}
for v in VERI:
    j = json.loads((DENETIM / f"secim_denetimi_tur3_{v}.json").read_text(encoding="utf-8"))
    DEN[v] = j.get(v, j)


# ── önbellekli gömme + temiz10 marj tanımı (varyantlar/temiz10/secim.py ile aynı formül; yeni gömme yok)
def gomme_yukle(v):
    z = dict(np.load(CACHE / f"gomme_havuz_{v}.npz"))
    z["konum"] = {int(i): k for k, i in enumerate(z["idx"])}
    return z


Z = {v: gomme_yukle(v) for v in VERI}


def merkezler(v):
    z = Z[v]; r = z["ref_idx"]
    E = z["emb"][[z["konum"][int(i)] for i in r]]
    y = HAVUZ[v].label.values[r]
    sn = sorted(int(c) for c in np.unique(HAVUZ[v].label.values))
    M = np.stack([E[y == c].mean(0) for c in sn])
    return M / np.linalg.norm(M, axis=1, keepdims=True), sn, E, y


def marj(E, y, M, sn):
    S = E @ M.T
    pos = np.array([sn.index(int(c)) for c in y])
    kendi = S[np.arange(len(y)), pos]
    S2 = S.copy(); S2[np.arange(len(y)), pos] = -np.inf
    return kendi - S2.max(1)


MRK = {}
for v in VERI:
    M, sn, RE, ry = merkezler(v)
    rm = marj(RE, ry, M, sn)
    MRK[v] = dict(M=M, sn=sn, tau={c: float(np.percentile(rm[ry == c], 10)) for c in sn})

# ══ 0. rakip_kos.py değişikliği (--govde/--secim-seed) öncesi/sonrası tutarlılık — tur3a
yaz("\n══ 0. tur3a: rakip_kos.py değişikliği öncesi/sonrası seçim tutarlılığı")
rk_mtime = datetime.fromtimestamp(os.path.getmtime(WS / "scripts" / "rakip_kos.py"))
yaz(f"  scripts/rakip_kos.py mtime (son düzenleme): {rk_mtime:%Y-%m-%d %H:%M:%S}")
TUT0 = {}
for v in VERI:
    for s in S1:
        k = D[("temiz10", v)][s]; sj = sec(("temiz10", v), s); t = sj["tani"]
        yeni_kod = "secim_seed" in sj
        k0 = D[("K0", v)][s]; k0sj = sec(("K0", v), s)
        sel, eb = sj["havuz_idx"], t["ebeveyn_havuz_idx"]
        fark_konum = [i for i in range(len(sel)) if sel[i] != eb[i]]
        y = HAVUZ[v].label.values
        # işaret: ebeveyn_marj < tau (kaydedilen değerlerle) ve önbellekten bağımsız yeniden hesap (AG: önbellek dışı → atla)
        tau = {int(c): x for c, x in t["tau"].items()}
        isr_kayit = [i for i, mm in enumerate(t["ebeveyn_marj"]) if mm < tau[int(y[eb[i]])]]
        z = Z[v]; bulunan = [z["konum"].get(int(i)) for i in eb]
        if all(b is not None for b in bulunan):
            mm = marj(z["emb"][bulunan], y[eb], MRK[v]["M"], MRK[v]["sn"])
            isr_yeni = [i for i in range(len(eb)) if mm[i] < MRK[v]["tau"][int(y[eb[i]])]]
            marj_maxfark = float(np.max(np.abs(mm - np.array(t["ebeveyn_marj"]))))
        else:
            isr_yeni, marj_maxfark = None, None
        yeni_ok = all(d_["yeni_marj"] >= tau[d_["sinif"]] and y[d_["yeni_idx"]] == d_["sinif"] for d_ in t["degisim"])
        tau_fark = max(abs(tau[c] - MRK[v]["tau"][c]) for c in tau)
        den_n = DEN[v]["H07_temiz10_s10_19"]["n_isaretli"][s - 10]
        r = dict(run=k["run"], yeni_kod=yeni_kod, secim_seed=sj.get("secim_seed"), basla=k["cfg"].get("baslangic"),
                 ebeveyn_cfg=k["cfg"].get("ebeveyn") == k0["run"], ebeveyn_idx=eb == k0sj["havuz_idx"],
                 fark_eq_degisen=fark_konum == sorted(t["degisen_konumlar"]), degisen_eq_isaretli=sorted(t["degisen_konumlar"]) == sorted(t["isaretli_konumlar"]),
                 isaretli_kayit_ok=isr_kayit == sorted(t["isaretli_konumlar"]),
                 isaretli_yeniden=None if isr_yeni is None else isr_yeni == sorted(t["isaretli_konumlar"]),
                 marj_maxfark=marj_maxfark, tau_fark=tau_fark, yeni_uye_ok=yeni_ok, n_isaretli=t["n_isaretli"],
                 n_isaretli_onden=den_n, onden_ok=t["n_isaretli"] == den_n, rng_ok=t["rng_seed"] == 10_000 + s,
                 etiket_ok=list(y[sel]) == list(sj["etiketler"]), sinif8=all(x == 8 for x in sj["sinif_basina"].values()),
                 tekrarsiz=len(set(sel)) == len(sel), govde=(k["m"].get("govde"), k["m"].get("govde_model")))
        TUT0[f"{v}|s{s}"] = r
eski = [x for x in TUT0.values() if not x["yeni_kod"]]; yeni = [x for x in TUT0.values() if x["yeni_kod"]]
yaz(f"  eski kodla (secim_seed alanı yok): {len(eski)} koşum · yeni kodla: {len(yeni)} koşum")
if eski and yeni:
    yaz(f"  eski son: {max(x['basla'] for x in eski)} · yeni ilk: {min(x['basla'] for x in yeni)} ({min(yeni, key=lambda x: x['basla'])['run']})")
for ad, grup in [("ESKİ", eski), ("YENİ", yeni)]:
    if not grup:
        continue
    alanlar = ["ebeveyn_cfg", "ebeveyn_idx", "fark_eq_degisen", "degisen_eq_isaretli", "isaretli_kayit_ok", "yeni_uye_ok",
               "onden_ok", "rng_ok", "etiket_ok", "sinif8", "tekrarsiz"]
    ozet = {a: sum(1 for x in grup if x[a]) for a in alanlar}
    yy = [x["isaretli_yeniden"] for x in grup if x["isaretli_yeniden"] is not None]
    mf = [x["marj_maxfark"] for x in grup if x["marj_maxfark"] is not None]
    yaz(f"  {ad} ({len(grup)}): " + " · ".join(f"{a} {ozet[a]}/{len(grup)}" for a in alanlar)
        + f" · işaret önbellekten yeniden {sum(yy)}/{len(yy)} (AG önbellek dışı ebeveyn atlandı: {len(grup) - len(yy)}) · marj max fark {max(mf) if mf else float('nan'):.2e}"
        + f" · tau max fark {max(x['tau_fark'] for x in grup):.2e} · secim_seed=seed {sum(1 for x in grup if x['secim_seed'] in (None, int(x['run'].split('_s')[-1])))}/{len(grup)}"
        + f" · gövde {sorted({str(x['govde']) for x in grup})}")
yaz("  seed başına n_isaretli (koşum | ön-denetim): " + " ; ".join(
    f"{v}: " + ",".join(f"{TUT0[f'{v}|s{s}']['n_isaretli']}{'' if TUT0[f'{v}|s{s}']['onden_ok'] else '≠' + str(TUT0[f'{v}|s{s}']['n_isaretli_onden'])}{'*' if TUT0[f'{v}|s{s}']['yeni_kod'] else ''}" for s in S1)
    for v in VERI) + "  (* = yeni kod)")
# metrics anahtar kümeleri: eski ↔ yeni yalnız eklenen alanlarla mı farklı?
ka = {tuple(sorted(D[("temiz10", v)][s]["m"].keys())) for v in VERI for s in S1 if not TUT0[f"{v}|s{s}"]["yeni_kod"]}
kb = {tuple(sorted(D[("temiz10", v)][s]["m"].keys())) for v in VERI for s in S1 if TUT0[f"{v}|s{s}"]["yeni_kod"]}
if ka and kb:
    yaz(f"  metrics anahtar farkı (yeni − eski): {sorted(set().union(*kb) - set().union(*ka))} · (eski − yeni): {sorted(set().union(*ka) - set().union(*kb))}")
# eğitim protokolü sabit mi? (n_egitim, govde_adim, setfit_surum, hizli, grad_ckpt)
for f_ in ["n_egitim", "govde_adim", "setfit_surum", "grad_ckpt", "hizli", "param_sayisi"]:
    ve = sorted({str(D[("temiz10", v)][s]["m"].get(f_)) + "@" + v for v in VERI for s in S1 if not TUT0[f"{v}|s{s}"]["yeni_kod"]})
    vy = sorted({str(D[("temiz10", v)][s]["m"].get(f_)) + "@" + v for v in VERI for s in S1 if TUT0[f"{v}|s{s}"]["yeni_kod"]})
    yaz(f"  {f_}: eski {ve} | yeni {vy}")

# ══ H07
yaz("\n══ H07 temiz10 s10–19 ↔ K0 s10–19 (eşli) ve R20")
H7 = {}
for v in VERI:
    x = acc(("temiz10", v)); k0 = acc(("K0", v)); d = x - k0
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), min_seed=S1[int(np.argmin(x))], D=d.mean() * 100,
             t_p=stats.ttest_rel(x, k0).pvalue if np.any(np.abs(d) > 1e-12) else 1.0, w_p=wil(d),
             K=int((d > 1e-12).sum()), E=int((np.abs(d) <= 1e-12).sum()), L=int((d < -1e-12).sum()),
             dR=(x.mean() - R20_DONUK[v]) * 100, rK0=x.std(ddof=1) / k0.std(ddof=1), rK0_ci=boot_oran(x, k0, True),
             rR=x.std(ddof=1) / R20[v].std(ddof=1), m=(x.min() - k0.min()) * 100, k0_min=k0.min(), k0_min_seed=S1[int(np.argmin(k0))],
             p_std=float(np.mean(alt[v]["std"] <= x.std(ddof=1))), p_min=float(np.mean(alt[v]["min"] >= x.min())),
             bf=stats.levene(x, k0, center="median").pvalue, ci_D=[c * 100 for c in boot_ci_ort(d)],
             degerler=x.tolist(), farklar=(d * 100).round(2).tolist(),
             runs=[D[("temiz10", v)][s]["run"] for s in S1],
             s0_9=acc(("temiz10_0", v), S0).mean())
    H7[v] = r
ht = holm({v: H7[v]["t_p"] for v in VERI}); hw = holm({v: H7[v]["w_p"] for v in VERI})
for v in VERI:
    r = H7[v]; r["t_p_h4"] = ht[v]; r["w_p_h4"] = hw[v]
    yaz(f"  {v:7s} ort {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} (s{r['min_seed']}) | Δ_v {r['D']:+.2f} GA[{r['ci_D'][0]:+.2f},{r['ci_D'][1]:+.2f}] "
        f"t p={r['t_p']:.4f} (Holm4 {r['t_p_h4']:.4f}) W p={r['w_p']:.4f} (Holm4 {r['w_p_h4']:.4f}) K/E/K {r['K']}/{r['E']}/{r['L']} | Δ^R {r['dR']:+.2f} "
        f"| r_v {r['rK0']:.2f} GA{[round(c, 2) for c in r['rK0_ci']]} BF p={r['bf']:.3f} std/R20 {r['rR']:.2f} | m_v {r['m']:+.2f} (K0 min {r['k0_min']:.4f} s{r['k0_min_seed']}) "
        f"| p_std {r['p_std']:.3f} p_min {r['p_min']:.3f} | s0–9 ort {r['s0_9']:.4f}")
    yaz(f"           farklar (puan, s10..19): {r['farklar']}")
Dt7 = np.mean([H7[v]["D"] for v in VERI]); DR7 = np.mean([H7[v]["dR"] for v in VERI])
zf = np.concatenate([(acc(("temiz10", v)) - acc(("K0", v))) / acc(("K0", v)).std(ddof=1) for v in VERI])
zp7 = wil(zf)
zalt = {"R20 std": wil(np.concatenate([(acc(("temiz10", v)) - acc(("K0", v))) / R20[v].std(ddof=1) for v in VERI])),
        "ölçeksiz": wil(np.concatenate([(acc(("temiz10", v)) - acc(("K0", v))) for v in VERI]))}
yaz(f"  Δ̄_taze {Dt7:+.3f} · Δ̄^R {DR7:+.3f} · toplu z-Wilcoxon (K0 std) p={zp7:.4f} · duyarlılık {', '.join(f'{a} {b:.4f}' for a, b in zalt.items())} "
    f"· kazanılan {sum(H7[v]['K'] for v in VERI)}/40, eşit {sum(H7[v]['E'] for v in VERI)}")
# (1b) determinizm: n_isaretli=0 seed'ler K0 ile birebir
yaz("  (1b) n_isaretli=0 seed'ler:")
B1 = []
for v in VERI:
    for s in S1:
        t = sec(("temiz10", v), s)["tani"]
        if t["n_isaretli"] == 0:
            mt, mk = D[("temiz10", v)][s]["m"], D[("K0", v)][s]["m"]
            pt = pd.read_csv(D[("temiz10", v)][s]["dir"] / "preds_val.csv"); pk = pd.read_csv(D[("K0", v)][s]["dir"] / "preds_val.csv")
            pc = [c for c in pt.columns if c.startswith("proba_")]
            o = dict(v=v, s=s, yeni_kod=TUT0[f"{v}|s{s}"]["yeni_kod"], dval=mt["val_accuracy"] - mk["val_accuracy"], df1=mt["val_macro_f1"] - mk["val_macro_f1"],
                     pred_fark=int((pt.pred != pk.pred).sum()), proba_maxfark=float(np.max(np.abs(pt[pc].values - pk[pc].values))),
                     idx_ayni=sec(("temiz10", v), s)["havuz_idx"] == sec(("K0", v), s)["havuz_idx"])
            B1.append(o); yaz(f"    {o}")
# Jaccard + sızıntı
JAC7 = {}
for v in VERI:
    A = [set(sec(("temiz10", v), s)["havuz_idx"]) for s in S1]
    ji = [len(a & b) / len(a | b) for a, b in itertools.combinations(A, 2)]
    JAC7[v] = (float(np.mean(ji)), float(np.max(ji)))
yaz("  Jaccard s10–19 iç (ort/max): " + ", ".join(f"{v} {a:.3f}/{b:.3f}" for v, (a, b) in JAC7.items()))
yaz("  Tavan: " + "; ".join([f"max Δ_v {max(H7[v]['D'] for v in VERI):+.2f} (>+3?)", f"CR ort {H7['cr']['ort']:.4f} vs 0.909 (sızıntı 0.924)",
                             f"AG ort {H7['agnews']['ort']:.4f} vs 0.880 (sızıntı 0.938)", f"min std/R20 {min(H7[v]['rR'] for v in VERI):.2f} (<0.30?)"]))
# AG: K0'ın en kötü kümesi
s_k = H7["agnews"]["k0_min_seed"]
yaz(f"  AG K0 en kötü küme s{s_k}: K0 {D[('K0', 'agnews')][s_k]['m']['val_accuracy']:.4f} → temiz10 {D[('temiz10', 'agnews')][s_k]['m']['val_accuracy']:.4f} "
    f"(n_isaretli {sec(('temiz10', 'agnews'), s_k)['tani']['n_isaretli']}; değişen sınıflar {[d_['sinif'] for d_ in sec(('temiz10', 'agnews'), s_k)['tani']['degisim']]})")
# AG uç-küme olmadan (duyarlılık)
x = acc(("temiz10", "agnews")); k0 = acc(("K0", "agnews")); mk_ = np.array(S1) != s_k
yaz(f"  AG Δ_v s{s_k} hariç (n=9): {100 * (x[mk_] - k0[mk_]).mean():+.2f} (t p={stats.ttest_rel(x[mk_], k0[mk_]).pvalue:.3f}); r_v s{s_k} hariç {x[mk_].std(ddof=1) / k0[mk_].std(ddof=1):.2f}")
# n_isaretli dağılımı ve Δ ilişkisi
for v in VERI:
    ni = np.array([sec(("temiz10", v), s)["tani"]["n_isaretli"] for s in S1])
    ni0 = np.array([sec(("temiz10_0", v), s)["tani"]["n_isaretli"] for s in S0])
    d = (acc(("temiz10", v)) - acc(("K0", v))) * 100
    rho = stats.spearmanr(ni, d) if ni.std() > 0 else None
    yaz(f"  {v}: n_isaretli s10–19 {ni.tolist()} (ort {ni.mean():.1f}; s0–9 ort {ni0.mean():.1f}) · Spearman(n_isaretli, Δ) "
        + (f"{rho.correlation:+.2f} (p={rho.pvalue:.3f})" if rho is not None else "—"))
# sızıntı (seçilen ∩ val)
SIZ = {}
for v in VERI:
    vs1, vs2 = set(VAL[v].text.map(norm)), set(VAL[v].text.map(norm_sert))
    for kol in ["temiz10", "belirsiz4"]:
        idx = set(); et_ok = True
        for s in S1:
            sj = sec((kol, v), s); idx |= set(sj["havuz_idx"])
            et_ok &= list(HAVUZ[v].label.values[sj["havuz_idx"]]) == list(sj["etiketler"])
        st_ = HAVUZ[v].iloc[sorted(idx)]
        SIZ[f"{kol}|{v}"] = (len(idx), int(st_.text.map(norm).isin(vs1).sum()), int(st_.text.map(norm_sert).isin(vs2).sum()), et_ok)
yaz("  Sızıntı seçilen∩val (tekil, tam, alnum, etiket=havuz): " + "; ".join(f"{k} {a}" for k, a in SIZ.items()))
# makale tablosu: temiz10 s0–19 ↔ R20
ANA7 = {}
for v in VERI:
    x = np.concatenate([acc(("temiz10_0", v), S0), acc(("temiz10", v), S1)]); d = x - R20[v]
    ANA7[v] = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), D=d.mean() * 100, ci=[c * 100 for c in boot_ci_ort(d)],
                   t_p=stats.ttest_rel(x, R20[v]).pvalue, w_p=wil(d), K=int((d > 1e-12).sum()), oran=x.std(ddof=1) / R20[v].std(ddof=1))
hh = holm({v: ANA7[v]["t_p"] for v in VERI})
yaz("  Makale (rapor): temiz10 s0–19 ↔ R20 seed-eşli")
for v in VERI:
    a = ANA7[v]; a["t_p_h4"] = hh[v]
    yaz(f"    {v:7s} {a['ort']:.4f}±{a['std']:.4f} (min {a['min']:.4f}) Δ {a['D']:+.2f} GA[{a['ci'][0]:+.2f},{a['ci'][1]:+.2f}] t p={a['t_p']:.4f} (Holm4 {a['t_p_h4']:.4f}) "
        f"W p={a['w_p']:.4f} kazanç {a['K']}/20 std oranı {a['oran']:.2f}")
z80 = np.concatenate([(np.concatenate([acc(("temiz10_0", v), S0), acc(("temiz10", v), S1)]) - R20[v]) / R20[v].std(ddof=1) for v in VERI])
yaz(f"    Δ̄ {np.mean([ANA7[v]['D'] for v in VERI]):+.2f} · 80 çift z-Wilcoxon p={wil(z80):.4f}")
for v in VERI:
    a0 = acc(("temiz10_0", v), S0); a1 = acc(("temiz10", v))
    yaz(f"    {v}: temiz10 s0–9 {a0.mean():.4f} vs s10–19 {a1.mean():.4f} (Welch p={stats.ttest_ind(a0, a1, equal_var=False).pvalue:.3f})")

# H07 kural
A_yol = Dt7 >= 0.5 and all(H7[v]["D"] > -1.0 for v in VERI) and DR7 >= 0.5
B_aday = [v for v in VERI if H7[v]["m"] >= 3.0 and H7[v]["rK0"] <= 0.75]
B_yol = Dt7 >= 0 and all(H7[v]["D"] > -1.0 for v in VERI) and len(B_aday) > 0
T3 = (not A_yol) and (not B_yol) and (Dt7 < 0.25 or DR7 < 0.25)
T3_b_basarisiz = (not A_yol) and (Dt7 < 0.25 or DR7 < 0.25)
yaz(f"  KURAL: (2) A {A_yol} · (2') B koşulları {B_yol} (aday v: {B_aday}) → B ise B-BEKLEMEDE (onay kolu temizrast10 s10–19) · (3) {T3} · "
    f"onay kolu başarısız olursa (3) {T3_b_basarisiz}, değilse (4) ZAYIF")

# ══ H09
yaz("\n══ H09 belirsiz4 s10–19 ↔ K0 s10–19 (eşli), R20, kmeans s10–19")
TANI9 = {}
from sklearn.linear_model import LogisticRegression  # noqa: E402
for v in VERI:
    y = HAVUZ[v].label.values; z = Z[v]
    ok = dict(onyukleme=0, bt_disi=0, ebeveyn=0, bt_yeniden=0, bt_yeniden_n=0, etiket=0, sinif8=0, sira=0)
    isr_oran, cos_bt, cos_k0, lr_R = [], [], [], []
    for s in S1:
        sj = sec(("belirsiz4", v), s); t = sj["tani"]; k0 = sec(("K0", v), s)["havuz_idx"]; sel = sj["havuz_idx"]
        ok["ebeveyn"] += t["ebeveyn_havuz_idx"] == k0
        ok["onyukleme"] += all(sel[p] == k0[p] for c, ps in t["onyukleme_konumlar"].items() for p in ps)
        B = set(t["onyukleme_idx"])
        btsec = {c: [sel[p] for p in ps] for c, ps in t["bt_konumlar"].items()}
        ok["bt_disi"] += all(i not in B for c in btsec for i in btsec[c])
        ok["etiket"] += all(int(y[i]) == int(c) for c in btsec for i in btsec[c]) and list(y[sel]) == list(sj["etiketler"])
        ok["sinif8"] += all(x == 8 for x in sj["sinif_basina"].values()) and len(set(sel)) == len(sel)
        ok["sira"] += all(list(t["bt_secilen"][c]) == sorted(t["bt_secilen"][c]) for c in t["bt_secilen"])
        lr_R.append(t["lr_R_dogruluk"])
        # BT bağımsız yeniden hesap (önbellekteki gömmelerle; önyükleme önbellekte değilse atla)
        bk = [z["konum"].get(int(i)) for i in t["onyukleme_idx"]]
        if all(b is not None for b in bk):
            ok["bt_yeniden_n"] += 1
            lr = LogisticRegression(max_iter=1000).fit(z["emb"][bk], y[t["onyukleme_idx"]])
            ana = np.array([i for i in z["ana_idx"] if int(i) not in B])
            P = lr.predict_proba(z["emb"][[z["konum"][int(i)] for i in ana]]); Ps = np.sort(P, 1)
            bt = Ps[:, -1] - Ps[:, -2]; ya = y[ana]; dogru = True
            for c in btsec:
                m_ = ya == int(c); order = np.lexsort((ana[m_], bt[m_]))
                dogru &= [int(i) for i in ana[m_][order][:4]] == btsec[c]
            ok["bt_yeniden"] += dogru
        # işaretli oranı (temiz10 τ_c) ve fazlalık (BT örnekleri çiftler arası kosinüs; aynı sınıf)
        bt_all = [i for c in btsec for i in btsec[c]]
        Ebt = z["emb"][[z["konum"][int(i)] for i in bt_all]]
        mm = marj(Ebt, y[bt_all], MRK[v]["M"], MRK[v]["sn"])
        isr_oran.append(float(np.mean([mm[j] < MRK[v]["tau"][int(y[bt_all[j]])] for j in range(len(bt_all))])))
        for c in btsec:
            Ec = z["emb"][[z["konum"][int(i)] for i in btsec[c]]]
            S = Ec @ Ec.T; cos_bt.append(float(S[np.triu_indices(len(Ec), 1)].mean()))
            kpos = [p for p, i in enumerate(k0) if int(y[i]) == int(c)][4:]  # K0'ın aynı (son 4) konumları
            kk = [z["konum"].get(int(k0[p])) for p in kpos]
            if all(b is not None for b in kk):
                Ek = z["emb"][kk]; S = Ek @ Ek.T; cos_k0.append(float(S[np.triu_indices(len(Ek), 1)].mean()))
    TANI9[v] = dict(ok=ok, isr_oran=isr_oran, isr_ort=float(np.mean(isr_oran)), cos_bt=float(np.mean(cos_bt)),
                    cos_k0=float(np.mean(cos_k0)) if cos_k0 else None, lr_R=lr_R, den_isr=DEN[v]["H09_belirsiz4_s10_19"]["bt_isaretli_orani_ort"])
    yaz(f"  tani {v}: {ok} · işaretli oran ort {TANI9[v]['isr_ort']:.3f} (ön-denetim {TANI9[v]['den_isr']:.3f}) · BT içi kos {TANI9[v]['cos_bt']:.3f} vs K0 son-4 kos "
        f"{TANI9[v]['cos_k0'] if TANI9[v]['cos_k0'] is None else round(TANI9[v]['cos_k0'], 3)}")
H9 = {}
for v in VERI:
    x = acc(("belirsiz4", v)); k0 = acc(("K0", v)); km = acc(("kmeans1", v)); d = x - k0
    lr = np.array(TANI9[v]["lr_R"]); rho = stats.spearmanr(lr, d)
    r = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), min_seed=S1[int(np.argmin(x))], D=d.mean() * 100,
             t_p=stats.ttest_rel(x, k0).pvalue, w_p=wil(d), K=int((d > 1e-12).sum()), E=int((np.abs(d) <= 1e-12).sum()), L=int((d < -1e-12).sum()),
             dR=(x.mean() - R20_DONUK[v]) * 100, vs_km=(x - km).mean() * 100, vs_km_p=stats.ttest_rel(x, km).pvalue,
             rK0=x.std(ddof=1) / k0.std(ddof=1), rK0_ci=boot_oran(x, k0, True), rR=x.std(ddof=1) / R20[v].std(ddof=1),
             bf=stats.levene(x, k0, center="median").pvalue, min_fark=(x.min() - k0.min()) * 100, ci_D=[c * 100 for c in boot_ci_ort(d)],
             lr_rho=rho.correlation, lr_p=rho.pvalue, farklar=(d * 100).round(2).tolist(), runs=[D[("belirsiz4", v)][s]["run"] for s in S1])
    H9[v] = r
ht = holm({v: H9[v]["t_p"] for v in VERI}); hw = holm({v: H9[v]["w_p"] for v in VERI})
for v in VERI:
    r = H9[v]; r["t_p_h4"] = ht[v]; r["w_p_h4"] = hw[v]
    yaz(f"  {v:7s} ort {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} (s{r['min_seed']}) | D_v {r['D']:+.2f} GA[{r['ci_D'][0]:+.2f},{r['ci_D'][1]:+.2f}] "
        f"t p={r['t_p']:.4f} (Holm4 {r['t_p_h4']:.4f}) W p={r['w_p']:.4f} (Holm4 {r['w_p_h4']:.4f}) K/E/K {r['K']}/{r['E']}/{r['L']} | Δ^R {r['dR']:+.2f} "
        f"| −kmeans {r['vs_km']:+.2f} (p={r['vs_km_p']:.4f}) | std/K0 {r['rK0']:.2f} GA{[round(c, 2) for c in r['rK0_ci']]} BF p={r['bf']:.3f} std/R20 {r['rR']:.2f} "
        f"| min−K0min {r['min_fark']:+.2f} | ρ(lr_R, D) {r['lr_rho']:+.2f} (p={r['lr_p']:.3f})")
    yaz(f"           farklar (puan, s10..19): {r['farklar']}")
Dt9 = np.mean([H9[v]["D"] for v in VERI]); DR9 = np.mean([H9[v]["dR"] for v in VERI])
zf9 = np.concatenate([(acc(("belirsiz4", v)) - acc(("K0", v))) / acc(("K0", v)).std(ddof=1) for v in VERI])
zp9 = wil(zf9)
zalt9 = {"R20 std": wil(np.concatenate([(acc(("belirsiz4", v)) - acc(("K0", v))) / R20[v].std(ddof=1) for v in VERI])),
         "ölçeksiz": wil(np.concatenate([(acc(("belirsiz4", v)) - acc(("K0", v))) for v in VERI]))}
z3 = np.concatenate([(acc(("belirsiz4", v)) - acc(("K0", v))) / acc(("K0", v)).std(ddof=1) for v in ["sst2", "cr", "trec"]])
yaz(f"  Δ̄_taze {Dt9:+.3f} · Δ̄^R {DR9:+.3f} · toplu z-Wilcoxon (K0 std) p={zp9:.4f} · duyarlılık {', '.join(f'{a} {b:.4f}' for a, b in zalt9.items())} "
    f"· z ort {zf9.mean():+.3f} · kazanılan {sum(H9[v]['K'] for v in VERI)}/40 · (rapor) AG hariç 30 çift p={wil(z3):.4f}")
yaz(f"  belirsiz4 − kmeans 4 veri ort {np.mean([H9[v]['vs_km'] for v in VERI]):+.2f}")
JAC9 = {}
for v in VERI:
    A = [set(sec(("belirsiz4", v), s)["havuz_idx"]) for s in S1]
    ji = [len(a & b) / len(a | b) for a, b in itertools.combinations(A, 2)]
    JAC9[v] = (float(np.mean(ji)), float(np.max(ji)))
yaz("  Jaccard s10–19 iç (ort/max): " + ", ".join(f"{v} {a:.3f}/{b:.3f}" for v, (a, b) in JAC9.items()))
yaz("  Tavan: " + "; ".join([f"max D_v {max(H9[v]['D'] for v in VERI):+.2f} (>+3?)", f"CR ort {H9['cr']['ort']:.4f}", f"AG ort {H9['agnews']['ort']:.4f}",
                             f"min std/R20 {min(H9[v]['rR'] for v in VERI):.2f} (<0.30?)"]))
TUT9 = Dt9 >= 0.5 and DR9 >= 0.5 and all(H9[v]["D"] > -1.0 for v in VERI) and zp9 < 0.05
OLD9 = Dt9 < 0.25 or DR9 < 0.25
ZAR9 = OLD9 and Dt9 <= -0.5 and zp9 < 0.05 and zf9.mean() < 0
yaz(f"  KURAL: (2) TUT {TUT9} · (3) ÖLDÜR {OLD9} · (3z) ZARARLI {ZAR9} · (3n) ETKİSİZ {OLD9 and not ZAR9} · (4) ZAYIF {not TUT9 and not OLD9}")

# ══ sınıf kırılımı + macro-F1 + ECE
yaz("\n══ Sınıf kırılımı (s10–19, eşli vs K0)")
SK = {}
for v in VERI:
    k0A = pd.DataFrame([D[("K0", v)][s]["m"]["alt_grup"] for s in S1])
    for kol in ["temiz10", "belirsiz4"]:
        A = pd.DataFrame([D[(kol, v)][s]["m"]["alt_grup"] for s in S1])
        par = []
        for c in A.columns:
            dd = (A[c] - k0A[c]).values
            p = stats.ttest_rel(A[c], k0A[c]).pvalue if np.any(np.abs(dd) > 1e-12) else 1.0
            par.append(f"{SINIF_AD[v][int(c.split('_')[1])]} {A[c].mean():.3f} ({100 * dd.mean():+.1f}, p={p:.3f})")
            SK[f"{kol}|{v}|{SINIF_AD[v][int(c.split('_')[1])]}"] = [float(A[c].mean()), float(100 * dd.mean()), float(p)]
        f1 = np.array([D[(kol, v)][s]["m"]["val_macro_f1"] for s in S1]); f0 = np.array([D[("K0", v)][s]["m"]["val_macro_f1"] for s in S1])
        e1 = np.array([ece(D[(kol, v)][s]["dir"]) for s in S1]); e0 = np.array([ece(D[("K0", v)][s]["dir"]) for s in S1])
        t1 = np.array([D[(kol, v)][s]["m"]["egitim_sure_sn"] for s in S1]); t0 = np.array([D[("K0", v)][s]["m"]["egitim_sure_sn"] for s in S1])
        vr = max(D[(kol, v)][s]["m"]["max_vram_mb"] for s in S1)
        ss = np.array([D[(kol, v)][s]["m"].get("secim_sure_sn", 0) for s in S1])
        pf = stats.ttest_rel(f1, f0).pvalue if np.any(np.abs(f1 - f0) > 1e-12) else 1.0
        pe = stats.ttest_rel(e1, e0).pvalue if np.any(np.abs(e1 - e0) > 1e-12) else 1.0
        SK[f"{kol}|{v}|mF1"] = [float(f1.mean()), float(100 * (f1 - f0).mean()), float(pf)]
        SK[f"{kol}|{v}|ECE"] = [float(e1.mean()), float(e0.mean()), float(pe)]
        yaz(f"  {v:7s} {kol:9s} " + " · ".join(par) + f" | mF1 {f1.mean():.4f} ({100 * (f1 - f0).mean():+.2f}, p={pf:.4f}) | ECE {e1.mean():.4f} vs K0 {e0.mean():.4f} (p={pe:.3f}) "
            f"| eğitim {t1.mean():.0f}s vs K0 {t0.mean():.0f}s | VRAM max {vr:.0f} | seçim max {ss.max():.2f}s")
# pozitif tahmin oranı (ikili veriler)
for v in ["sst2", "cr"]:
    for kol in ["K0", "temiz10", "belirsiz4"]:
        pp = np.mean([(pd.read_csv(D[(kol, v)][s]["dir"] / "preds_val.csv").pred == 1).mean() for s in S1])
        yaz(f"  {v} {kol} pozitif tahmin oranı {pp:.3f}")

# ══ bütçe
yaz("\n══ Süre / bütçe (tur 3)")
kuy = {}
for k in kayit:
    q = k["kuyruk"] or ""
    if q.startswith("tur3"):
        kuy.setdefault(q, dict(n=0, sure=0.0, tsure=0.0, rc0=0, bitmemis=0))
        a = kuy[q]; a["n"] += 1; a["sure"] += k["sure"] or 0; a["tsure"] += (k["m"] or {}).get("toplam_sure_sn", 0) or 0
        a["rc0"] += int(k["rc"] == 0); a["bitmemis"] += int(k["rc"] is None)
for q, a in sorted(kuy.items()):
    yaz(f"  kuyruk {q}: {a['n']} koşum (rc=0 {a['rc0']}, bitmemiş {a['bitmemis']}), .done sure {a['sure'] / 3600:.3f} sa · metrics toplam_sure {a['tsure'] / 3600:.3f} sa")
kuyruksuz = [k for k in kayit if k["run"] >= "20261004-1628" and not (k["kuyruk"] or "").startswith(("tur2", "tur3"))]
yaz(f"  2026-10-04 16:28 sonrası tur2/tur3 dışı koşum: {len(kuyruksuz)} · .done sure {sum((k['sure'] or 0) for k in kuyruksuz) / 3600:.3f} sa · "
    + ", ".join(f"{k['run']}[{k['kuyruk']}]" for k in kuyruksuz[:20]))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tahlil_tur3_cikti.txt").write_text("\n".join(satirlar), encoding="utf-8")
(OUT / "tahlil_tur3.json").write_text(json.dumps(dict(tutarlilik=TUT0, H07=H7, H07_ana=ANA7, H07_1b=B1, H09=H9, H09_tani=TANI9, sinif=SK, sizinti=SIZ,
                                                      ozet=dict(Dt7=Dt7, DR7=DR7, zp7=zp7, A7=A_yol, B7=B_yol, B7_aday=B_aday, Dt9=Dt9, DR9=DR9, zp9=zp9,
                                                                TUT9=TUT9, OLD9=OLD9, ZAR9=ZAR9)),
                                                 ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
print("yazıldı:", OUT / "tahlil_tur3_cikti.txt")
