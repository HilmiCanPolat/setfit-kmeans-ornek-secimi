# -*- coding: utf-8 -*-
"""H25 ön-kayıtlı tahlili (Aile 6: havuzkm; Aile 6b: havuztc). Kart: hipotezler/H25.md (DEĞİŞTİRİLMEZ).

Bütçe S-D (kullanıcı kararı): 4 veri (emotion, ttc4900, ng20, dbpedia14) × 2 kol × s0–9 = 80 koşum.
Kartın S-A için yazılmış kısımları k-kuralıyla genellenir: Holm(2k), toplu sınama 10k değer, Ū/V̄ = k veri ağırlıksız ortalaması.
Yan tablo: S-A alt kümesi (Aile 6: emotion, ttc4900, ng20; Aile 6b: emotion, ttc4900) — ön-kayıtla birebir kıyas.

YALNIZ VAL: test_kilitli.json / preds_test_kilitli.csv / test.parquet hiçbir hesapta OKUNMAZ.
Girdiler: runs/*/config.json (varyant, seed→int, kuyruk), .done (rc), metrics.json (val_*), secim.json, preds_val.csv;
data/<v>/pool.parquet (yalnız havuz etiket önseli + metin uzunluğu); varyantlar/_ortak/cache gömmeleri (yalnız havuz);
varyantlar/_ortak/denetim/secim_denetimi_h25.json (0b-i, 0b-iv CPU denetimi). GPU kullanılmaz.
Çıktı: sonuclar/h25-tahlil.json, sonuclar/h25-tahlil.md (+ stdout).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob, json, math, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon, spearmanr, nct, t as tdist
from scipy.optimize import brentq

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
sys.path.insert(0, str(WS / "varyantlar" / "_ortak"))
S = list(range(10))
V4 = ["emotion", "ttc4900", "ng20", "dbpedia14"]
SA6, SA6b = ["emotion", "ttc4900", "ng20"], ["emotion", "ttc4900"]
KUYRUK = {"havuzkm": {"h25-yerel", "h25-yerel-v2"}, "havuztc": {"h25-yerel", "h25-yerel-v2"},
          "kmeans": {"v2-k-yerel"}, "baseline": {"v2-rakip-yerel"}, "typiclust": {"v2-t1-yerel"}}
KART_MTIME = "20261014-003315"   # hipotezler/H25.md mtime (2026-10-14 00:33:15 +0300)
TAVAN_B = {"emotion": 0.762, "ttc4900": 0.934, "ng20": 0.77, "dbpedia14": 0.973}   # dbpedia14: şef kararı 2026-10-14 (kartta yok)
KIRMIZI = {"emotion": 0.926, "ttc4900": 0.97, "ng20": 0.85, "dbpedia14": None}
MAN = json.load(open(WS / "data" / "data_manifest_v2.json", encoding="utf-8"))["veri"]
C = {v: int(MAN[v]["havuz_sinif_sayisi"]) for v in V4}
ADLAR = {v: MAN[v]["etiket_adlari"] for v in V4}
B_BOOT, B_PERM = 10000, 100000


def jl(p): return json.load(open(p, encoding="utf-8"))


# ---------------- koşum eşleme ----------------
def tara():
    tab = {}
    for d in glob.glob(str(R / "*")):
        p = Path(d)
        if not (p / "config.json").exists(): continue
        cf = jl(p / "config.json"); var = cf.get("varyant", "")
        kol, _, v = var.partition("_")
        if kol not in KUYRUK or v not in V4 or cf.get("kuyruk") not in KUYRUK[kol]: continue
        s = int(cf["seed"])
        if s not in S: continue
        if not (p / "metrics.json").exists() or not (p / ".done").exists(): continue   # yetim / ölü kopya dışlanır
        if jl(p / ".done").get("rc") != 0: continue
        tab.setdefault((kol, v, s), []).append(p)
    return tab


TAB = tara()
RUN, MET, SEC, MEKANIK = {}, {}, {}, []
for kol in KUYRUK:
    for v in V4:
        for s in S:
            L = TAB.get((kol, v, s), [])
            if len(L) != 1:
                MEKANIK.append(f"{kol}_{v}/s{s}: {len(L)} geçerli koşum")
                continue
            RUN[kol, v, s] = L[0]; m = jl(L[0] / "metrics.json")
            MET[kol, v, s] = {k: m[k] for k in m if not k.startswith("test")}   # test_* anahtarı alınmaz
            SEC[kol, v, s] = jl(L[0] / "secim.json")
assert not MEKANIK, MEKANIK


def arr(kol, v, key="val_accuracy"): return 100 * np.array([MET[kol, v, s][key] for s in S], float)


# ---------------- (0)/(0b)/(0c) ----------------
den = jl(WS / "varyantlar" / "_ortak" / "denetim" / "secim_denetimi_h25.json")
ob = dict(i=[], ii=[], iii=[], iv=[], idx_birebir=[], c0=[], sema_eki_ebeveynde_yok=[])
EGITIM_ALAN = ["n_shot", "n_egitim", "n_val", "seed", "govde", "govde_model", "govde_rev", "govde_adim", "body_lr", "onek",
               "havuzlama", "normalize", "hizli", "grad_ckpt", "max_seq_length", "sinif_sayisi", "num_iterations", "setfit_surum"]


def komut_ozu(p):
    k = jl(p / "config.json")["komut"][2:]; o = []; i = 0
    while i < len(k):
        if k[i] in ("--out", "--secim"): i += 2; continue
        o.append(k[i]); i += 1
    return o


for v in V4:
    for s in S:
        for kol, eb in (("havuzkm", "kmeans"), ("havuztc", "typiclust")):
            d = den["h25"][v][f"{kol}/s{s}"]
            ob["i"].append(bool(d.get("perm")))
            ob["idx_birebir"].append(list(SEC[kol, v, s]["havuz_idx"]) == list(d["havuz_idx"]))
            a, b = MET[kol, v, s], MET[eb, v, s]
            # H21 sonrası yalnız-kayıt şema eki (havuzlama/normalize/onek) ebeveyn metrics.json'unda yok → yalnız iki tarafta da varsa kıyaslanır;
            # havuz kolunda MPNet varsayılanı olmalı (mean, 0, None) — gövde kimliği govde_model + govde_rev ile ayrıca eşit.
            fark = [f for f in EGITIM_ALAN if (f in a and f in b and a[f] != b[f]) or (f in b and f not in a)]
            if (a.get("havuzlama"), a.get("normalize"), a.get("onek")) != ("mean", 0, None): fark.append("sema_eki_degeri")
            ob["sema_eki_ebeveynde_yok"].append(all(f not in b for f in ("havuzlama", "normalize", "onek")))
            ok2 = (not fark) and komut_ozu(RUN[kol, v, s]) == komut_ozu(RUN[eb, v, s]) and a["secim"] == kol
            ob["ii"].append(ok2 or f"{kol}_{v}/s{s}: {fark}")
            ob["iii"].append(a["n_egitim"] == C[v] * 8 and len(SEC[kol, v, s]["havuz_idx"]) == C[v] * 8
                             and len(set(SEC[kol, v, s]["havuz_idx"])) == C[v] * 8)
        ta, tb = SEC["havuzkm", v, s]["tani"], SEC["havuztc", v, s]["tani"]
        ob["iv"].append(ta["alt_hash"] == tb["alt_hash"] and ta["kume_hash"] == tb["kume_hash"])
for (kol, v, s), p in RUN.items():
    if kol in ("kmeans", "baseline", "typiclust"):
        ob["c0"].append(p.name.split("_")[0] < KART_MTIME)
OB = {k: (int(sum(x is True for x in L)), len(L), [x for x in L if x is not True][:5]) for k, L in ob.items()}
OB_GECTI = all(n == N for n, N, _ in OB.values())


# ---------------- istatistik yardımcıları ----------------
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); cur = 0.0
    for r, i in enumerate(o): cur = max(cur, min(1.0, (m - r) * ps[i])); adj[i] = cur
    return adj


def boot_ci(d):
    rng = np.random.default_rng(0); d = np.asarray(d)
    m = d[rng.integers(0, len(d), (B_BOOT, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def wil(d):
    d = np.asarray(d, float)
    if not np.any(np.abs(d) > 1e-12): return 1.0, "hepsi-sıfır"
    nz = d[np.abs(d) > 1e-12]
    bag = len(np.unique(np.round(np.abs(nz), 10))) < len(nz)
    yontem = "approx" if (bag or len(nz) < len(d) or len(d) > 50) else "exact"
    r = wilcoxon(d, alternative="two-sided", zero_method="wilcox", correction=False, method=yontem)
    return float(r.pvalue), yontem


def hl(d):
    d = np.asarray(d, float); i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def mde_t(sd, n=10, alpha=0.05, guc=0.8):
    df = n - 1; tc = tdist.ppf(1 - alpha / 2, df)
    f = lambda dz: float(nct.sf(tc, df, dz * math.sqrt(n)) + np.nan_to_num(nct.cdf(-tc, df, dz * math.sqrt(n)))) - guc
    return float(brentq(f, 0.01, 4) * sd)


def etiket(PU, HLU, Ub, PV, HLV, Pi):
    vsig = PV < 0.05 and HLV > 0
    if PU < 0.05 and HLU < 0 and Ub <= -1.0 and not vsig: e = "KOŞULLULUK TAM KAYNAK"
    elif PU < 0.05 and HLU < 0 and Ub <= -1.0 and vsig: e = "KISMEN KAYNAK"
    elif PU >= 0.05 and vsig and Pi is not None and Pi >= 0.7: e = "KOŞULLULUK GEREKSİZ"
    elif PU < 0.05 and HLU > 0 and Ub >= 1.0: e = "KOŞULSUZ ÜSTÜN"
    else: e = "BELİRSİZ"
    return e


# ---------------- aile analizi ----------------
def aile(veriler, x, u_ref, metric="val_accuracy", s_ref_key=None):
    """x: havuz kolu; u_ref: koşullu ebeveyn (kmeans / typiclust); r: baseline. Π = V̄ / D̄, D = u_ref − r."""
    k = len(veriler); out = {"veriler": veriler, "k": k, "metrik": metric, "veri": {}}
    pt, dU, dV, dU_S1, dV_S1, rawU, rawV = [], [], [], [], [], [], []
    for v in veriler:
        a, u, r = arr(x, v, metric), arr(u_ref, v, metric), arr("baseline", v, metric)
        U, Vd, D = a - u, a - r, u - r
        sU, sR = np.std(u, ddof=1), np.std(r, ddof=1)
        o = dict(ort_x=float(a.mean()), ort_u=float(u.mean()), ort_r=float(r.mean()),
                 std_x=float(np.std(a, ddof=1)), std_u=float(sU), std_r=float(sR),
                 std_orani=float(np.std(a, ddof=1) / sU),
                 U=float(U.mean()), U_ga=boot_ci(U), U_p=float(ttest_rel(a, u).pvalue), U_wil=wil(U)[0],
                 U_kazanir=int((U > 1e-9).sum()), U_sd=float(np.std(U, ddof=1)),
                 V=float(Vd.mean()), V_ga=boot_ci(Vd), V_p=float(ttest_rel(a, r).pvalue), V_wil=wil(Vd)[0],
                 V_kazanir=int((Vd > 1e-9).sum()), V_sd=float(np.std(Vd, ddof=1)), D=float(D.mean()),
                 dU_ort=float((U / sU).mean()), dV_ort=float((Vd / sR).mean()),
                 U_cift=[round(float(z), 2) for z in U], V_cift=[round(float(z), 2) for z in Vd])
        o["MDE_U"] = mde_t(o["U_sd"]); o["MDE_U_holm"] = mde_t(o["U_sd"], alpha=0.05 / (2 * k))
        o["MDE_V"] = mde_t(o["V_sd"]); o["MDE_V_holm"] = mde_t(o["V_sd"], alpha=0.05 / (2 * k))
        out["veri"][v] = o; pt += [o["U_p"], o["V_p"]]
        dU += list(U / sU); dV += list(Vd / sR); dU_S1 += list(U / np.std(U, ddof=1)); dV_S1 += list(Vd / np.std(Vd, ddof=1))
        rawU += list(U); rawV += list(Vd)
    h = holm(pt)
    for i, v in enumerate(veriler):
        o = out["veri"][v]; o["U_p_holm"], o["V_p_holm"] = float(h[2 * i]), float(h[2 * i + 1])
        o["U_anlamli"] = bool(o["U_p_holm"] < 0.05 and abs(o["U"]) >= 0.5)
        o["V_anlamli"] = bool(o["V_p_holm"] < 0.05 and abs(o["V"]) >= 0.5)
    (pU, mU), (pV, mV) = wil(dU), wil(dV); hp = holm([pU, pV])
    Ub = float(np.mean([out["veri"][v]["U"] for v in veriler])); Vb = float(np.mean([out["veri"][v]["V"] for v in veriler]))
    Db = float(np.mean([out["veri"][v]["D"] for v in veriler]))
    # Π bootstrap: seed indeksleri veriler arasında birlikte yeniden örneklenir
    rng = np.random.default_rng(0); I = rng.integers(0, 10, (B_BOOT, 10)); Vbs, Dbs = [], []
    for v in veriler:
        a, u, r = arr(x, v, metric), arr(u_ref, v, metric), arr("baseline", v, metric)
        Vbs.append((a - r)[I].mean(1)); Dbs.append((u - r)[I].mean(1))
    Vbs, Dbs = np.mean(Vbs, 0), np.mean(Dbs, 0); keep = Dbs > 0.5
    Pi = Vb / Db if Db > 0 else None
    T = dict(n_toplu=len(dU), P_U_ham=pU, P_V_ham=pV, yontem_U=mU, yontem_V=mV, P_U=float(hp[0]), P_V=float(hp[1]),
             HL_U=hl(dU), HL_V=hl(dV), dU_ort=float(np.mean(dU)), dV_ort=float(np.mean(dV)), Ub=Ub, Vb=Vb, Db=Db,
             Pi=Pi, Pi_ga=[float(np.percentile(Vbs[keep] / Dbs[keep], 2.5)), float(np.percentile(Vbs[keep] / Dbs[keep], 97.5))],
             Pi_atilan=int((~keep).sum()))
    T["karar"] = etiket(T["P_U"], T["HL_U"], Ub, T["P_V"], T["HL_V"], Pi)
    # duyarlılık S1–S3 (karar değiştirmez)
    s1 = holm([wil(dU_S1)[0], wil(dV_S1)[0]]); s2 = holm([wil(rawU)[0], wil(rawV)[0]])
    T["S1"] = dict(P_U=float(s1[0]), P_V=float(s1[1]), HL_U=hl(dU_S1), HL_V=hl(dV_S1),
                   karar=etiket(s1[0], hl(dU_S1), Ub, s1[1], hl(dV_S1), Pi))
    T["S2"] = dict(P_U=float(s2[0]), P_V=float(s2[1]), HL_U=hl(rawU), HL_V=hl(rawV),
                   karar=etiket(s2[0], hl(rawU), Ub, s2[1], hl(rawV), Pi))
    rng = np.random.default_rng(0); s3 = {}
    for ad, ref in (("U", u_ref), ("V", "baseline")):
        M = np.stack([(arr(x, v, metric) - arr(ref, v, metric)) / np.std(arr(ref, v, metric), ddof=1) for v in veriler])  # k×10
        T0 = M.mean(1).sum()
        sg = rng.choice([-1.0, 1.0], size=(B_PERM, k, 10))
        Tp = (sg * M[None]).mean(2).sum(1)
        s3[ad] = dict(T=float(T0), p=float((np.sum(np.abs(Tp) >= abs(T0) - 1e-12) + 1) / (B_PERM + 1)))
    T["S3"] = s3
    out["toplu"] = T
    return out


SONUC = {}
for ad, ver, x, u in (("6_SD", V4, "havuzkm", "kmeans"), ("6b_SD", V4, "havuztc", "typiclust"),
                      ("6_SA", SA6, "havuzkm", "kmeans"), ("6b_SA", SA6b, "havuztc", "typiclust")):
    SONUC[ad] = aile(ver, x, u)
    SONUC[ad + "_F1"] = aile(ver, x, u, metric="val_macro_f1")      # S4 / ön-kayıtlı ikincil
# ek bilgi: Aile 6 S-D, dbpedia14 hariç zaten = 6_SA. Kart S-A beklentisi (6b) 2 veri; S-D 6b'de ng20 + dbpedia14 eklendi.


# ---------------- (1) görülmemiş eşik / alt sınır ----------------
def esik(veriler, x, ebev, ad):
    L = []
    for v in veriler:
        o = SONUC[ad]["veri"][v]
        if o["U"] > 3.0: L.append(f"(a) {x}_{v}: U = {o['U']:+.2f} > +3.0")
        m = o["ort_x"] / 100
        if m > TAVAN_B[v]: L.append(f"(b) {x}_{v}: ort {m:.4f} > {TAVAN_B[v]}" + (" [eşik şef kararı, kartta yok]" if v == "dbpedia14" else ""))
        if KIRMIZI[v] and m > KIRMIZI[v]: L.append(f"KIRMIZI {x}_{v}: {m:.4f} > {KIRMIZI[v]}")
        if o["std_orani"] < 0.30: L.append(f"(c) {x}_{v}: std oranı {o['std_orani']:.2f} < 0.30")
        if o["ort_x"] < o["ort_r"] - 10: L.append(f"ALT {x}_{v}: {o['ort_x']:.2f} < baseline {o['ort_r']:.2f} − 10")
    return L


ESIK = {"6_SD": esik(V4, "havuzkm", "kmeans", "6_SD"), "6b_SD": esik(V4, "havuztc", "typiclust", "6b_SD"),
        "6_SA": esik(SA6, "havuzkm", "kmeans", "6_SA"), "6b_SA": esik(SA6b, "havuztc", "typiclust", "6b_SA")}


# ---------------- kapsam / boş sınıf ----------------
def kapsam_ist(sb, Cn, onsel):
    say = np.array([sb.get(str(c), sb.get(c, 0)) for c in range(Cn)], float); p = say / say.sum(); nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum() / math.log(Cn)); mm = 0.5 * (p + onsel)
    kl = lambda a, b: float((a[a > 0] * np.log(a[a > 0] / b[a > 0])).sum())
    dolu = say[say > 0]
    return dict(bos=int((say == 0).sum()), min=int(say.min()), max=int(say.max()), maxmin_dolu=float(say.max() / dolu.min()),
                H_norm=H, JS=0.5 * kl(p, mm) + 0.5 * kl(onsel, mm), n_sinif=int((say > 0).sum()))


HAVUZ = {v: pd.read_parquet(WS / "data" / v / "pool.parquet") for v in V4}
ONSEL = {v: np.bincount(HAVUZ[v].label.values, minlength=C[v]) / len(HAVUZ[v]) for v in V4}
den_kap = {(d["veri"], d["kol"], d["seed"]): d for d in den["kapsam"]}
KAP, kap_uyum = {}, []
for v in V4:
    for kol in ("havuzkm", "havuztc", "kmeans", "typiclust", "baseline"):
        rows = []
        for s in S:
            sj = SEC[kol, v, s]; k = kapsam_ist(sj["sinif_basina"], C[v], ONSEL[v])
            k["kucuk_kume_lt5"] = (sj.get("tani") or {}).get("kucuk_kume_lt5"); rows.append(k)
            if kol in ("havuzkm", "havuztc"):
                dd = den_kap[(v, kol, s)]
                kap_uyum.append(dd["bos"] == k["bos"] and dd["min"] == k["min"] and dd["max"] == k["max"] and abs(dd["JS"] - k["JS"]) < 1e-3)
        KAP[f"{kol}_{v}"] = dict(bos_seed=int(sum(r["bos"] > 0 for r in rows)), bos_toplam=int(sum(r["bos"] for r in rows)),
                                 min_ort=float(np.mean([r["min"] for r in rows])), max_ort=float(np.mean([r["max"] for r in rows])),
                                 maxmin_ort=float(np.mean([r["maxmin_dolu"] for r in rows])),
                                 H_ort=float(np.mean([r["H_norm"] for r in rows])), JS_ort=float(np.mean([r["JS"] for r in rows])),
                                 secim_cokusu=int(sum(r["n_sinif"] < 2 for r in rows)),
                                 kucuk_kume_ort=(float(np.mean([r["kucuk_kume_lt5"] for r in rows])) if rows[0]["kucuk_kume_lt5"] is not None else None),
                                 seed=rows)

# ---------------- mekanizma (betimsel) ----------------
import gomme
MEK = {}
for v in V4:
    z = gomme.yukle(v); emb = lambda idx: z["emb"][[z["konum"][int(i)] for i in idx]]
    ana = z["ana_idx"]; y_ana = HAVUZ[v].label.values[ana]; E_ana = emb(ana)
    M = np.stack([E_ana[y_ana == c].mean(0) for c in range(C[v])]); M /= np.linalg.norm(M, axis=1, keepdims=True)
    def proto(kol, s):
        idx = SEC[kol, v, s]["havuz_idx"]; y = HAVUZ[v].label.values[idx]
        if any(int(i) not in z["konum"] for i in idx): return None   # dbpedia14 baseline: aday evreni dışı (önbellekte yok)
        return float(np.mean(np.sum(emb(idx) * M[y], 1)))
    def joy_pay(kol, s, cls):
        df = pd.read_csv(RUN[kol, v, s] / "preds_val.csv", usecols=["pred"]); return float((df.pred == cls).mean())
    o = dict(
        ortusme_km=[len(set(SEC["havuzkm", v, s]["havuz_idx"]) & set(SEC["kmeans", v, s]["havuz_idx"])) for s in S],
        ortusme_tc=[len(set(SEC["havuztc", v, s]["havuz_idx"]) & set(SEC["typiclust", v, s]["havuz_idx"])) for s in S],
        proto={kol: [proto(kol, s) for s in S] for kol in ("havuzkm", "kmeans", "havuztc", "typiclust", "baseline")})
    o["proto_ort"] = {k: (float(np.mean(x)) if None not in x else None) for k, x in o["proto"].items()}
    tah = {}
    for kol in ("havuzkm", "kmeans", "havuztc", "typiclust", "baseline"):
        P = np.stack([np.bincount(pd.read_csv(RUN[kol, v, s] / "preds_val.csv", usecols=["pred"]).pred.values, minlength=C[v]) for s in S])
        tah[kol] = (P / P.sum(1, keepdims=True)).mean(0).round(4).tolist()
    o["tahmin_dagilimi"] = tah
    o["sinif_dogrulugu"] = {kol: {ADLAR[v][str(c)]: float(np.mean([MET[kol, v, s]["alt_grup"][f"sinif_{c}"] for s in S]))
                                  for c in range(C[v])} for kol in ("havuzkm", "kmeans", "havuztc", "typiclust", "baseline")}
    if v == "ng20":
        kisa = lambda kol, s: float(np.mean([len(t.split()) < 20 for t in HAVUZ[v].text.values[SEC[kol, v, s]["havuz_idx"]]]))
        o["kisa_pay_lt20"] = {kol: float(np.mean([kisa(kol, s) for s in S])) for kol in ("havuzkm", "kmeans", "havuztc", "typiclust", "baseline")}
    # [KEŞİF] seed düzeyi Spearman: U (havuzkm − kmeans) ile boş sınıf / JS / prototip yakınlığı
    U = arr("havuzkm", v) - arr("kmeans", v); ks = KAP[f"havuzkm_{v}"]["seed"]
    def rho(x):
        x = np.asarray(x, float)
        return None if np.ptp(x) == 0 else [float(spearmanr(U, x)[0]), float(spearmanr(U, x)[1])]
    o["kesif_rho"] = dict(bos=rho([r["bos"] for r in ks]), JS=rho([r["JS"] for r in ks]), proto=rho(o["proto"]["havuzkm"]))
    MEK[v] = o

# ---------------- süreler ----------------
SURE = {f"{kol}_{v}": dict(secim=float(np.mean([MET[kol, v, s]["secim_sure_sn"] for s in S])),
                           egitim=float(np.mean([MET[kol, v, s]["egitim_sure_sn"] for s in S])),
                           toplam_sa=float(np.sum([MET[kol, v, s]["toplam_sure_sn"] for s in S]) / 3600),
                           vram=float(max(MET[kol, v, s]["max_vram_mb"] for s in S)))
        for v in V4 for kol in ("havuzkm", "havuztc", "kmeans", "typiclust")}


def j(o):
    if isinstance(o, dict): return {str(k): j(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)): return [j(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, Path): return o.name
    return o


RUNIDS = {f"{kol}_{v}": [RUN[kol, v, s].name for s in S] for kol in KUYRUK for v in V4}
CIKTI = j(dict(kart="hipotezler/H25.md", butce="S-D", veriler=V4, run_ids=RUNIDS,
               mekanik=dict(n_her_hucre=10, rc0=True, eksik=MEKANIK), ob=OB, ob_gecti=OB_GECTI,
               kapsam_denetim_uyum=[int(sum(kap_uyum)), len(kap_uyum)],
               esik=ESIK, aile=SONUC, kapsam={k: {kk: x for kk, x in d.items() if kk != "seed"} for k, d in KAP.items()},
               kapsam_seed={k: d["seed"] for k, d in KAP.items() if k.startswith("havuz")},
               mekanizma=MEK, sure=SURE))


def test_anahtari(o):
    if isinstance(o, dict): return sum((str(k).startswith("test") and k != "test_anahtari_sayisi") + test_anahtari(x) for k, x in o.items())
    if isinstance(o, list): return sum(test_anahtari(x) for x in o)
    return 0


CIKTI["test_anahtari_sayisi"] = test_anahtari(CIKTI)
(WS / "sonuclar" / "h25-tahlil.json").write_text(json.dumps(CIKTI, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------- stdout özeti ----------------
print("0b:", OB, "GEÇTİ" if OB_GECTI else "İHLAL"); print("kapsam denetim uyumu", CIKTI["kapsam_denetim_uyum"])
for ad in ("6_SD", "6b_SD", "6_SA", "6b_SA"):
    for suf in ("", "_F1"):
        A = SONUC[ad + suf]; T = A["toplu"]
        print(f"\n== Aile {ad}{suf} (k={A['k']}) → {T['karar']}   eşik: {ESIK[ad] if not suf else '-'}")
        for v, o in A["veri"].items():
            print(f"  {v}: x {o['ort_x']:.2f} u {o['ort_u']:.2f} r {o['ort_r']:.2f} | U {o['U']:+.2f} {np.round(o['U_ga'],2)} p {o['U_p']:.3g} H {o['U_p_holm']:.3g} {'*' if o['U_anlamli'] else ''} "
                  f"| V {o['V']:+.2f} {np.round(o['V_ga'],2)} p {o['V_p']:.3g} H {o['V_p_holm']:.3g} {'*' if o['V_anlamli'] else ''} | D {o['D']:+.2f} std-or {o['std_orani']:.2f} MDE_U {o['MDE_U']:.2f}/{o['MDE_U_holm']:.2f}")
        print(f"  toplu: Ū {T['Ub']:+.2f} V̄ {T['Vb']:+.2f} D̄ {T['Db']:+.2f} Π {T['Pi']:.3f} {np.round(T['Pi_ga'],3)} (atılan {T['Pi_atilan']}) | "
              f"P_U {T['P_U']:.3g} ({T['yontem_U']}) HL_U {T['HL_U']:+.3f} d̄U {T['dU_ort']:+.3f} | P_V {T['P_V']:.3g} HL_V {T['HL_V']:+.3f} d̄V {T['dV_ort']:+.3f}")
        print(f"  S1 {T['S1']['karar']} S2 {T['S2']['karar']} S3 U p {T['S3']['U']['p']:.3g} V p {T['S3']['V']['p']:.3g}")
for k, d in KAP.items():
    if k.startswith("havuz"): print(k, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in d.items() if kk != "seed"})
for v, o in MEK.items():
    print(v, "örtüşme km", np.mean(o["ortusme_km"]), "tc", np.mean(o["ortusme_tc"]), "proto", {k: (round(x, 4) if x is not None else None) for k, x in o["proto_ort"].items()},
          "rho", o["kesif_rho"], o.get("kisa_pay_lt20"))
    print("   tahmin", o["tahmin_dagilimi"]); print("   sınıf", {k: {c: round(x, 3) for c, x in d.items()} for k, d in o["sinif_dogrulugu"].items()} if v == "emotion" else "")
print("test_anahtari_sayisi", CIKTI["test_anahtari_sayisi"])
