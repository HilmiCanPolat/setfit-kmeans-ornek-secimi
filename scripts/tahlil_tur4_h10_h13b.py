"""Tur 4 kapanış tahlili: H10 (tipik8, tur3d) + H13b (MiniLM lr 1e-4, tur4f) + H07 onay kolu (tur3e).
Ön-kayıtlı karar kuralları kartlardaki gibi birebir. Yalnız val; test dosyaları (preds_test_kilitli.csv,
test_kilitli.json, test.parquet) OKUNMAZ. GPU kullanılmaz (gömmeler önbellekten).
Çıktı: sonuclar/analiz_cache/tahlil_tur4_h10_h13b.json + stdout."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, glob, math, re, hashlib
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, ttest_rel

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
S = list(range(10, 20))
SINIF = {"cr": ["neg", "poz"], "sst2": ["neg", "poz"],
         "trec": ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"],
         "agnews": ["World", "Sports", "Business", "Sci/Tech"]}
R20 = {"sst2": 0.8858, "cr": 0.8901, "trec": 0.7838, "agnews": 0.8290}


def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = [x for x in d if (Path(x) / "metrics.json").exists()]
    return Path(sorted(d)[-1])


def jl(p): return json.load(open(p, encoding="utf-8"))
def met(p): return jl(p / "metrics.json")
def cfg(p): return jl(p / "config.json")
def sec(p): return jl(p / "secim.json")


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
    return e, df


def jacc(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)


def acc(runs): return np.array([met(runs[s])["val_accuracy"] for s in S])


def j(o):
    if isinstance(o, dict): return {str(k): j(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)): return [j(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    return o


OUT = {}
# ============================ H10 ============================
V = ["cr", "trec", "agnews"]
h10 = {}; zall = []; pt = []; pw = []
for v in V:
    t8 = {s: run(f"tipik8_{v}", s) for s in S}
    km = {s: R / cfg(t8[s])["ebeveyn"] for s in S}
    kr = {s: run(f"kmeansrast_{v}", s) for s in S}
    k0 = {s: run(f"rastgele_taze_{v}", s) for s in S}
    a_t, a_k, a_r, a_0 = acc(t8), acc(km), acc(kr), acc(k0)
    T = a_t - a_k; zs = a_k.std(ddof=1); zall += list(T / zs)
    p_t = ttest_rel(a_t, a_k).pvalue; p_w = wilcoxon(a_t, a_k).pvalue; pt.append(p_t); pw.append(p_w)
    I = (a_k - a_t) - (a_r - a_0)
    # kod değişikliği teyidi
    kod = []
    for s in S:
        m = met(t8[s]); c = cfg(t8[s]); kom = [x for x in c["komut"][2:] if not x.endswith("metrics.json")]
        kod.append(dict(seed=s, run=t8[s].name, yeni_kod=("body_lr" in m), body_lr=m.get("body_lr"),
                        baslangic=c.get("baslangic"), komut=" ".join(kom), govde_adim=m["govde_adim"],
                        grad_ckpt=m["grad_ckpt"], govde_rev=m["govde_rev"][:7], n_egitim=m["n_egitim"]))
    # (0b) alt örneklem + seçim yeniden hesap (önbellek, CPU)
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet", columns=["label"]).reset_index(drop=True)
    z = np.load(WS / "varyantlar" / "_ortak" / "cache" / f"gomme_havuz_{v}.npz")
    zidx, zemb, ana = z["idx"], z["emb"], z["ana_idx"]; konum = {int(i): k for k, i in enumerate(zidx)}
    y_ana = havuz.label.values[ana]; siniflar = sorted(int(x) for x in np.unique(havuz.label.values))
    ob = []; div = {"tipik8": [], "kmeans": [], "kmeansrast": [], "K0": []}
    kap = {"tipik8": [], "kmeans": [], "kmeansrast": [], "K0": []}; k0_eksik = 0; ayni_kmeans = []
    for s in S:
        rng = np.random.default_rng(s); st = sec(t8[s]); sk = sec(km[s]); tani = st["tani"]["sinif"]
        hk = 0; ksub = 0; yeniden = []; alts = {}
        for c in siniflar:
            P = ana[y_ana == c]; m_ = min(1000, math.ceil(0.5 * len(P)))
            alt = np.sort(rng.choice(P, size=m_, replace=False)); alts[c] = alt
            hk += int(hashlib.sha1(np.asarray(alt, dtype=np.int64).tobytes()).hexdigest() == tani[str(c)]["alt_hash"])
            E = zemb[[konum[int(i)] for i in alt]]; mu = E.mean(0); mu /= np.linalg.norm(mu)
            yeniden += [int(alt[t]) for t in np.argsort(-(E @ mu), kind="stable")[:8]]
        ksel = sk["havuz_idx"]; aset = set(np.concatenate(list(alts.values())).tolist())
        ksub = sum(int(i) in aset for i in ksel)
        ob.append(dict(seed=s, alt_hash_eslesen=hk, sinif=len(siniflar), yeniden_ayni=(yeniden == st["havuz_idx"]),
                       kmeans_alt_icinde=f"{ksub}/{len(ksel)}"))
        ayni_kmeans.append(len(set(st["havuz_idx"]) & set(ksel)))
        for ad, rr in (("tipik8", t8[s]), ("kmeans", km[s]), ("kmeansrast", kr[s]), ("K0", k0[s])):
            idx = np.array(sec(rr)["havuz_idx"]); yy = havuz.label.values[idx]
            ic, kp = [], []
            for c in siniflar:
                ii = [int(i) for i in idx[yy == c] if int(i) in konum]
                if ad == "K0": k0_eksik += int((yy == c).sum()) - len(ii)
                if len(ii) < 2: continue
                E = zemb[[konum[i] for i in ii]]; G = E @ E.T
                ic.append(1 - G[np.triu_indices(len(ii), 1)].mean())
                Pc = ana[y_ana == c]; EP = zemb[[konum[int(i)] for i in Pc]]
                kp.append(float((EP @ E.T).max(1).mean()))
            div[ad].append(float(np.mean(ic))); kap[ad].append(float(np.mean(kp)))
    jac = [jacc(sec(t8[a])["havuz_idx"], sec(t8[b])["havuz_idx"]) for a, b in combinations(S, 2)]
    jac_k = [jacc(sec(km[a])["havuz_idx"], sec(km[b])["havuz_idx"]) for a, b in combinations(S, 2)]
    # sınıf kırılımı, macro-F1, ECE
    sin = {}
    for i, ad in enumerate(SINIF[v]):
        g = lambda rr: np.array([met(rr[s])["alt_grup"][f"sinif_{i}"] for s in S])
        dt, dk = g(t8) - g(km), g(t8) - g(k0)
        sin[ad] = dict(tipik8=g(t8).mean(), kmeans=g(km).mean(), K0=g(k0).mean(), kmeansrast=g(kr).mean(),
                       t_eksi_k=dt.mean(), p_tk=(wilcoxon(dt).pvalue if np.any(dt != 0) else 1.0),
                       t_eksi_K0=dk.mean())
    f1 = lambda rr: float(np.mean([met(rr[s])["val_macro_f1"] for s in S]))
    ec = {ad: float(np.mean([ece(rr[s])[0] for s in S])) for ad, rr in (("tipik8", t8), ("kmeans", km), ("K0", k0))}
    # TREC: tahmin dağılımı (hangi sınıfa yığılıyor)
    pdist = {}
    for ad, rr in (("tipik8", t8), ("kmeans", km)):
        cnt = np.zeros(len(SINIF[v]))
        for s in S:
            _, df = ece(rr[s]); cnt += np.bincount(df.pred.to_numpy(), minlength=len(SINIF[v]))
        pdist[ad] = dict(zip(SINIF[v], np.round(cnt / cnt.sum(), 3)))
    gercek = dict(zip(SINIF[v], np.round(np.bincount(ece(t8[10])[1].label.to_numpy(), minlength=len(SINIF[v])) / len(ece(t8[10])[1]), 3)))
    sure = lambda rr, k: float(np.mean([met(rr[s])[k] for s in S]))
    mcos = float(np.mean([np.mean([np.mean(x["merkez_cos"]) for x in sec(t8[s])["tani"]["sinif"].values()]) for s in S]))
    mcos_k = float(np.mean([np.mean([np.mean(x["merkez_cos"]) for x in sec(km[s])["tani"]["sinif"].values()]) for s in S]))
    h10[v] = dict(tipik8=a_t.mean(), kmeans=a_k.mean(), kmeansrast=a_r.mean(), K0=a_0.mean(), R20=R20[v],
                  T=T.mean(), T_ga=boot(T), T_ciftler=list(np.round(T, 4)), kazanan_t8=int((T > 0).sum()),
                  esit=int((T == 0).sum()), p_t=p_t, p_w=p_w, t8_eksi_K0=(a_t - a_0).mean(),
                  t8_eksi_R20=a_t.mean() - R20[v], G=(a_k - a_0).mean(), Rk=(a_r - a_0).mean(), I=I.mean(),
                  I_ga=boot(I), p_I=ttest_rel(a_k - a_t, a_r - a_0).pvalue,
                  std=dict(t8=a_t.std(ddof=1), k=a_k.std(ddof=1), K0=a_0.std(ddof=1), kr=a_r.std(ddof=1)),
                  std_oran_k=a_t.std(ddof=1) / a_k.std(ddof=1),
                  min=dict(t8=a_t.min(), k=a_k.min(), K0=a_0.min(), kr=a_r.min()),
                  jaccard_t8=float(np.mean(jac)), jaccard_t8_max=float(np.max(jac)), jaccard_k=float(np.mean(jac_k)),
                  ayni_seed_kesisim_kmeans=float(np.mean(ayni_kmeans)), n_sec=len(sec(t8[10])["havuz_idx"]),
                  cesitlilik_ic={k: float(np.mean(x)) for k, x in div.items()},
                  kapsama={k: float(np.mean(x)) for k, x in kap.items()}, K0_onbellek_disi=k0_eksik,
                  merkez_cos_t8=mcos, merkez_cos_k=mcos_k,
                  f1=dict(t8=f1(t8), k=f1(km), K0=f1(k0)), ece=ec, tahmin_dagilimi=pdist, val_dagilimi=gercek,
                  sinif=sin, egitim_sn=dict(t8=sure(t8, "egitim_sure_sn"), k=sure(km, "egitim_sure_sn")),
                  secim_sn=dict(t8=sure(t8, "secim_sure_sn"), k=sure(km, "secim_sure_sn")),
                  vram_max=max(met(t8[s])["max_vram_mb"] for s in S), ob=ob, kod=kod)
ht, hw = holm(pt), holm(pw)
for i, v in enumerate(V): h10[v]["p_t_holm"], h10[v]["p_w_holm"] = ht[i], hw[i]
Tbar = float(np.mean([h10[v]["T"] for v in V]))
zp = wilcoxon(zall).pvalue; zp_alt = wilcoxon(zall, alternative="less").pvalue
h10["_toplu"] = dict(Tbar=Tbar, z_wilcoxon_p=zp, z_wilcoxon_p_tek=zp_alt, n=len(zall),
                     Ibar=float(np.mean([h10[v]["I"] for v in V])))
# karar (kart Öldürme kuralı)
tavan = [v for v in V if h10[v]["T"] > 0.03] + (["CR≥0.909"] if h10["cr"]["tipik8"] >= 0.909 else []) + \
        (["AG≥0.880"] if h10["agnews"]["tipik8"] >= 0.880 else []) + (["TREC−R20>4"] if h10["trec"]["t8_eksi_R20"] > 0.04 else [])
h10["_karar"] = dict(tavan=tavan, TUT=bool(Tbar <= -0.0075 and zp < 0.05 and np.mean(zall) < 0),
                     OLDUR=bool(Tbar >= -0.0025), arti3=bool(Tbar >= 0.005 and zp < 0.05 and np.mean(zall) > 0))
OUT["H10"] = h10

# ============================ H13b ============================
V2 = ["sst2", "cr"]; h13b = {}; zall = []; pt = []; pw = []; Bcells = []
for v in V2:
    L = {kol: {s: run(f"minilm_lr_{kol}_{v}", s) for s in S} for kol in ("rastgele", "kmeans")}
    P = {kol: {s: R / cfg(L[kol][s])["ebeveyn"] for s in S} for kol in ("rastgele", "kmeans")}
    MP = {kol: {s: R / cfg(P[kol][s])["ebeveyn"] for s in S} for kol in ("rastgele", "kmeans")}  # MPNet
    a = {kol: acc(L[kol]) for kol in L}; ap = {kol: acc(P[kol]) for kol in P}; am = {kol: acc(MP[kol]) for kol in MP}
    G = a["kmeans"] - a["rastgele"]; Gm = ap["kmeans"] - ap["rastgele"]
    zs = a["rastgele"].std(ddof=1); zall += list(G / zs)
    p_t = ttest_rel(a["kmeans"], a["rastgele"]).pvalue; p_w = wilcoxon(a["kmeans"], a["rastgele"]).pvalue
    pt.append(p_t); pw.append(p_w)
    B = {kol: (a[kol] - ap[kol]) for kol in a}; Bcells += [B[kol].mean() for kol in B]
    # (0b) tek değişken + (0c) çöküş
    ob = []; cok = {}; loss = {}; loss_p = {}
    for kol in L:
        cok[kol] = 0; loss[kol] = []; loss_p[kol] = []
        for s in S:
            m, mp_ = met(L[kol][s]), met(P[kol][s]); c, cp = cfg(L[kol][s]), cfg(P[kol][s])
            kom = [x for x in c["komut"][2:] if not x.endswith("metrics.json")]
            komp = [x for x in cp["komut"][2:] if not x.endswith("metrics.json")]
            fark = [x for x in kom if x not in komp] + ["-" + x for x in komp if x not in kom]
            ob.append(dict(kol=kol, seed=s, havuz_ayni=sec(L[kol][s])["havuz_idx"] == sec(P[kol][s])["havuz_idx"],
                           body_lr=m.get("body_lr"), rev=m["govde_rev"][:7], param=m["param_sayisi"],
                           adim=m["govde_adim"], ebeveyn_adim=mp_["govde_adim"], komut_fark=fark))
            l = m.get("govde_son_loss"); loss[kol].append(l)
            if min(m["alt_grup"].values()) < 0.05 or l is None or not np.isfinite(l): cok[kol] += 1
            lg = [ln for ln in open(P[kol][s] / "stdout.log", encoding="utf-8", errors="replace") if "embedding_loss" in ln]
            mm = re.findall(r"'embedding_loss': '([0-9.e-]+)'", lg[-1]) if lg else []
            loss_p[kol].append(float(mm[0]) if mm else np.nan)
    sin = {}
    for i, ad in enumerate(SINIF[v]):
        g = lambda rr: np.array([met(rr[s])["alt_grup"][f"sinif_{i}"] for s in S])
        sin[ad] = {f"lr_{kol}": g(L[kol]).mean() for kol in L} | {f"h13_{kol}": g(P[kol]).mean() for kol in P}
    # uç koşum ayrıntısı
    uc = {}
    for kol in L:
        for s in S:
            m = met(L[kol][s])
            if m["val_accuracy"] < 0.60:
                _, df = ece(L[kol][s])
                uc[f"{kol}_s{s}"] = dict(val=m["val_accuracy"], alt_grup=m["alt_grup"], son_loss=m.get("govde_son_loss"),
                                        poz_tahmin_orani=float((df.pred == 1).mean()), sabit=bool(df.pred.nunique() == 1),
                                        h13_ayni_seed=met(P[kol][s])["val_accuracy"])
    h13b[v] = dict(lr_r=a["rastgele"].mean(), lr_k=a["kmeans"].mean(), h13_r=ap["rastgele"].mean(), h13_k=ap["kmeans"].mean(),
                   mp_r=am["rastgele"].mean(), mp_k=am["kmeans"].mean(),
                   G=G.mean(), G_ga=boot(G), G_ciftler=list(np.round(G, 4)), kazanan=int((G > 0).sum()),
                   Gm=Gm.mean(), dG=G.mean() - Gm.mean(), p_t=p_t, p_w=p_w,
                   B_r=B["rastgele"].mean(), B_k=B["kmeans"].mean(), B_r_ga=boot(B["rastgele"]), B_k_ga=boot(B["kmeans"]),
                   p_B_r=ttest_rel(a["rastgele"], ap["rastgele"]).pvalue, p_B_k=ttest_rel(a["kmeans"], ap["kmeans"]).pvalue,
                   std=dict(lr_r=a["rastgele"].std(ddof=1), lr_k=a["kmeans"].std(ddof=1), h13_r=ap["rastgele"].std(ddof=1), h13_k=ap["kmeans"].std(ddof=1)),
                   min=dict(lr_r=a["rastgele"].min(), lr_k=a["kmeans"].min(), h13_r=ap["rastgele"].min(), h13_k=ap["kmeans"].min()),
                   f1={kol: float(np.mean([met(L[kol][s])["val_macro_f1"] for s in S])) for kol in L},
                   ece={kol: float(np.mean([ece(L[kol][s])[0] for s in S])) for kol in L} | {f"h13_{kol}": float(np.mean([ece(P[kol][s])[0] for s in S])) for kol in P},
                   son_loss={kol: (float(np.mean(loss[kol])), float(np.max(loss[kol]))) for kol in loss},
                   son_loss_h13={kol: (float(np.nanmean(loss_p[kol])), float(np.nanmax(loss_p[kol]))) for kol in loss_p},
                   cokus=cok, sinif=sin, uc=uc,
                   ob_ozet=dict(havuz_ayni=sum(o["havuz_ayni"] for o in ob), body_lr=sorted({o["body_lr"] for o in ob}),
                                rev=sorted({o["rev"] for o in ob}), param=sorted({o["param"] for o in ob}),
                                adim=sorted({(o["adim"], o["ebeveyn_adim"]) for o in ob}),
                                komut_fark=sorted({" ".join(o["komut_fark"]) for o in ob})),
                   sure=float(np.mean([met(L[k][s])["toplam_sure_sn"] for k in L for s in S])))
ht, hw = holm(pt), holm(pw)
for i, v in enumerate(V2): h13b[v]["p_t_holm"], h13b[v]["p_w_holm"] = ht[i], hw[i]
Bbar = float(np.mean(Bcells)); Gbar = float(np.mean([h13b[v]["G"] for v in V2])); zp = wilcoxon(zall).pvalue
A = Bbar >= 0.01
k = dict(A=A, TEYIT=bool(A and Gbar >= 0.005 and all(h13b[v]["G"] > -0.01 for v in V2)),
         ZAYIFLATIR=bool(A and (Gbar < 0.0025 or any(h13b[v]["G"] <= -0.01 for v in V2))),
         AYAR_BASARISIZ=bool(not A),
         tavan=[f"{v}:{x}" for v in V2 for x, ok in (("a_r", h13b[v]["lr_r"] > h13b[v]["mp_r"]), ("a_k", h13b[v]["lr_k"] > h13b[v]["mp_k"]),
                                                     ("c", h13b[v]["G"] > (0.04 if v == "sst2" else 0.05)),
                                                     ("d", max(h13b[v]["B_r"], h13b[v]["B_k"]) > 0.15)) if ok])
h13b["_toplu"] = dict(Bbar=Bbar, Gbar=Gbar, Gbar_h13=float(np.mean([h13b[v]["Gm"] for v in V2])), z_wilcoxon_p=zp, n=len(zall))
h13b["_karar"] = k
OUT["H13b"] = h13b

# ============================ H07 onay kolu ============================
tr = acc({s: run("temizrast10_agnews", s) for s in S}); t10 = acc({s: run("temiz10_agnews", s) for s in S})
k0 = acc({s: run("rastgele_taze_agnews", s) for s in S})
OUT["H07_onay"] = dict(temizrast10_ort=tr.mean(), temizrast10_min=tr.min(), temizrast10_min_seed=S[int(tr.argmin())],
                       temiz10_min=t10.min(), K0_min=k0.min(), m_t10=(t10.min() - k0.min()) * 100,
                       m_tr=(tr.min() - k0.min()) * 100, fark=(t10.min() - tr.min()) * 100,
                       olcut_0792=bool(tr.min() <= 0.7920), tr_eksi_K0=(tr - k0).mean() * 100,
                       tr_degerleri=list(np.round(tr, 4)), K0_degerleri=list(np.round(k0, 4)),
                       r_tr=tr.std(ddof=1) / k0.std(ddof=1))

(WS / "sonuclar" / "analiz_cache" / "tahlil_tur4_h10_h13b.json").write_text(json.dumps(j(OUT), indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(j(OUT), indent=1, ensure_ascii=False))
