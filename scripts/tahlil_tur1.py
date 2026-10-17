# -*- coding: utf-8 -*-
"""Tur 1 tahlili (K4c, deney-tahlilci) — yalnız mevcut runs/*/metrics.json, secim.json, .done ve val/pool.

TEST KİLİTLİ: test.parquet, preds_test_kilitli.csv, test_kilitli.json OKUNMAZ.
Çıktı: sonuclar/analiz_cache/tahlil_tur1_cikti.txt + tahlil_tur1.json
Koşum: env/.venv/Scripts/python.exe scripts/tahlil_tur1.py
"""
import itertools
import json
import re
import statistics as st
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
OUT = WS / "sonuclar" / "analiz_cache"
VERI = ["sst2", "cr", "trec", "agnews"]
KOLLAR = ["temiz10", "vekil8", "kmeans"]
SINIF_AD = {"trec": {0: "DESC", 1: "ENTY", 2: "ABBR", 3: "HUM", 4: "NUM", 5: "LOC"},
            "agnews": {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"},
            "cr": {0: "neg", 1: "pos"}, "sst2": {0: "neg", 1: "pos"}}
satirlar = []


def yaz(*a):
    s = " ".join(str(x) for x in a)
    satirlar.append(s)
    print(s, flush=True)


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def norm_sert(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


# ── 1. koşum envanteri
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
test_anahtar = [k["run"] for k in kayit if k["m"] and any(x.startswith("test") for x in k["m"])]
yaz(f"metrics.json'da test_* anahtarı olan koşum: {len(test_anahtar)} {test_anahtar[:3]}")

# ── 2. mekanik ihlal: yetim kmeans_agnews_s2
yaz("\n== İHLAL (1) mekanik: kmeans_agnews_s2")
for k in kayit:
    if k["varyant"] == "kmeans_agnews" and k["seed"] == 2:
        yaz(f"  {k['run']} kuyruk={k['kuyruk']} rc={k['rc']} metrics={'var' if k['m'] else 'yok'} "
            f"val={k['m']['val_accuracy'] if k['m'] else '—'} sure={k['sure']}")
y = [k for k in kayit if k["varyant"] == "kmeans_agnews" and k["seed"] == 2]
if len(y) == 2:
    a, b = (json.loads((k["dir"] / "secim.json").read_text(encoding="utf-8"))["havuz_idx"] for k in y)
    yaz(f"  yetim ve yeniden koşum seçimi aynı: {a == b}")
    prog = json.loads((y[0]["dir"] / "progress.json").read_text(encoding="utf-8"))
    yaz(f"  yetim progress: {prog}")


# geçerli (rc=0 + metrics) tam koşumlar
def gecerli(var):
    r = {}
    for k in kayit:
        if k["varyant"] == var and k["rc"] == 0 and k["m"] is not None:
            if k["seed"] in r:
                yaz(f"  UYARI: {var} s{k['seed']} birden çok geçerli koşum: {r[k['seed']]['run']} / {k['run']}")
            r[k["seed"]] = k
    return r


D = {}
for v in VERI:
    D[("baseline", v)] = gecerli(f"baseline_{v}")
    D[("K0", v)] = gecerli(f"rastgele_taze_{v}")
    for c in KOLLAR:
        D[(c, v)] = gecerli(f"{c}_{v}")
for key, r in D.items():
    if len(r) != 10:
        yaz(f"  UYARI n≠10: {key} n={len(r)}")


def acc(key):
    r = D[key]
    return np.array([r[s]["m"]["val_accuracy"] for s in sorted(r)]), sorted(r)


# ── 3. sızıntı denetimi
yaz("\n== Sızıntı denetimi (seçilen ∩ val; havuz ∩ val) — normalize tam eşleşme + alfanümerik eşleşme + TF-IDF char 3-5 kosinüs")
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

sizinti = {}
for v in VERI:
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
    val = pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True)
    vset, vset2 = set(val.text.map(norm)), set(val.text.map(norm_sert))
    hn, hn2 = havuz.text.map(norm), havuz.text.map(norm_sert)
    h_val = int(hn.isin(vset).sum()); h_val2 = int(hn2.isin(vset2).sum())
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit(pd.concat([val.text, havuz.text.sample(min(20000, len(havuz)), random_state=0)]))
    Vv = vec.transform(val.text)
    for kol in ["baseline", "K0"] + KOLLAR:
        idx = set()
        etiket_ok = True
        for s, k in D[(kol, v)].items():
            sj = json.loads((k["dir"] / "secim.json").read_text(encoding="utf-8"))
            idx |= set(sj["havuz_idx"])
            if list(havuz.label.values[sj["havuz_idx"]]) != list(sj["etiketler"]):
                etiket_ok = False
        idx = sorted(idx)
        sec = havuz.iloc[idx]
        e1 = int(sec.text.map(norm).isin(vset).sum()); e2 = int(sec.text.map(norm_sert).isin(vset2).sum())
        cs = (vec.transform(sec.text) @ Vv.T).max(axis=1).toarray().ravel()
        sizinti[(kol, v)] = dict(n_tekil=len(idx), tam=e1, alnum=e2, cos_max=float(cs.max()), cos_ge09=int((cs >= 0.9).sum()),
                                 cos_ge08=int((cs >= 0.8).sum()), etiket_havuzla_ayni=etiket_ok)
        yaz(f"  {v:7s} {kol:9s} tekil seçilen={len(idx):4d} ∩val tam={e1} alnum={e2} tfidf-cos max={cs.max():.3f} "
            f"≥0.9:{(cs >= 0.9).sum()} ≥0.8:{(cs >= 0.8).sum()} etiket=havuz:{etiket_ok}")
    yaz(f"  {v:7s} HAVUZ ∩ val: tam={h_val} alnum={h_val2} (havuz {len(havuz)}, val {len(val)})")

# ── 4. ana istatistik
yaz("\n== Ana tablo (val_accuracy, puan = ×100)")
sonuc = {}
bm = {}
for v in VERI:
    b, sb = acc(("baseline", v)); k0, _ = acc(("K0", v))
    r20 = np.concatenate([b, k0])
    bm[v] = dict(b=b, k0=k0, r20=r20)
    yaz(f"  {v}: baseline {b.mean():.4f}±{b.std(ddof=1):.4f} min {b.min():.4f} | K0 {k0.mean():.4f}±{k0.std(ddof=1):.4f} min {k0.min():.4f} "
        f"| R20 {r20.mean():.4f}±{r20.std(ddof=1):.4f} | K0−base Welch p={stats.ttest_ind(k0, b, equal_var=False).pvalue:.3f}")


def boot_oran(x, ref, eslesik, B=10000, rng=np.random.default_rng(0)):
    o = []
    n = len(x)
    for _ in range(B):
        i = rng.integers(0, n, n)
        j = i if eslesik else rng.integers(0, len(ref), len(ref))
        sr = ref[j].std(ddof=1)
        if sr > 0:
            o.append(x[i].std(ddof=1) / sr)
    return np.percentile(o, [2.5, 97.5])


# R20 alt küme dağılımı (C(20,10)) — std/min/ort
alt_std, alt_min, alt_ort = {}, {}, {}
for v in VERI:
    r20 = bm[v]["r20"]
    combs = np.array(list(itertools.combinations(range(20), 10)), dtype=np.int8)
    X = r20[combs]
    alt_std[v], alt_min[v], alt_ort[v] = X.std(axis=1, ddof=1), X.min(axis=1), X.mean(axis=1)

ham_p_eslesik, ham_p_welch = {}, {}
for c in KOLLAR:
    for v in VERI:
        x, sx = acc((c, v)); b, sb = acc(("baseline", v)); k0 = bm[v]["k0"]
        assert sx == sb == list(range(10)), (c, v, sx, sb)
        d = x - b
        t = stats.ttest_rel(x, b)
        nz = d[np.abs(d) > 1e-12]
        try:
            w = stats.wilcoxon(x, b, zero_method="wilcox").pvalue if len(nz) > 0 else 1.0
        except ValueError:
            w = float("nan")
        we = stats.ttest_ind(x, k0, equal_var=False)
        bf_b = stats.levene(x, b, center="median").pvalue
        bf_k = stats.levene(x, k0, center="median").pvalue
        ci_b = boot_oran(x, b, True); ci_k = boot_oran(x, k0, False)
        sxs = x.std(ddof=1)
        p_std = float(np.mean(alt_std[v] <= sxs)); p_min = float(np.mean(alt_min[v] >= x.min()))
        p_ort = float(np.mean(alt_ort[v] >= x.mean()))
        rec = dict(ort=x.mean(), std=sxs, min=x.min(), max=x.max(), delta_b=d.mean() * 100, t_p=t.pvalue, w_p=w,
                   kazan=int((d > 1e-12).sum()), esit=int((np.abs(d) <= 1e-12).sum()), kaybet=int((d < -1e-12).sum()),
                   delta_k0=(x.mean() - k0.mean()) * 100, welch_p=we.pvalue, delta_r20=(x.mean() - bm[v]["r20"].mean()) * 100,
                   r_b=sxs / b.std(ddof=1), r_b_ci=ci_b.tolist(), r_k0=sxs / k0.std(ddof=1), r_k0_ci=ci_k.tolist(),
                   r_r20=sxs / bm[v]["r20"].std(ddof=1), bf_b=bf_b, bf_k0=bf_k, m_b=(x.min() - b.min()) * 100,
                   m_k0=(x.min() - k0.min()) * 100, p_std=p_std, p_min=p_min, p_ort_r20=p_ort,
                   runs=[D[(c, v)][s]["run"] for s in range(10)])
        sonuc[(c, v)] = rec
        ham_p_eslesik[(c, v)] = t.pvalue
        ham_p_welch[(c, v)] = we.pvalue


def holm(pd_):
    ks = sorted(pd_, key=lambda k: pd_[k])
    m = len(ks); out = {}; run = 0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * pd_[k]))
        out[k] = run
    return out


h_e = holm(ham_p_eslesik); h_w = holm(ham_p_welch)
h_wil = holm({k: sonuc[k]["w_p"] for k in sonuc})
for k in sonuc:
    sonuc[k]["t_p_holm"] = h_e[k]; sonuc[k]["welch_p_holm"] = h_w[k]; sonuc[k]["w_p_holm"] = h_wil[k]
# kart içi Holm (4 veri) — kartların ön-kayıtlı tanımı
for c in KOLLAR:
    hh = holm({v: sonuc[(c, v)]["t_p"] for v in VERI}); hw = holm({v: sonuc[(c, v)]["w_p"] for v in VERI})
    for v in VERI:
        sonuc[(c, v)]["t_p_holm4"] = hh[v]; sonuc[(c, v)]["w_p_holm4"] = hw[v]

for c in KOLLAR:
    yaz(f"\n-- {c}")
    for v in VERI:
        r = sonuc[(c, v)]
        yaz(f"  {v:7s} ort {r['ort']:.4f}±{r['std']:.4f} min {r['min']:.4f} | Δb {r['delta_b']:+.2f} t p={r['t_p']:.4f} "
            f"(Holm4 {r['t_p_holm4']:.4f}, Holm12 {r['t_p_holm']:.4f}) W p={r['w_p']:.4f} (Holm4 {r['w_p_holm4']:.4f}) "
            f"K/E/K {r['kazan']}/{r['esit']}/{r['kaybet']} | ΔK0 {r['delta_k0']:+.2f} Welch p={r['welch_p']:.4f} (Holm12 {r['welch_p_holm']:.4f}) "
            f"| ΔR20 {r['delta_r20']:+.2f} p_ort(R20 alt)={r['p_ort_r20']:.4f}")
        yaz(f"           std oranı vs base {r['r_b']:.2f} GA[{r['r_b_ci'][0]:.2f},{r['r_b_ci'][1]:.2f}] BF p={r['bf_b']:.3f} | vs K0 {r['r_k0']:.2f} "
            f"GA[{r['r_k0_ci'][0]:.2f},{r['r_k0_ci'][1]:.2f}] BF p={r['bf_k0']:.3f} | vs R20 {r['r_r20']:.2f} | m_b {r['m_b']:+.2f} m_K0 {r['m_k0']:+.2f} "
            f"| B-yolu p_std={r['p_std']:.3f} p_min={r['p_min']:.3f}")
    db = np.mean([sonuc[(c, v)]["delta_b"] for v in VERI]); dk = np.mean([sonuc[(c, v)]["delta_k0"] for v in VERI])
    dr = np.mean([sonuc[(c, v)]["delta_r20"] for v in VERI])
    kz = sum(sonuc[(c, v)]["kazan"] for v in VERI)
    # toplu: 40 çift z-skor farkı (baseline std'si ile ölçekli) Wilcoxon
    zf = np.concatenate([(acc((c, v))[0] - acc(("baseline", v))[0]) / acc(("baseline", v))[0].std(ddof=1) for v in VERI])
    wt = stats.wilcoxon(zf[np.abs(zf) > 1e-12]).pvalue
    yaz(f"  Δ̄ vs base {db:+.2f} · Δ̄ vs K0 {dk:+.2f} · Δ̄ vs R20 {dr:+.2f} · kazanılan seed çifti {kz}/40 · toplu z-Wilcoxon p={wt:.4f}")
    sonuc[(c, "_toplam")] = dict(db=db, dk=dk, dr=dr, kz=kz, wt=wt)
k0d = np.mean([(bm[v]["k0"].mean() - bm[v]["b"].mean()) * 100 for v in VERI])
yaz(f"\nK0 − baseline Δ̄ (4 veri) = {k0d:+.2f} puan")

# ── 5. CR tavan teşhisi
yaz("\n== CR tavan (0.904) teşhisi")
b = bm["cr"]["b"]; k0 = bm["cr"]["k0"]; r20 = bm["cr"]["r20"]
yaz(f"  baseline s8 hariç ort {np.delete(b, 8).mean():.4f}; K0 ort {k0.mean():.4f}; R20 ort {r20.mean():.4f}; R20 s8 hariç {np.delete(r20, 8).mean():.4f}")
yaz(f"  R20'nin 10'lu alt kümelerinde ort ≥ 0.904 payı: {np.mean(alt_ort['cr'] >= 0.904):.4f}; max alt ort {alt_ort['cr'].max():.4f}")
p = r20.mean(); se_val = np.sqrt(p * (1 - p) / 338)
yaz(f"  val n=338 → tek val kümesinin örnekleme SE'si ≈ {se_val * 100:.2f} puan (tüm koşumlarca paylaşılan, ortalamayla küçülmez)")
for c in ["vekil8", "kmeans"]:
    x = acc((c, "cr"))[0]
    yaz(f"  {c}: ort {x.mean():.4f}; tavan aşımı {(x.mean() - 0.904) * 100:+.2f} puan = {(x.mean() - 0.904) / se_val:.2f} val-SE; "
        f"0.904'ü aşan seed sayısı {(x > 0.904).sum()}/10; K0'da {(k0 > 0.904).sum()}/10, baseline'da {(b > 0.904).sum()}/10")
# kmeans CR std oranı < 0.30 (H03 tavanının 3. bileşeni)
yaz(f"  kmeans_cr std oranı vs base {sonuc[('kmeans', 'cr')]['r_b']:.3f} (eşik 0.30) · vs K0 {sonuc[('kmeans', 'cr')]['r_k0']:.3f} · vs R20 {sonuc[('kmeans', 'cr')]['r_r20']:.3f}")

# ── 6. H03 Jaccard
yaz("\n== H03 seed bağlılığı: ortalama ikili Jaccard (seçilen küme)")
jac = {}
for kol in ["kmeans", "baseline", "K0", "vekil8", "temiz10"]:
    for v in VERI:
        S = [set(json.loads((D[(kol, v)][s]["dir"] / "secim.json").read_text(encoding="utf-8"))["havuz_idx"]) for s in sorted(D[(kol, v)])]
        J = [len(a & b) / len(a | b) for a, b in itertools.combinations(S, 2)]
        jac[(kol, v)] = (float(np.mean(J)), float(np.max(J)))
    yaz(f"  {kol:9s} " + " ".join(f"{v} {jac[(kol, v)][0]:.3f}(max {jac[(kol, v)][1]:.3f})" for v in VERI))

# ── 7. H01 1b
yaz("\n== H01 (1b): kümesi değişmeyen seed'lerde temiz10 = baseline?")
h01 = {}
for v in VERI:
    for s in range(10):
        t = D[("temiz10", v)][s]; bb = D[("baseline", v)][s]
        st_ = json.loads((t["dir"] / "secim.json").read_text(encoding="utf-8"))
        sb_ = json.loads((bb["dir"] / "secim.json").read_text(encoding="utf-8"))
        tani = st_.get("tani") or {}
        ebe_ayni = tani.get("ebeveyn_havuz_idx") == sb_["havuz_idx"]
        nd = tani.get("n_degisen")
        ayni_kume = st_["havuz_idx"] == sb_["havuz_idx"]
        dv = t["m"]["val_accuracy"] - bb["m"]["val_accuracy"]
        df1 = t["m"]["val_macro_f1"] - bb["m"]["val_macro_f1"]
        pred_fark = None
        if ayni_kume:
            pa = pd.read_csv(t["dir"] / "preds_val.csv"); pb = pd.read_csv(bb["dir"] / "preds_val.csv")
            pred_fark = int((pa["pred"] != pb["pred"]).sum())
        h01[(v, s)] = dict(n_degisen=nd, ebeveyn_ayni=ebe_ayni, ayni_kume=ayni_kume, dval=dv, df1=df1, pred_fark=pred_fark)
        if ayni_kume or not ebe_ayni or nd == 0:
            yaz(f"  {v} s{s}: n_degisen={nd} ebeveyn_idx=baseline:{ebe_ayni} küme aynı:{ayni_kume} Δval={dv:+.6f} Δf1={df1:+.6f} tahmin farkı={pred_fark}")
    nds = [h01[(v, s)]["n_degisen"] for s in range(10)]
    yaz(f"  {v}: n_degisen/seed {nds} · değişmeyen seed {sum(1 for x in nds if x == 0)} · ebeveyn idx hepsi baseline: {all(h01[(v, s)]['ebeveyn_ayni'] for s in range(10))}")

# ── 8. H02 vekil tanısı
yaz("\n== H02 vekil tanısı: seçilen skor ↔ val_accuracy (veri içi Spearman)")
for v in VERI:
    sk, va, sec_k = [], [], []
    for s in range(10):
        k = D[("vekil8", v)][s]
        tani = json.loads((k["dir"] / "secim.json").read_text(encoding="utf-8"))["tani"]
        sk.append(tani["secilen_skor"]); va.append(k["m"]["val_accuracy"]); sec_k.append(tani["secilen_k"])
        kes = globals().setdefault("kes_" + v, []); kes.append(max(tani["ebeveyn_kesisim"]))
    rho = stats.spearmanr(sk, va)
    yaz(f"  {v}: ρ={rho.statistic:+.2f} p={rho.pvalue:.3f} · adayların ebeveynle maks kesişimi {max(globals()['kes_' + v])} · seçilen_k {sec_k} · seçilen skor ort {np.mean(sk):.3f}")

# ── 9. sınıf kırılımı
yaz("\n== Sınıf doğruluğu (alt_grup, 10 seed ort±std)")
sinif = {}
for v in VERI:
    for kol in ["baseline", "K0"] + KOLLAR:
        A = pd.DataFrame([D[(kol, v)][s]["m"]["alt_grup"] for s in sorted(D[(kol, v)])])
        sinif[(kol, v)] = {c: (float(A[c].mean()), float(A[c].std(ddof=1))) for c in A.columns}
        yaz(f"  {v:7s} {kol:9s} " + " ".join(f"{SINIF_AD[v][int(c.split('_')[1])]} {A[c].mean():.3f}±{A[c].std(ddof=1):.3f}" for c in A.columns)
            + f" | macroF1 {np.mean([D[(kol, v)][s]['m']['val_macro_f1'] for s in D[(kol, v)]]):.4f}")
# eşli fark: TREC DESC, AG Sci/Tech
for v, c in [("trec", "sinif_0"), ("agnews", "sinif_3"), ("agnews", "sinif_2"), ("cr", "sinif_1")]:
    b_ = np.array([D[("baseline", v)][s]["m"]["alt_grup"][c] for s in range(10)])
    for kol in KOLLAR:
        x_ = np.array([D[(kol, v)][s]["m"]["alt_grup"][c] for s in range(10)])
        yaz(f"  {v} {SINIF_AD[v][int(c[-1])]} {kol}: Δ {100 * (x_ - b_).mean():+.1f} puan eşli t p={stats.ttest_rel(x_, b_).pvalue:.4f} std {x_.std(ddof=1):.3f} vs {b_.std(ddof=1):.3f}")

# ── 10. süre / bütçe
yaz("\n== Süre / bütçe (.done sure_sn)")
kuy = {}
for k in kayit:
    if k["sure"] is not None:
        kuy.setdefault(k["kuyruk"], []).append(k["sure"])
for q, ss in sorted(kuy.items(), key=lambda x: str(x[0])):
    yaz(f"  kuyruk {q}: {len(ss)} koşum, {sum(ss) / 3600:.3f} saat")
tur1 = sum(sum(ss) for q, ss in kuy.items() if q and q.startswith("tur1"))
k3 = sum(sum(ss) for q, ss in kuy.items() if q and q.startswith("k3"))
yaz(f"  tur1 toplam (tamamlanan koşumlar) {tur1 / 3600:.3f} saat; k3 toplam {k3 / 3600:.3f} saat; diğer {sum(sum(ss) for q, ss in kuy.items() if not (q and (q.startswith('tur1') or q.startswith('k3')))) / 3600:.3f}")
yaz("  ikincil süre (egitim_sure_sn ort, 10 seed):")
for v in VERI:
    yaz("   " + v + " " + " ".join(f"{kol} {np.mean([D[(kol, v)][s]['m']['egitim_sure_sn'] for s in D[(kol, v)]]):.0f}s/"
                                   f"seç {np.mean([D[(kol, v)][s]['m'].get('secim_sure_sn', 0) for s in D[(kol, v)]]):.1f}s/"
                                   f"vram {np.max([D[(kol, v)][s]['m']['max_vram_mb'] for s in D[(kol, v)]]):.0f}"
                                   for kol in ["baseline", "K0"] + KOLLAR))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tahlil_tur1_cikti.txt").write_text("\n".join(satirlar), encoding="utf-8")
(OUT / "tahlil_tur1.json").write_text(json.dumps({f"{a}|{b}": r for (a, b), r in sonuc.items()}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("yazıldı:", OUT / "tahlil_tur1_cikti.txt")
