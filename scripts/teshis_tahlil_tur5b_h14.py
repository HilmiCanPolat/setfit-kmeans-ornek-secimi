# -*- coding: utf-8 -*-
"""tur5b (H14, CR) — Aşama-3 İHLAL teşhisi + H14 kart kuralları KESİN (AG + TREC + CR, 30 d).
(teshis_tahlil_tur5a_h14.py kopyası; VERI listesine CR eklendi, (a)/(b) yalnız CR için, (f) CR mekanizma bölümü eklendi.)
YALNIZ CPU, YALNIZ val. test.parquet / test_kilitli.json / preds_test_kilitli.csv OKUNMAZ.
Kullanım: CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python scripts/teshis_tahlil_tur5b_h14.py
Çıktı: sonuclar/analiz_cache/teshis_tahlil_tur5b_h14.json (+ stdout)
"""
import glob, json, os, re, sys, importlib.util
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf17"))
sys.stdout.reconfigure(encoding="utf-8")
WS = Path(__file__).resolve().parents[1]
R = WS / "runs"
SEEDS = list(range(10, 20))
VERI = ["agnews", "trec", "cr"]
TESHIS_VERI = ["cr"]  # (a)/(b) AG + TREC için tur5a betiğinde yapıldı
SIGMA = {"cr": 0.0312, "trec": 0.0322, "agnews": 0.0246}  # H14 kartı, ön-kayıtlı R20 std
OUT = WS / "sonuclar" / "analiz_cache" / "teshis_tahlil_tur5b_h14.json"


def run_dir(varyant, s):
    d = [x for x in glob.glob(str(R / f"2026*_{varyant}_s{s}")) if "_onucus_" not in x and "_duman_" not in x
         and re.search(rf"\d{{6}}_{varyant}_s{s}$", x)]
    assert d, (varyant, s)
    return Path(sorted(d)[-1])


def kol_ad(kol, n, v):
    if n == 8:
        return {"rastgele": f"rastgele_taze_{v}", "kmeans": f"kmeans_{v}"}[kol]
    return f"{kol}_n{n}_{v}"


def oku(kol, n, v):
    out = {}
    for s in SEEDS:
        d = run_dir(kol_ad(kol, n, v), s)
        m = json.load(open(d / "metrics.json", encoding="utf-8"))
        sc = json.load(open(d / "secim.json", encoding="utf-8"))
        out[s] = {"dir": d.name, "m": m, "sec": sc}
    return out


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    from setfit.data import create_samples
    sp = importlib.util.spec_from_file_location("kmsec", WS / "varyantlar" / "kmeans" / "secim.py")
    kmsec = importlib.util.module_from_spec(sp); sp.loader.exec_module(kmsec)
    gomme = kmsec.gomme

    D = {v: {(k, n): oku(k, n, v) for k in ["rastgele", "kmeans"] for n in [4, 8, 16]} for v in VERI}
    rapor = {"teshis": {}, "kart": {}}

    # ───── (a) sızıntı + (b) protokol
    for v in TESHIS_VERI:
        havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
        val = pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True)
        vnorm = set(norm(t) for t in val.text)
        vpre = set(norm(t)[:60] for t in val.text)
        Ev = np.load(WS / "sonuclar" / "analiz_cache" / f"gomme_{v}.npz")["val_emb"]
        Ev = Ev / np.linalg.norm(Ev, axis=1, keepdims=True)
        C = havuz.label.nunique()
        z = gomme.yukle(v)
        ana = z["ana_idx"]; y_ana = havuz.label.values[ana]
        tv = {}
        for (k, n), runs in D[v].items():
            r = {"sizinti_metin": 0, "sizinti_onek60": 0, "max_cos_val": [], "cos_ge_0.95": 0, "cos_ge_0.98": 0,
                 "n_dogru": True, "n_egitim_dogru": True, "adim": set(), "yeniden_uretim_esit": True,
                 "kume_sayisi_dogru": None, "alt_hash": {}, "egitim_sure": [], "vram": []}
            for s, x in runs.items():
                idx = x["sec"]["havuz_idx"]; m = x["m"]
                metin = [norm(t) for t in havuz.text.values[idx]]
                r["sizinti_metin"] += sum(t in vnorm for t in metin)
                r["sizinti_onek60"] += sum(t[:60] in vpre for t in metin)
                E, _ = gomme.gom(v, havuz, idx)
                E = E / np.linalg.norm(E, axis=1, keepdims=True)
                mc = (E @ Ev.T).max(1)
                r["max_cos_val"].append(float(mc.max()))
                r["cos_ge_0.95"] += int((mc >= 0.95).sum()); r["cos_ge_0.98"] += int((mc >= 0.98).sum())
                sb = x["sec"]["sinif_basina"]
                if not (len(sb) == C and all(int(c) == n for c in sb.values()) and len(idx) == n * C and m["n_shot"] == n):
                    r["n_dogru"] = False
                if m["n_egitim"] != n * C:
                    r["n_egitim_dogru"] = False
                r["adim"].add(m["govde_adim"])
                r["egitim_sure"].append(m["egitim_sure_sn"]); r["vram"].append(m["max_vram_mb"])
                if k == "rastgele":
                    yeni = [int(i) for i in create_samples(havuz[["text", "label"]], n, s).index]
                else:
                    yeni, tani = kmsec._kmeans_sec(havuz, n, s, uye="merkez")
                    ks = [len(tani["sinif"][c]["merkez_cos"]) for c in tani["sinif"]]
                    kk = all(len(x["sec"]["tani"]["sinif"][c]["kume_boylari"]) == n for c in x["sec"]["tani"]["sinif"])
                    r["kume_sayisi_dogru"] = (r["kume_sayisi_dogru"] is not False) and kk and all(q == n for q in ks)
                    # alt örneklem özeti (rng akışı N'den bağımsız olmalı) — kod yolunu birebir tekrarla
                    rng = np.random.default_rng(s); hs = []
                    for c in sorted(int(q) for q in np.unique(havuz.label.values)):
                        P = ana[y_ana == c]; mm = min(1000, int(np.ceil(0.5 * len(P))))
                        hs.append(hash(tuple(np.sort(rng.choice(P, size=mm, replace=False)).tolist())))
                    r["alt_hash"][s] = hash(tuple(hs))
                if list(map(int, yeni)) != list(map(int, idx)):
                    r["yeniden_uretim_esit"] = False
            r["adim"] = sorted(r["adim"])
            r["max_cos_val_max"] = max(r["max_cos_val"]); r["max_cos_val_ort"] = float(np.mean(r["max_cos_val"]))
            del r["max_cos_val"]
            r["egitim_sure_ort"] = float(np.mean(r["egitim_sure"])); r["vram_max"] = float(max(r["vram"]))
            del r["egitim_sure"], r["vram"]
            tv[f"{k}_n{n}"] = r
        # alt örneklem eşitliği N=4/8/16 (kmeans)
        for n in [4, 16]:
            tv[f"kmeans_n{n}"]["alt_ornek_esit_n8"] = all(
                tv[f"kmeans_n{n}"]["alt_hash"][s] == tv["kmeans_n8"]["alt_hash"][s] for s in SEEDS)
        for kk in tv:
            tv[kk].pop("alt_hash", None)
        # içiçelik rastgele_4 ⊆ rastgele_8 ⊆ rastgele_16
        ic = {"4in8": 0, "8in16": 0}
        for s in SEEDS:
            a4 = set(D[v][("rastgele", 4)][s]["sec"]["havuz_idx"]); a8 = set(D[v][("rastgele", 8)][s]["sec"]["havuz_idx"])
            a16 = set(D[v][("rastgele", 16)][s]["sec"]["havuz_idx"])
            ic["4in8"] += int(a4 <= a8); ic["8in16"] += int(a8 <= a16)
        tv["rastgele_icicelik_seed_sayisi"] = ic
        rapor["teshis"][v] = tv
        print(f"\n=== {v} (a)/(b) ===")
        for kk, r in tv.items():
            print(kk, json.dumps(r, ensure_ascii=False))

    # ───── (c)/(e) dağılım, sınıf bazında
    dag = {}
    for v in VERI:
        dag[v] = {}
        for (k, n), runs in D[v].items():
            acc = np.array([runs[s]["m"]["val_accuracy"] for s in SEEDS])
            sinif = pd.DataFrame([runs[s]["m"]["alt_grup"] for s in SEEDS], index=SEEDS)
            dag[v][f"{k}_n{n}"] = {"ort": float(acc.mean()), "std": float(acc.std(ddof=1)), "min": float(acc.min()),
                                   "max": float(acc.max()), "seed": acc.round(4).tolist(),
                                   "sinif_ort": sinif.mean().round(4).to_dict(), "sinif_min": sinif.min().round(4).to_dict(),
                                   "sinif_lt_0.30_hucre": int((sinif < 0.30).sum().sum()),
                                   "makro_f1_ort": float(np.mean([runs[s]["m"]["val_macro_f1"] for s in SEEDS]))}
        print(f"\n=== {v} (c) dağılım ===")
        for kk, r in dag[v].items():
            print(kk, f"ort {r['ort']:.4f} std {r['std']:.4f} min {r['min']:.4f} | sınıf ort {r['sinif_ort']} | sınıf min {r['sinif_min']} | <0.30 hücre {r['sinif_lt_0.30_hucre']}")
    rapor["dagilim"] = dag

    # (e) ayrıştırma: N=8→N=4 düşüş
    ayr = {}
    for v in VERI:
        a = {k: dag[v][f"{k}_n{n}"]["ort"] for k in ["rastgele", "kmeans"] for n in [4]}
        ayr[v] = {"rastgele_8to4": dag[v]["rastgele_n4"]["ort"] - dag[v]["rastgele_n8"]["ort"],
                  "kmeans_8to4": dag[v]["kmeans_n4"]["ort"] - dag[v]["kmeans_n8"]["ort"],
                  "rastgele_8to16": dag[v]["rastgele_n16"]["ort"] - dag[v]["rastgele_n8"]["ort"],
                  "kmeans_8to16": dag[v]["kmeans_n16"]["ort"] - dag[v]["kmeans_n8"]["ort"]}
        # sınıf bazında G(4)
        ayr[v]["sinif_G4"] = {c: round(dag[v]["kmeans_n4"]["sinif_ort"][c] - dag[v]["rastgele_n4"]["sinif_ort"][c], 4)
                              for c in dag[v]["kmeans_n4"]["sinif_ort"]}
        ayr[v]["sinif_G8"] = {c: round(dag[v]["kmeans_n8"]["sinif_ort"][c] - dag[v]["rastgele_n8"]["sinif_ort"][c], 4)
                              for c in dag[v]["kmeans_n8"]["sinif_ort"]}
        print(f"\n=== {v} (e) ===", json.dumps(ayr[v], ensure_ascii=False))
    rapor["ayristirma"] = ayr

    # ───── H14 kart kuralları (AG + TREC; CR beklemede)
    acc = {v: {(k, n): np.array([D[v][(k, n)][s]["m"]["val_accuracy"] for s in SEEDS]) for k in ["rastgele", "kmeans"]
               for n in [4, 8, 16]} for v in VERI}
    g = {v: {n: acc[v][("kmeans", n)] - acc[v][("rastgele", n)] for n in [4, 8, 16]} for v in VERI}
    kart = {"G_v": {}, "Gbar": {}}
    for v in VERI:
        kart["G_v"][v] = {n: {"G": float(g[v][n].mean() * 100), "GA95": [100 * q for q in boot_ci(g[v][n])],
                              "pozitif_seed": int((g[v][n] > 0).sum())} for n in [4, 8, 16]}
    for n in [4, 8, 16]:
        kart["Gbar"][n] = float(np.mean([g[v][n].mean() for v in VERI]) * 100)
    Dk = kart["Gbar"][4] - kart["Gbar"][16]
    d = np.concatenate([(g[v][4] - g[v][16]) / SIGMA[v] for v in VERI])
    w = wilcoxon(d, alternative="two-sided")
    kart["D"] = Dk; kart["d_n"] = len(d); kart["d_pozitif"] = int((d > 0).sum())
    kart["wilcoxon_D_p"] = float(w.pvalue); kart["wilcoxon_D_stat"] = float(w.statistic)
    kart["monoton_G4>=G8>=G16"] = bool(kart["Gbar"][4] >= kart["Gbar"][8] >= kart["Gbar"][16])
    kart["G16<G8"] = bool(kart["Gbar"][16] < kart["Gbar"][8])
    # ikincil (Holm, 3 test) — z = g/σ_v, tek yönlü (>0 / ≥0)
    z16 = np.concatenate([g[v][16] / SIGMA[v] for v in VERI]); z4 = np.concatenate([g[v][4] / SIGMA[v] for v in VERI])
    E1 = {v: acc[v][("kmeans", 8)] - acc[v][("rastgele", 16)] for v in VERI}
    E2 = {v: acc[v][("kmeans", 4)] - acc[v][("rastgele", 8)] for v in VERI}
    zE = np.concatenate([E1[v] / SIGMA[v] for v in VERI])
    p = {"i_G16>0": float(wilcoxon(z16, alternative="greater").pvalue),
         "ii_G4>0": float(wilcoxon(z4, alternative="greater").pvalue),
         "iii_E_k8-r16>=0": float(wilcoxon(zE, alternative="greater").pvalue)}
    sira = sorted(p, key=p.get); holm = {}; onceki = 0
    for i, kk in enumerate(sira):
        onceki = max(onceki, min(1.0, p[kk] * (3 - i))); holm[kk] = onceki
    kart["ikincil_p"] = p; kart["ikincil_holm"] = holm
    kart["E_v"] = {v: {"k8_r16": float(E1[v].mean() * 100), "k8_r16_GA": [100 * q for q in boot_ci(E1[v])],
                       "k4_r8": float(E2[v].mean() * 100), "k4_r8_GA": [100 * q for q in boot_ci(E2[v])],
                       "k4_r16": float((acc[v][("kmeans", 4)] - acc[v][("rastgele", 16)]).mean() * 100)} for v in VERI}
    # std oranı, min, Jaccard
    sj = {}
    for v in VERI:
        sj[v] = {}
        for n in [4, 8, 16]:
            sets = [set(D[v][("kmeans", n)][s]["sec"]["havuz_idx"]) for s in SEEDS]
            jac = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
            sj[v][n] = {"std_k": float(acc[v][("kmeans", n)].std(ddof=1)), "std_r": float(acc[v][("rastgele", n)].std(ddof=1)),
                        "oran": float(acc[v][("kmeans", n)].std(ddof=1) / acc[v][("rastgele", n)].std(ddof=1)),
                        "min_k": float(acc[v][("kmeans", n)].min()), "min_r": float(acc[v][("rastgele", n)].min()),
                        "jaccard_ort": float(np.mean(jac))}
    kart["std_jaccard"] = sj
    # süre ~ N
    kart["egitim_sure"] = {v: {f"{k}_n{n}": float(np.mean([D[v][(k, n)][s]["m"]["egitim_sure_sn"] for s in SEEDS]))
                               for k in ["rastgele", "kmeans"] for n in [4, 8, 16]} for v in VERI}
    # tavan kuralları
    kart["tavan"] = {f"{v}_G4>8": kart["G_v"][v][4]["G"] > 8.0 for v in VERI}
    kart["tavan"].update({f"{v}_G16>5": kart["G_v"][v][16]["G"] > 5.0 for v in VERI})
    kart["tavan"].update({f"{v}_n{n}_std_oran<0.30": sj[v][n]["oran"] < 0.30 for v in VERI for n in [4, 16]})
    kart["tavan"]["agnews_kmeans_mutlak>=0.88"] = {n: float(acc["agnews"][("kmeans", n)].mean()) >= 0.88 for n in [4, 16]}
    kart["tavan"]["cr_kmeans_mutlak>=0.909"] = {n: float(acc["cr"][("kmeans", n)].mean()) >= 0.909 for n in [4, 16]}
    kart["tavan"]["kesin_sizinti_cr>=0.924"] = {f"{k}_n{n}": float(acc["cr"][(k, n)].mean()) >= 0.924 for k in ["rastgele", "kmeans"] for n in [4, 16]}
    # karar (KESİN tanım: 3 veri, 30 d)
    if Dk >= 1.0 and w.pvalue < 0.05 and kart["G16<G8"]:
        kr = "TUT"
    elif Dk < 0.25:
        kr = "ÖLDÜR"
    else:
        kr = "KARMA"
    kart["karar_kural"] = kr
    rapor["kart"] = kart
    print("\n=== H14 kart (AG+TREC+CR, kesin) ===")
    print(json.dumps(kart, ensure_ascii=False, indent=1, default=str))
    rapor["cr_mekanizma"] = cr_mekanizma(D, gomme)
    OUT.write_text(json.dumps(rapor, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("yazıldı:", OUT)


def cr_mekanizma(D, gomme):
    """(f) CR: kmeans N16 düşüşü, kmeans N4 tavanı, rastgele N4 s11 — val tahminleri + dondurulmuş gömme tanıları.
    Yalnız preds_val.csv, secim.json, havuz ve val gömmeleri. Eşik ayarı (oracle/önsel-eşleşik) yalnız TANI'dır."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    v = "cr"
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
    val = pd.read_parquet(WS / "data" / v / "val.parquet").reset_index(drop=True)
    yv = val.label.values
    Ev = np.load(WS / "sonuclar" / "analiz_cache" / "gomme_cr.npz")["val_emb"]
    Ev = Ev / np.linalg.norm(Ev, axis=1, keepdims=True)
    Ep, eksik = gomme.gom(v, havuz, list(range(len(havuz))))
    assert eksik == 0
    Ep = Ep / np.linalg.norm(Ep, axis=1, keepdims=True)
    yp = havuz.label.values
    M = np.stack([Ep[yp == c].mean(0) for c in (0, 1)]); M /= np.linalg.norm(M, axis=1, keepdims=True)
    tip_p = (Ep * M[yp]).sum(1); marj_p = tip_p - (Ep * M[1 - yp]).sum(1)
    S = Ep @ Ep.T; np.fill_diagonal(S, -9)
    nn = np.argsort(-S, axis=1)[:, :10]
    knn_uyumsuz_p = (yp[nn] != yp[:, None]).mean(1) > 0.5
    del S
    uz = havuz.text.str.split().str.len().values
    out = {"havuz": {"P": {c: int((yp == c).sum()) for c in (0, 1)},
                     "m_c": {c: int(min(1000, np.ceil(0.5 * (yp == c).sum()))) for c in (0, 1)},
                     "uzunluk_ort": {c: float(uz[yp == c].mean()) for c in (0, 1)},
                     "tipiklik_ort": {c: float(tip_p[yp == c].mean()) for c in (0, 1)},
                     "marj_ort": {c: float(marj_p[yp == c].mean()) for c in (0, 1)},
                     "knn_uyumsuz_oran": {c: float(knn_uyumsuz_p[yp == c].mean()) for c in (0, 1)},
                     "corr_uzunluk_tipiklik": float(np.corrcoef(uz, tip_p)[0, 1]),
                     "corr_uzunluk_marj": float(np.corrcoef(uz, marj_p)[0, 1])},
           "val_pozitif_oran": float(yv.mean()), "kol": {}}
    satir = []
    for (k, n), runs in D[v].items():
        for s, x in runs.items():
            d = R / x["dir"]
            pr = pd.read_csv(d / "preds_val.csv")
            assert len(pr) == len(val) and (pr.label.values == yv).all()
            p1 = pr.proba_1.values; pred = pr.pred.values
            acc = float((pred == yv).mean())
            ths = np.unique(np.r_[p1, 0.5]); accs = [((p1 >= t).astype(int) == yv).mean() for t in ths]
            t_on = np.quantile(p1, 1 - yv.mean())  # tahmin pozitif oranı = val pozitif oranı (önsel eşleşik)
            idx = np.array(x["sec"]["havuz_idx"]); ys = np.array(x["sec"]["etiketler"])
            assert (yp[idx] == ys).all()
            Es = Ep[idx]
            mer = np.stack([Es[ys == c].mean(0) for c in (0, 1)]); mer /= np.linalg.norm(mer, axis=1, keepdims=True)
            lr = LogisticRegression(max_iter=2000, C=1.0).fit(Es, ys)
            ncm = (Ev @ mer.T).argmax(1)
            tani = x["sec"].get("tani", {})
            satir.append({"kol": f"{k}_n{n}", "seed": s, "acc": acc,
                          "pos_tahmin": float(pred.mean()), "proba1_ort": float(p1.mean()),
                          "acc_neg": float((pred[yv == 0] == 0).mean()), "acc_pos": float((pred[yv == 1] == 1).mean()),
                          "auc": float(roc_auc_score(yv, p1)), "oracle_esik_acc": float(max(accs)),
                          "onsel_esik_acc": float(((p1 >= t_on).astype(int) == yv).mean()),
                          "sabit_tahmin": bool(pred.min() == pred.max()),
                          "sec_uzunluk": float(uz[idx].mean()), "sec_uzunluk_neg": float(uz[idx][ys == 0].mean()),
                          "sec_uzunluk_pos": float(uz[idx][ys == 1].mean()),
                          "sec_tipiklik": float(tip_p[idx].mean()), "sec_marj": float(marj_p[idx].mean()),
                          "sec_marj_neg": float(marj_p[idx][ys == 0].mean()), "sec_marj_pos": float(marj_p[idx][ys == 1].mean()),
                          "sec_marj_negatif_say": int((marj_p[idx] < 0).sum()),
                          "sec_knn_uyumsuz": int(knn_uyumsuz_p[idx].sum()),
                          "neg_merkez_fark": float(mer[0] @ M[0] - mer[0] @ M[1]),
                          "pos_merkez_fark": float(mer[1] @ M[1] - mer[1] @ M[0]),
                          "merkez_hiza": float((mer[0] @ M[0] + mer[1] @ M[1]) / 2),
                          "vekil_ncm_val": float((ncm == yv).mean()), "vekil_ncm_pos_tahmin": float(ncm.mean()),
                          "vekil_lr_val": float(lr.score(Ev, yv)), "vekil_lr_pos_tahmin": float(lr.predict(Ev).mean()),
                          "merkez_cos_ort": (float(np.mean([q for c in tani["sinif"].values() for q in c["merkez_cos"]]))
                                             if k == "kmeans" else np.nan),
                          "kume_boy_min": (int(min(min(c["kume_boylari"]) for c in tani["sinif"].values()))
                                           if k == "kmeans" else np.nan)})
    df = pd.DataFrame(satir)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n=== CR (f) koşum başına ===")
    print(df.round(4).to_string(index=False))
    ozet = df.drop(columns=["seed"]).groupby("kol").mean(numeric_only=True)
    print("\n=== CR (f) kol ortalaması ===")
    print(ozet.round(4).T.to_string())
    out["kosum"] = df.round(5).to_dict(orient="records")
    out["kol"] = ozet.round(5).to_dict(orient="index")
    k16 = df[df.kol == "kmeans_n16"]
    out["k16_spearman_acc"] = {c: float(spearmanr(k16[c], k16.acc)[0]) for c in
                               ["pos_tahmin", "neg_merkez_fark", "sec_marj", "sec_uzunluk", "vekil_lr_val", "auc"]}
    out["esli"] = {}
    for n in (4, 8, 16):
        a = df[df.kol == f"kmeans_n{n}"].set_index("seed"); b = df[df.kol == f"rastgele_n{n}"].set_index("seed")
        out["esli"][n] = {c: {"ort": float((a[c] - b[c]).mean()), "negatif_seed": int(((a[c] - b[c]) < 0).sum())}
                          for c in ["acc", "oracle_esik_acc", "onsel_esik_acc", "auc", "vekil_lr_val", "vekil_ncm_val",
                                    "acc_neg", "acc_pos", "pos_tahmin", "sec_uzunluk", "sec_marj", "neg_merkez_fark"]}
        print(f"=== CR eşli G{n} (k − r) ===", json.dumps(out["esli"][n], ensure_ascii=False))
    print("=== kmeans_n16 Spearman(acc, ·) ===", json.dumps(out["k16_spearman_acc"], ensure_ascii=False))
    print("=== havuz ===", json.dumps(out["havuz"], ensure_ascii=False))
    # val kırılımı: sınıf × marj üçte-biri (val gömmesi, havuz merkezleri) ve uzunluk üçte-biri; kol başına 10 seed ort.
    vm = (Ev * M[yv]).sum(1) - (Ev * M[1 - yv]).sum(1); vl = val.text.str.split().str.len().values
    kir = {}
    for (k, n), runs in D[v].items():
        P = np.stack([pd.read_csv(R / runs[s]["dir"] / "preds_val.csv").pred.values for s in SEEDS]) == yv
        r_ = {}
        for c in (0, 1):
            for ad, z_ in (("marj", vm), ("uz", vl)):
                q = np.quantile(z_[yv == c], [1 / 3, 2 / 3])
                for t, (lo, hi) in enumerate(((-1e9, q[0]), (q[0], q[1]), (q[1], 1e9))):
                    mk = (yv == c) & (z_ > lo) & (z_ <= hi)
                    r_[f"c{c}_{ad}{t}"] = float(P[:, mk].mean())
        kir[f"{k}_n{n}"] = r_
    out["val_kirilim"] = kir
    print("=== val kırılımı (sınıf c, marj/uzunluk üçte-biri 0=düşük) ===")
    print(pd.DataFrame(kir).round(3).to_string())
    print("val marj üçte-bir sınırları pos:", np.quantile(vm[yv == 1], [1 / 3, 2 / 3]).round(3).tolist(),
          "neg:", np.quantile(vm[yv == 0], [1 / 3, 2 / 3]).round(3).tolist(), "val marj<0 oranı pos/neg:",
          round(float((vm[yv == 1] < 0).mean()), 3), round(float((vm[yv == 0] < 0).mean()), 3))
    s_kotu = int(k16.sort_values("acc").seed.iloc[0])
    x = D[v][("kmeans", 16)][s_kotu]["sec"]; idx = np.array(x["havuz_idx"]); ys = np.array(x["etiketler"])
    out["ornek_kotu_seed"] = s_kotu
    for c, ad in ((0, "neg"), (1, "pos")):
        grp = idx[ys == c]
        out[f"ornek_{ad}"] = [{"marj": round(float(marj_p[i]), 3), "kelime": int(uz[i]), "metin": str(havuz.text[i])[:140]}
                              for i in grp[np.argsort(marj_p[grp])]]
        print(f"=== kmeans_n16 s{s_kotu} {ad} seçimleri (marja göre) ===")
        for r_ in out[f"ornek_{ad}"]:
            print(" ", r_)
    return out


if __name__ == "__main__":
    main()
