# -*- coding: utf-8 -*-
"""tur5a (H14, AG + TREC) — Aşama-3 İHLAL teşhisi + H14 kart kuralları (ara; CR = tur5b bekleniyor).
YALNIZ CPU, YALNIZ val. test.parquet / test_kilitli.json / preds_test_kilitli.csv OKUNMAZ.
Kullanım: CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python scripts/teshis_tahlil_tur5a_h14.py
Çıktı: sonuclar/analiz_cache/teshis_tahlil_tur5a_h14.json (+ stdout)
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
VERI = ["agnews", "trec"]
SIGMA = {"cr": 0.0312, "trec": 0.0322, "agnews": 0.0246}  # H14 kartı, ön-kayıtlı R20 std
OUT = WS / "sonuclar" / "analiz_cache" / "teshis_tahlil_tur5a_h14.json"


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
    for v in VERI:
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
    # karar (yedek tanım değil: CR bekleniyor → ARA)
    if Dk >= 1.0 and w.pvalue < 0.05 and kart["G16<G8"]:
        kr = "TUT"
    elif Dk < 0.25:
        kr = "ÖLDÜR"
    else:
        kr = "KARMA"
    kart["ara_karar_kural"] = kr
    rapor["kart"] = kart
    print("\n=== H14 kart (AG+TREC, ara) ===")
    print(json.dumps(kart, ensure_ascii=False, indent=1, default=str))
    OUT.write_text(json.dumps(rapor, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("yazıldı:", OUT)


if __name__ == "__main__":
    main()
