#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_betimsel_test_sonrasi.py — TEST SONRASI BETİMSEL analiz (K5, deney-tahlilci, 2026-10-05).

Sözleşme: test kilidi k5_test_ac.py ile BİR KEZ açıldı. Bu betik yeni seçim/arama/ayar YAPMAZ, Holm
ailelerine bir şey eklemez, k5_test_ac.py'yi çağırmaz (yalnız eşleme yardımcılarını içe aktarır; bayrağa
dokunmaz). Tüm çıktılar "test sonrası betimsel" etiketlidir.

Çıktı: sonuclar/analiz_cache/k5_betimsel_cikti.json + stdout.
  §1 TREC test varyansı: seed başına test/val, sınıf başına doğruluk, felaket sayısı, test↔val sınıf
     dağılımı, val sınıf ağırlıklarıyla yeniden ağırlıklandırılmış test doğruluğu.
  §2 Val ↔ test tutarlılığı (aynı koşumların val_accuracy'si; aynı esli/holm tanımı).
  §3 Varyans/kuyruk (betimsel): std oranı bootstrap GA, Brown–Forsythe, H03 B-yolu p_std/p_min (C(20,10)).
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import k5_test_ac as K  # noqa: E402  (main() çağrılmaz)

TREC_AD = {0: "DESC", 1: "ENTY", 2: "ABBR", 3: "HUM", 4: "NUM", 5: "LOC"}
KOLLAR = ["kmeans", "R20", "vekil8", "kmeansrast", "tipik8"]
OUT = {}


def oku(p):
    d = pd.read_csv(p)
    return d["label"].to_numpy(), d["pred"].to_numpy()


def sinif_acc(y, p, C):
    return {c: float((p[y == c] == c).mean()) if (y == c).any() else None for c in range(C)}


E = K.envanter()
M, sorun, _ = K.esleme(E, KOLLAR)
assert not sorun, sorun

# ── değer tabloları
T, V, RUN = {}, {}, {}
for kol in KOLLAR:
    for v, ss in M[kol].items():
        for s, k in ss.items():
            yt, pt = oku(k["dir"] / K.KILITLI_CSV)
            T[(kol, v, s)] = float((yt == pt).mean())
            V[(kol, v, s)] = float(k["val"])
            RUN[(kol, v, s)] = k["run_id"]

# test-sonuclari.json ile öz-denetim
TS = json.loads((WS / "sonuclar/test-sonuclari.json").read_text(encoding="utf-8"))
fark = 0
for kol in KOLLAR:
    for v, oz in TS["kol_ozet"][kol].items():
        for sk, val in oz["seed_deger"].items():
            if abs(T[(kol, v, int(sk[1:]))] - val) > 1e-12:
                fark += 1
print(f"[öz-denetim] test-sonuclari.json seed değerleriyle fark: {fark}")
OUT["oz_denetim_fark"] = fark


def arr(D, kol, v, S):
    return np.array([D[(kol, v, s)] for s in S])


# ═══ §1 TREC
print("\n=== §1 TREC test varyansı (test sonrası betimsel) ===")
dag = {}
for sp in ["pool", "val", "test"]:
    y = pd.read_parquet(WS / f"data/trec/{sp}.parquet")["label"].to_numpy()
    dag[sp] = {TREC_AD[c]: float((y == c).mean()) for c in range(6)}
    print(sp, {k: round(x, 3) for k, x in dag[sp].items()})
OUT["trec_dagilim"] = dag
w_val = np.array([dag["val"][TREC_AD[c]] for c in range(6)])

satirlar = []
for kol in KOLLAR:
    for s, k in sorted(M[kol]["trec"].items()):
        yt, pt = oku(k["dir"] / K.KILITLI_CSV)
        yv, pv = oku(k["dir"] / "preds_val.csv")
        ct, cv = sinif_acc(yt, pt, 6), sinif_acc(yv, pv, 6)
        rew = float(sum(w_val[c] * ct[c] for c in range(6)))  # test sınıf doğrulukları, val sınıf ağırlıklarıyla
        tahmin_dag = {TREC_AD[c]: float((pt == c).mean()) for c in range(6)}
        satirlar.append(dict(kol=kol, seed=s, run=k["run_id"], test=T[(kol, "trec", s)], val=V[(kol, "trec", s)],
                             test_valagirlik=rew, **{f"t_{TREC_AD[c]}": ct[c] for c in range(6)},
                             **{f"v_{TREC_AD[c]}": cv[c] for c in range(6)},
                             **{f"pred_{a}": b for a, b in tahmin_dag.items()}))
df = pd.DataFrame(satirlar)
df.to_csv(WS / "sonuclar/analiz_cache/k5_trec_seed_sinif.csv", index=False)

ozet = {}
for kol in KOLLAR:
    d = df[df.kol == kol]
    ozet[kol] = dict(n=len(d), test_ort=d.test.mean(), test_std=d.test.std(ddof=1), test_med=d.test.median(),
                     test_min=d.test.min(), val_ort=d.val.mean(), val_std=d.val.std(ddof=1), val_min=d.val.min(),
                     rew_ort=d.test_valagirlik.mean(), rew_std=d.test_valagirlik.std(ddof=1),
                     felaket_070=int((d.test < 0.70).sum()), felaket_075=int((d.test < 0.75).sum()),
                     val_lt_075=int((d.val < 0.75).sum()),
                     rho_val_test=float(stats.spearmanr(d.val, d.test).statistic) if len(d) > 2 else None,
                     std_felaketsiz=float(d.test[d.test >= 0.70].std(ddof=1)))
    o = ozet[kol]
    print(f"{kol:10s} n={o['n']:2d} test {o['test_ort']:.4f}±{o['test_std']:.4f} med {o['test_med']:.4f} "
          f"min {o['test_min']:.3f} | val {o['val_ort']:.4f}±{o['val_std']:.4f} min {o['val_min']:.3f} | "
          f"valağırlıklı test {o['rew_ort']:.4f}±{o['rew_std']:.4f} | <0.70: {o['felaket_070']} <0.75: {o['felaket_075']} "
          f"| ρ(val,test) {o['rho_val_test']:.2f} | std(≥0.70) {o['std_felaketsiz']:.4f}")
OUT["trec_ozet"] = ozet

print("\nTREC test < 0.75 olan seed'ler (sınıf doğrulukları test | val):")
cok = df[df.test < 0.75].sort_values("test")
for _, r in cok.iterrows():
    print(f"  {r.kol:10s} s{r.seed:2d} {r.run}: test {r.test:.3f} val {r.val:.3f} | "
          + " ".join(f"{TREC_AD[c]} {r[f't_{TREC_AD[c]}']:.2f}/{r[f'v_{TREC_AD[c]}']:.2f}" for c in range(6))
          + " | tahmin NUM payı %.2f" % r["pred_NUM"])
OUT["trec_felaket_seedler"] = cok[["kol", "seed", "run", "test", "val"] + [f"t_{a}" for a in TREC_AD.values()]
                                  + [f"v_{a}" for a in TREC_AD.values()] + ["pred_NUM"]].to_dict("records")

# sınıf ortalamaları kol başına (test / val)
print("\nSınıf doğruluğu ort (test | val) ve test std:")
sinif_oz = {}
for kol in KOLLAR:
    d = df[df.kol == kol]
    sinif_oz[kol] = {a: dict(test=d[f"t_{a}"].mean(), val=d[f"v_{a}"].mean(), test_std=d[f"t_{a}"].std(ddof=1),
                             test_min=d[f"t_{a}"].min()) for a in TREC_AD.values()}
    print(f"  {kol:10s} " + " ".join(f"{a} {x['test']:.2f}/{x['val']:.2f}(sd{x['test_std']:.2f},min{x['test_min']:.2f})"
                                     for a, x in sinif_oz[kol].items()))
OUT["trec_sinif_ozet"] = sinif_oz

# varyans payı: test acc varyansının hangi sınıftan geldiği (ağırlıklı katkı) — R20
for kol in ["R20", "kmeans", "vekil8"]:
    d = df[df.kol == kol]
    w_t = np.array([dag["test"][a] for a in TREC_AD.values()])
    katki = {a: float(w_t[i] * np.cov(d[f"t_{a}"], d.test)[0, 1] / d.test.var(ddof=1)) for i, a in enumerate(TREC_AD.values())}
    print(f"  varyans katkısı ({kol}, test acc = Σ w_c·acc_c ⇒ Var payı): " + " ".join(f"{a} {x:+.2f}" for a, x in katki.items()))
    OUT.setdefault("trec_varyans_katki", {})[kol] = katki

# kmeans vs R20 eşli: medyan farkı, en kötü seed farkı
S20 = list(range(20))
k_, r_ = arr(T, "kmeans", "trec", S20), arr(T, "R20", "trec", S20)
d = k_ - r_
OUT["trec_kmeans_R20"] = dict(med_k=float(np.median(k_)), med_r=float(np.median(r_)), med_fark_puan=float((np.median(k_) - np.median(r_)) * 100),
                              med_esli_fark_puan=float(np.median(d) * 100), min_k=float(k_.min()), min_r=float(r_.min()),
                              min_fark_puan=float((k_.min() - r_.min()) * 100),
                              alt3_k=float(np.sort(k_)[:3].mean()), alt3_r=float(np.sort(r_)[:3].mean()),
                              felaket_k=int((k_ < 0.70).sum()), felaket_r=int((r_ < 0.70).sum()),
                              felaketsiz_D_puan=float(d[r_ >= 0.70].mean() * 100), felaketsiz_n=int((r_ >= 0.70).sum()),
                              felaketsiz_t_p=float(stats.ttest_rel(k_[r_ >= 0.70], r_[r_ >= 0.70]).pvalue))
print("\nkmeans↔R20 TREC test:", {a: round(b, 4) if isinstance(b, float) else b for a, b in OUT["trec_kmeans_R20"].items()})

# ═══ §2 Val ↔ test tutarlılığı
print("\n=== §2 Val ↔ test (aynı koşumlar) ===")
S0, S1 = list(range(10)), list(range(10, 20))
aileler = [("Aile 1", [("kmeans", "R20", v, S20) for v in K.VERILER]),
           ("Aile 2", [("vekil8", "R20", v, S20) for v in K.VERILER]),
           ("Aile 3", [(k, "R20", v, S1) for k in ("kmeansrast", "tipik8") for v in K.V3])]
VT = {}
for ad, kars in aileler:
    res = {}
    for kol, ref, v, S in kars:
        for nm, D in (("val", V), ("test", T)):
            x, r = arr(D, kol, v, S), arr(D, ref, v, S)
            e = K.esli(x, r)
            res.setdefault(f"{kol}↔{'K0' if S == S1 and ref == 'R20' else ref}|{v}", {})[nm] = e
    for nm in ("val", "test"):
        h = K.holm({k: e[nm]["t_p"] for k, e in res.items()})
        for k in res:
            res[k][nm]["t_p_holm"] = h[k]
    VT[ad] = res
    for k, e in res.items():
        a, b = e["val"], e["test"]
        yon = "AYNI" if np.sign(a["D_puan"]) == np.sign(b["D_puan"]) else "TERS"
        print(f"  {ad} {k:24s} val {a['D_puan']:+6.2f} (Holm {a['t_p_holm']:.4f}, std oranı {a['std_oran']:.2f}) | "
              f"test {b['D_puan']:+6.2f} [{b['ci_puan'][0]:+.2f},{b['ci_puan'][1]:+.2f}] (Holm {b['t_p_holm']:.4f}, std oranı {b['std_oran']:.2f}) | {yon}")
OUT["val_test"] = VT

# val toplu z-Wilcoxon (Aile 1)
z = np.concatenate([(arr(V, "kmeans", v, S20) - arr(V, "R20", v, S20)) / arr(V, "R20", v, S20).std(ddof=1) for v in K.VERILER])
OUT["val_toplu_z_p"] = K.wil(z)
print(f"  Aile 1 val toplu 80-çift z-Wilcoxon p = {OUT['val_toplu_z_p']:.2e}")

# val→test seviye düşüşü (aşırı-ayar işareti)
print("\nVal→test seviye (ort, puan):")
sev = {}
for kol in KOLLAR:
    for v in M[kol]:
        S = sorted(M[kol][v])
        sev[f"{kol}|{v}"] = dict(val=float(arr(V, kol, v, S).mean() * 100), test=float(arr(T, kol, v, S).mean() * 100))
for v in K.VERILER:
    print(f"  {v:7s} " + " ".join(f"{kol} {sev[f'{kol}|{v}']['val']:.2f}→{sev[f'{kol}|{v}']['test']:.2f}"
                                  for kol in KOLLAR if f"{kol}|{v}" in sev))
OUT["seviye"] = sev

# ═══ §3 Varyans / kuyruk (betimsel; H03/H03b B-yolu tanımının test karşılığı)
print("\n=== §3 Varyans/kuyruk (test sonrası betimsel; Holm dışı) ===")
rng = np.random.default_rng(0)
vk = {}
for v in K.VERILER:
    for nm, D in (("val", V), ("test", T)):
        k20, r20 = arr(D, "kmeans", v, S20), arr(D, "R20", v, S20)
        bs = []
        for _ in range(10000):
            i, j = rng.integers(0, 20, 20), rng.integers(0, 20, 20)
            sr = r20[j].std(ddof=1)
            if sr > 0:
                bs.append(k20[i].std(ddof=1) / sr)
        bf = float(stats.levene(k20, r20, center="median").pvalue)
        k10 = arr(D, "kmeans", v, S1)
        alt = list(combinations(range(20), 10))
        sd_k, mn_k = k10.std(ddof=1), k10.min()
        p_std = float(np.mean([r20[list(c)].std(ddof=1) <= sd_k for c in alt]))
        p_min = float(np.mean([r20[list(c)].min() >= mn_k for c in alt]))
        vk[f"{v}|{nm}"] = dict(std_oran=float(k20.std(ddof=1) / r20.std(ddof=1)), ga=np.percentile(bs, [2.5, 97.5]).tolist(),
                               bf_p=bf, p_std_s1019=p_std, p_min_s1019=p_min, min_k=float(k20.min()), min_r=float(r20.min()),
                               alt10pct_k=float(np.sort(k20)[:2].mean()), alt10pct_r=float(np.sort(r20)[:2].mean()))
        x = vk[f"{v}|{nm}"]
        print(f"  {v:7s} {nm:4s} std oranı {x['std_oran']:.2f} GA [{x['ga'][0]:.2f},{x['ga'][1]:.2f}] BF p {x['bf_p']:.4f} | "
              f"B-yolu (kmeans s10–19 vs R20 C(20,10)) p_std {p_std:.3f} p_min {p_min:.3f} | min k {x['min_k']:.3f} r {x['min_r']:.3f} | "
              f"alt-2 ort k {x['alt10pct_k']:.3f} r {x['alt10pct_r']:.3f}")
OUT["varyans_kuyruk"] = vk

(WS / "sonuclar/analiz_cache").mkdir(exist_ok=True)
(WS / "sonuclar/analiz_cache/k5_betimsel_cikti.json").write_text(
    json.dumps(OUT, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("\nyazıldı: sonuclar/analiz_cache/k5_betimsel_cikti.json, k5_trec_seed_sinif.csv")
