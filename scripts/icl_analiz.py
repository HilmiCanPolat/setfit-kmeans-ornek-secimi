#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
icl_analiz.py — H24 (Basamak 3, Qwen2.5-7B-Instruct-AWQ ICL) ön-kayıtlı analizi (Holm ailesi 5). deney-tahlilci yazdı
(2026-10-17), hiçbir H24 test dosyası açılmadan. Bağlayıcı: hipotezler/H24.md "Öldürme kuralı = karar kuralı" (0a)–(5),
"Literatürde görülmemiş kadar iyi eşiği" (a)–(d), "Ön-kayıtlı analiz (bağlayıcı) — Holm ailesi 5" BİREBİR.

Bu betik YALNIZ val okur: runs/*_icl_*/{config.json,.done,metrics.json,preds_val.csv} + kaynak SetFit koşumlarının
{secim.json,preds_val.csv,metrics.json}. Hiçbir preds_test_kilitli.csv / test_kilitli.json / data/*/test.parquet dosyasını
açmaz, hash'lemez, adını bile kurmaz (test yolu yalnız scripts/v2_test_ac_h24.py `ac --ac` içinde; o betik bu modülü
sha256 sabitiyle içe aktarır ve aynı `analiz()` yolunu test sayılarıyla çağırır).

Kapsam (kart):
  Kapılar (0a) işlerlik, (0b) biçim, (0c) tek değişken, (0d) n = 10/hücre, (0e) A+ determinizm (teyitasil ↔ teyit, val
  tahmin uyuşması ≥ 0.995; test için yalnız hash, burada YOK). Eşikler (a) Δ_v > +7.7, (b) mutlak tavanlar, (c)
  kontaminasyon, (d) alt sınır → İNCELE / KIRMIZI.
  Aile 5 (H24a): veri başına ttest_rel çift yönlü Holm-k; bootstrap %95 GA (10 000, rng 0); toplu Glass-Δ (σ_v = baseline
  std, ddof 1) 30 değer wilcoxon(two-sided, wilcox, correction=False, method="auto") → P_top; yön HL; TOST seed düzeyi
  δ_s = ort_v Δ_v(s) %90 GA ⊂ [−1, +1]; karar AKTARILIR / KISMEN / GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR) / TERS; k < 2 → betimsel.
  Aile 5-var: Brown–Forsythe levene(center="median"), Holm-k.
  Aile 5b (H24b): Y_v = typiclust − kmeans, K_v = kcenter − baseline; Holm-2k; toplu P^Y (σ = kmeans std), P^K (σ =
  baseline std), Holm2; karar adları H20 ile aynı (scripts/v2_test_ac.py H20 bloğu) + "düşük güç" etiketi.
  Aile 5c (H24c): E_{v,m}(s) = ICL − SetFit (aynı v, m ∈ {baseline, kmeans}, seed, aynı değerlendirme satırları), ttest_rel,
  Holm-6; hüküm ICL ÜSTÜN / SetFit ÜSTÜN / FARK GÖSTERİLEMEDİ. Betimsel: I_v, en iyi yöntem kıyası, maliyet tablosu.
  Duyarlılık S1 (geçersizleri dışlayan doğruluk), S2 (σ = eşli fark std), S3 (ilk-token etiket-kısıtlı doğruluk),
  S4 (diğer split; yalnız test modunda, açılış betiği verir).
Dışlananlar: varyant ya da dizin adında `_teyit`, `_teyitasil`, `teyitk`, `duman_` geçen koşumlar analize GİRMEZ ((0e)
yalnız teyit üçlüsünü ayrıca okur). `icl_kapi_*` yalnız kernel kapı kaydı olarak çapraz denetlenir.

Kullanım:
  env/.venv/Scripts/python.exe scripts/icl_analiz.py --kuru      # ön-çalıştırma → sonuclar/h24-val-tahlil-kuru.md
  env/.venv/Scripts/python.exe scripts/icl_analiz.py             # VAL tahlili → sonuclar/h24-val-tahlil.{md,json}
  [--disla v:neden ...]  k-kuralı (neden ∈ yetersiz_seed, isleyis_0a, bicim_0b); kapılar zaten kendiliğinden düşürür.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

# ───────────────────────── yollar (kok_ayarla ile değiştirilebilir; yalnız sahte sınama için) ─────────────────────────
WS = RUNS = SONUC = KART = None


def kok_ayarla(ws):
    global WS, RUNS, SONUC, KART
    WS = Path(ws)
    RUNS, SONUC, KART = WS / "runs", WS / "sonuclar", WS / "hipotezler" / "H24.md"


kok_ayarla(Path(__file__).resolve().parents[1])
A1_BETIK = Path(__file__).resolve().parent / "v2_test_ac.py"     # yardımcılar (holm, hl, boot_ci, tost_ga)

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# SABİT BLOK — hipotezler/H24.md (ön-kayıt 2026-10-09; sha256 orkestrasyon_durumu.md) + kullanıcı kararları
# 2026-10-12 23:00 (test yolu B, açılış-4; dbpedia14 test alt örneklemi + 128-token) ve 2026-10-13 06:58 (bütçe
# merdiveni: dbpedia14 val 500 / test 1000, indeksler aynı rng'nin ilk 500/1000'i). Açılış-4 sonrası DEĞİŞMEZ.
# ═════════════════════════════════════════════════════════════════════════════════════════════════
KART_SHA256 = "9d7059923ce03d9a1c2983ef1fa423dc277c8436a1cd646f5d2c39cfb3c5c3d0"
A1_BETIK_SHA256 = "7a99818695e032bc4ba6fd90235d2ad4cc95f3a51f424a298c515fbb400411a5"
SABLON_SHA256 = "1ba88a831e6f8672b0a8e45f11f70707e7ebc67c170792c071b99e7331f7da71"     # günlük 2026-10-12
MODEL_REV = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
KESME_TOKEN = 128

VERILER = ["emotion", "ttc4900", "dbpedia14"]
KOLLAR = ["baseline", "kmeans", "typiclust", "kcenter"]
SEEDLER = list(range(10))                     # s0–9; ek seed yok (M9)
C = {"emotion": 6, "ttc4900": 7, "dbpedia14": 14}
DISLA_DESEN = ("_teyit", "_teyitasil", "teyitk", "duman_")
TEYIT = [("kmeans", "emotion", 3), ("baseline", "ttc4900", 7)]      # (0e) kart

# Değerlendirme indeksleri (sablon.sha_obj; günlük 2026-10-12 + varyantlar/h24/beklenen_onek.json, ilk koşumdan önce)
VAL_IDX_SHA = {"emotion": "b1c32e2197c96b83093960b247b9a8eac730c9527f14fa7691c116b77d679a63",
               "ttc4900": "a32d1b315f141c57320c8281105f54424b7e74c1a8aa45be6c34c3b4017f9e2e",
               "dbpedia14": "b1c32e2197c96b83093960b247b9a8eac730c9527f14fa7691c116b77d679a63"}
VAL_IDX_SHA_KUCUK = {"dbpedia14": "0a336b5187e6b52c1db6e9bf547d88f2607068acb8439179ff988509e0525527"}

ALFA = 0.05
MARJ = 0.5                 # veri başına "anlamlı" = Holm p < 0.05 VE |Δ| ≥ 0.5 puan (H24a, 5b, 5c)
TOST_MARJ = 1.0            # H24a İHMAL: δ_s %90 GA ⊂ [−1.0, +1.0]; H24b Y (H20a DENK tanımı) aynı
K_MARJ = 1.0               # H20b: |K̄| eşiği
BOOT_B, BOOT_RNG = 10000, 0
K_MIN = 2
# Kapılar
COGUNLUK_ALT = {"emotion": 0.448, "ttc4900": 0.252, "dbpedia14": 0.171}   # çoğunluk + 0.10 ((0a) ve (d))
SIFIR_PAYI = 0.02          # (0a) baseline ≥ sıfır-atış − 2.0 puan
GECERSIZ_ORT, GECERSIZ_TEK = 0.10, 0.05      # (0b)
TEYIT_ESIK = 0.995         # (0e)
# Eşikler
ESIK_A = 7.7                                                      # (a) Δ_v > +7.7 puan (Chang & Jia 2023)
TAVAN_B = {"emotion": 0.880, "ttc4900": 0.934, "dbpedia14": 0.990}  # (b) İNCELE
KIRMIZI_B = {"emotion": 0.926}                                     # (b) KIRMIZI → DUR
KONTAM_PAY, KONTAM_EMOTION = 3.0, 0.80                             # (c)
DISLA_NEDENLER = ("yetersiz_seed", "isleyis_0a", "bicim_0b")
# Maliyet tablosu (betimsel): SetFit değerlendirme süresi val + tam test üzerinden (v2 test boyları)
SETFIT_TEST_N = {"emotion": 2000, "ttc4900": 908, "dbpedia14": 5000}
ICL_PARAM = 7615616512
# ═════════════════════════════════════════════════════════════════════════════════════════════════


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _a1_yukle():
    h = _sha(A1_BETIK)
    if h != A1_BETIK_SHA256:
        raise SystemExit(f"HATA: {A1_BETIK.name} sha256 {h} ≠ sabit {A1_BETIK_SHA256} (yardımcılar değişmiş).")
    spec = importlib.util.spec_from_file_location("v2_test_ac_a1", A1_BETIK)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if (m.BOOT_B, m.BOOT_RNG) != (BOOT_B, BOOT_RNG):
        raise SystemExit("HATA: açılış-1 bootstrap sabitleri kartla uyuşmuyor.")
    return m


A1 = _a1_yukle()
sha256, jyukle, atomik_yaz, holm, hl, boot_ci, tost_ga = (A1.sha256, A1.jyukle, A1.atomik_yaz, A1.holm, A1.hl,
                                                          A1.boot_ci, A1.tost_ga)


def sha_obj(o):
    """varyantlar/h24/sablon.sha_obj ile aynı tanım."""
    return hashlib.sha256(json.dumps(o, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def sha_liste(x):
    """varyantlar/h24/icl_kos.sha_liste ile aynı tanım (havuz_idx kimliği)."""
    return hashlib.sha256(json.dumps([int(i) for i in x], separators=(",", ":")).encode()).hexdigest()


def wil_kart(d):
    """Kart çağrısı birebir: wilcoxon(two-sided, zero_method="wilcox", correction=False, method="auto")."""
    import numpy as np
    from scipy import stats
    d = np.asarray(d, dtype=float)
    if not np.any(np.abs(d) > 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", correction=False, method="auto").pvalue)


def metrics_oku(p):
    """metrics.json; 'test_' anahtarı → K4 ihlali → DUR."""
    m = jyukle(p)
    tk = [a for a in m if str(a).startswith("test_")]
    if tk:
        raise SystemExit(f"HATA: {p} test_ anahtarı içeriyor {tk} (K4 ihlali) — durdu.")
    return m


# ───────────────────────── envanter + eşleme (yalnız val/yapılandırma) ─────────────────────────
RE_KOL = re.compile(r"^icl_(baseline|kmeans|typiclust|kcenter)_(emotion|ttc4900|dbpedia14)$")
RE_SIFIR = re.compile(r"^icl_sifir_(emotion|ttc4900|dbpedia14)$")
RE_KAPI = re.compile(r"^icl_kapi_(emotion|ttc4900|dbpedia14)$")


def _kayit(d, c):
    dn = d / ".done"
    D = jyukle(dn) if dn.exists() else {}
    return dict(run_id=c.get("run_id", d.name), dir=d, varyant=c.get("varyant"), seed=int(c.get("seed", -1)),
                kuyruk=c.get("kuyruk"), asama=c.get("asama"), donanim=c.get("donanim") or "yerel",
                rc=D.get("rc") if dn.exists() else None, metrics_var=(d / "metrics.json").exists(),
                preds_val=(d / "preds_val.csv").exists())


def envanter():
    """Döndürür: kol[(v,kol,s)] = [kayıt], sifir[v] = [kayıt], kapi[v] = [kayıt], teyit[varyant,s] = [kayıt], dislanan."""
    kol, sifir, kapi, teyit, dislanan = {}, {}, {}, {}, []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or "icl_" not in d.name or not (d / "config.json").exists():
            continue
        try:
            c = jyukle(d / "config.json")
        except Exception:
            continue
        var = str(c.get("varyant", ""))
        k = _kayit(d, c)
        if "teyit" in var or "teyit" in d.name:          # (0e) üçlüsü — analize girmez
            teyit.setdefault((var, k["seed"]), []).append(k)
            continue
        if any(x in d.name or x in var for x in DISLA_DESEN):
            dislanan.append(k["run_id"]); continue
        m = RE_KOL.match(var)
        if m:
            kol.setdefault((m.group(2), m.group(1), k["seed"]), []).append(k); continue
        m = RE_SIFIR.match(var)
        if m:
            sifir.setdefault(m.group(1), []).append(k); continue
        m = RE_KAPI.match(var)
        if m:
            kapi.setdefault(m.group(1), []).append(k); continue
        dislanan.append(k["run_id"])
    return dict(kol=kol, sifir=sifir, kapi=kapi, teyit=teyit, dislanan=dislanan)


def _tek(liste, ad, sorun, notlar):
    ok = [k for k in liste if k["rc"] == 0 and k["metrics_var"] and k["preds_val"]]
    for k in liste:
        if k not in ok:
            notlar.append(f"dışlandı (rc={k['rc']}, metrics={k['metrics_var']}, preds_val={k['preds_val']}): {k['run_id']}")
    if len(ok) > 1:
        sorun.append(f"{ad}: ÇİFT rc=0 koşum ({', '.join(x['run_id'] for x in ok)}) → DUR")
        return None
    return ok[0] if ok else None


def esleme(E):
    """M[v][kol][s] = kayıt (+ 'm' metrics); S[v] = sıfır-atış kaydı. (0d) eksikleri listelenir."""
    M, S, sorun, notlar, eksik = {}, {}, [], [], []
    for v in VERILER:
        M[v] = {}
        for kol in KOLLAR:
            M[v][kol] = {}
            for s in SEEDLER:
                k = _tek(E["kol"].get((v, kol, s), []), f"icl_{kol}_{v} s{s}", sorun, notlar)
                if k is None:
                    eksik.append(f"icl_{kol}_{v} s{s}"); continue
                k["m"] = metrics_oku(k["dir"] / "metrics.json")
                M[v][kol][s] = k
        k = _tek(E["sifir"].get(v, []), f"icl_sifir_{v}", sorun, notlar)
        if k is None:
            eksik.append(f"icl_sifir_{v}")
        else:
            k["m"] = metrics_oku(k["dir"] / "metrics.json"); S[v] = k
    return M, S, sorun, sorted(set(notlar)), eksik


def tam_mi(M, v, kol):
    return len(M[v][kol]) == len(SEEDLER)


# ───────────────────────── ölçüm (val ve test AYNI fonksiyon) ─────────────────────────
def olc_df(df, Cv):
    """df sütunları: idx, label, tahmin, gecerli[, ilk_token_tahmin]. Geçersiz (−1) = yanlış (kart). Oranlar 0–1."""
    import numpy as np
    from sklearn.metrics import f1_score
    y, p = df["label"].to_numpy(dtype=int), df["tahmin"].to_numpy(dtype=int)
    g = df["gecerli"].to_numpy(dtype=int) == 1 if "gecerli" in df else p >= 0
    out = dict(n=int(len(df)), acc=float((p == y).mean()),
               f1=float(f1_score(y, p, labels=list(range(Cv)), average="macro", zero_division=0)),
               gecersiz=float((p < 0).mean()),
               acc_gecerli=float((p[g] == y[g]).mean()) if g.any() else float("nan"))
    it = df["ilk_token_tahmin"] if "ilk_token_tahmin" in df else None
    if it is not None and it.notna().all() and len(it):
        out["ilk"] = float((it.to_numpy(dtype=int) == y).mean())
    else:
        out["ilk"] = None
    en_sik = int(np.bincount(p[p >= 0], minlength=Cv).argmax()) if (p >= 0).any() else 0
    out["yanlilik"] = float((p == en_sik).mean() - (y == en_sik).mean())
    out["sinif_acc"] = {int(c): float((p[y == c] == c).mean()) for c in range(Cv) if (y == c).any()}
    out["idx_sha"] = sha_obj([int(i) for i in df["idx"].tolist()])
    out["etiket_hash"] = hashlib.sha256(y.astype("int64").tobytes()).hexdigest()
    return out


def setfit_olc(p_csv, idx, etiket=None):
    """SetFit preds_*.csv (idx,label,pred,...) → yalnız `idx` satırları (sıra = idx sırası). Döndürür (ölçüm, sorun)."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(p_csv, usecols=["idx", "label", "pred"]).set_index("idx")
    eks = [i for i in idx if i not in df.index]
    if eks:
        return None, f"{p_csv}: {len(eks)} satır yok"
    sub = df.loc[list(idx)]
    y, p = sub["label"].to_numpy(dtype=int), sub["pred"].to_numpy(dtype=int)
    sor = None
    if etiket is not None and not np.array_equal(y, np.asarray(etiket, dtype=int)):
        sor = f"{p_csv}: SetFit etiketleri ICL etiketleriyle aynı satırlarda FARKLI"
    return dict(n=int(len(sub)), acc=float((p == y).mean())), sor


def kaynak_setfit(k):
    """ICL koşumunun demo kaynağı SetFit koşumu (aynı v, kol, seed)."""
    src = k["m"].get("demo_kaynak_run_id")
    return (RUNS / src) if src else None


def val_olc(M, S):
    """VAL: O[v][kol] = [ölçüm s0–9] (tam hücreler), Os[v] = sıfır-atış, OSF[v][kol] = SetFit aynı satırlar.
    Ayrıca metrics val_accuracy çapraz denetimi."""
    import pandas as pd
    O, Os, OSF, uy, sor = {}, {}, {}, [], []
    for v in VERILER:
        O[v], OSF[v] = {}, {}
        for kol in KOLLAR:
            if not tam_mi(M, v, kol):
                continue
            L, LS = [], []
            for s in SEEDLER:
                k = M[v][kol][s]
                df = pd.read_csv(k["dir"] / "preds_val.csv")
                o = olc_df(df, C[v])
                x = k["m"].get("val_accuracy")
                if x is None or abs(float(x) - o["acc"]) > 1e-9:
                    uy.append(f"{k['run_id']}: preds_val acc {o['acc']:.6f} ≠ metrics val_accuracy {x}")
                L.append(o)
                sp = kaynak_setfit(k)
                if sp is None or not (sp / "preds_val.csv").exists():
                    sor.append(f"{k['run_id']}: kaynak SetFit preds_val yok ({sp})"); LS = None; continue
                if LS is not None:
                    so, sr = setfit_olc(sp / "preds_val.csv", df["idx"].tolist(), df["label"].tolist())
                    if sr:
                        sor.append(sr)
                    if so is None:
                        LS = None
                    else:
                        so["run_id"] = sp.name; so["m"] = metrics_oku(sp / "metrics.json"); LS.append(so)
            O[v][kol] = L
            if LS is not None and len(LS) == len(SEEDLER):
                OSF[v][kol] = LS
        if v in S:
            Os[v] = olc_df(pd.read_csv(S[v]["dir"] / "preds_val.csv"), C[v])
    return O, Os, OSF, uy, sor


# ───────────────────────── kapılar (0a)–(0e) — val ─────────────────────────
def kapilar(M, S, O, Os, E, disla=None):
    """Döndürür dict: veri başına (0a)/(0b) durumu, (0c) denetimi, (0d) eksikleri, (0e) teyit, k kümesi."""
    import numpy as np
    import pandas as pd
    disla = disla or {}
    K = dict(veri={}, inc=[], c0={}, e0={}, d0={})
    for v in VERILER:
        r = dict(n_baseline=len(M[v]["baseline"]), sifir=None, baseline_ort=None, gecersiz_ort=None,
                 a0=None, b0=None, tek_gecersiz={}, kernel_kapi=None, kucuk=None)
        if v in Os:
            r["sifir"] = Os[v]["acc"]
        if "baseline" in O[v]:
            bs = O[v]["baseline"]
            r["baseline_ort"] = float(np.mean([x["acc"] for x in bs]))
            r["gecersiz_ort"] = float(np.mean([x["gecersiz"] for x in bs]))
            r["tek_gecersiz"] = {f"s{s}": x["gecersiz"] for s, x in zip(SEEDLER, bs) if x["gecersiz"] > GECERSIZ_TEK}
            if r["sifir"] is not None:
                r["a0"] = bool(r["baseline_ort"] >= r["sifir"] - SIFIR_PAYI and r["baseline_ort"] >= COGUNLUK_ALT[v])
            r["b0"] = bool(r["gecersiz_ort"] <= GECERSIZ_ORT)
            for s_, g in r["tek_gecersiz"].items():
                K["inc"].append(f"İNCELE (0b, engelleyici değil): icl_baseline_{v} {s_} geçersiz oranı {g:.3f} > {GECERSIZ_TEK}")
        kp = [k for k in E["kapi"].get(v, []) if k["rc"] == 0 and k["metrics_var"]]
        if kp:
            km = jyukle(kp[-1]["dir"] / "metrics.json")
            r["kernel_kapi"] = dict(run_id=kp[-1]["run_id"], kapi_gecti=km.get("kapi_gecti"),
                                    baseline_val_ort=km.get("baseline_val_ort"), sifir_val=km.get("sifir_val"))
            if r["a0"] is not None and km.get("kapi_gecti") is not None and bool(km["kapi_gecti"]) != bool(r["a0"] and r["b0"]):
                K["inc"].append(f"İNCELE: {v} kernel kapısı ({km.get('kapi_gecti')}) ↔ yerel (0a)∧(0b) ({r['a0'] and r['b0']}) UYUŞMUYOR")
        kc = {k["m"].get("kucuk") for kol in KOLLAR for k in M[v][kol].values()} | ({S[v]["m"].get("kucuk")} if v in S else set())
        r["kucuk"] = sorted(kc)
        K["veri"][v] = r
    # (0c) tek değişken — her koşum
    for v in VERILER:
        o = dict(n=0, havuz_ok=0, dosya_ok=0, kaynak_ok=0, yerel_ok=0, etiket_dizisi_esit=0, seed_n=0, val_idx_ok=0)
        sab, dec, mrev, kes, motor = set(), set(), set(), set(), set()
        bek_val = VAL_IDX_SHA_KUCUK.get(v) if K["veri"][v]["kucuk"] == [1] else VAL_IDX_SHA[v]
        for kol in KOLLAR:
            for s, k in M[v][kol].items():
                m = k["m"]; o["n"] += 1
                sab.add(m.get("sablon_sha256")); dec.add(json.dumps(m.get("decoding"), sort_keys=True))
                mrev.add(m.get("model_rev")); kes.add(m.get("kesme_token")); motor.add(m.get("motor_surum"))
                sp = kaynak_setfit(k)
                if m.get("val_idx_sha256") == bek_val:
                    o["val_idx_ok"] += 1
                else:
                    K["inc"].append(f"İNCELE (0c): {k['run_id']} val_idx_sha256 ≠ beklenen ({str(m.get('val_idx_sha256'))[:12]}…)")
                if m.get("tek_degisken_yerel_ok") is True:
                    o["yerel_ok"] += 1
                else:
                    K["inc"].append(f"İNCELE (0c): {k['run_id']} tek_degisken_yerel_ok = {m.get('tek_degisken_yerel_ok')}")
                if sp is None or not (sp / "secim.json").exists():
                    K["inc"].append(f"İNCELE (0c): {k['run_id']} kaynak SetFit secim.json yok ({sp})"); continue
                try:
                    sc = jyukle(sp / "config.json")
                    if sc.get("varyant") == f"{kol}_{v}" and int(sc.get("seed")) == s:
                        o["kaynak_ok"] += 1
                    else:
                        K["inc"].append(f"İNCELE (0c): {k['run_id']} kaynak {sp.name} varyant/seed uyuşmuyor")
                except Exception:
                    K["inc"].append(f"İNCELE (0c): {k['run_id']} kaynak config okunamadı")
                sj = jyukle(sp / "secim.json")
                if sha_liste(sj["havuz_idx"]) == m.get("demo_havuz_idx_sha256"):
                    o["havuz_ok"] += 1
                else:
                    K["inc"].append(f"İNCELE (0c): {k['run_id']} demo havuz_idx sha ≠ kaynak secim.json")
                if sha256(sp / "secim.json") == m.get("demo_dosya_sha256"):
                    o["dosya_ok"] += 1
                else:
                    K["inc"].append(f"İNCELE (0c): {k['run_id']} demo dosya sha ≠ kaynak secim.json sha")
        for s in SEEDLER:
            ed = {M[v][kol][s]["m"].get("etiket_dizisi_sha256") for kol in KOLLAR if s in M[v][kol]}
            if len(ed) == 1:
                o["etiket_dizisi_esit"] += 1
            elif ed:
                K["inc"].append(f"İNCELE (0c): {v} s{s} etiket_dizisi_sha256 kollar arasında farklı ({len(ed)} değer)")
            o["seed_n"] += 1 if ed else 0
        o.update(sablon=sorted(map(str, sab)), decoding_tek=len(dec) <= 1, model_rev=sorted(map(str, mrev)),
                 kesme=sorted(map(str, kes)), motor=sorted(map(str, motor)))
        if sab - {SABLON_SHA256}:
            K["inc"].append(f"İNCELE (0c): {v} sablon_sha256 kart/günlük değerinden farklı: {sorted(map(str, sab))}")
        if len(dec) > 1:
            K["inc"].append(f"İNCELE (0c): {v} decoding parametreleri koşumlar arasında farklı")
        if mrev - {MODEL_REV} or kes - {KESME_TOKEN}:
            K["inc"].append(f"İNCELE (0c): {v} model_rev/kesme beklenenden farklı {sorted(map(str, mrev))} {sorted(map(str, kes))}")
        K["c0"][v] = o
    # (0d)
    for v in VERILER:
        K["d0"][v] = {kol: len(M[v][kol]) for kol in KOLLAR}
        K["d0"][v]["sifir"] = 1 if v in S else 0
    # (0e)
    for kol, v, s in TEYIT:
        K["e0"][f"icl_{kol}_{v}_s{s}"] = teyit_denetim(E, kol, v, s, M)
    # k kümesi: (0a)∧(0b) geçen ve baseline+kmeans n = 10 olan, --disla dışı
    k_set, dusen = [], {}
    for v in VERILER:
        r = K["veri"][v]
        if v in disla:
            dusen[v] = f"--disla {disla[v]}"
        elif r["a0"] is False:
            dusen[v] = "(0a) ICL demo kullanımı başarısız"
        elif r["b0"] is False:
            dusen[v] = "(0b) biçim başarısızlığı"
        elif r["a0"] is None:
            dusen[v] = "(0a) hesaplanamadı (baseline 10 seed ya da sıfır-atış EKSİK)"
        elif not (tam_mi(M, v, "baseline") and tam_mi(M, v, "kmeans")):
            dusen[v] = "(0d) EKSİK (kmeans/baseline n < 10)"
        else:
            k_set.append(v)
    K["k_set"], K["dusen"] = k_set, dusen
    K["d0_eksik_toplam"] = sum(len(SEEDLER) - n for v in VERILER for kol, n in K["d0"][v].items() if kol != "sifir") + \
        sum(1 - K["d0"][v]["sifir"] for v in VERILER)
    return K


def teyit_denetim(E, kol, v, s, M):
    """(0e): teyitasil ↔ teyit preds_val tahmin uyuşması ≥ 0.995 (yeniden hesap) + teyitk metrics durumu. Test YOK."""
    import pandas as pd
    def bul(var):
        L = [k for k in E["teyit"].get((var, s), []) if k["rc"] == 0 and k["preds_val"]]
        return L[-1] if L else None
    asl, tey = bul(f"icl_{kol}_{v}_teyitasil"), bul(f"icl_{kol}_{v}_teyit")
    tk = [k for k in E["teyit"].get((f"icl_teyitk_{kol}_{v}", s), []) if k["metrics_var"]]
    r = dict(teyitasil=asl and asl["run_id"], teyit=tey and tey["run_id"], teyitk=tk[-1]["run_id"] if tk else None)
    if tk:
        tm = jyukle(tk[-1]["dir"] / "metrics.json")
        r.update(teyitk_durum=tm.get("durum"), teyitk_uyusma=tm.get("val_tahmin_uyusma"), teyitk_asil=tm.get("asil"),
                 teyitk_hash_esit=tm.get("kilitli_dosya_hash_esit"), teyitk_rc=tk[-1]["rc"])
    if not (asl and tey):
        r["durum"] = "EKSİK"; return r
    a = pd.read_csv(asl["dir"] / "preds_val.csv", usecols=["idx", "tahmin", "ham_cikti"]).set_index("idx")
    t = pd.read_csv(tey["dir"] / "preds_val.csv", usecols=["idx", "tahmin", "ham_cikti"]).set_index("idx")
    ort = a.index.intersection(t.index)
    uy = float((a.loc[ort, "tahmin"] == t.loc[ort, "tahmin"]).mean()) if len(ort) else 0.0
    r.update(n=int(len(ort)), n_asil=int(len(a)), n_teyit=int(len(t)), val_tahmin_uyusma=uy,
             val_ham_uyusma=float((a.loc[ort, "ham_cikti"].astype(str) == t.loc[ort, "ham_cikti"].astype(str)).mean()) if len(ort) else 0.0)
    ok = uy >= TEYIT_ESIK and len(ort) == len(a) == len(t) and (r.get("teyitk_durum") in (None, "GEÇTİ"))
    r["durum"] = "GEÇTİ" if ok else "İNCELE"
    if not tk:
        r["not"] = "teyitk kaydı yok (yerel yeniden hesap esas)"
    # betimsel: oturumlar arası asıl (analizdeki) ↔ teyitasil
    ak = M[v][kol].get(s)
    if ak is not None:
        b = pd.read_csv(ak["dir"] / "preds_val.csv", usecols=["idx", "tahmin"]).set_index("idx")
        o2 = b.index.intersection(a.index)
        r["oturumlar_arasi_uyusma_betimsel"] = float((b.loc[o2, "tahmin"] == a.loc[o2, "tahmin"]).mean()) if len(o2) else None
    return r


# ───────────────────────── analiz (val ve test AYNI yol) ─────────────────────────
def pts(O, v, kol, alan="acc"):
    import numpy as np
    return np.array([100.0 * x[alan] for x in O[v][kol]], dtype=float)


def veri_ist(a, r):
    import numpy as np
    from scipy import stats
    d = a - r
    sr = float(r.std(ddof=1))
    tp = float(stats.ttest_rel(a, r).pvalue) if np.any(np.abs(d) > 0) else 1.0
    return dict(n=int(len(d)), ort=float(a.mean()), std=float(a.std(ddof=1)), min=float(a.min()),
                ref_ort=float(r.mean()), ref_std=sr, ref_min=float(r.min()), D=float(d.mean()), ci=boot_ci(d), t_p=tp,
                kazanc=f"{int((d > 0).sum())}/{len(d)}", sigma=sr, d_glass=float(d.mean() / sr) if sr > 0 else None,
                std_oran=float(a.std(ddof=1) / sr) if sr > 0 else None, fark_sd=float(d.std(ddof=1)),
                seed_D=[float(x) for x in d])


def toplu(parcalar):
    """[(a, r, σ)] → d = (a − r)/σ birleştirilir → P (kart çağrısı), HL, d̄."""
    import numpy as np
    d = np.concatenate([(a - r) / s for a, r, s in parcalar if s and s > 0]) if parcalar else np.array([])
    if not len(d):
        return dict(n=0, p=1.0, HL=0.0, d_ort=0.0, kazanc="0/0")
    return dict(n=int(len(d)), p=wil_kart(d), HL=hl(d), d_ort=float(d.mean()), kazanc=f"{int((d > 0).sum())}/{len(d)}")


def karar_h24a(top, tost_ic, n_pos, k):
    if k < K_MIN:
        return f"BETİMSEL (k = {k} < {K_MIN})"
    if top["p"] < ALFA and top["HL"] > 0:
        return "AKTARILIR" if n_pos >= math.ceil(2 * k / 3 - 1e-12) else "KISMEN"
    if top["p"] < ALFA and top["HL"] < 0:
        return "TERS"
    if top["p"] < ALFA:
        return "KARAR YOK (P_top < 0.05, HL = 0)"
    return "GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR)" if tost_ic else "GÖSTERİLEMEDİ"


def aile5(P, veriler):
    """P[v] = (kmeans, baseline) puan dizileri s0–9. H24a + Aile 5-var."""
    import numpy as np
    from scipy import stats
    k = len(veriler)
    V = {v: veri_ist(*P[v]) for v in veriler}
    hp, imp = holm({v: V[v]["t_p"] for v in veriler}) if veriler else ({}, "-")
    for v in veriler:
        V[v]["t_p_holm"] = float(hp[v])
        V[v]["anlamli"] = bool(hp[v] < ALFA and abs(V[v]["D"]) >= MARJ)
    top = toplu([(P[v][0], P[v][1], V[v]["sigma"]) for v in veriler])
    ds = np.mean([P[v][0] - P[v][1] for v in veriler], axis=0) if veriler else np.zeros(len(SEEDLER))
    ga = tost_ga(ds, 0.90) if veriler else [0.0, 0.0]
    tost_ic = bool(ga[0] >= -TOST_MARJ and ga[1] <= TOST_MARJ)
    n_pos = int(sum(V[v]["D"] > 0 for v in veriler))
    kr = karar_h24a(top, tost_ic, n_pos, k)
    lp = {v: float(stats.levene(P[v][0], P[v][1], center="median").pvalue) for v in veriler}
    lh, _ = holm(lp) if veriler else ({}, "-")
    var = {v: dict(p=lp[v], p_holm=float(lh[v]), std_oran=V[v]["std_oran"],
                   azaltir=bool(lh[v] < ALFA and (V[v]["std_oran"] if V[v]["std_oran"] is not None else 9) < 1)) for v in veriler}
    return dict(veriler=list(veriler), k=k, veri=V, holm_yontem=imp, toplu=top,
                tost=dict(ds=[float(x) for x in ds], ga90=ga, marj=TOST_MARJ, ic=tost_ic),
                n_pozitif=n_pos, esik_sayim=math.ceil(2 * k / 3 - 1e-12) if k else 0,
                n_anlamli=int(sum(V[v]["anlamli"] for v in veriler)), karar=kr, aile5var=var)


def aile5b(O, veriler):
    """H24b: Y_v = typiclust − kmeans (σ = kmeans std), K_v = kcenter − baseline (σ = baseline std). H20 tanımları."""
    import numpy as np
    k = len(veriler)
    if k == 0:
        return dict(veriler=[], k=0, karar_Y="HESAPLANMADI (veri yok)", karar_K="HESAPLANMADI (veri yok)")
    Y = {v: veri_ist(pts(O, v, "typiclust"), pts(O, v, "kmeans")) for v in veriler}
    K_ = {v: veri_ist(pts(O, v, "kcenter"), pts(O, v, "baseline")) for v in veriler}
    h, _ = holm({**{f"Y|{v}": e["t_p"] for v, e in Y.items()}, **{f"K|{v}": e["t_p"] for v, e in K_.items()}})
    for pre, D_ in (("Y", Y), ("K", K_)):
        for v, e in D_.items():
            e["t_p_holm"] = float(h[f"{pre}|{v}"])
            e["anlamli"] = bool(e["t_p_holm"] < ALFA and abs(e["D"]) >= MARJ)
    tY = toplu([(pts(O, v, "typiclust"), pts(O, v, "kmeans"), Y[v]["sigma"]) for v in veriler])
    tK = toplu([(pts(O, v, "kcenter"), pts(O, v, "baseline"), K_[v]["sigma"]) for v in veriler])
    h2, _ = holm({"Y": tY["p"], "K": tK["p"]})
    tY["p_holm2"], tK["p_holm2"] = float(h2["Y"]), float(h2["K"])
    Ybar = float(np.mean([e["D"] for e in Y.values()])); Kbar = float(np.mean([e["D"] for e in K_.values()]))
    ys = np.mean([pts(O, v, "typiclust") - pts(O, v, "kmeans") for v in veriler], axis=0)
    ga90 = tost_ga(ys)
    denk = bool(ga90[0] >= -TOST_MARJ and ga90[1] <= TOST_MARJ)
    esik_pos, esik_anl = math.ceil(2 * k / 3 - 1e-12), math.ceil(k / 2 - 1e-12)
    PY, PK = tY["p_holm2"], tK["p_holm2"]
    # H20a (scripts/v2_test_ac.py birebir)
    if PY < ALFA and tY["HL"] > 0 and Ybar >= MARJ:
        kY = "TYPICLUST ÜSTÜN"
    elif denk and not any(e["anlamli"] for e in Y.values()):
        kY = "DENK"
    elif PY < ALFA and tY["HL"] < 0 and Ybar <= -MARJ:
        kY = "KMEANS ÜSTÜN"
    else:
        kY = "KARMA"
    n_neg = int(sum(e["D"] < 0 for e in K_.values()))
    n_anl_neg = int(sum(e["t_p_holm"] < ALFA and e["D"] <= -MARJ for e in K_.values()))
    # H20b (scripts/v2_test_ac.py birebir)
    if PK < ALFA and tK["HL"] < 0 and Kbar <= -K_MARJ:
        kK = "DOĞRULANDI" if (n_neg >= esik_pos and n_anl_neg >= esik_anl) else "KISMEN"
    elif PK >= ALFA and abs(Kbar) < K_MARJ:
        kK = "NÖTR"
    elif PK < ALFA and tK["HL"] > 0 and Kbar >= K_MARJ:
        kK = "YANLIŞLANDI"
    else:
        kK = "KARMA"
    ek = " [doğrulayıcı-ikincil, düşük güç: n = 10]" if k >= K_MIN else f" [BETİMSEL: k = {k} < {K_MIN}]"
    return dict(veriler=list(veriler), k=k, Y=Y, K=K_, toplu_Y=tY, toplu_K=tK, Ybar=Ybar, Kbar=Kbar,
                tost_Y_ga90=ga90, tost_Y_denk=denk, n_negatif_K=n_neg, n_anlamli_negatif_K=n_anl_neg,
                esik_sayim=dict(pozitif=esik_pos, anlamli=esik_anl), karar_Y=kY + ek, karar_K=kK + ek)


def aile5c(O, OSF, veriler):
    """H24c: E_{v,m} = ICL − SetFit (aynı satırlar), m ∈ {baseline, kmeans}, ttest_rel, Holm (6 test)."""
    import numpy as np
    from scipy import stats
    E_ = {}
    for v in veriler:
        for m in ("baseline", "kmeans"):
            if m in O.get(v, {}) and m in OSF.get(v, {}):
                E_[f"{v}|{m}"] = veri_ist(pts(O, v, m), pts(OSF, v, m))
    hp, _ = holm({x: e["t_p"] for x, e in E_.items()}) if E_ else ({}, "-")
    for x, e in E_.items():
        e["t_p_holm"] = float(hp[x])
        e["hukum"] = ("ICL ÜSTÜN" if (hp[x] < ALFA and e["D"] >= MARJ) else
                      "SetFit ÜSTÜN" if (hp[x] < ALFA and e["D"] <= -MARJ) else "FARK GÖSTERİLEMEDİ")
    # I_v (betimsel): Δ_SetFit − Δ_ICL, seed eşli; 30 değer Wilcoxon (ham puan)
    I, Ivals = {}, []
    for v in veriler:
        if all(kol in O.get(v, {}) and kol in OSF.get(v, {}) for kol in ("baseline", "kmeans")):
            iv = (pts(OSF, v, "kmeans") - pts(OSF, v, "baseline")) - (pts(O, v, "kmeans") - pts(O, v, "baseline"))
            I[v] = dict(ort=float(iv.mean()), D_setfit=float((pts(OSF, v, "kmeans") - pts(OSF, v, "baseline")).mean()),
                        D_icl=float((pts(O, v, "kmeans") - pts(O, v, "baseline")).mean()), kazanc=f"{int((iv > 0).sum())}/{len(iv)}")
            Ivals.append(iv)
    It = dict(n=0, p=None, HL=None)
    if Ivals:
        d = np.concatenate(Ivals)
        It = dict(n=int(len(d)), p=wil_kart(d), HL=hl(d), ort=float(d.mean()))
    # en iyi seçim yöntemi (betimsel)
    eniyi = {}
    for v in veriler:
        ic = {kol: float(pts(O, v, kol).mean()) for kol in KOLLAR if kol in O.get(v, {})}
        sf = {kol: float(pts(OSF, v, kol).mean()) for kol in KOLLAR if kol in OSF.get(v, {})}
        if ic and sf:
            bi, bs = max(ic, key=ic.get), max(sf, key=sf.get)
            eniyi[v] = dict(icl=ic, setfit=sf, icl_en_iyi=bi, setfit_en_iyi=bs, fark=ic[bi] - sf[bs])
    return dict(E=E_, I=I, I_toplu=It, en_iyi=eniyi, n_test=len(E_))


def maliyet(M, OSF, veriler):
    """Betimsel maliyet tablosu: ICL (T4, vLLM) ↔ SetFit (kayıtlı donanım). Değerler metrics.json'dan."""
    import numpy as np
    T = {}
    for v in veriler:
        ks = [k for k in M[v]["baseline"].values()]
        if not ks:
            continue
        f = lambda a: float(np.mean([k["m"].get(a) for k in ks if k["m"].get(a) is not None])) if any(
            k["m"].get(a) is not None for k in ks) else None
        r = dict(icl_t4_sn=f("t4_saniye"), icl_ms_sorgu=f("sorgu_basina_ms"), icl_onek_token=f("onek_token"),
                 icl_param=ICL_PARAM, icl_donanim="Kaggle T4 (vLLM 0.11.0, AWQ 4-bit)")
        sf = OSF.get(v, {}).get("baseline")
        if sf:
            g = lambda a: float(np.mean([x["m"].get(a) for x in sf if x["m"].get(a) is not None])) if any(
                x["m"].get(a) is not None for x in sf) else None
            n_deg = (sf[0]["m"].get("n_val") or 0) + SETFIT_TEST_N[v]
            dg = g("degerlendirme_sure_sn")
            r.update(setfit_egitim_sn=g("egitim_sure_sn"), setfit_deg_sn=dg,
                     setfit_ms_sorgu=(1000.0 * dg / n_deg) if dg and n_deg else None, setfit_param=sf[0]["m"].get("param_sayisi"),
                     setfit_donanim=sf[0]["m"].get("cihaz"))
            if r.get("setfit_ms_sorgu") and r.get("icl_ms_sorgu"):
                r["ms_orani"] = r["icl_ms_sorgu"] / r["setfit_ms_sorgu"]
            if r.get("setfit_param"):
                r["param_orani"] = ICL_PARAM / r["setfit_param"]
        T[v] = r
    return T


def esikler(R, O, Os):
    """(1) görülmemiş eşikler (a)–(d) — analiz edilen split'te."""
    import numpy as np
    inc = []
    for v, e in R["H24a"]["veri"].items():
        if e["D"] > ESIK_A:
            inc.append(f"İNCELE (a): {v} Δ_v {e['D']:+.2f} > +{ESIK_A} puan (Chang & Jia 2023 denetimli üst değer)")
    for v in VERILER:
        kollar = {kol: float(np.mean([x["acc"] for x in O[v][kol]])) for kol in KOLLAR if kol in O.get(v, {})}
        if v in Os:
            kollar["sifir"] = Os[v]["acc"]
        for kol, m in kollar.items():
            if v in KIRMIZI_B and m > KIRMIZI_B[v]:
                inc.append(f"KIRMIZI → DUR (b): icl_{kol}_{v} ort {m:.4f} > {KIRMIZI_B[v]}")
            elif m > TAVAN_B[v]:
                inc.append(f"İNCELE (b): icl_{kol}_{v} ort {m:.4f} > {TAVAN_B[v]}")
            if kol != "sifir" and m < COGUNLUK_ALT[v]:
                inc.append(f"TEŞHİS (d): icl_{kol}_{v} ort {m:.4f} < çoğunluk + 0.10 = {COGUNLUK_ALT[v]} (şablon/ayrıştırma)")
        if v in Os and "baseline" in O.get(v, {}):
            bs = kollar["baseline"]
            if (Os[v]["acc"] - bs) * 100 > KONTAM_PAY:
                inc.append(f"İNCELE (c): {v} sıfır-atış {Os[v]['acc']:.4f} > rastgele-demo ort {bs:.4f} + {KONTAM_PAY} puan")
        if v == "emotion" and v in Os and Os[v]["acc"] > KONTAM_EMOTION:
            inc.append(f"İNCELE (c): emotion sıfır-atış {Os[v]['acc']:.4f} > {KONTAM_EMOTION}")
    return inc


def ikincil(O, Os):
    import numpy as np
    T = {}
    for v in VERILER:
        T[v] = {}
        for kol in KOLLAR:
            if kol not in O.get(v, {}):
                continue
            L = O[v][kol]
            f = lambda a: float(np.mean([x[a] for x in L]))
            T[v][kol] = dict(ort=100 * f("acc"), std=float(pts(O, v, kol).std(ddof=1)), min=float(pts(O, v, kol).min()),
                             f1=f("f1"), gecersiz=f("gecersiz"), gecersiz_max=float(max(x["gecersiz"] for x in L)),
                             yanlilik=f("yanlilik"), acc_gecerli=f("acc_gecerli"),
                             ilk=f("ilk") if all(x["ilk"] is not None for x in L) else None,
                             sinif_acc={c: float(np.mean([x["sinif_acc"].get(c, np.nan) for x in L])) for c in L[0]["sinif_acc"]},
                             seed={f"s{s}": 100 * x["acc"] for s, x in zip(SEEDLER, L)})
        if v in Os:
            T[v]["sifir"] = dict(ort=100 * Os[v]["acc"], f1=Os[v]["f1"], gecersiz=Os[v]["gecersiz"], yanlilik=Os[v]["yanlilik"])
    return T


def analiz(O, Os, OSF, k_set, split, M=None):
    """Bütün aileler. O/Os/OSF aynı split'ten. k_set = kapıları geçen ve baseline+kmeans n = 10 olan veriler."""
    import numpy as np
    R = dict(split=split, k_set=list(k_set), alfa=ALFA, marj=MARJ)
    P = {v: (pts(O, v, "kmeans"), pts(O, v, "baseline")) for v in k_set}
    R["H24a"] = aile5(P, k_set)
    b_set = [v for v in k_set if all(kol in O.get(v, {}) for kol in KOLLAR)]
    R["H24b"] = aile5b(O, b_set)
    c_set = [v for v in VERILER if any(m in O.get(v, {}) and m in OSF.get(v, {}) for m in ("baseline", "kmeans"))]
    R["H24c"] = aile5c(O, OSF, c_set)
    # duyarlılık (karar vermez)
    B = R["H24a"]; D = {}
    if k_set:
        D["S1_gecerli_dogruluk"] = (lambda x: dict(toplu=x["toplu"], karar=x["karar"], tost=x["tost"]["ga90"],
                                                   D={v: e["D"] for v, e in x["veri"].items()}))(
            aile5({v: (pts(O, v, "kmeans", "acc_gecerli"), pts(O, v, "baseline", "acc_gecerli")) for v in k_set}, k_set))
        D["S2_sigma_esli_fark"] = toplu([(a, r, (a - r).std(ddof=1)) for a, r in P.values()])
        s3 = [v for v in k_set if all(x["ilk"] is not None for kol in ("kmeans", "baseline") for x in O[v][kol])]
        if s3:
            D["S3_ilk_token"] = (lambda x: dict(toplu=x["toplu"], karar=x["karar"], tost=x["tost"]["ga90"],
                                                D={v: e["D"] for v, e in x["veri"].items()}, veriler=s3))(
                aile5({v: (pts(O, v, "kmeans", "ilk"), pts(O, v, "baseline", "ilk")) for v in s3}, s3))
        else:
            D["S3_ilk_token"] = dict(not_="ilk-token tahmini yok")
    ayr = []
    for ad in ("S1_gecerli_dogruluk", "S3_ilk_token"):
        if "karar" in D.get(ad, {}) and D[ad]["karar"] != B["karar"]:
            ayr.append(ad.split("_")[0])
    if "S2_sigma_esli_fark" in D and (D["S2_sigma_esli_fark"]["p"] < ALFA) != (B["toplu"]["p"] < ALFA):
        ayr.append("S2")
    R["duyarlilik"] = D
    R["olcege_duyarli"] = ayr
    R["ikincil"] = ikincil(O, Os)
    R["esikler"] = esikler(R, O, Os)
    R["maliyet"] = maliyet(M, OSF, VERILER) if M is not None else {}
    if any(x.startswith("KIRMIZI") for x in R["esikler"]):
        B["karar"] += " [KIRMIZI → DUR: sızıntı teşhisi bitene dek karar askıda]"
    elif any(x.startswith("İNCELE") for x in R["esikler"]):
        B["karar"] += " [İNCELE: kart sırasıyla teşhis (sızıntı → şablon/ayrıştırma → kontaminasyon); eşik gevşetilmez]"
    return R


# ───────────────────────── rapor ─────────────────────────
def _p(x):
    if x is None:
        return "-"
    return f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"


def _f(x, b="+.2f"):
    return "-" if x is None else format(x, b)


def rapor_md(R, K=None, baslik="", ust_not=""):
    L = [baslik or "# H24 tahlili", ""]
    if ust_not:
        L += [ust_not, ""]
    if K is not None:
        L += ["## Kapılar", "", "| Veri | sıfır-atış | baseline ort (n) | (0a) | geçersiz ort | (0b) | kernel kapı | (0d) b/k/t/c/sıfır | durum |",
              "|---|---|---|---|---|---|---|---|---|"]
        for v in VERILER:
            r = K["veri"][v]; d0 = K["d0"][v]
            kk = r["kernel_kapi"]
            L.append(f"| {v} | {_f(r['sifir'], '.4f')} | {_f(r['baseline_ort'], '.4f')} ({r['n_baseline']}) | {r['a0']} | "
                     f"{_f(r['gecersiz_ort'], '.4f')} | {r['b0']} | {kk['kapi_gecti'] if kk else '-'} | "
                     f"{d0['baseline']}/{d0['kmeans']}/{d0['typiclust']}/{d0['kcenter']}/{d0['sifir']} | "
                     f"{'k içinde' if v in K['k_set'] else 'DÜŞTÜ/BEKLİYOR: ' + K['dusen'].get(v, '?')} |")
        L += ["", f"(0d) eksik hücre-seed toplamı: **{K['d0_eksik_toplam']}** · k = {len(K['k_set'])} ({', '.join(K['k_set']) or '-'})", ""]
        L += ["(0c) tek değişken: " + "; ".join(
            f"{v}: koşum {o['n']}, havuz_idx sha {o['havuz_ok']}/{o['n']}, dosya sha {o['dosya_ok']}/{o['n']}, kaynak {o['kaynak_ok']}/{o['n']}, "
            f"yerel_ok {o['yerel_ok']}/{o['n']}, val_idx {o['val_idx_ok']}/{o['n']}, etiket dizisi eşit {o['etiket_dizisi_esit']}/{o['seed_n']} seed, "
            f"şablon {[s[:8] for s in o['sablon']]}, decoding tek {o['decoding_tek']}, motor {o['motor']}"
            for v, o in K["c0"].items()) + ".", ""]
        L += ["(0e) A+ determinizm: " + "; ".join(
            f"{a}: **{e['durum']}**" + (f" (val uyuşma {e['val_tahmin_uyusma']:.4f}, n {e['n']}; teyitk {e.get('teyitk_durum')})"
                                        if "val_tahmin_uyusma" in e else f" (teyitasil {e.get('teyitasil')}, teyit {e.get('teyit')}, teyitk {e.get('teyitk')})")
            for a, e in K["e0"].items()) + ".", ""]
        if K["inc"]:
            L += ["**Kapı bayrakları:**", *[f"- {x}" for x in K["inc"][:40]],
                  *([f"- … (+{len(K['inc']) - 40})"] if len(K["inc"]) > 40 else []), ""]
    B = R["H24a"]; T = B["toplu"]
    if R.get("esikler"):
        L += ["**Eşik bayrakları (kural 1):**", *[f"- {u}" for u in R["esikler"]], ""]
    L += [f"## H24a (Aile 5, birincil; split {R['split']}): **{B['karar']}**", "",
          f"k = {B['k']} ({', '.join(B['veriler']) or '-'}); P_top = {_p(T['p'])} (n = {T['n']}), HL = {T['HL']:+.3f}, "
          f"d̄ = {T['d_ort']:+.3f}; TOST δ_s %90 GA [{B['tost']['ga90'][0]:+.2f}, {B['tost']['ga90'][1]:+.2f}] ⊂ ±{TOST_MARJ}? "
          f"{B['tost']['ic']}; #{{Δ_v > 0}} = {B['n_pozitif']}/{B['k']} (eşik {B['esik_sayim']}); anlamlı (Holm-k p < 0.05 VE |Δ| ≥ 0.5) {B['n_anlamli']}.",
          "", "| Veri | kmeans | baseline | Δ_v puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, e in B["veri"].items():
        L.append(f"| {v} | {e['ort']:.2f} | {e['ref_ort']:.2f} | {e['D']:+.2f} [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}] | {_p(e['t_p'])} | "
                 f"{_p(e['t_p_holm'])} | {'EVET' if e['anlamli'] else 'hayır'} | {e['kazanc']} | {e['sigma']:.2f} | "
                 f"{_f(e['d_glass'], '+.3f')} | {_f(e['std_oran'], '.2f')} | {_p(B['aile5var'][v]['p_holm'])} |")
    L += ["", "Aile 5-var (Brown–Forsythe, Holm-k; 'ICL'de de varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1): "
          + ("; ".join(f"{v}: {'AZALTIR' if x['azaltir'] else 'gösterilemedi'}" for v, x in B["aile5var"].items()) or "-") + "."]
    D = R.get("duyarlilik", {})
    if D:
        parca = []
        if "S1_gecerli_dogruluk" in D:
            parca.append(f"S1 geçerli-yalnız doğruluk → {D['S1_gecerli_dogruluk']['karar']} (P {_p(D['S1_gecerli_dogruluk']['toplu']['p'])})")
        if "S2_sigma_esli_fark" in D:
            parca.append(f"S2 σ = eşli fark std → P {_p(D['S2_sigma_esli_fark']['p'])}, HL {D['S2_sigma_esli_fark']['HL']:+.3f}")
        if "karar" in D.get("S3_ilk_token", {}):
            parca.append(f"S3 ilk-token etiket-kısıtlı [KEŞİF] → {D['S3_ilk_token']['karar']} (P {_p(D['S3_ilk_token']['toplu']['p'])})")
        if "S4_diger_split" in D:
            s4 = D["S4_diger_split"]
            parca.append(f"S4 {s4['split']} → {s4['karar']} (P {_p(s4['toplu']['p'])}, HL {s4['toplu']['HL']:+.3f}; Δ_v "
                         + ", ".join(f"{v} {x:+.2f}" for v, x in s4["D"].items()) + ")")
        else:
            parca.append("S4 yalnız test modunda (açılış-4)")
        L += ["", "Duyarlılık (karar vermez): " + "; ".join(parca) + "."
              + (f" **Duyarlı:** {', '.join(R['olcege_duyarli'])}." if R.get("olcege_duyarli") else "")]
    Gb = R["H24b"]
    L += ["", f"## H24b (Aile 5b, ikincil): Y = **{Gb['karar_Y']}** · K = **{Gb['karar_K']}**", ""]
    if Gb["k"]:
        tY, tK = Gb["toplu_Y"], Gb["toplu_K"]
        L += [f"k = {Gb['k']} ({', '.join(Gb['veriler'])}); Ȳ = {Gb['Ybar']:+.2f}, P^Y Holm2 {_p(tY['p_holm2'])} (HL {tY['HL']:+.3f}), "
              f"TOST ȳ_s [{Gb['tost_Y_ga90'][0]:+.2f}, {Gb['tost_Y_ga90'][1]:+.2f}] ⊂ ±{TOST_MARJ}? {Gb['tost_Y_denk']}; "
              f"K̄ = {Gb['Kbar']:+.2f}, P^K Holm2 {_p(tK['p_holm2'])} (HL {tK['HL']:+.3f}); #{{K_v < 0}} {Gb['n_negatif_K']} "
              f"(eşik {Gb['esik_sayim']['pozitif']}), anlamlı-negatif {Gb['n_anlamli_negatif_K']} (eşik {Gb['esik_sayim']['anlamli']}).",
              "", "| Veri | Y_v typ − km [GA] | Holm-2k p | anl. | K_v kc − bs [GA] | Holm-2k p | anl. | std oranı kc/bs |", "|---|---|---|---|---|---|---|---|"]
        for v in Gb["veriler"]:
            y, kk = Gb["Y"][v], Gb["K"][v]
            L.append(f"| {v} | {y['D']:+.2f} [{y['ci'][0]:+.2f}, {y['ci'][1]:+.2f}] | {_p(y['t_p_holm'])} | {'E' if y['anlamli'] else '-'} | "
                     f"{kk['D']:+.2f} [{kk['ci'][0]:+.2f}, {kk['ci'][1]:+.2f}] | {_p(kk['t_p_holm'])} | {'E' if kk['anlamli'] else '-'} | {_f(kk['std_oran'], '.2f')} |")
    Gc = R["H24c"]
    L += ["", f"## H24c (Aile 5c, ikincil; ICL − SetFit aynı satırlar, Holm-{Gc['n_test']})", "",
          "| Veri | m | ICL | SetFit | E puan [GA] | t p | Holm p | hüküm |", "|---|---|---|---|---|---|---|---|"]
    for x, e in Gc["E"].items():
        v, m = x.split("|")
        L.append(f"| {v} | {m} | {e['ort']:.2f} | {e['ref_ort']:.2f} | {e['D']:+.2f} [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}] | "
                 f"{_p(e['t_p'])} | {_p(e['t_p_holm'])} | **{e['hukum']}** |")
    if Gc["I"]:
        L += ["", "Etkileşim I_v = Δ_SetFit − Δ_ICL (betimsel, karar değil): " + "; ".join(
            f"{v} {e['ort']:+.2f} (Δ_SF {e['D_setfit']:+.2f}, Δ_ICL {e['D_icl']:+.2f}, {e['kazanc']})" for v, e in Gc["I"].items())
              + f"; toplu Wilcoxon p {_p(Gc['I_toplu']['p'])} (n {Gc['I_toplu']['n']})."]
    if Gc["en_iyi"]:
        L += ["", "En iyi seçim yöntemi (betimsel): " + "; ".join(
            f"{v}: ICL {e['icl_en_iyi']} {e['icl'][e['icl_en_iyi']]:.2f} ↔ SetFit {e['setfit_en_iyi']} {e['setfit'][e['setfit_en_iyi']]:.2f} (fark {e['fark']:+.2f})"
            for v, e in Gc["en_iyi"].items()) + "."]
    if R.get("maliyet"):
        L += ["", "Maliyet (betimsel; donanımlar farklı): " + "; ".join(
            f"{v}: ICL {_f(x.get('icl_ms_sorgu'), '.1f')} ms/sorgu, {_f(x.get('icl_t4_sn'), '.0f')} T4-s/koşum, önek {_f(x.get('icl_onek_token'), '.0f')} tok ↔ "
            f"SetFit eğitim {_f(x.get('setfit_egitim_sn'), '.0f')} s + {_f(x.get('setfit_ms_sorgu'), '.2f')} ms/sorgu ({x.get('setfit_donanim')}); "
            f"ms oranı {_f(x.get('ms_orani'), '.0f')}×, param oranı {_f(x.get('param_orani'), '.0f')}×" for v, x in R["maliyet"].items()) + "."]
    L += ["", "## İkincil (betimsel)", "", "| Veri | kol | doğruluk ort ± std | min | makro-F1 | geçersiz ort (maks) | etiket yanlılığı | geçerli-yalnız | ilk-token |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v, T_ in R["ikincil"].items():
        for kol, o in T_.items():
            if kol == "sifir":
                L.append(f"| {v} | sıfır-atış | {o['ort']:.2f} | - | {o['f1']:.4f} | {o['gecersiz']:.4f} | {o['yanlilik']:+.3f} | - | - |")
            else:
                L.append(f"| {v} | {kol} | {o['ort']:.2f} ± {o['std']:.2f} | {o['min']:.2f} | {o['f1']:.4f} | {o['gecersiz']:.4f} ({o['gecersiz_max']:.3f}) | "
                         f"{o['yanlilik']:+.3f} | {100 * o['acc_gecerli']:.2f} | {_f(None if o['ilk'] is None else 100 * o['ilk'], '.2f')} |")
    if "emotion" in R["ikincil"]:
        L += ["", "Emotion sınıf doğrulukları (love = 2, surprise = 5): " + "; ".join(
            f"{kol} love {o['sinif_acc'].get(2, float('nan')):.3f} / surprise {o['sinif_acc'].get(5, float('nan')):.3f}"
            for kol, o in R["ikincil"]["emotion"].items() if kol != "sifir") + "."]
    return "\n".join(L) + "\n"


# ───────────────────────── ana akış ─────────────────────────
def hazirla(disla=None):
    """Envanter → eşleme → val ölçümü → kapılar. Açılış betiği de kullanır (test içermez)."""
    E = envanter()
    M, S, sorun, notlar, eksik = esleme(E)
    O, Os, OSF, uy, sor = val_olc(M, S)
    K = kapilar(M, S, O, Os, E, disla)
    return dict(E=E, M=M, S=S, O=O, Os=Os, OSF=OSF, K=K, sorun=sorun + sor, notlar=notlar, eksik=eksik, uyari_val=uy)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kuru", action="store_true", help="ön-çalıştırma (eksik hücreler normal) → sonuclar/h24-val-tahlil-kuru.md")
    p.add_argument("--disla", nargs="*", default=[], help="k-kuralı: veri:neden (neden ∈ %s)" % (DISLA_NEDENLER,))
    a = p.parse_args()
    disla = {}
    for x in a.disla:
        v, _, n = x.partition(":")
        if v not in VERILER or n not in DISLA_NEDENLER:
            raise SystemExit(f"HATA: --disla {x}: veri ∈ {VERILER}, neden ∈ {DISLA_NEDENLER}")
        disla[v] = n
    kart_ok = sha256(KART) == KART_SHA256
    H = hazirla(disla)
    K = H["K"]
    R = analiz(H["O"], H["Os"], H["OSF"], K["k_set"], "val", H["M"])
    tam = K["d0_eksik_toplam"] == 0 and not H["sorun"]
    e0_ok = all(e["durum"] == "GEÇTİ" for e in K["e0"].values())
    test_anahtar = 0   # metrics_oku 'test_' anahtarında durur; buraya gelindiyse 0
    zaman = datetime.now().isoformat(timespec="seconds")
    if a.kuru:
        etiket = "ÖN-ÇALIŞTIRMA, KARAR DEĞİL"
    elif not tam:
        etiket = "ASKIDA: (0d) EKSİK / eşleme sorunu — karar değil"
    else:
        etiket = "VAL (yol B: karar TEST'te, açılış-4) — val eşdeğer etiketi, bağlayıcı değil"
    for ad in ("H24a",):
        R[ad]["karar"] = f"[{etiket}] {R[ad]['karar']}"
    R["H24b"]["karar_Y"] = f"[{etiket}] {R['H24b']['karar_Y']}"
    R["H24b"]["karar_K"] = f"[{etiket}] {R['H24b']['karar_K']}"
    ust = (f"*{zaman} · scripts/icl_analiz.py{' --kuru' if a.kuru else ''} · betik sha256 {sha256(Path(__file__))[:16]}… · kart H24.md sha "
           f"{'=' if kart_ok else '≠ (KART DEĞİŞMİŞ!)'} {KART_SHA256[:12]}… · test_* anahtarı {test_anahtar} · test dosyası okunmadı · "
           f"dışlanan adlar: {', '.join(DISLA_DESEN)} ({len(H['E']['dislanan'])} dizin) · teyit üçlüsü yalnız (0e).*")
    if H["sorun"]:
        ust += "\n\n**Eşleme sorunları:**\n" + "\n".join(f"- {x}" for x in H["sorun"][:30])
    if H["uyari_val"]:
        ust += "\n\n**Val çapraz denetim uyarıları:**\n" + "\n".join(f"- {x}" for x in H["uyari_val"][:20])
    if H["eksik"]:
        ust += f"\n\n**(0d) EKSİK ({len(H['eksik'])}):** " + ", ".join(H["eksik"])
    ust += f"\n\n**Karar satırı:** {etiket}. (0e) {'GEÇTİ ×2' if e0_ok else 'TAMAM DEĞİL'}; tam = {tam}."
    baslik = "# H24 VAL tahlili — " + ("ÖN-ÇALIŞTIRMA (kuru; karar değil)" if a.kuru else "Aile 5 / 5-var / 5b / 5c")
    md = rapor_md(R, K, baslik, ust)
    if a.kuru:
        out = SONUC / "h24-val-tahlil-kuru.md"
        atomik_yaz(out, md)
        print(f"yazıldı: {out}")
    else:
        J = dict(zaman=zaman, etiket=etiket, kart_sha_ok=kart_ok, betik_sha256=sha256(Path(__file__)), tam=tam, kapilar=K,
                 sonuc=R, sorun=H["sorun"], eksik=H["eksik"], uyari_val=H["uyari_val"], notlar=H["notlar"],
                 dislanan=H["E"]["dislanan"], test_anahtari=test_anahtar)
        atomik_yaz(SONUC / "h24-val-tahlil.json", json.dumps(J, ensure_ascii=False, indent=2, default=str))
        atomik_yaz(SONUC / "h24-val-tahlil.md", md)
        print(f"yazıldı: {SONUC / 'h24-val-tahlil.md'} (+ .json)")
    print(f"{etiket} · H24a {R['H24a']['karar']} · k = {len(K['k_set'])} {K['k_set']} · (0d) eksik {K['d0_eksik_toplam']} · "
          f"(0e) {[e['durum'] for e in K['e0'].values()]} · kapı bayrağı {len(K['inc'])} · eşik bayrağı {len(R['esikler'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
