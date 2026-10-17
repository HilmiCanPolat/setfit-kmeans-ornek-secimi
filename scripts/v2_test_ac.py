#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v2_test_ac.py — v2 AÇILIŞ-1 (H19 + H20) test kilidini TEK SEFER açan, önceden yazılmış (ön-kayıtlı) betik.

Temel: v1 scripts/k5_test_ac.py (hash-teyit + tek seferlik `ac`, O_EXCL kilit). Tasarım: hipotezler/v2-plan.md §6–7.
Sabit blok: hipotezler/H19.md ve H20.md "Ön-kayıtlı analiz (bağlayıcı)" + "Öldürme kuralı" bölümlerinden BİREBİR.

Alt komutlar (sıra önemli):
  1) hash-teyit [--teyit-kosumlari <dizin...>] [--kuru]
       v2-teyit (A+ determinizm): `-test` son ekli 6 yeniden koşumun (kuyruk v2-teyit-yerel / v2-teyit-kaggle)
       preds_test_kilitli.csv SHA-256'sı asıl koşumunkiyle; ayrıca val_accuracy / val_macro_f1 bit-bit, preds_val.csv
       SHA-256, secim.json havuz_idx, komut (--out hariç) ve donanım eşitliği. Test DEĞERİ HESAPLANMAZ, test
       dosyası ayrıştırılmaz (yalnız bayt hash'i). Dizin verilmezse runs/ altında beklenen `-test` koşumları aranır.
       Çıktı: sonuclar/v2-hash-teyit.json + .md. `ac`tan ÖNCE koşulur.
  2) ac --onay "<kullanıcı açılış onayı: tarih/kanal>" --ng20-bos {birak,cikar} --kapisiz-kabul {evet,hayir}
        [--disla veri:neden ...] [--teyitsiz]
       Test kilidini açar. Çıktı: sonuclar/test-sonuclari-v2-a1.{json,md}; kilit sonuclar/.test_kilidi_acildi_v2_a1
       (O_EXCL, test dosyaları ondan SONRA açılır). Kilit varsa REDDEDER (ikinci açılış yok).
       AÇIK PARAMETRELER (kullanıcı kararı; VARSAYILAN YOK — verilmezse `ac` reddeder):
         --ng20-bos birak : 20NG n = 5000 (birincil); S4 duyarlılığı = boş satırlar maskeli.
         --ng20-bos cikar : 20NG test metni boş satırlar TÜM kollarda maskelenir (n = 4863 beklenir; birincil);
                            S4 duyarlılığı = maskesiz. (v2-plan §7)
           Boş-satır indeks KAYNAĞI: data/ng20/splits.json ve data_manifest_v2.json yalnız SAYI içerir
           (sizinti_son.test_bos_metin_dokunulmadi = 137); indeks listesi YOK (cikarilan.bos_metin = 300 HAVUZ satırı).
           Bu yüzden maske, kilit alındıktan SONRA data/ng20/test.parquet'in YALNIZ `text` sütunundan manifest
           normalizasyonuyla (lowercase + \\s+→' ' + strip == '') türetilir; dosya sha256'sı manifestle ve boş
           sayısı 137 ile eşleşmezse açılış DURUR. `kuru` modda test.parquet açılmaz (yalnız varlığı).
         --kapisiz-kabul evet : 20NG ve TTC4900 çıpasız veriler, (i)–(iii) val ölçütleri geçtiyse "SARI-eşdeğeri"
                                (kullanıcı onayı) ile ailelerde kalır.
         --kapisiz-kabul hayir: 20NG ve TTC4900 ailelerden çıkar (k-kuralı, "çözülemeyen replikasyon"). UYARI: H19
                                kartı bu çıkarmayı "o veride hiçbir kmeans koşumu yapılmadan" koşuluna bağlar;
                                kmeans koşumları yapılmış olduğundan bu seçenek protokol notuyla raporlanır.
       --disla veri:neden  : k-kuralı (yalnız önceden tanımlı nedenler: yetersiz_seed, sizinti, butce, replikasyon).
       --teyitsiz          : v2-hash-teyit GEÇTİ olmadan aç (kullanıcı kararı).
  --kuru (her iki alt komutla): yalnız eşleme/varlık/donanım/val denetimi; hiçbir preds_test_kilitli.csv /
       test_kilitli.json / data/*/test.parquet okunmaz ya da hash'lenmez (yalnız VARLIK); kilit yazılmaz.

Koşum eşleme kuralı (runs/*/config.json; yerel ve Kaggle'dan çekilen koşumlar aynı runs/ altında):
  - config.varyant == "<kol>_<veri>" BİREBİR (kol ∈ baseline, kmeans, typiclust, kcenter) ve config.seed == s
    (s0–19). duman_/onucus_/-test vb. doğal olarak dışlanır.
  - Geçerli = .done var, rc == 0, metrics_var, config.kuyruk dolu, val_accuracy var, preds_val.csv ve
    preds_test_kilitli.csv VAR.
  - Aynı varyant+seed'de >1 geçerli koşum: val_accuracy ve preds_val.csv SHA-256 hepsinde aynıysa EN SON alınır
    (not düşülür); farklıysa TUTARSIZ → `ac` reddedilir. `ac`ta ikizlerin preds_test hash'i de karşılaştırılır.
  - Donanım = config.donanim (Kaggle koşumlarında "kaggle-T4"), yoksa "yerel". VERİ BAŞINA TEK DONANIM kuralı
    (scripts/kuyruk_bol_v2.py, şef kararı 2026-10-07, sonuçlardan önce): bir verinin bütün kolları ve seed'leri
    aynı donanımda; beklenen eşleme yerel = {emotion, dbpedia14, ttc4900, ng20}, kaggle-T4 = {banking77, clinc150}.
    İhlal → `ac` reddedilir.

Çalıştırma (deney Python'u): env/.venv/Scripts/python.exe scripts/v2_test_ac.py ac --kuru
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
SONUC = WS / "sonuclar"
DATA = WS / "data"
KILIT = SONUC / ".test_kilidi_acildi_v2_a1"
TEYIT_JSON = SONUC / "v2-hash-teyit.json"
CIKTI_JSON = SONUC / "test-sonuclari-v2-a1.json"
CIKTI_MD = SONUC / "test-sonuclari-v2-a1.md"

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# SABİT BLOK — H19.md / H20.md "Ön-kayıtlı analiz (bağlayıcı)" BİREBİR. `ac` koşulduktan sonra DEĞİŞMEZ
# (v2-plan §6: betik sha256'sı açılıştan önce günlüğe yazılır; sonra değişirse sonuç [TSB]).
# ═════════════════════════════════════════════════════════════════════════════════════════════════
VERILER = ["banking77", "clinc150", "dbpedia14", "emotion", "ng20", "ttc4900"]
SEEDLER = list(range(0, 20))                      # s0–19 (H19: 20'nin altına inmez; H20 kuyrukları da 20)
KOLLAR = ["baseline", "kmeans", "typiclust", "kcenter"]   # varyant = f"{kol}_{veri}"
DONANIM_BEKLENEN = {"emotion": "yerel", "dbpedia14": "yerel", "ttc4900": "yerel", "ng20": "yerel",
                    "banking77": "kaggle-T4", "clinc150": "kaggle-T4"}
KAPISIZ = ["ng20", "ttc4900"]                     # çıpasız (H19 Aşama V; kullanıcı onayıyla SARI-eşdeğeri)

ALFA = 0.05
PRATIK_MARJ = 0.5          # puan; "anlamlı" = Holm p < 0.05 VE Δ ≥ 0.5 (v1 D2)
BOOT_B, BOOT_RNG = 10000, 0
PERM_B, PERM_RNG = 100000, 0
TOST_MARJ = 1.0            # puan; H20a DENK: Ȳ'nin %90 GA'sı ⊂ [−1.0, +1.0]

# H19 Aile 1 (birincil): kmeans ↔ baseline, veri başına eşli t (çift yönlü) + Holm6; toplu TEK: 120-çift Wilcoxon,
#   d_{v,s} = [a_v(s) − r_v(s)] / σ_v, σ_v = baseline_<v> 20 test doğruluğunun std'si (ddof=1) (Glass Δ).
#   wilcoxon(d, alternative="two-sided", zero_method="wilcox", correction=False) → P_top; yön = HL (Walsh medyanı).
# H19 Aile 1b (ikincil): veri başına Brown–Forsythe levene(center="median") kmeans ↔ baseline test, Holm6;
#   "kmeans seçim varyansını azaltır" yalnız Holm p < 0.05 VE std oranı < 1 VE (0c) Jaccard ≤ 0.25.
# H20 Aile 2: veri başına 12 test (Y_v typiclust↔kmeans, K_v kcenter↔baseline) Holm12; "anlamlı" = Holm12 p<0.05
#   VE |Δ| ≥ 0.5; toplu P_top^Y (σ = kmeans std), P_top^K (σ = baseline std), Holm2. TOST ȳ_s (20 değer) %90 GA.
# H20 Aile 2b (ikincil): M_v = kmeans − kcenter, D_v = typiclust − baseline, Holm12; "kmeans k-center'ı geçer"
#   yalnız M̄ > 0 VE 120-çift toplu Wilcoxon (σ = rakip std'si) p < 0.05.
# k-kuralı: k = kalan veri; Holm-k (H20: Holm 2k); sayım eşikleri ⌈2k/3⌉, ⌈k/2⌉; k < 4 → keşifsel.
# Duyarlılık (H19, karar değiştirmez): S1 σ = eşli fark std'si; S2 ham puan 120-çift Wilcoxon;
#   S3 veri katmanlı işaret-çevirme permütasyonu, istatistik Σ_v Δ_v/σ_v, 100 000, rng 0; S4 20NG boş metin alternatifi.

# Görülmemiş-eşikler (H19 satırı; H20a/H20b aynı tavanlar). Mutlak: herhangi bir kolun 20-seed test ortalaması.
TAVAN_INCELE = {"banking77": ("acc", 0.872), "clinc150": ("acc", 0.9418), "emotion": ("acc", 0.762),
                "dbpedia14": ("f1", 0.973), "ng20": ("acc", 0.77), "ttc4900": ("acc", 0.934)}
TAVAN_KIRMIZI = {"banking77": 0.9057, "clinc150": 0.9613, "emotion": 0.926}   # → DUR (neredeyse kesin sızıntı)
GORECELI_ESIK = {"H19": 5.0, "H20a": 3.0, "H20b": 4.0}                          # Δ_v / Y_v / K_v > eşik → İNCELE
STD_ORAN_INCELE = 0.30
ALT_SINIR = {"H19": 5.0, "H20a": 5.0, "H20b": 15.0}                             # kol ort ≥ ref ort − eşik (puan)

# Replikasyon Aşama T (test; açılış-1'de raporlanır, dahil edilen verileri DEĞİŞTİRMEZ).
# Kaynak: kuyruk/v2-rakip.beklenti.json `_replikasyon_kapisi` + H19 "Rakip replikasyon kapısı" (tolerans 1×).
REPLIKASYON_T = {
    "emotion":   dict(metrik="acc", lit=0.488, lit_ust=None, tol=0.025, aralik=(0.463, 0.513),
                      kaynak="Tunstall 2022 T2 48.8 ± 4.5"),
    "banking77": dict(metrik="acc", lit=0.773, lit_ust=0.848, tol=0.015, aralik=(0.758, 0.863),
                      kaynak="FastFit T1 SetFit-S 5/10-shot (köşeli; en iyi SARI-köşeli)"),
    "clinc150":  dict(metrik="acc", lit=0.890, lit_ust=0.909, tol=0.02, aralik=(0.870, 0.929),
                      kaynak="FastFit T1 SetFit-S 5/10-shot (köşeli)"),
    "dbpedia14": dict(metrik="f1", lit=0.939, lit_ust=None, tol=0.03, aralik=(0.909, 0.969),
                      kaynak="HAST T3 makro-F1 (zayıf çıpa)"),
    "ng20":      None,   # kapı uygulanamaz (çıpa yok; --kapisiz-kabul)
    "ttc4900":   None,
}
# Kapısız (i)–(iii) val ölçütleri (H19): (i) 20/20 rc=0; (ii) s0≠s1 seçim ve tahmin; (iii) val ort ≥ 3 × çoğunluk
KAPISIZ_VAL_ALT = {"ng20": 0.162, "ttc4900": 0.455}

# 20NG boş test metni (v2-plan §7; manifest)
NG20_TEST_SHA256 = "d16d31533184881271376f83c89e58b43781ef4c68c241d0096c32bb853a553c"
NG20_BOS_BEKLENEN = 137
NG20_N = 5000

# v2-teyit beklenenleri (v2-plan §2 sıra 5; kuyruk/v2-teyit-{yerel,kaggle}.jsonl)
TEYIT_BEKLENEN = [("baseline_emotion", 10), ("kmeans_emotion", 10), ("kmeans_banking77", 10),
                  ("baseline_dbpedia14", 10), ("typiclust_ttc4900", 10), ("kcenter_ttc4900", 10)]
DISLA_NEDENLER = ("yetersiz_seed", "sizinti", "butce", "replikasyon")
# ═════════════════════════════════════════════════════════════════════════════════════════════════

KILITLI_CSV = "preds_test_kilitli.csv"
KILITLI_JSON = "test_kilitli.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jyukle(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def atomik_yaz(p: Path, metin: str):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(metin, encoding="utf-8")
    os.replace(tmp, p)


# ───────────────────────── koşum envanteri (test içeriğine dokunmaz) ─────────────────────────
def envanter():
    E = {}
    for d in sorted(RUNS.iterdir()):
        cfg = d / "config.json"
        if not d.is_dir() or not cfg.exists():
            continue
        try:
            c = jyukle(cfg)
        except Exception:
            continue
        dn = d / ".done"
        D = jyukle(dn) if dn.exists() else {}
        m = D.get("metrics") or {}
        k = dict(run_id=c.get("run_id", d.name), dir=d, kuyruk=c.get("kuyruk"), asama=c.get("asama"),
                 donanim=c.get("donanim") or "yerel", makine=c.get("makine"),
                 rc=D.get("rc") if dn.exists() else None, metrics_var=bool(D.get("metrics_var")),
                 val=m.get("val_accuracy"), val_f1=m.get("val_macro_f1"),
                 preds_val=(d / "preds_val.csv").exists(), kilitli_csv=(d / KILITLI_CSV).exists(),
                 kilitli_json=(d / KILITLI_JSON).exists(), komut=c.get("komut"))
        E.setdefault((c["varyant"], int(c["seed"])), []).append(k)
    return E


def gecerli_mi(k):
    return (k["rc"] == 0 and k["metrics_var"] and bool(k["kuyruk"]) and k["val"] is not None
            and k["preds_val"] and k["kilitli_csv"])


def sec(E, varyant, seed):
    adaylar = E.get((varyant, seed), [])
    gec = sorted([k for k in adaylar if gecerli_mi(k)], key=lambda k: k["run_id"])
    notlar = [f"dışlandı {k['run_id']} (rc={k['rc']}, kuyruk={k['kuyruk']}, kilitli_csv={k['kilitli_csv']})"
              for k in adaylar if not gecerli_mi(k)]
    if not gec:
        return None, "EKSİK", notlar
    if len(gec) > 1:
        vals = {k["val"] for k in gec}
        hs = {sha256(k["dir"] / "preds_val.csv") for k in gec}
        if len(vals) > 1 or len(hs) > 1:
            return None, "TUTARSIZ", notlar + [f"{len(gec)} geçerli koşum val/preds_val farklı: "
                                                + ", ".join(f"{k['run_id']}={k['val']}" for k in gec)]
        return gec[-1], "TAMAM*", notlar + [f"{len(gec)} geçerli koşum bit-bit aynı → en son: {gec[-1]['run_id']}"]
    return gec[0], "TAMAM", notlar


def esleme(E):
    """M[kol][veri][seed] = kayıt; satır tablosu; sorunlar; donanım denetimi."""
    M, satirlar, sorunlar = {}, [], []
    for kol in KOLLAR:
        M[kol] = {}
        for v in VERILER:
            var = f"{kol}_{v}"
            M[kol][v] = {}
            eksik, tutarsiz, ikiz, disl_n = [], [], [], 0
            for s in SEEDLER:
                k, durum, notlar = sec(E, var, s)
                disl_n += sum(1 for n in notlar if n.startswith("dışlandı"))
                if durum == "EKSİK":
                    eksik.append(s)
                elif durum == "TUTARSIZ":
                    tutarsiz.append((s, notlar[-1]))
                else:
                    M[kol][v][s] = k
                    if durum == "TAMAM*":
                        ikiz.append((s, notlar[-1]))
            don = sorted({k["donanim"] for k in M[kol][v].values()})
            n_csv = sum(1 for k in M[kol][v].values() if k["kilitli_csv"])
            n_json = sum(1 for k in M[kol][v].values() if k["kilitli_json"])
            satirlar.append(dict(kol=kol, veri=v, varyant=var, eslesen=len(M[kol][v]), beklenen=len(SEEDLER),
                                 eksik=eksik, tutarsiz=tutarsiz, ikiz=ikiz, dislanan=disl_n, donanim=don,
                                 kilitli_csv=n_csv, kilitli_json=n_json))
            if eksik:
                sorunlar.append(f"{var}: eksik seed {_aralik(eksik)}")
            for s, n in tutarsiz:
                sorunlar.append(f"{var} s{s}: TUTARSIZ — {n}")
    # veri başına tek donanım
    don_sorun = []
    for v in VERILER:
        don = sorted({k["donanim"] for kol in KOLLAR for k in M[kol][v].values()})
        if len(don) > 1:
            don_sorun.append(f"{v}: birden çok donanım {don}")
        elif don and don[0] != DONANIM_BEKLENEN[v]:
            don_sorun.append(f"{v}: donanım {don[0]} ≠ beklenen {DONANIM_BEKLENEN[v]}")
    return M, satirlar, sorunlar, don_sorun


def _aralik(xs):
    xs = sorted(xs)
    if not xs:
        return "-"
    out, b = [], xs[0]
    for i in range(1, len(xs) + 1):
        if i == len(xs) or xs[i] != xs[i - 1] + 1:
            e = xs[i - 1]
            out.append(f"s{b}" if b == e else f"s{b}–{e}")
            if i < len(xs):
                b = xs[i]
    return ",".join(out)


# ───────────────────────── test içermeyen denetimler (kuru modda da) ─────────────────────────
def havuz_idx(k):
    try:
        return jyukle(k["dir"] / "secim.json").get("havuz_idx")
    except Exception:
        return None


def jaccard_ort(M, kol, v):
    """(0c) seed bağlılığı: seed'ler arası ortalama ikili Jaccard (havuz_idx)."""
    kumeler = [set(h) for h in (havuz_idx(M[kol][v][s]) for s in sorted(M[kol][v])) if h]
    if len(kumeler) < 2:
        return None
    js = [len(a & b) / len(a | b) for i, a in enumerate(kumeler) for b in kumeler[i + 1:] if (a | b)]
    return float(sum(js) / len(js)) if js else None


def kapisiz_val(M, E, v):
    """H19 kapısız ölçütler (i)–(iii) — yalnız val ve seçim dosyaları."""
    kayit = M["baseline"][v]
    i_ok = len(kayit) == 20 and all(k["rc"] == 0 for k in kayit.values())
    ii_ok = None
    if 0 in kayit and 1 in kayit:
        h0, h1 = havuz_idx(kayit[0]), havuz_idx(kayit[1])
        p0, p1 = sha256(kayit[0]["dir"] / "preds_val.csv"), sha256(kayit[1]["dir"] / "preds_val.csv")
        ii_ok = (h0 is not None and h0 != h1) and p0 != p1
    vals = [k["val"] for k in kayit.values()]
    ort = sum(vals) / len(vals) if vals else None
    iii_ok = ort is not None and ort >= KAPISIZ_VAL_ALT[v]
    return dict(i_20_rc0=i_ok, ii_s0_ne_s1=ii_ok, iii_val_ort=ort, iii_esik=KAPISIZ_VAL_ALT[v], iii_ok=iii_ok,
                gecti=bool(i_ok and ii_ok and iii_ok))


def tek_degisken(M, v):
    """(0b) H19: komut (--out, --secim hariç) baseline ile aynı; H20a: typiclust kume_boylari = kmeans;
    H20b: kcenter alt_hash = typiclust alt_hash (aynı %50 alt örneklem). Test içermez."""
    def komut_norm(k):
        kk = list(k["komut"] or [])
        for bay in ("--out", "--secim"):
            if bay in kk:
                i = kk.index(bay); del kk[i:i + 2]
        return kk[1:]   # yorumlayıcı yolu (yerel ↔ Kaggle) hariç; donanım ayrıca denetlenir

    def tani(k):
        try:
            return (jyukle(k["dir"] / "secim.json").get("tani") or {}).get("sinif") or {}
        except Exception:
            return {}
    sorun = []
    for s in SEEDLER:
        b, km, ty, kc = (M[x][v].get(s) for x in KOLLAR)
        if b and km and komut_norm(b) != komut_norm(km):
            sorun.append(f"H19 s{s}: kmeans komutu baseline'dan --secim dışında farklı")
        if km and ty:
            tk, tt = tani(km), tani(ty)
            if tk and tt and any(tk.get(c, {}).get("kume_boylari") != tt.get(c, {}).get("kume_boylari") for c in tt):
                sorun.append(f"H20a s{s}: typiclust küme boyları kmeans'ten farklı")
        if ty and kc:
            tt, tc = tani(ty), tani(kc)
            if tt and tc and any(tt.get(c, {}).get("alt_hash") != tc.get(c, {}).get("alt_hash") for c in tc):
                sorun.append(f"H20b s{s}: kcenter alt_hash typiclust/kmeans alt örnekleminden farklı")
    return sorun


# ───────────────────────── istatistik ─────────────────────────
def holm(pdict):
    """Holm step-down (statsmodels multipletests(method="holm") ile aynı: monoton, 1'de kesik)."""
    try:
        from statsmodels.stats.multitest import multipletests
        ks = list(pdict)
        return dict(zip(ks, map(float, multipletests([pdict[k] for k in ks], method="holm")[1]))), "statsmodels"
    except ImportError:
        ks = sorted(pdict, key=lambda k: pdict[k]); m = len(ks); out = {}; run = 0.0
        for i, k in enumerate(ks):
            run = max(run, min(1.0, (m - i) * pdict[k])); out[k] = run
        return out, "elle (statsmodels yok; aynı tanım)"


def boot_ci(d):
    import numpy as np
    rng = np.random.default_rng(BOOT_RNG)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT_B)], [2.5, 97.5]).tolist()


def hl(d):
    import numpy as np
    d = np.asarray(d, dtype=float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def wil_kart(d):
    """Kart çağrısı birebir: wilcoxon(d, alternative="two-sided", zero_method="wilcox", correction=False)."""
    import numpy as np
    from scipy import stats
    d = np.asarray(d, dtype=float)
    if not np.any(np.abs(d) > 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", correction=False).pvalue)


def esli(x, r, fx=None, fr=None):
    import numpy as np
    from scipy import stats
    d = x - r
    tp = float(stats.ttest_rel(x, r).pvalue) if np.any(np.abs(d) > 0) else 1.0
    e = dict(n=int(len(d)), ort=float(x.mean()), std=float(x.std(ddof=1)), min=float(x.min()),
             ref_ort=float(r.mean()), ref_std=float(r.std(ddof=1)), ref_min=float(r.min()),
             D_puan=float(d.mean() * 100), ci_puan=[c * 100 for c in boot_ci(d)], t_p=tp,
             w_p_duyarlilik=wil_kart(d), kazanc=f"{int((d > 0).sum())}/{len(d)}",
             std_oran=float(x.std(ddof=1) / r.std(ddof=1)) if r.std(ddof=1) > 0 else None)
    if fx is not None:
        e["f1_D_puan"] = float((fx - fr).mean() * 100)
        e["f1_ort"], e["f1_ref_ort"] = float(fx.mean()), float(fr.mean())
    return e


def toplu(parcalar):
    """parcalar: [(x, r, sigma)] veri başına; d = (x − r)/σ birleştirilir → P (kart çağrısı), HL, d̄."""
    import numpy as np
    d = np.concatenate([(x - r) / s for x, r, s in parcalar if s and s > 0])
    return dict(n=int(len(d)), p=wil_kart(d), HL=hl(d), d_ort=float(d.mean()),
                kazanc=f"{int((d > 0).sum())}/{len(d)}")


def perm_s3(parcalar):
    """S3: veri katmanlı işaret-çevirme, istatistik Σ_v Δ_v/σ_v, PERM_B permütasyon, rng 0, çift yönlü."""
    import numpy as np
    rng = np.random.default_rng(PERM_RNG)
    D = [((x - r) / s) for x, r, s in parcalar if s and s > 0]
    T_obs = sum(float(d.mean()) for d in D)
    say, kalan, parca = 0, PERM_B, 5000
    while kalan > 0:
        b = min(parca, kalan)
        T = np.zeros(b)
        for d in D:
            T += (rng.choice([-1.0, 1.0], size=(b, len(d))) * d).mean(axis=1)
        say += int((np.abs(T) >= abs(T_obs) - 1e-12).sum())
        kalan -= b
    return dict(T_obs=T_obs, p=(say + 1) / (PERM_B + 1), B=PERM_B)


def tost_ga(ys, guven=0.90):
    import numpy as np
    from scipy import stats
    ys = np.asarray(ys, dtype=float); n = len(ys)
    se = ys.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(1 - (1 - guven) / 2, n - 1)
    return [float(ys.mean() - t * se), float(ys.mean() + t * se)]


# ───────────────────────── hash-teyit ─────────────────────────
def _komut_out_haric(komut):
    if not komut:
        return None
    k = list(komut)
    if "--out" in k:
        i = k.index("--out"); del k[i:i + 2]
    return k


def cmd_hash_teyit(a):
    E = envanter()
    if a.teyit_kosumlari:
        dizinler = [Path(x) if Path(x).is_absolute() else (RUNS / x if (RUNS / x).exists() else WS / x)
                    for x in a.teyit_kosumlari]
    else:
        dizinler = []
        for var, s in TEYIT_BEKLENEN:
            ks = sorted([k for k in E.get((var + "-test", s), []) if k["rc"] == 0], key=lambda k: k["run_id"])
            if ks:
                dizinler.append(ks[-1]["dir"])
    satirlar, hepsi_ok, gorulen = [], True, set()
    for d in dizinler:
        r = dict(teyit_dir=str(d))
        try:
            c = jyukle(d / "config.json")
        except Exception as e:
            r.update(durum="HATA", neden=f"config okunamadı: {e}"); satirlar.append(r); hepsi_ok = False; continue
        var, s = c["varyant"], int(c["seed"])
        r.update(teyit_run=c.get("run_id"), varyant=var, seed=s, kuyruk=c.get("kuyruk"))
        if not var.endswith("-test"):
            r.update(durum="HATA", neden="varyant '-test' son ekli değil"); satirlar.append(r); hepsi_ok = False; continue
        asil_var = var[: -len("-test")]
        gorulen.add((asil_var, s))
        asil, durum, notlar = sec(E, asil_var, s)
        if asil is None:
            r.update(durum="HATA", neden=f"asıl koşum {durum}: {notlar}"); satirlar.append(r); hepsi_ok = False; continue
        D = jyukle(d / ".done") if (d / ".done").exists() else {}
        tm = D.get("metrics") or {}
        r.update(asil_run=asil["run_id"], teyit_rc=D.get("rc"))
        K = {}
        K["rc0"] = D.get("rc") == 0
        K["donanim_ayni"] = (c.get("donanim") or "yerel") == asil["donanim"]
        K["komut_ayni_out_haric"] = _komut_out_haric(c.get("komut")) == _komut_out_haric(asil["komut"])
        K["val_accuracy_bitbit"] = tm.get("val_accuracy") is not None and tm.get("val_accuracy") == asil["val"]
        K["val_macro_f1_bitbit"] = tm.get("val_macro_f1") is not None and tm.get("val_macro_f1") == asil["val_f1"]
        pv_t, pv_a = d / "preds_val.csv", asil["dir"] / "preds_val.csv"
        K["preds_val_sha256"] = pv_t.exists() and sha256(pv_t) == sha256(pv_a)
        try:
            K["secim_havuz_idx"] = jyukle(d / "secim.json")["havuz_idx"] == jyukle(asil["dir"] / "secim.json")["havuz_idx"]
        except Exception:
            K["secim_havuz_idx"] = False
        if a.kuru:
            K["preds_test_sha256"] = "KURU: hash alınmadı (yalnız varlık: teyit=%s, asıl=%s)" % (
                (d / KILITLI_CSV).exists(), (asil["dir"] / KILITLI_CSV).exists())
            ok = all(v is True for kk, v in K.items() if kk != "preds_test_sha256")
        else:
            pt_t, pt_a = d / KILITLI_CSV, asil["dir"] / KILITLI_CSV
            if pt_t.exists() and pt_a.exists():
                ht, ha = sha256(pt_t), sha256(pt_a)
                K["preds_test_sha256"] = ht == ha
                r.update(sha_teyit=ht, sha_asil=ha)
            else:
                K["preds_test_sha256"] = False
            ok = all(v is True for v in K.values())
        r.update(kontroller=K, durum="AYNI" if ok else "FARKLI")
        hepsi_ok &= ok
        satirlar.append(r)
    eksik = [f"{v}-test_s{s}" for v, s in TEYIT_BEKLENEN if (v, s) not in gorulen]
    if eksik:
        hepsi_ok = False
    sonuc = dict(zaman=datetime.now().isoformat(timespec="seconds"), kuru=bool(a.kuru), gecti=bool(hepsi_ok),
                 beklenen=[f"{v}-test_s{s}" for v, s in TEYIT_BEKLENEN], eksik_teyit=eksik, satirlar=satirlar,
                 not_="Test DEĞERİ hesaplanmadı; preds_test_kilitli.csv yalnız bayt SHA-256 ile karşılaştırıldı.",
                 betik_sha256=sha256(Path(__file__)))
    print(f"hash-teyit: {'GEÇTİ' if hepsi_ok else 'GEÇMEDİ'} — {len(satirlar)} teyit koşumu, eksik {len(eksik)}"
          + (" [KURU: test hash'i alınmadı, dosya yazılmadı]" if a.kuru else ""))
    for r in satirlar:
        print(f"  {r.get('varyant','?')} s{r.get('seed','?')}: {r['durum']} {r.get('neden','')} "
              + " ".join(f"{k}={v}" for k, v in (r.get('kontroller') or {}).items()))
    if eksik:
        print("  eksik teyit:", ", ".join(eksik))
    if not a.kuru:
        SONUC.mkdir(exist_ok=True)
        atomik_yaz(TEYIT_JSON, json.dumps(sonuc, ensure_ascii=False, indent=2, default=str))
        md = ["# v2 A+ determinizm teyidi (hash)", "", f"*{sonuc['zaman']} · v2_test_ac.py hash-teyit · {sonuc['not_']}*", "",
              f"**Sonuç: {'GEÇTİ' if hepsi_ok else 'GEÇMEDİ'}** ({len(satirlar)} koşum; eksik: {', '.join(eksik) or 'yok'})", "",
              "| Teyit koşumu | Asıl koşum | val bit-bit | preds_val | havuz_idx | komut | donanım | preds_test SHA-256 | Durum |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in satirlar:
            k = r.get("kontroller") or {}
            md.append(f"| {r.get('teyit_run','?')} | {r.get('asil_run','?')} | {k.get('val_accuracy_bitbit')} | "
                      f"{k.get('preds_val_sha256')} | {k.get('secim_havuz_idx')} | {k.get('komut_ayni_out_haric')} | "
                      f"{k.get('donanim_ayni')} | {k.get('preds_test_sha256')} | {r['durum']} {r.get('neden','')} |")
        atomik_yaz(TEYIT_JSON.with_suffix(".md"), "\n".join(md) + "\n")
        print(f"yazıldı: {TEYIT_JSON} (+ .md)")
    return 0 if hepsi_ok else 2


# ───────────────────────── kuru rapor ─────────────────────────
def kuru_rapor(E, a):
    M, satirlar, sorunlar, don_sorun = esleme(E)
    print("KURU MOD — hiçbir preds_test_kilitli.csv / test_kilitli.json / test.parquet okunmadı (yalnız varlık).")
    print(f"Kilit: {'VAR (ac reddedilir)' if KILIT.exists() else 'yok'} ({KILIT.name}); betik sha256 {sha256(Path(__file__))[:16]}…")
    print("kol | veri | eşleşen/20 | kilitli csv/json | eksik | ikiz | dışlanan(rc≠0/kuyruksuz) | donanım")
    for r in satirlar:
        print(f"{r['kol']} | {r['veri']} | {r['eslesen']}/{r['beklenen']} | {r['kilitli_csv']}/{r['kilitli_json']} | "
              f"{_aralik(r['eksik'])} | {[f's{s}' for s, _ in r['ikiz']] or '-'} | {r['dislanan']} | {','.join(r['donanim']) or '-'}")
        for s, n in r["tutarsiz"]:
            print(f"    TUTARSIZ s{s}: {n}")
    print("Veri başına tek donanım:", "; ".join(don_sorun) if don_sorun else
          "UYGUN (" + ", ".join(f"{v}={DONANIM_BEKLENEN[v]}" for v in VERILER) + "; yalnız mevcut koşumlar)")
    for v in VERILER:
        td = tek_degisken(M, v)
        if td:
            print(f"(0b) tek-değişken {v}: {len(td)} sorun — " + "; ".join(td[:3]) + (" …" if len(td) > 3 else ""))
    print("(0c) ort. ikili Jaccard (kmeans; ≤ 0.25 olmalı):",
          ", ".join(f"{v}={j:.3f}" if j is not None else f"{v}=-" for v, j in ((v, jaccard_ort(M, 'kmeans', v)) for v in VERILER)))
    for v in KAPISIZ:
        kv = kapisiz_val(M, E, v)
        print(f"Kapısız {v} (val; i–iii): i={kv['i_20_rc0']} ii={kv['ii_s0_ne_s1']} "
              f"iii={'-' if kv['iii_val_ort'] is None else format(kv['iii_val_ort'], '.4f')}≥{kv['iii_esik']} → {'GEÇTİ' if kv['gecti'] else 'GEÇMEDİ/eksik'}")
    print(f"20NG boş-metin indeksi: splits.json/manifest'te İNDEKS LİSTESİ YOK (yalnız sayı: {NG20_BOS_BEKLENEN}); "
          f"`ac`ta kilitten sonra test.parquet 'text' sütunundan türetilir. Dosya var: {(DATA / 'ng20' / 'test.parquet').exists()}")
    teyit = [k for ks in E.values() for k in ks if (k["kuyruk"] or "").startswith("v2-teyit")]
    print(f"v2-teyit koşumları: {len(teyit)}/{len(TEYIT_BEKLENEN)} (" + ", ".join(sorted(k['run_id'].split('_', 1)[1] for k in teyit)) + "); "
          + "hash-teyit sonucu: " + (f"VAR, geçti={jyukle(TEYIT_JSON).get('gecti')}" if TEYIT_JSON.exists() else "YOK"))
    acik = [f"--ng20-bos={a.ng20_bos or 'VERİLMEDİ'}", f"--kapisiz-kabul={a.kapisiz_kabul or 'VERİLMEDİ'}",
            f"--onay={'var' if a.onay else 'VERİLMEDİ'}"]
    print("Açık parametreler (ac için zorunlu):", ", ".join(acik))
    toplam = sum(r["eslesen"] for r in satirlar)
    print(f"Toplam eşleşen {toplam}/{len(KOLLAR) * len(VERILER) * len(SEEDLER)}; "
          f"eksik: {'; '.join(sorunlar) if sorunlar else 'yok'}")
    return 3 if (sorunlar or don_sorun) else 0


# ───────────────────────── ac ─────────────────────────
def metrik_csv(p: Path, maske=None):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    df = pd.read_csv(p)
    if not {"idx", "label", "pred"} <= set(df.columns):
        raise SystemExit(f"HATA: {p} başlığı beklenmedik: {list(df.columns)[:5]}")
    y, pr = df["label"].to_numpy(), df["pred"].to_numpy()
    out = dict(acc=float((pr == y).mean()), f1=float(f1_score(y, pr, average="macro")), n=len(df),
               etiket_hash=hashlib.sha256(y.astype("int64").tobytes()).hexdigest(), y=y)
    if maske is not None:
        if not np.array_equal(df["idx"].to_numpy(), np.arange(len(df))):
            raise SystemExit(f"HATA: {p} idx sırası 0..n-1 değil; 20NG maskesi hizalanamaz.")
        keep = ~maske
        out.update(acc_m=float((pr[keep] == y[keep]).mean()), f1_m=float(f1_score(y[keep], pr[keep], average="macro")),
                   n_m=int(keep.sum()))
    return out


def ng20_maske():
    """KİLİTTEN SONRA çağrılır. Manifest normalizasyonuyla boş test metni maskesi (yalnız text + label sütunu)."""
    import pandas as pd
    p = DATA / "ng20" / "test.parquet"
    h = sha256(p)
    if h != NG20_TEST_SHA256:
        raise SystemExit(f"HATA: {p} sha256 {h} ≠ manifest {NG20_TEST_SHA256}; 20NG maskesi türetilemez.")
    df = pd.read_parquet(p, columns=["text", "label"])
    norm = df["text"].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    maske = (norm == "").to_numpy()
    if len(df) != NG20_N or int(maske.sum()) != NG20_BOS_BEKLENEN:
        raise SystemExit(f"HATA: 20NG test n={len(df)} boş={int(maske.sum())} ≠ manifest ({NG20_N}, {NG20_BOS_BEKLENEN}).")
    return maske, df["label"].to_numpy(), dict(kaynak="test.parquet text sütunu (manifest normalizasyonu)",
                                               sha256=h, n=len(df), bos=int(maske.sum()),
                                               bos_idx_sha256=hashlib.sha256(maske.nonzero()[0].astype("int64").tobytes()).hexdigest())


def cmd_ac(a):
    if KILIT.exists():
        print(f"HATA: v2 açılış-1 kilidi ZATEN AÇILDI ({KILIT}). İkinci açılış reddedildi.\n"
              f"Kilit içeriği:\n{KILIT.read_text(encoding='utf-8')}", file=sys.stderr)
        return 4
    E = envanter()
    if a.kuru:
        return kuru_rapor(E, a)

    # ── ön koşullar (hiçbir test dosyası açılmadan)
    eksik_param = [ad for ad, d in (("--onay", a.onay), ("--ng20-bos", a.ng20_bos), ("--kapisiz-kabul", a.kapisiz_kabul)) if not d]
    if eksik_param:
        raise SystemExit("HATA: açık parametre(ler) verilmedi (varsayılan YOK, kullanıcı kararı): " + ", ".join(eksik_param))
    disla = {}
    for x in a.disla or []:
        v, _, neden = x.partition(":")
        if v not in VERILER or neden not in DISLA_NEDENLER:
            raise SystemExit(f"HATA: --disla '{x}' geçersiz (veri ∈ {VERILER}, neden ∈ {DISLA_NEDENLER}).")
        disla[v] = neden
    M, satirlar, sorunlar, don_sorun = esleme(E)
    if a.kapisiz_kabul == "hayir":
        for v in KAPISIZ:
            disla.setdefault(v, "replikasyon (kapısız, kullanıcı kabul etmedi)")
    else:
        for v in KAPISIZ:
            if v not in disla and not kapisiz_val(M, E, v)["gecti"]:
                raise SystemExit(f"HATA: {v} kapısız val ölçütleri (i)–(iii) geçmedi; SARI-eşdeğeri kabul edilemez "
                                 f"(teşhis ya da --disla {v}:replikasyon).")
    aktif = [v for v in VERILER if v not in disla]
    sorun_aktif = [s for s in sorunlar if s.split("_", 1)[1].split(":")[0].split(" ")[0] in aktif]
    if sorun_aktif or [d for d in don_sorun if d.split(":")[0] in aktif]:
        raise SystemExit("HATA: eşleme eksik/tutarsız ya da donanım kuralı ihlali, test açılmadı:\n  "
                         + "\n  ".join(sorun_aktif + don_sorun))
    teyit = jyukle(TEYIT_JSON) if TEYIT_JSON.exists() else None
    if not a.teyitsiz and (not teyit or teyit.get("kuru") or not teyit.get("gecti")):
        raise SystemExit("HATA: v2-hash-teyit sonucu yok ya da GEÇMEDİ. Önce `hash-teyit`; ya da kullanıcı kararıyla --teyitsiz.")
    k = len(aktif)

    # ── KİLİT (münhasır, test bundan sonra açılır)
    SONUC.mkdir(exist_ok=True)
    kilit = dict(zaman=datetime.now().isoformat(timespec="seconds"), durum="AÇILIYOR", onay=a.onay,
                 ng20_bos=a.ng20_bos, kapisiz_kabul=a.kapisiz_kabul, disla=disla, aktif=aktif, k=k,
                 teyitsiz=bool(a.teyitsiz), betik=str(Path(__file__)), betik_sha256=sha256(Path(__file__)),
                 hash_teyit=dict(gecti=teyit.get("gecti"), zaman=teyit.get("zaman")) if teyit else None)
    try:
        fd = os.open(KILIT, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("HATA: kilit eşzamanlı oluşturulmuş; reddedildi.", file=sys.stderr); return 4
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(kilit, ensure_ascii=False, indent=2))

    import numpy as np
    uyari = []
    maske, ng_etiket, maske_bilgi = ng20_maske()

    # ── test metrikleri (tüm veriler; dışlananlar betimsel)
    T, F, TM, FM, RUN, VAL = ({kol: {v: {} for v in VERILER} for kol in KOLLAR} for _ in range(6))
    etiket_hash = {}
    for kol in KOLLAR:
        for v in VERILER:
            for s, kk in sorted(M[kol][v].items()):
                r = metrik_csv(kk["dir"] / KILITLI_CSV, maske if v == "ng20" else None)
                if etiket_hash.setdefault(v, (r["etiket_hash"], r["n"])) != (r["etiket_hash"], r["n"]):
                    raise SystemExit(f"HATA: {kk['run_id']} test etiket dizisi/n farklı ({v}).")
                if v == "ng20" and not np.array_equal(r["y"], ng_etiket):
                    raise SystemExit(f"HATA: {kk['run_id']} preds etiketleri test.parquet sırasıyla hizalı değil.")
                tj = kk["dir"] / KILITLI_JSON
                if tj.exists():
                    tjv = jyukle(tj).get("test_accuracy")
                    if tjv is None or abs(tjv - r["acc"]) > 1e-12:
                        uyari.append(f"{kk['run_id']}: test_kilitli.json {tjv} ≠ csv {r['acc']}")
                birincil_m = v == "ng20" and a.ng20_bos == "cikar"
                T[kol][v][s] = r["acc_m"] if birincil_m else r["acc"]
                F[kol][v][s] = r["f1_m"] if birincil_m else r["f1"]
                if v == "ng20":   # S4 alternatifi
                    TM[kol][v][s] = r["acc"] if birincil_m else r["acc_m"]
                    FM[kol][v][s] = r["f1"] if birincil_m else r["f1_m"]
                RUN[kol][v][s], VAL[kol][v][s] = kk["run_id"], kk["val"]
    for r_ in satirlar:
        for s, _ in r_["ikiz"]:
            ks = [x for x in E[(r_["varyant"], s)] if gecerli_mi(x)]
            if len({sha256(x["dir"] / KILITLI_CSV) for x in ks}) > 1:
                uyari.append(f"TUTARSIZ ikiz {r_['varyant']} s{s}: preds_test hash'leri farklı (en son kullanıldı)")

    def A(D, kol, v):
        return np.array([D[kol][v][s] for s in SEEDLER])

    R = dict(zaman=kilit["zaman"], onay=a.onay, ng20_bos=a.ng20_bos, ng20_maske=maske_bilgi,
             kapisiz_kabul=a.kapisiz_kabul, disla=disla, aktif=aktif, k=k, alfa=ALFA, pratik_marj=PRATIK_MARJ,
             uyarilar=uyari, kol_ozet={}, protokol_notu=[])
    if a.kapisiz_kabul == "hayir":
        R["protokol_notu"].append("20NG/TTC4900 kapısız kabul edilmedi → çıkarıldı; H19 kartı bu çıkarmayı 'hiçbir "
                                  "kmeans koşumu yapılmadan' koşuluna bağlar, koşul karşılanmadı (beyan edilir).")
    else:
        R["protokol_notu"].append("20NG/TTC4900: kapısız (i)–(iii) geçti, kullanıcı onayıyla SARI-eşdeğeri.")
    for kol in KOLLAR:
        R["kol_ozet"][kol] = {v: dict(ort=float(A(T, kol, v).mean()), std=float(A(T, kol, v).std(ddof=1)),
                                      min=float(A(T, kol, v).min()), f1_ort=float(A(F, kol, v).mean()),
                                      val_ort=float(A(VAL, kol, v).mean()),
                                      seed={f"s{s}": T[kol][v][s] for s in SEEDLER},
                                      run_id={f"s{s}": RUN[kol][v][s] for s in SEEDLER}) for v in VERILER}
    esik_pos, esik_anl = math.ceil(2 * k / 3), math.ceil(k / 2)
    R["k_kurali"] = dict(k=k, holm_H19=k, holm_H20=2 * k, esik_pozitif=esik_pos, esik_anlamli=esik_anl,
                         dogrulayici=k >= 4)

    # ═══ H19 Aile 1
    h19 = {v: esli(A(T, "kmeans", v), A(T, "baseline", v), A(F, "kmeans", v), A(F, "baseline", v)) for v in aktif}
    hp, holm_imp = holm({v: e["t_p"] for v, e in h19.items()})
    for v, e in h19.items():
        e["t_p_holm"] = hp[v]
        e["anlamli_pozitif"] = bool(hp[v] < ALFA and e["D_puan"] >= PRATIK_MARJ)
        e["anlamli_negatif"] = bool(hp[v] < ALFA and e["D_puan"] <= -PRATIK_MARJ)
        e["sigma_v"] = float(A(T, "baseline", v).std(ddof=1))
    P = [(A(T, "kmeans", v), A(T, "baseline", v), A(T, "baseline", v).std(ddof=1)) for v in aktif]
    top = toplu(P)
    Dbar = float(np.mean([e["D_puan"] for e in h19.values()]))
    n_pos = sum(e["D_puan"] > 0 for e in h19.values()); n_anl = sum(e["anlamli_pozitif"] for e in h19.values())
    if top["p"] < ALFA and top["HL"] > 0:
        karar = ("DOĞRULANDI" if (Dbar >= PRATIK_MARJ and n_pos >= esik_pos and n_anl >= esik_anl) else "KISMEN DOĞRULANDI")
    elif top["p"] < ALFA and top["HL"] < 0:
        karar = "YANLIŞLANDI"
    elif top["p"] >= ALFA:
        karar = "DOĞRULANMADI"
    else:
        karar = "KARAR YOK (P_top < 0.05, HL = 0)"
    if k < 4:
        karar += " [KEŞİFSEL: k < 4]"
    # duyarlılık
    S1 = toplu([(x, r, (x - r).std(ddof=1)) for x, r, _ in P])
    S2 = toplu([(x * 100, r * 100, 1.0) for x, r, _ in P])
    S3 = perm_s3(P)
    S4 = None
    if "ng20" in aktif:
        P4 = [(A(TM, "kmeans", v), A(TM, "baseline", v), A(TM, "baseline", v).std(ddof=1)) if v == "ng20" else p_
              for v, p_ in zip(aktif, P)]
        e4 = esli(A(TM, "kmeans", "ng20"), A(TM, "baseline", "ng20"))
        S4 = dict(alternatif="maskeli (n=4863)" if a.ng20_bos == "birak" else "maskesiz (n=5000)",
                  ng20_D_puan=e4["D_puan"], ng20_t_p=e4["t_p"], toplu=toplu(P4))
    # val ↔ test
    val_t = {v: esli(A(VAL, "kmeans", v), A(VAL, "baseline", v))["D_puan"] for v in aktif}
    # Aile 1b Brown–Forsythe
    from scipy import stats
    bf = {v: float(stats.levene(A(T, "kmeans", v), A(T, "baseline", v), center="median").pvalue) for v in aktif}
    bfh, _ = holm(bf)
    jac = {v: jaccard_ort(M, "kmeans", v) for v in aktif}
    aile1b = {v: dict(p=bf[v], p_holm=bfh[v], std_oran=h19[v]["std_oran"], jaccard=jac[v],
                      varyans_azaltir=bool(bfh[v] < ALFA and (h19[v]["std_oran"] or 9) < 1 and jac[v] is not None and jac[v] <= 0.25))
              for v in aktif}
    R["H19"] = dict(veri=h19, holm=holm_imp, toplu=top, Dbar=Dbar, n_pozitif=n_pos, n_anlamli_pozitif=n_anl,
                    n_anlamli_negatif=sum(e["anlamli_negatif"] for e in h19.values()), karar=karar,
                    duyarlilik=dict(S1=S1, S2=S2, S3=S3, S4=S4), val_D_puan=val_t, aile1b=aile1b,
                    tek_degisken={v: tek_degisken(M, v) for v in aktif})

    # ═══ H20 Aile 2
    Y = {v: esli(A(T, "typiclust", v), A(T, "kmeans", v), A(F, "typiclust", v), A(F, "kmeans", v)) for v in aktif}
    K_ = {v: esli(A(T, "kcenter", v), A(T, "baseline", v), A(F, "kcenter", v), A(F, "baseline", v)) for v in aktif}
    h12, _ = holm({**{f"Y|{v}": e["t_p"] for v, e in Y.items()}, **{f"K|{v}": e["t_p"] for v, e in K_.items()}})
    for pre, D_ in (("Y", Y), ("K", K_)):
        for v, e in D_.items():
            e["t_p_holm12"] = h12[f"{pre}|{v}"]
            e["anlamli"] = bool(e["t_p_holm12"] < ALFA and abs(e["D_puan"]) >= PRATIK_MARJ)
    tY = toplu([(A(T, "typiclust", v), A(T, "kmeans", v), A(T, "kmeans", v).std(ddof=1)) for v in aktif])
    tK = toplu([(A(T, "kcenter", v), A(T, "baseline", v), A(T, "baseline", v).std(ddof=1)) for v in aktif])
    h2, _ = holm({"Y": tY["p"], "K": tK["p"]})
    tY["p_holm2"], tK["p_holm2"] = h2["Y"], h2["K"]
    Ybar = float(np.mean([e["D_puan"] for e in Y.values()])); Kbar = float(np.mean([e["D_puan"] for e in K_.values()]))
    ys = np.mean([(A(T, "typiclust", v) - A(T, "kmeans", v)) * 100 for v in aktif], axis=0)
    ga90 = tost_ga(ys)
    denk = ga90[0] >= -TOST_MARJ and ga90[1] <= TOST_MARJ
    PY, PK = tY["p_holm2"], tK["p_holm2"]
    if PY < ALFA and tY["HL"] > 0 and Ybar >= PRATIK_MARJ:
        kY = "TYPICLUST ÜSTÜN"
    elif denk and not any(e["anlamli"] for e in Y.values()):
        kY = "DENK"
    elif PY < ALFA and tY["HL"] < 0 and Ybar <= -PRATIK_MARJ:
        kY = "KMEANS ÜSTÜN"
    else:
        kY = "KARMA"
    n_neg = sum(e["D_puan"] < 0 for e in K_.values())
    n_anl_neg = sum(e["t_p_holm12"] < ALFA and e["D_puan"] <= -PRATIK_MARJ for e in K_.values())
    if PK < ALFA and tK["HL"] < 0 and Kbar <= -1.0:
        kK = "DOĞRULANDI" if (n_neg >= esik_pos and n_anl_neg >= esik_anl) else "KISMEN"
    elif PK >= ALFA and abs(Kbar) < 1.0:
        kK = "NÖTR"
    elif PK < ALFA and tK["HL"] > 0 and Kbar >= 1.0:
        kK = "YANLIŞLANDI"
    else:
        kK = "KARMA"
    # Aile 2b
    Mv = {v: esli(A(T, "kmeans", v), A(T, "kcenter", v)) for v in aktif}
    Dv = {v: esli(A(T, "typiclust", v), A(T, "baseline", v)) for v in aktif}
    h12b, _ = holm({**{f"M|{v}": e["t_p"] for v, e in Mv.items()}, **{f"D|{v}": e["t_p"] for v, e in Dv.items()}})
    for pre, D_ in (("M", Mv), ("D", Dv)):
        for v, e in D_.items():
            e["t_p_holm12"] = h12b[f"{pre}|{v}"]
    tM = toplu([(A(T, "kmeans", v), A(T, "kcenter", v), A(T, "baseline", v).std(ddof=1)) for v in aktif])
    Mbar = float(np.mean([e["D_puan"] for e in Mv.values()]))
    R["H20"] = dict(H20a=dict(veri=Y, toplu=tY, Ybar=Ybar, tost_ga90=ga90, tost_denk=denk, karar=kY),
                    H20b=dict(veri=K_, toplu=tK, Kbar=Kbar, n_negatif=n_neg, n_anlamli_negatif=n_anl_neg, karar=kK),
                    aile2b=dict(M=Mv, D=Dv, toplu_M=tM, Mbar=Mbar,
                                kmeans_kcenteri_gecer=bool(Mbar > 0 and tM["p"] < ALFA)),
                    val_Y_puan={v: esli(A(VAL, "typiclust", v), A(VAL, "kmeans", v))["D_puan"] for v in aktif},
                    val_K_puan={v: esli(A(VAL, "kcenter", v), A(VAL, "baseline", v))["D_puan"] for v in aktif})
    if k < 4:
        R["H20"]["H20a"]["karar"] += " [KEŞİFSEL: k < 4]"; R["H20"]["H20b"]["karar"] += " [KEŞİFSEL: k < 4]"

    # ═══ görülmemiş eşikler / alt sınırlar (İNCELE / DUR)
    inc = []
    for v in VERILER:
        for kol in KOLLAR:
            met, es = TAVAN_INCELE[v]
            deger = R["kol_ozet"][kol][v]["f1_ort" if met == "f1" else "ort"]
            if deger > es:
                inc.append(f"İNCELE: {kol}_{v} test {met} ort {deger:.4f} > {es}")
            if v in TAVAN_KIRMIZI and R["kol_ozet"][kol][v]["ort"] > TAVAN_KIRMIZI[v]:
                inc.append(f"KIRMIZI → DUR: {kol}_{v} test ort {R['kol_ozet'][kol][v]['ort']:.4f} > {TAVAN_KIRMIZI[v]}")
    for ad, D_, ref in (("H19", h19, None), ("H20a", Y, None), ("H20b", K_, None)):
        for v, e in D_.items():
            if e["D_puan"] > GORECELI_ESIK[ad]:
                inc.append(f"İNCELE ({ad}): {v} Δ {e['D_puan']:+.2f} > +{GORECELI_ESIK[ad]}")
            if e["D_puan"] < -ALT_SINIR[ad]:
                inc.append(f"ALT SINIR ({ad}): {v} Δ {e['D_puan']:+.2f} < −{ALT_SINIR[ad]} → boru hattı teşhisi")
    for v, e in h19.items():
        if e["std_oran"] is not None and e["std_oran"] < STD_ORAN_INCELE:
            inc.append(f"İNCELE (std oranı, engellemez): {v} {e['std_oran']:.2f} < {STD_ORAN_INCELE}")
    R["esikler"] = inc

    # ═══ replikasyon Aşama T
    rep = {}
    for v in VERILER:
        Q = REPLIKASYON_T[v]
        if Q is None:
            rep[v] = dict(durum="kapı uygulanamaz (çıpasız)", kabul=a.kapisiz_kabul)
            continue
        m = R["kol_ozet"]["baseline"][v]["f1_ort" if Q["metrik"] == "f1" else "ort"]
        rep[v] = dict(metrik=Q["metrik"], deger=m, aralik=Q["aralik"], ici=bool(Q["aralik"][0] <= m <= Q["aralik"][1]),
                      etiket=None if Q["aralik"][0] <= m <= Q["aralik"][1] else "rakip test çıpası dışında", kaynak=Q["kaynak"])
    R["replikasyon_T"] = rep

    atomik_yaz(CIKTI_JSON, json.dumps(R, ensure_ascii=False, indent=2, default=float))
    atomik_yaz(CIKTI_MD, rapor_md(R))
    kilit.update(durum="AÇILDI", bitis=datetime.now().isoformat(timespec="seconds"),
                 ciktilar=[str(CIKTI_JSON.relative_to(WS)), str(CIKTI_MD.relative_to(WS))], uyari_sayisi=len(uyari),
                 H19=karar, H20a=kY, H20b=kK)
    atomik_yaz(KILIT, json.dumps(kilit, ensure_ascii=False, indent=2))
    print(f"V2 AÇILIŞ-1 TAMAM. H19 {karar} · H20a {kY} · H20b {kK}. Yazıldı: {CIKTI_MD.name}/.json; kilit {KILIT.name}. "
          f"Uyarı {len(uyari)}, eşik bayrağı {len(inc)}")
    for u in uyari + inc:
        print("  ", u)
    return 0


def rapor_md(R):
    p = lambda x: f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"
    L = ["# Test sonuçları v2 — açılış-1 (H19 + H20; kilit TEK SEFER açıldı)", "",
         f"*{R['zaman']} · scripts/v2_test_ac.py ac · onay: {R['onay']} · 20NG boş: {R['ng20_bos']} "
         f"({R['ng20_maske']['bos']} boş satır, {R['ng20_maske']['kaynak']}) · kapısız kabul: {R['kapisiz_kabul']} · "
         f"aktif veri k = {R['k']} ({', '.join(R['aktif'])}); dışlanan: {R['disla'] or 'yok'} · "
         f"\"anlamlı\" = Holm p < {R['alfa']} VE Δ ≥ {R['pratik_marj']} puan.*", ""]
    for n in R["protokol_notu"]:
        L.append(f"- Protokol: {n}")
    if R["uyarilar"]:
        L += ["", "**Uyarılar:**", *[f"- {u}" for u in R["uyarilar"]]]
    if R["esikler"]:
        L += ["", "**Görülmemiş eşik / alt sınır bayrakları:**", *[f"- {u}" for u in R["esikler"]]]
    L += ["", "## Kol özetleri (test accuracy ort ± std, n = 20; DBpedia makro-F1 ayrıca)", "",
          "| Kol | " + " | ".join(VERILER) + " |", "|---|" + "---|" * len(VERILER)]
    for kol, vv in R["kol_ozet"].items():
        L.append(f"| {kol} | " + " | ".join(f"{vv[v]['ort']:.4f} ± {vv[v]['std']:.4f} (F1 {vv[v]['f1_ort']:.4f})" for v in VERILER) + " |")
    H = R["H19"]
    L += ["", f"## H19 Aile 1 — kmeans ↔ baseline (eşli t, Holm{R['k']}) — KARAR: **{H['karar']}**", "",
          "| Veri | kmeans | baseline | Δ puan [boot %95] | t p | Holm p | anlamlı | kazanç | std oranı | Δ F1 | σ_v | W p (duyarlılık) | val Δ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, e in H["veri"].items():
        an = "POZİTİF" if e["anlamli_pozitif"] else ("NEGATİF" if e["anlamli_negatif"] else "hayır")
        L.append(f"| {v} | {e['ort']:.4f} | {e['ref_ort']:.4f} | {e['D_puan']:+.2f} [{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}] | "
                 f"{p(e['t_p'])} | {p(e['t_p_holm'])} | {an} | {e['kazanc']} | {(e['std_oran'] or float('nan')):.2f} | "
                 f"{e['f1_D_puan']:+.2f} | {e['sigma_v']*100:.2f} | {p(e['w_p_duyarlilik'])} | {H['val_D_puan'][v]:+.2f} |")
    t = H["toplu"]; d = H["duyarlilik"]
    L += ["", f"Birincil toplu: {t['n']}-çift Wilcoxon (d = fark/σ_v) P_top = {p(t['p'])}, HL = {t['HL']:+.3f}, d̄ = {t['d_ort']:+.3f}; "
          f"Δ̄ = {H['Dbar']:+.2f} puan; #pozitif {H['n_pozitif']} (eşik {R['k_kurali']['esik_pozitif']}), "
          f"#anlamlı-pozitif {H['n_anlamli_pozitif']} (eşik {R['k_kurali']['esik_anlamli']}), #anlamlı-negatif {H['n_anlamli_negatif']}.",
          f"Duyarlılık: S1 (σ = eşli fark std) p = {p(d['S1']['p'])}, HL {d['S1']['HL']:+.3f}; S2 (ham puan) p = {p(d['S2']['p'])}; "
          f"S3 (katmanlı işaret-çevirme, {d['S3']['B']}) p = {p(d['S3']['p'])}"
          + (f"; S4 (20NG {d['S4']['alternatif']}) 20NG Δ {d['S4']['ng20_D_puan']:+.2f}, toplu p = {p(d['S4']['toplu']['p'])}" if d["S4"] else "") + ".",
          "", "### Aile 1b — Brown–Forsythe (ikincil)", "", "| Veri | p | Holm p | std oranı | Jaccard | varyansı azaltır |", "|---|---|---|---|---|---|"]
    for v, e in H["aile1b"].items():
        L.append(f"| {v} | {p(e['p'])} | {p(e['p_holm'])} | {(e['std_oran'] or float('nan')):.2f} | "
                 f"{'-' if e['jaccard'] is None else format(e['jaccard'], '.3f')} | {'EVET' if e['varyans_azaltir'] else 'hayır'} |")
    td = {v: x for v, x in H["tek_degisken"].items() if x}
    if td:
        L += ["", "**(0b) tek-değişken İNCELE:** " + "; ".join(f"{v}: {len(x)}" for v, x in td.items())]
    G = R["H20"]
    for ad, baslik, anah in (("H20a", "typiclust ↔ kmeans", "Ybar"), ("H20b", "kcenter ↔ baseline", "Kbar")):
        B = G[ad]
        L += ["", f"## {ad} — {baslik} (Aile 2, Holm{2 * R['k']}) — KARAR: **{B['karar']}**", "",
              "| Veri | kol | ref | Δ puan [boot %95] | t p | Holm12 p | anlamlı | kazanç | Δ F1 | val Δ |", "|---|---|---|---|---|---|---|---|---|---|"]
        vd = G["val_Y_puan"] if ad == "H20a" else G["val_K_puan"]
        for v, e in B["veri"].items():
            L.append(f"| {v} | {e['ort']:.4f} | {e['ref_ort']:.4f} | {e['D_puan']:+.2f} [{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}] | "
                     f"{p(e['t_p'])} | {p(e['t_p_holm12'])} | {'EVET' if e['anlamli'] else 'hayır'} | {e['kazanc']} | {e['f1_D_puan']:+.2f} | {vd[v]:+.2f} |")
        t = B["toplu"]
        L.append(f"\nToplu {t['n']}-çift Wilcoxon p = {p(t['p'])} (Holm2 {p(t['p_holm2'])}), HL {t['HL']:+.3f}; ortalama {B[anah]:+.2f} puan."
                 + (f" TOST %90 GA [{B['tost_ga90'][0]:+.2f}, {B['tost_ga90'][1]:+.2f}] ⊂ ±{TOST_MARJ}: {B['tost_denk']}." if ad == "H20a" else
                    f" #negatif {B['n_negatif']}, #anlamlı-negatif {B['n_anlamli_negatif']}."))
    b2 = G["aile2b"]
    L += ["", "### Aile 2b (ikincil, Holm12)", "", "| Karşılaştırma | Δ puan | t p | Holm12 p |", "|---|---|---|---|"]
    for pre, D_ in (("kmeans − kcenter", b2["M"]), ("typiclust − baseline", b2["D"])):
        for v, e in D_.items():
            L.append(f"| {pre} · {v} | {e['D_puan']:+.2f} | {p(e['t_p'])} | {p(e['t_p_holm12'])} |")
    L.append(f"\nM̄ = {b2['Mbar']:+.2f}; toplu p = {p(b2['toplu_M']['p'])} → \"kmeans k-center'ı geçer\": {b2['kmeans_kcenteri_gecer']}.")
    L += ["", "## Rakip replikasyonu — Aşama T (dahil edilen verileri değiştirmez)", "", "| Veri | metrik | baseline test | aralık | durum |", "|---|---|---|---|---|"]
    for v, e in R["replikasyon_T"].items():
        if "deger" in e:
            L.append(f"| {v} | {e['metrik']} | {e['deger']:.4f} | [{e['aralik'][0]}, {e['aralik'][1]}] | {'içinde' if e['ici'] else e['etiket']} ({e['kaynak']}) |")
        else:
            L.append(f"| {v} | — | — | — | {e['durum']}; kapısız kabul: {e['kabul']} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hash-teyit", help="v2-teyit A+ determinizm (yalnız SHA-256; test değeri hesaplanmaz)")
    h.add_argument("--teyit-kosumlari", nargs="+", default=None, help="'-test' koşum dizinleri (verilmezse otomatik)")
    h.add_argument("--kuru", action="store_true", help="test hash'i alma, dosya yazma")
    c = sp.add_parser("ac", help="v2 açılış-1 test kilidini TEK SEFER aç")
    c.add_argument("--kuru", action="store_true", help="yalnız eşleme/varlık/donanım/val denetimi; test içeriğine dokunmaz")
    c.add_argument("--onay", default=None, help="kullanıcı açılış onayı (zorunlu; kilide yazılır)")
    c.add_argument("--ng20-bos", choices=["birak", "cikar"], default=None,
                   help="AÇIK PARAMETRE (varsayılan yok): 20NG boş test metinleri birincil analizde bırakılsın mı çıkarılsın mı")
    c.add_argument("--kapisiz-kabul", choices=["evet", "hayir"], default=None,
                   help="AÇIK PARAMETRE (varsayılan yok): 20NG/TTC4900 kapısız SARI-eşdeğeri kabulü")
    c.add_argument("--disla", nargs="*", default=None, help="k-kuralı: veri:neden (neden ∈ %s)" % (DISLA_NEDENLER,))
    c.add_argument("--teyitsiz", action="store_true", help="v2-hash-teyit GEÇTİ olmadan aç (kullanıcı kararı)")
    a = p.parse_args()
    return cmd_hash_teyit(a) if a.komut == "hash-teyit" else cmd_ac(a)


if __name__ == "__main__":
    sys.exit(main())
