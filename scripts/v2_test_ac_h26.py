#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v2_test_ac_h26.py — v2 AÇILIŞ-5 (yalnız H26, ikili veri doğrulayıcısı; Holm Aile 7) test kilidini TEK SEFER açan,
önceden yazılmış betik. Deney-yürütücü yazdı (2026-10-16), hiçbir H26 test dosyası açılmadan.

Temel: scripts/v2_test_ac_h21.py (açılış-2 emsali) ve scripts/v2_test_ac.py (açılış-1; yardımcılar sha256 teyidiyle
yeniden kullanılır). Sabit blok: hipotezler/H26.md "Öldürme kuralı = karar kuralı" (0)–(6), k-kuralı, "Ön-kayıtlı analiz
(bağlayıcı) — Holm ailesi 7", "Literatürde görülmemiş kadar iyi eşiği", "Rakip replikasyon kapısı" Aşama T BİREBİR;
kullanıcı kararları 2026-10-15 19:41 (veri enron + amzcf [+ imdb S-D eki, kapısız], amzcf birincil = MCC, s0–19).

Alt komutlar (sıra önemli):
  1) hash-teyit [--kuru]
       A+ determinizm (kart): `baseline_enron-test` s10 ve `kmeans_amzcf-test` s10 (kuyruk h26-teyit) ↔ asıl s10
       (h26-r / h26-k): rc, donanım, komut (--out hariç), val_accuracy / val_macro_f1 / val_mcc bit-bit,
       preds_val.csv SHA-256, secim.json havuz_idx; kuru olmayan modda ek olarak preds_test_kilitli.csv bayt SHA-256
       (DEĞER hesaplanmaz, ayrıştırılmaz). Çıktı: sonuclar/v2-a5-hash-teyit.{json,md}. `ac`tan ÖNCE koşulur.
  2) ac --onay "<kullanıcı açılış-5 onayı>" --imdb {aile,betimsel} [--sari-kabul enron,amzcf] [--disla v:neden ...] [--teyitsiz]
       --imdb (VARSAYILAN YOK; kullanıcı/şef kararı, açılıştan ÖNCE): kart S-D satırı "k = 3 → Holm3, sayım 2/2"
       (imdb çıpasız → kapısız SARI-eşdeğeri, kullanıcı onayı) ↔ şef talimatı "imdb kapısız betimsel" (k = 2).
         aile     : imdb Aile 7'ye girer (k = 3; Holm3; sayım ⌈2k/3⌉ = 2, ⌈k/2⌉ = 2); marj imdb 0.5 acc puan [TÜRETİLMİŞ:
                    kart imdb marjı tanımlamıyor; enron acc marjı].
         betimsel : Aile 7 = enron + amzcf (k = 2); imdb aynı hesapla yalnız betimsel raporlanır.
       Ön koşullar: açılış-5 kilidi YOK; kart sha256 sabit; eşleme (veri × kol × s0–19) tam, çift yok, rc = 0, aşama 3,
       komut = kuyruk satırı; Aşama V replikasyon (val) YEŞİL ya da --sari-kabul; hash-teyit GEÇTİ (ya da --teyitsiz);
       --onay. Sonra kilit sonuclar/.test_kilidi_acildi_v2_a5 (O_EXCL) yazılır, test dosyaları YALNIZ ondan sonra açılır.
       Çıktı: sonuclar/test-sonuclari-v2-a5.{json,md}.
  --kuru (her iki alt komutla): hiçbir preds_test_kilitli.csv / test_kilitli.json / data/*/test.parquet açılmaz ya da
       hash'lenmez (yalnız os.path.exists). Eşleme, (0)/(0b)/(0c), sha kayıtları denetlenir; ardından analiz yolu SAHTE
       sayılarla (val düzeyleri çevresinde, rng sabit) uçtan uca koşulur: 6 karar dalı (GENELLENİR / KISMEN / DENK /
       BELİRSİZ / TERS + İNCELE) × imdb kipi {aile, betimsel}. Kmeans kolu henüz yoksa sahte sınama baseline val
       düzeyinden kurulur (eşleme sorunu yine raporlanır, KURU GEÇMEDİ döner). Kilit ve sonuç dosyası yazılmaz.

Koşum sayma kuralı (kart "Sabit blok"): kuyruk h26-r (baseline_<v>) / h26-k (kmeans_<v>), config.asama = 3, varyant
BİREBİR `<kol>_<v>`, seed s0–19; `*-test` ve `duman_*` sayılmaz. (varyant, seed) başına bu kuyruklarda rc = 0 TAM 1 dizin;
rc ≠ 0 yetim dizinler (aynı seed yeniden koşulmuşsa; kart (0)) dışlanır ve beyan edilir; rc = 0 iki dizin → ÇİFT → DUR.

Bu modül tahlil_h26.py tarafından (VAL için aynı analiz yolu) içe aktarılır; içe aktarma test dosyasına dokunmaz.
Çalıştırma: env/.venv/Scripts/python.exe scripts/v2_test_ac_h26.py ac --kuru
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
SONUC = WS / "sonuclar"
KUYRUK_DIR = WS / "kuyruk"
KILIT = SONUC / ".test_kilidi_acildi_v2_a5"
TEYIT_JSON = SONUC / "v2-a5-hash-teyit.json"
CIKTI_JSON = SONUC / "test-sonuclari-v2-a5.json"
CIKTI_MD = SONUC / "test-sonuclari-v2-a5.md"
A1_BETIK = WS / "scripts" / "v2_test_ac.py"
A1_JSON = SONUC / "test-sonuclari-v2-a1.json"        # v2 H19 Glass d (moderatör [KEŞİF]); test DOSYASI değil
V1_JSON = SONUC / "test-sonuclari.json"              # v1 K5 (SST-2/CR/TREC/AG; dört ikili veri tablosu [TSB])
KART = WS / "hipotezler" / "H26.md"
MANIFEST_V3 = WS / "data" / "data_manifest_v3.json"
MANIFEST_V2 = WS / "data" / "data_manifest_v2.json"
SECIM_DENETIM = WS / "varyantlar" / "_ortak" / "denetim" / "secim_denetimi_h26.json"   # (0b) CPU yeniden üretim

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# SABİT BLOK — hipotezler/H26.md (ön-kayıt 2026-10-14) + kullanıcı kararları 2026-10-15 19:41 (sonuç görülmeden).
# `ac` sonrası DEĞİŞMEZ (kart: betiğin sha256'sı açılıştan önce günlüğe yazılır; sonra değişirse sonuç [TSB]).
# ═════════════════════════════════════════════════════════════════════════════════════════════════
KART_SHA256 = "2c9d98f463183ccfc88d3b18dc144e792157854c0410c64994850c9e1180f9d3"       # orkestrasyon_durumu.md kaydı
A1_BETIK_SHA256 = "7a99818695e032bc4ba6fd90235d2ad4cc95f3a51f424a298c515fbb400411a5"   # açılış-1 kilidindeki sha
A1_JSON_SHA256 = "f67e0dd33bf8428f3e876caed4726c95df65043dac6e9d27c3420c229f31b5e4"    # açılış-1 sonuç dosyası
V1_JSON_SHA256 = "670b06a0dfd1e9603612d2c6489ba2ee8d4729d403bf1f7951895892f46f07b4"    # v1 K5 sonuç dosyası
MANIFEST_V3_SHA256 = "93dafe4c0535392fae952632fadfcc5fbc27b7dbcc507996fae72c1bca1d43a2"

VERILER_AILE = ["enron", "amzcf"]          # Aile 7 (kart + kullanıcı kararı)
VERI_EK = "imdb"                           # S-D eki, çıpasız → kapısız; aile üyeliği `--imdb` (VARSAYILAN YOK)
METRIK = {"enron": "acc", "amzcf": "mcc", "imdb": "acc"}   # birincil; puan = 100 × metrik
METRIK_S4 = {"amzcf": "acc"}               # S4: amzcf birincil olmayan metrik (doğruluk)
KOLLAR = ["baseline", "kmeans"]            # varyant = f"{kol}_{v}"
KUYRUK = {"baseline": "h26-r", "kmeans": "h26-k"}
TEYIT_KUYRUK = "h26-teyit"
TEYIT_BEKLENEN = [("baseline_enron", 10), ("kmeans_amzcf", 10)]
SEEDLER = list(range(0, 20))               # s0–19; ek seed yok (M9)

ALFA = 0.05
MARJ = {"enron": 0.5, "amzcf": 1.0, "imdb": 0.5}   # anlamlı-pozitif marjı (puan); imdb [TÜRETİLMİŞ]: kartta yok → enron acc marjı
D_MARJ = 0.15                              # (2) GENELLENİR: d̄ ≥ +0.15
TOST_MARJ = 0.5                            # (4) DENK: d̄_s %90 GA ⊂ (−0.5, +0.5)
BOOT_B, BOOT_RNG = 10000, 0
PERM_B, PERM_RNG = 100000, 0
K_MIN = 2                                  # k < 2 → doğrulayıcı statü yok (betimsel)

# (1) Görülmemiş eşikler (puan). imdb için kartta tanım yok (kapısız) → yalnız (d) std oranı uygulanır.
SIGMA_LIT = {"enron": 3.4, "amzcf": 11.8}  # Tunstall 2022 T2 std (S5 ve (a))
GORECELI_ESIK = 1.5                        # (a) Δ_v / σ_lit > +1.5 → İNCELE
TAVAN_B = {"enron": 96.1, "amzcf": 61.9}   # (b) herhangi kol 20-seed ort > SetFit N=64 → İNCELE
KIRMIZI = {"enron": 99.0, "amzcf": 80.1}   # (c) tam veri FT → KIRMIZI → DUR
STD_ORAN_INCELE = 0.30                     # (d) std(kmeans)/std(baseline) < 0.30 → İNCELE (engelleyici değil)
ALT_SINIR = {"enron": 5.0, "amzcf": 15.0}  # kmeans ort < baseline ort − eşik → seçim/önsel teşhisi
JACCARD_ESIK = 0.25                        # (0c) seed bağlılığı
# Aşama T (test, tolerans 1×; raporlanır, aileyi değiştirmez)
REPLIKASYON_T = {"enron": (87.6, 92.6, "acc", "Tunstall 2022 T2 90.1 ± 3.4; tol 0.025"),
                 "amzcf": (32.8, 47.8, "mcc", "Tunstall 2022 T2 MCC 40.3 ± 11.8; tol 0.075")}
REPLIKASYON_V_MD = {"enron": SONUC / "replikasyon-h26-enron.md", "amzcf": SONUC / "replikasyon-h26-amzcf.md"}
DISLA_NEDENLER = ("yetersiz_seed", "sizinti", "replikasyon")      # k-kuralı (kart; bütçe/veri seçimi sonuç görülmeden yapıldı)
EGITIM_ALAN = ["n_shot", "n_egitim", "n_val", "seed", "secim_seed", "veri", "govde", "govde_model", "govde_rev", "govde_adim",
               "body_lr", "onek", "havuzlama", "normalize", "hizli", "grad_ckpt", "max_seq_length", "sinif_sayisi",
               "num_iterations", "setfit_surum"]
V1_C = {"sst2": 2, "cr": 2, "trec": 6, "agnews": 4}
ECE_NB = 15
SAHTE_RNG = 20261016
# ═════════════════════════════════════════════════════════════════════════════════════════════════

KILITLI_CSV = "preds_test_kilitli.csv"
KILITLI_JSON = "test_kilitli.json"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _a1_yukle():
    """Açılış-1 betiğini (yardımcılar) yükle; sha256 sabitle eşleşmezse DUR."""
    h = _sha(A1_BETIK)
    if h != A1_BETIK_SHA256:
        raise SystemExit(f"HATA: {A1_BETIK.name} sha256 {h} ≠ sabit {A1_BETIK_SHA256} (yardımcılar değişmiş).")
    spec = importlib.util.spec_from_file_location("v2_test_ac_a1", A1_BETIK)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if (m.BOOT_B, m.BOOT_RNG, m.PERM_B, m.PERM_RNG) != (BOOT_B, BOOT_RNG, PERM_B, PERM_RNG):
        raise SystemExit("HATA: açılış-1 bootstrap/permütasyon sabitleri kartla uyuşmuyor.")
    return m


A1 = _a1_yukle()
sha256, jyukle, atomik_yaz, holm, hl, boot_ci, perm_s3, tost_ga = (A1.sha256, A1.jyukle, A1.atomik_yaz, A1.holm, A1.hl,
                                                                     A1.boot_ci, A1.perm_s3, A1.tost_ga)


def _komut_out_haric(komut):
    if not komut:
        return None
    k = [str(x) for x in komut]
    if "--out" in k:
        i = k.index("--out"); del k[i:i + 2]
    return k


def _komut_norm(komut):
    k = _komut_out_haric(komut) or []
    if "--secim" in k:
        i = k.index("--secim"); del k[i:i + 2]
    return k


# ───────────────────────── kuyruk + envanter + eşleme (test içeriğine dokunmaz) ─────────────────────────
def kuyruk_oku(ad):
    Q = {}
    for i, l in enumerate((KUYRUK_DIR / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip():
            continue
        d = json.loads(l)
        anah = (d["varyant"], int(d["seed"]))
        if anah in Q:
            raise SystemExit(f"HATA: {ad}.jsonl satır {i}: {anah} kuyrukta İKİ KEZ.")
        Q[anah] = d
    return Q


def metrics_oku(d: Path):
    """metrics.json (yalnız val/yapılandırma). 'test_' anahtarı varsa K4 ihlali → DUR."""
    m = jyukle(d / "metrics.json")
    tk = [a for a in m if a.startswith("test_")]
    if tk:
        raise SystemExit(f"HATA: {d / 'metrics.json'} test_ anahtarı içeriyor {tk} (K4 ihlali) — durdu.")
    return m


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
        E.setdefault((c["varyant"], int(c["seed"])), []).append(dict(
            run_id=c.get("run_id", d.name), dir=d, kuyruk=c.get("kuyruk"), asama=c.get("asama"),
            donanim=c.get("donanim") or "yerel", makine=c.get("makine"), komut=c.get("komut"),
            rc=D.get("rc") if dn.exists() else None, metrics_var=bool(D.get("metrics_var")) and (d / "metrics.json").exists(),
            preds_val=(d / "preds_val.csv").exists(), kilitli_csv=(d / KILITLI_CSV).exists(),
            kilitli_json=(d / KILITLI_JSON).exists()))
    return E


def esleme(E, veriler):
    """M[v][kol][s] = kayıt (+ 'm' = metrics). Sorun → DUR; notlar = dışlanan yetimler."""
    Q = {kol: kuyruk_oku(q) for kol, q in KUYRUK.items()}
    M, sorun, notlar, satir = {}, [], [], []
    for v in veriler:
        M[v] = {}
        for kol in KOLLAR:
            var = f"{kol}_{v}"
            M[v][kol] = {}
            for s in SEEDLER:
                q = Q[kol].get((var, s))
                if q is None:
                    sorun.append(f"{var} s{s}: kuyruk {KUYRUK[kol]} satırı YOK"); continue
                ad = [k for k in E.get((var, s), []) if k["kuyruk"] == KUYRUK[kol]]
                ok = [k for k in ad if k["rc"] == 0]
                for k in ad:
                    if k["rc"] != 0:
                        notlar.append(f"dışlandı (rc={k['rc']}; None = .done yok: koşuyor ya da yetim): {k['run_id']}")
                if not ok:
                    sorun.append(f"{var} s{s}: koşum EKSİK (kuyruk {KUYRUK[kol]}, rc=0)"); continue
                if len(ok) > 1:
                    sorun.append(f"{var} s{s}: ÇİFT rc=0 koşum ({', '.join(x['run_id'] for x in ok)}) → DUR"); continue
                k = ok[0]
                hata = []
                if not (k["metrics_var"] and k["preds_val"] and k["kilitli_csv"]):
                    hata.append(f"eksik dosya (metrics={k['metrics_var']}, preds_val={k['preds_val']}, kilitli_csv={k['kilitli_csv']})")
                if k["asama"] != 3:
                    hata.append(f"aşama {k['asama']} ≠ 3")
                if _komut_out_haric(k["komut"]) != _komut_out_haric(q.get("komut")):
                    hata.append("komut (--out hariç) kuyruk satırından farklı")
                if hata:
                    sorun.append(f"{var} s{s} {k['run_id']}: " + "; ".join(hata)); continue
                k["m"] = metrics_oku(k["dir"])
                M[v][kol][s] = k
            satir.append(dict(veri=v, kol=kol, varyant=var, n=len(M[v][kol]),
                              donanim=sorted({k["donanim"] for k in M[v][kol].values()}),
                              kilitli_csv=sum(1 for k in M[v][kol].values() if k["kilitli_csv"]),
                              kilitli_json=sum(1 for k in M[v][kol].values() if k["kilitli_json"])))
        don = sorted({k["donanim"] for kol in KOLLAR for k in M[v][kol].values()})
        if len(don) > 1:
            sorun.append(f"{v}: veri içinde birden çok donanım {don} (eşli karşılaştırma aynı donanımda olmalı)")
    for r in satir:
        if r["n"] != len(SEEDLER):
            sorun.append(f"(0) {r['varyant']}: n = {r['n']} ≠ {len(SEEDLER)} (YETERSİZ SEED adayı; k-kuralı --disla yetersiz_seed)")
    return M, satir, sorun, sorted(set(notlar))


# ───────────────────────── (0b) / (0c) — test içermez ─────────────────────────
def denetim_0b_0c(M, veriler):
    """(0b) tek değişken: komut (--out, --secim hariç) ve eğitim alanları baseline ile aynı; secim alanı; havuz_idx =
    CPU yeniden üretimi (secim_denetimi_h26.json v3); 8/sınıf. (0c) ortalama ikili Jaccard ≤ 0.25. Uyarı = İNCELE."""
    inc, ozet = [], {}
    den = jyukle(SECIM_DENETIM).get("v3", {}) if SECIM_DENETIM.exists() else {}
    for v in veriler:
        o = dict(komut_ayni=0, alan_ayni=0, cpu_birebir=0, cpu_n=0, n8=0, n=0, jaccard={})
        for s in SEEDLER:
            kb, kk = M[v]["baseline"].get(s), M[v]["kmeans"].get(s)
            if kb and kk:
                o["n"] += 1
                if _komut_norm(kb["komut"]) == _komut_norm(kk["komut"]):
                    o["komut_ayni"] += 1
                else:
                    inc.append(f"(0b) {v} s{s}: kmeans komutu baseline'dan --secim dışında farklı")
                fark = [f for f in EGITIM_ALAN if kb["m"].get(f) != kk["m"].get(f)]
                if kb["m"].get("secim") != "rastgele" or kk["m"].get("secim") != "kmeans":
                    fark.append(f"secim ({kb['m'].get('secim')}/{kk['m'].get('secim')})")
                if fark:
                    inc.append(f"(0b) {v} s{s}: eğitim alanı farkı {fark}")
                else:
                    o["alan_ayni"] += 1
            for kol, ref_kol in (("baseline", "rastgele"), ("kmeans", "kmeans")):
                k = M[v][kol].get(s)
                if not k:
                    continue
                sj = jyukle(k["dir"] / "secim.json")
                hidx = [int(i) for i in sj["havuz_idx"]]
                if len(hidx) == 16 and len(set(hidx)) == 16 and sorted(sj["sinif_basina"].values()) == [8, 8]:
                    o["n8"] += 1
                else:
                    inc.append(f"(0b) {k['run_id']}: seçim 8/sınıf tekrarsız değil")
                cpu = (den.get(v, {}).get(ref_kol) or {}).get(f"s{s}")
                if cpu is not None:
                    o["cpu_n"] += 1
                    if [int(i) for i in cpu] == hidx:
                        o["cpu_birebir"] += 1
                    else:
                        inc.append(f"(0b) {k['run_id']}: havuz_idx ≠ CPU yeniden üretimi ({SECIM_DENETIM.name})")
        for kol in KOLLAR:
            ks = [set(int(i) for i in jyukle(M[v][kol][s]["dir"] / "secim.json")["havuz_idx"]) for s in sorted(M[v][kol])]
            js = [len(a & b) / len(a | b) for i, a in enumerate(ks) for b in ks[i + 1:] if (a | b)]
            o["jaccard"][kol] = float(sum(js) / len(js)) if js else None
        jk = o["jaccard"].get("kmeans")
        o["jaccard_gecti"] = jk is not None and jk <= JACCARD_ESIK
        if jk is not None and jk > JACCARD_ESIK:
            inc.append(f"(0c) {v}: kmeans ort. ikili Jaccard {jk:.3f} > {JACCARD_ESIK} → std iddiası geçersiz (karar engellenmez)")
        if o["cpu_n"] < 2 * o["n"]:
            inc.append(f"(0b) {v}: CPU yeniden üretim kaydı eksik ({o['cpu_n']}/{2 * o['n']}; {SECIM_DENETIM.name})")
        ozet[v] = o
    return ozet, inc


def asama_v():
    """Aşama V replikasyon (val) — sonuclar/replikasyon-h26-<v>.md başlığı (replikasyon_kapisi.py)."""
    out = {}
    for v, p in REPLIKASYON_V_MD.items():
        if not p.exists():
            out[v] = "YOK"; continue
        bas = p.read_text(encoding="utf-8").splitlines()[0]
        out[v] = next((x for x in ("YEŞİL", "SARI", "KIRMIZI") if x in bas), "?")
    return out


# ───────────────────────── ölçüm (val ve test aynı fonksiyon) ─────────────────────────
def ece(proba, y, nb=ECE_NB):
    import numpy as np
    conf = proba.max(axis=1); dogru = (proba.argmax(axis=1) == y).astype(float)
    kenar = np.linspace(0, 1, nb + 1); e = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return float(e)


def olc(p: Path):
    """preds_*.csv (idx,label,pred,proba_*) → oranlar (0–1). MCC: sklearn.metrics.matthews_corrcoef (kart)."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, matthews_corrcoef
    df = pd.read_csv(p)
    if not {"idx", "label", "pred"} <= set(df.columns):
        raise SystemExit(f"HATA: {p} başlığı beklenmedik: {list(df.columns)[:5]}")
    y, pr = df["label"].to_numpy(), df["pred"].to_numpy()
    pc = sorted([c for c in df.columns if c.startswith("proba_")], key=lambda c: int(c.split("_")[1]))
    return dict(acc=float((pr == y).mean()), f1=float(f1_score(y, pr, average="macro")), mcc=float(matthews_corrcoef(y, pr)),
                ece=ece(df[pc].to_numpy(dtype=float), y) if pc else float("nan"),
                pred1=float((pr == 1).mean()), true1=float((y == 1).mean()),
                rec0=float((pr[y == 0] == 0).mean()) if (y == 0).any() else float("nan"),
                rec1=float((pr[y == 1] == 1).mean()) if (y == 1).any() else float("nan"),
                prec1=float((y[pr == 1] == 1).mean()) if (pr == 1).any() else float("nan"),
                n=int(len(df)), etiket_hash=hashlib.sha256(y.astype("int64").tobytes()).hexdigest())


def pts(O, v, kol, metrik=None):
    import numpy as np
    return np.array([100.0 * O[v][kol][i][metrik or METRIK[v]] for i in range(len(SEEDLER))])


# ───────────────────────── analiz (gerçek, val ve sahte veride AYNI yol) ─────────────────────────
def wil_kart(d):
    """Kart çağrısı birebir: wilcoxon(d, two-sided, zero_method="wilcox", correction=False, method="auto")."""
    import numpy as np
    from scipy import stats
    d = np.asarray(d, dtype=float)
    if not np.any(np.abs(d) > 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", correction=False, method="auto").pvalue)


def toplu(parcalar):
    import numpy as np
    d = np.concatenate([(a - r) / s for a, r, s in parcalar if s and s > 0])
    return dict(n=int(len(d)), p=wil_kart(d), HL=hl(d), d_ort=float(d.mean()), kazanc=f"{int((d > 0).sum())}/{len(d)}")


def veri_ist(a, r, v):
    import numpy as np
    from scipy import stats
    d = a - r
    sr = float(r.std(ddof=1))
    tp = float(stats.ttest_rel(a, r).pvalue) if np.any(np.abs(d) > 0) else 1.0
    s_ = np.sort(a)
    return dict(n=int(len(d)), ort=float(a.mean()), std=float(a.std(ddof=1)), min=float(a.min()), en_kotu3=float(s_[:3].mean()),
                ref_ort=float(r.mean()), ref_std=sr, ref_min=float(r.min()), ref_en_kotu3=float(np.sort(r)[:3].mean()),
                D=float(d.mean()), ci=boot_ci(d), t_p=tp, w_p_duyarlilik=wil_kart(d), kazanc=f"{int((d > 0).sum())}/{len(d)}",
                sigma_v=sr, d_glass=float(d.mean() / sr) if sr > 0 else None,
                std_oran=float(a.std(ddof=1) / sr) if sr > 0 else None,
                felaket=dict(kmeans=int((a < np.median(r) - 2 * sr).sum()), baseline=int((r < np.median(r) - 2 * sr).sum())),
                fark_sd=float(d.std(ddof=1)), marj=MARJ[v])


def karar_ver(top, tost_ic, n_pos, n_anl_pos, k, dbar):
    if k < K_MIN:
        return f"BETİMSEL (k = {k} < {K_MIN}: doğrulayıcı statü yok)"
    if top["p"] < ALFA and top["HL"] > 0:
        if dbar >= D_MARJ and n_pos >= math.ceil(2 * k / 3 - 1e-12) and n_anl_pos >= math.ceil(k / 2 - 1e-12):
            return "GENELLENİR"
        return "KISMEN GENELLENİR"
    if top["p"] < ALFA and top["HL"] < 0:
        return "TERS"
    if top["p"] < ALFA:
        return "KARAR YOK (P_top < 0.05, HL = 0)"
    return "DENK" if tost_ic else "BELİRSİZ"


def aile7(P, veriler, jaccard_ok=None):
    """P[v] = (a, r) puan dizileri (s0–19). Veri başına eşli t + Holm-k; toplu Glass-Δ Wilcoxon; TOST; Aile 7b."""
    import numpy as np
    from scipy import stats
    k = len(veriler)
    V = {v: veri_ist(*P[v], v) for v in veriler}
    hp, imp = holm({v: V[v]["t_p"] for v in veriler}) if veriler else ({}, "-")
    for v in veriler:
        e = V[v]; e["t_p_holm"] = float(hp[v])
        e["anlamli_pozitif"] = bool(hp[v] < ALFA and e["D"] >= MARJ[v])
        e["anlamli_negatif"] = bool(hp[v] < ALFA and e["D"] <= -MARJ[v])
    sifir = [v for v in veriler if not V[v]["sigma_v"] > 0]
    vv = [v for v in veriler if v not in sifir]
    top = toplu([(P[v][0], P[v][1], V[v]["sigma_v"]) for v in vv]) if vv else dict(n=0, p=1.0, HL=0.0, d_ort=0.0, kazanc="0/0")
    ds = np.mean([(P[v][0] - P[v][1]) / V[v]["sigma_v"] for v in vv], axis=0) if vv else np.zeros(len(SEEDLER))
    ga = tost_ga(ds, 0.90)
    tost_ic = bool(ga[0] > -TOST_MARJ and ga[1] < TOST_MARJ)
    n_pos = sum(V[v]["D"] > 0 for v in veriler)
    n_ap = sum(V[v]["anlamli_pozitif"] for v in veriler)
    dbar = top["d_ort"]
    kr = karar_ver(top, tost_ic, n_pos, n_ap, k, dbar)
    # Aile 7b: Brown–Forsythe, Holm-k
    lp = {v: float(stats.levene(P[v][0], P[v][1], center="median").pvalue) for v in veriler}
    lh, _ = holm(lp) if veriler else ({}, "-")
    b7 = {v: dict(p=lp[v], p_holm=float(lh[v]), std_oran=V[v]["std_oran"],
                  jaccard_gecti=None if jaccard_ok is None else jaccard_ok.get(v),
                  azaltir=bool(lh[v] < ALFA and (V[v]["std_oran"] or 9) < 1 and (jaccard_ok is None or jaccard_ok.get(v))))
          for v in veriler}
    return dict(veriler=veriler, k=k, veri=V, holm_yontem=imp, toplu=top, sigma_sifir=sifir,
                tost=dict(ds=[float(x) for x in ds], ga90=ga, marj=TOST_MARJ, ic=tost_ic),
                n_pozitif=int(n_pos), n_anlamli_pozitif=int(n_ap),
                n_anlamli_negatif=int(sum(V[v]["anlamli_negatif"] for v in veriler)),
                esik_sayim=dict(pozitif=math.ceil(2 * k / 3 - 1e-12), anlamli=math.ceil(k / 2 - 1e-12)),
                dbar=dbar, karar=kr, aile7b=b7)


def esikler(B, ozet_kol):
    inc = []
    for v, e in B["veri"].items():
        if v in SIGMA_LIT and e["D"] / SIGMA_LIT[v] > GORECELI_ESIK:
            inc.append(f"İNCELE (a): {v} Δ {e['D']:+.2f} / σ_lit {SIGMA_LIT[v]} = {e['D'] / SIGMA_LIT[v]:+.2f} > +{GORECELI_ESIK}")
        for kol in KOLLAR:
            m = ozet_kol[v][kol]["ort"]
            if v in TAVAN_B and m > TAVAN_B[v]:
                inc.append(f"İNCELE (b): {v} {kol} ort {m:.2f} > {TAVAN_B[v]} (SetFit N=64)")
            if v in KIRMIZI and m > KIRMIZI[v]:
                inc.append(f"KIRMIZI → DUR (c): {v} {kol} ort {m:.2f} > {KIRMIZI[v]} (tam veri FT)")
        if e["std_oran"] is not None and e["std_oran"] < STD_ORAN_INCELE:
            inc.append(f"İNCELE (d, engelleyici değil): {v} std oranı {e['std_oran']:.2f} < {STD_ORAN_INCELE}")
        if v in ALT_SINIR and e["ort"] < e["ref_ort"] - ALT_SINIR[v]:
            inc.append(f"TEŞHİS (alt sınır): {v} kmeans ort {e['ort']:.2f} < baseline {e['ref_ort']:.2f} − {ALT_SINIR[v]}")
    return inc


def analiz(O, imdb_kip, jaccard_ok=None, sahte=False):
    """O[v][kol] = [olc(...)] (s0–19 sırası; oranlar). imdb_kip ∈ {aile, betimsel, yok}. Döndürür R."""
    import numpy as np
    aile = VERILER_AILE + ([VERI_EK] if imdb_kip == "aile" else [])
    betimsel = [VERI_EK] if imdb_kip == "betimsel" and VERI_EK in O else []
    R = dict(sahte=sahte, imdb_kip=imdb_kip, aile_veriler=aile, betimsel_veriler=betimsel, alfa=ALFA, marj=MARJ,
             metrik=METRIK, kol_ozet={}, uyarilar=[])
    for v in aile + betimsel:
        R["kol_ozet"][v] = {}
        for kol in KOLLAR:
            L = O[v][kol]
            f = lambda a: float(np.mean([x[a] for x in L]))
            R["kol_ozet"][v][kol] = dict(ort=float(pts(O, v, kol).mean()), std=float(pts(O, v, kol).std(ddof=1)),
                                         min=float(pts(O, v, kol).min()), acc=f("acc"), f1=f("f1"), mcc=f("mcc"), ece=f("ece"),
                                         pred1=f("pred1"), true1=f("true1"), rec0=f("rec0"), rec1=f("rec1"),
                                         prec1=float(np.nanmean([x["prec1"] for x in L])),
                                         seed={f"s{s}": float(100 * L[i][METRIK[v]]) for i, s in enumerate(SEEDLER)})
    P = {v: (pts(O, v, "kmeans"), pts(O, v, "baseline")) for v in aile}
    B = aile7(P, aile, jaccard_ok)
    # duyarlılık (karar vermez)
    S1 = toplu([(a, r, (a - r).std(ddof=1)) for a, r in P.values()])
    S2 = toplu([(a, r, 1.0) for a, r in P.values()])
    S3 = perm_s3([(a, r, r.std(ddof=1)) for a, r in P.values()])
    P4 = {v: ((pts(O, v, "kmeans", METRIK_S4[v]), pts(O, v, "baseline", METRIK_S4[v])) if v in METRIK_S4 else P[v]) for v in aile}
    S4 = aile7(P4, aile, jaccard_ok)
    S5 = toplu([(a, r, SIGMA_LIT.get(v) or r.std(ddof=1)) for v, (a, r) in P.items()])
    B["duyarlilik"] = dict(S1_sigma_esli_fark=S1, S2_ham_puan=S2, S3_perm=S3,
                           S4_amzcf_dogruluk=dict(toplu=S4["toplu"], karar=S4["karar"], tost=S4["tost"]["ga90"]),
                           S5_sigma_literatur=dict(S5, not_="imdb: σ_lit yok → örneklem σ"))
    ayr = []
    for ad, t in (("S1", S1), ("S2", S2), ("S5", S5)):
        if (t["p"] < ALFA) != (B["toplu"]["p"] < ALFA) or (np.sign(t["HL"]) != np.sign(B["toplu"]["HL"]) and t["p"] < ALFA):
            ayr.append(ad)
    if (S3["p"] < ALFA) != (B["toplu"]["p"] < ALFA):
        ayr.append("S3")
    if S4["karar"] != B["karar"]:
        ayr.append("S4")
    B["olcege_duyarli"] = ayr
    R["birincil"] = B
    R["esikler"] = esikler(B, R["kol_ozet"])
    if any(x.startswith("KIRMIZI") for x in R["esikler"]):
        B["karar"] += " [KIRMIZI → DUR: sızıntı teşhisi bitene dek karar askıda]"
    elif any(x.startswith("İNCELE (a)") or x.startswith("İNCELE (b)") for x in R["esikler"]):
        B["karar"] += " [İNCELE: kart sırasıyla teşhis (sızıntı → boru hattı → Jaccard); eşik gevşetilmez]"
    # imdb betimsel (aileye girmez): aynı veri başına hesap, Holm'suz
    R["betimsel"] = {v: veri_ist(pts(O, v, "kmeans"), pts(O, v, "baseline"), v) for v in betimsel}
    return R


def moderator(R):
    """[KEŞİF] 6 v2 + 4 v1 + H26 (aile + betimsel) Glass d ↔ log C Spearman. Doğrulayıcı iddia kurulmaz."""
    from scipy import stats
    import numpy as np
    if sha256(A1_JSON) != A1_JSON_SHA256 or sha256(V1_JSON) != V1_JSON_SHA256:
        return dict(hata="a1/v1 sonuç dosyası sha256 sabitle uyuşmuyor; moderatör hesaplanmadı")
    A = jyukle(A1_JSON)["H19"]["veri"]
    C2 = {v: int(x["havuz_sinif_sayisi"]) for v, x in jyukle(MANIFEST_V2)["veri"].items()}
    K = jyukle(V1_JSON)["kol_ozet"]
    nok = [("v2", v, A[v]["D_puan"] / 100 / A[v]["sigma_v"], C2[v]) for v in A]
    nok += [("v1", v, (K["kmeans"][v]["ort"] - K["R20"][v]["ort"]) / K["R20"][v]["std"], V1_C[v]) for v in V1_C]
    for v, e in list(R["birincil"]["veri"].items()) + list(R["betimsel"].items()):
        if e["d_glass"] is not None:
            nok.append(("H26", v, e["d_glass"], 2))
    rho = stats.spearmanr([x[2] for x in nok], np.log([x[3] for x in nok]))
    dort = {v: dict(d=float((K["kmeans"][v]["ort"] - K["R20"][v]["ort"]) / K["R20"][v]["std"]),
                    D=float(100 * (K["kmeans"][v]["ort"] - K["R20"][v]["ort"])), etiket="v1 K5, açılış görmüş [TSB]")
            for v in ("sst2", "cr")}
    for v, e in list(R["birincil"]["veri"].items()) + list(R["betimsel"].items()):
        dort[v] = dict(d=e["d_glass"], D=e["D"], ci=e["ci"], etiket="H26 açılış-5" + (" (betimsel)" if v in R["betimsel"] else ""))
    return dict(noktalar=[dict(kaynak=a, veri=b, d=float(c), C=d) for a, b, c, d in nok], rho=float(rho[0]), p=float(rho[1]),
                n=len(nok), not_="[KEŞİF] Glass d (ort. farkı / baseline std) ↔ log C; doğrulayıcı iddia yok", dort_ikili=dort)


def rapor_md(R, baslik_ek="", test=True):
    p = lambda x: f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"
    B = R["birincil"]; T = B["toplu"]
    k = B["k"]
    L = [f"# Test sonuçları v2 — açılış-5 (H26 ikili veri doğrulayıcısı; Aile 7){baslik_ek}" if test else
         f"# H26 VAL tahlili (Aile 7 hesabı val üzerinde; karar TEST'te verilir){baslik_ek}", "",
         f"*{R.get('zaman', '-')} · {R.get('kaynak', 'scripts/v2_test_ac_h26.py ac')} · onay: {R.get('onay', '-')} · betik sha256 "
         f"{str(R.get('betik_sha256', '-'))[:16]}… · imdb kipi: {R['imdb_kip']} · Aile 7 = {', '.join(B['veriler'])} (k = {k}); "
         f"Holm-{k}; sayım ⌈2k/3⌉ = {B['esik_sayim']['pozitif']}, ⌈k/2⌉ = {B['esik_sayim']['anlamli']} · puan = 100 × metrik "
         f"({', '.join(f'{v}: {METRIK[v]}' for v in B['veriler'])}).*", ""]
    if R.get("uyarilar"):
        L += ["**Uyarılar:**", *[f"- {u}" for u in R["uyarilar"]], ""]
    if R["esikler"]:
        L += ["**Eşik bayrakları (kural 1):**", *[f"- {u}" for u in R["esikler"]], ""]
    L += [f"## Karar: **{B['karar']}**", "",
          f"P_top = {p(T['p'])} (n = {T['n']}), HL = {T['HL']:+.3f}, d̄ = {T['d_ort']:+.3f}; TOST d̄_s %90 GA "
          f"[{B['tost']['ga90'][0]:+.3f}, {B['tost']['ga90'][1]:+.3f}] ⊂ (±{TOST_MARJ})? {B['tost']['ic']}; "
          f"#{{Δ > 0}} = {B['n_pozitif']}/{k}; #anlamlı-pozitif {B['n_anlamli_pozitif']}, #anlamlı-negatif {B['n_anlamli_negatif']}.",
          "", "| Veri | kmeans | baseline | Δ puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, e in B["veri"].items():
        an = "POZİTİF" if e["anlamli_pozitif"] else ("NEGATİF" if e["anlamli_negatif"] else "hayır")
        L.append(f"| {v} ({METRIK[v]}) | {e['ort']:.2f} | {e['ref_ort']:.2f} | {e['D']:+.2f} [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}] | "
                 f"{p(e['t_p'])} | {p(e['t_p_holm'])} | {an} | {e['kazanc']} | {e['sigma_v']:.2f} | "
                 f"{'-' if e['d_glass'] is None else format(e['d_glass'], '+.3f')} | {'-' if e['std_oran'] is None else format(e['std_oran'], '.2f')} | "
                 f"{p(B['aile7b'][v]['p_holm'])} |")
    for v, e in R["betimsel"].items():
        L.append(f"| {v} ({METRIK[v]}; BETİMSEL, aile dışı) | {e['ort']:.2f} | {e['ref_ort']:.2f} | {e['D']:+.2f} [{e['ci'][0]:+.2f}, "
                 f"{e['ci'][1]:+.2f}] | {p(e['t_p'])} | - | - | {e['kazanc']} | {e['sigma_v']:.2f} | "
                 f"{'-' if e['d_glass'] is None else format(e['d_glass'], '+.3f')} | {'-' if e['std_oran'] is None else format(e['std_oran'], '.2f')} | - |")
    d = B["duyarlilik"]
    L += ["", "Duyarlılık (karar vermez): " + "; ".join([
        f"S1 σ = eşli fark std → p {p(d['S1_sigma_esli_fark']['p'])}, HL {d['S1_sigma_esli_fark']['HL']:+.3f}",
        f"S2 ham puan → p {p(d['S2_ham_puan']['p'])}, HL {d['S2_ham_puan']['HL']:+.3f} (iki metrik karışık; bilgi)",
        f"S3 permütasyon p {p(d['S3_perm']['p'])} (T {d['S3_perm']['T_obs']:+.3f})",
        f"S4 amzcf doğruluk → {d['S4_amzcf_dogruluk']['karar']} (p {p(d['S4_amzcf_dogruluk']['toplu']['p'])})",
        f"S5 σ_lit → p {p(d['S5_sigma_literatur']['p'])}, HL {d['S5_sigma_literatur']['HL']:+.3f}"]) + "."
          + (f" **Ölçeğe duyarlı:** {', '.join(B['olcege_duyarli'])}." if B["olcege_duyarli"] else ""),
          "", "Aile 7b (Brown–Forsythe, Holm-k; 'kmeans varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1 VE (0c)): "
          + "; ".join(f"{v}: {'AZALTIR' if x['azaltir'] else 'gösterilemedi'} (Holm p {p(x['p_holm'])})" for v, x in B["aile7b"].items()) + "."]
    if R.get("val"):
        Vb = R["val"]["birincil"]
        L += ["", f"Val ↔ test (aynı hesap, val): P_top {p(Vb['toplu']['p'])}, HL {Vb['toplu']['HL']:+.3f}, d̄ {Vb['toplu']['d_ort']:+.3f} → "
              f"eşdeğer etiket {Vb['karar']} (betimsel); veri başına val Δ: "
              + ", ".join(f"{v} {e['D']:+.2f}" for v, e in Vb["veri"].items()) + "."]
    if R.get("replikasyon_T"):
        L += ["", "Aşama T (test çıpası, tolerans 1×; aileyi değiştirmez): " + "; ".join(
            f"{v} baseline {x['deger']:.2f} ∈ [{x['alt']}, {x['ust']}]? {'EVET' if x['icinde'] else 'HAYIR → rakip test çıpası dışında'}"
            for v, x in R["replikasyon_T"].items())]
    L += ["", "## İkincil (betimsel)", "", "| Veri | kol | birincil ort ± std | acc | makro-F1 | MCC | ECE | tahmin pay(1) / gerçek | "
          "duyarlılık 0 / 1 | kesinlik 1 | min | en kötü 3 | felaket |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in list(B["veri"]) + list(R["betimsel"]):
        e = B["veri"].get(v) or R["betimsel"][v]
        for kol in KOLLAR:
            o = R["kol_ozet"][v][kol]
            L.append(f"| {v} | {kol} | {o['ort']:.2f} ± {o['std']:.2f} | {o['acc']:.4f} | {o['f1']:.4f} | {o['mcc']:.4f} | {o['ece']:.4f} | "
                     f"{o['pred1']:.3f} / {o['true1']:.3f} | {o['rec0']:.3f} / {o['rec1']:.3f} | {o['prec1']:.3f} | {o['min']:.2f} | "
                     f"{(e['en_kotu3'] if kol == 'kmeans' else e['ref_en_kotu3']):.2f} | {e['felaket'][kol]} |")
    if R.get("meta"):
        L += ["", "Seçim/süre (val-dışı; test değil): " + "; ".join(
            f"{v}: Jaccard km {m.get('jaccard', {}).get('kmeans')}, bs {m.get('jaccard', {}).get('baseline')}" for v, m in R["meta"].items())]
    if R.get("moderator") and "rho" in R["moderator"]:
        M_ = R["moderator"]
        L += ["", f"Moderatör [KEŞİF]: Glass d ↔ log C Spearman ρ = {M_['rho']:+.3f} (p {p(M_['p'])}, n = {M_['n']}).",
              "", "Dört ikili veri tablosu [TSB, betimsel]: " + "; ".join(
                  f"{v} d {('-' if x['d'] is None else format(x['d'], '+.2f'))}, Δ {x['D']:+.2f} ({x['etiket']})" for v, x in M_["dort_ikili"].items())]
    return "\n".join(L) + "\n"


# ───────────────────────── sahte veri (kuru ve tahlil --sahte) ─────────────────────────
SAHTE_SENARYO = {   # (kayma σ_v biriminde [aile sırası: enron, amzcf, imdb], gürültü sd σ_v biriminde, beklenen karar öneki)
    "GENELLENİR": ((+0.8, +0.8, +0.8), 0.3, "GENELLENİR"),
    "KISMEN": ((+1.0, -0.1, -0.1), 0.3, "KISMEN GENELLENİR"),
    "DENK": ((0.0, 0.0, 0.0), 0.3, "DENK"),
    "BELİRSİZ": ((0.0, 0.0, 0.0), 4.0, "BELİRSİZ"),
    "TERS": ((-0.8, -0.8, -0.8), 0.3, "TERS"),
    "İNCELE": (("lit1.6", +0.8, +0.8), 0.3, "İNCELE"),
}


def sahte_O(Oval, senaryo, imdb_kip, rng):
    """Baseline = val ölçümleri; kmeans birincil = baseline + kayma·σ_v + sd·σ_v·z (z simetrik: [z, −z]). Diğer alanlar
    baseline'dan kopya (S4 doğruluğu aynı kaymayla)."""
    import numpy as np
    import copy
    kay, sd, _ = SAHTE_SENARYO[senaryo]
    aile = VERILER_AILE + ([VERI_EK] if imdb_kip == "aile" else [])
    O = {}
    for i, v in enumerate([x for x in VERILER_AILE + [VERI_EK] if x in Oval]):
        bs = Oval[v]["baseline"]
        O[v] = {"baseline": bs, "kmeans": copy.deepcopy(bs)}
        z = rng.normal(0, 1, len(SEEDLER) // 2); z = np.concatenate([z, -z])
        ki = kay[aile.index(v)] if v in aile else 0.0
        for met in {METRIK[v], METRIK_S4.get(v, METRIK[v])}:
            r = np.array([x[met] for x in bs]); sg = r.std(ddof=1)
            sh = (1.6 * SIGMA_LIT[v] / 100 / sg) if ki == "lit1.6" else ki
            a = r + sh * sg + sd * sg * z
            for j, x in enumerate(O[v]["kmeans"]):
                x[met] = float(a[j])
    return O


def kuru_sahte(Oval, jaccard_ok, md_yol=None):
    import numpy as np
    ok_hepsi = True
    for kip in ("betimsel", "aile"):
        if kip == "aile" and VERI_EK not in Oval:
            continue
        rng = np.random.default_rng(SAHTE_RNG)
        for ad, (_, _, bek) in SAHTE_SENARYO.items():
            O = sahte_O(Oval, ad, kip, rng)
            R = analiz(O, kip, jaccard_ok, sahte=True)
            R["moderator"] = moderator(R)
            md = rapor_md(R, " [SAHTE — KURU SINAMA]")
            json.dumps(R, ensure_ascii=False, default=float)
            kr = R["birincil"]["karar"]
            ok = (("İNCELE" in kr and any(x.startswith("İNCELE (a)") for x in R["esikler"])) if bek == "İNCELE" else kr == bek)
            ok_hepsi &= bool(ok)
            T = R["birincil"]["toplu"]
            print(f"SAHTE[{kip}:{ad}]: karar {kr} (beklenen {bek}) {'OK' if ok else 'HATA'} · P {T['p']:.2e} HL {T['HL']:+.3f} "
                  f"d̄ {T['d_ort']:+.3f} n {T['n']} · TOST {np.round(R['birincil']['tost']['ga90'], 3).tolist()} · "
                  f"#Δ>0 {R['birincil']['n_pozitif']}/{R['birincil']['k']} anl+ {R['birincil']['n_anlamli_pozitif']} · "
                  f"bayrak {len(R['esikler'])} · ρ_mod {R['moderator'].get('rho', float('nan')):+.2f} · md {len(md)} kr")
            if md_yol and ad == "GENELLENİR" and kip == "betimsel":
                Path(md_yol).write_text(md, encoding="utf-8")
                print(f"  sahte rapor: {md_yol}")
    return ok_hepsi


def val_olc(M, veriler):
    """VAL ölçümü (preds_val.csv) + metrics val_* çapraz denetimi."""
    O, uy = {}, []
    for v in veriler:
        O[v] = {}
        for kol in KOLLAR:
            if len(M[v][kol]) != len(SEEDLER):
                continue
            L = []
            for s in SEEDLER:
                k = M[v][kol][s]
                o = olc(k["dir"] / "preds_val.csv")
                for a, b in (("acc", "val_accuracy"), ("f1", "val_macro_f1"), ("mcc", "val_mcc")):
                    x = k["m"].get(b)
                    if x is None or abs(float(x) - o[a]) > 1e-9:
                        uy.append(f"{k['run_id']}: preds_val {a} {o[a]:.6f} ≠ metrics {b} {x}")
                L.append(o)
            O[v][kol] = L
    return O, uy


# ───────────────────────── hash-teyit ─────────────────────────
def cmd_hash_teyit(a):
    E = envanter()
    satirlar, ok_hepsi = [], True
    for var, s in TEYIT_BEKLENEN:
        kol = var.split("_")[0]
        ts = [k for k in E.get((var + "-test", s), []) if k["kuyruk"] == TEYIT_KUYRUK]
        asl = [k for k in E.get((var, s), []) if k["kuyruk"] == KUYRUK[kol] and k["rc"] == 0 and k["asama"] == 3]
        r = dict(varyant=var + "-test", seed=s)
        if len(ts) != 1 or len(asl) != 1:
            r.update(durum="HATA", neden=f"teyit koşumu {len(ts)} adet (kuyruk {TEYIT_KUYRUK}); asıl rc=0 {len(asl)} adet (kuyruk {KUYRUK[kol]})")
            satirlar.append(r); ok_hepsi = False; continue
        t, asil = ts[0], asl[0]
        tm = metrics_oku(t["dir"]) if t["metrics_var"] else {}
        am = metrics_oku(asil["dir"])
        K = dict(rc0=t["rc"] == 0, donanim_ayni=t["donanim"] == asil["donanim"],
                 komut_ayni_out_haric=_komut_out_haric(t["komut"]) == _komut_out_haric(asil["komut"]))
        for b in ("val_accuracy", "val_macro_f1", "val_mcc"):
            K[f"{b}_bitbit"] = tm.get(b) is not None and tm.get(b) == am.get(b)
        K["preds_val_sha256"] = (t["dir"] / "preds_val.csv").exists() and sha256(t["dir"] / "preds_val.csv") == sha256(asil["dir"] / "preds_val.csv")
        try:
            K["secim_havuz_idx"] = jyukle(t["dir"] / "secim.json")["havuz_idx"] == jyukle(asil["dir"] / "secim.json")["havuz_idx"]
        except Exception:
            K["secim_havuz_idx"] = False
        if a.kuru:
            K["preds_test_sha256"] = (f"KURU: hash alınmadı (yalnız varlık: teyit={(t['dir'] / KILITLI_CSV).exists()}, "
                                      f"asıl={(asil['dir'] / KILITLI_CSV).exists()})")
            ok = all(x is True for kk, x in K.items() if kk != "preds_test_sha256")
        else:
            pt, pa = t["dir"] / KILITLI_CSV, asil["dir"] / KILITLI_CSV
            if pt.exists() and pa.exists():
                ht, ha = sha256(pt), sha256(pa)
                K["preds_test_sha256"] = ht == ha; r.update(sha_teyit=ht, sha_asil=ha)
            else:
                K["preds_test_sha256"] = False
            ok = all(x is True for x in K.values())
        r.update(teyit_run=t["run_id"], asil_run=asil["run_id"], kontroller=K, durum="AYNI" if ok else "FARKLI")
        ok_hepsi &= ok
        satirlar.append(r)
    sonuc = dict(zaman=datetime.now().isoformat(timespec="seconds"), kuru=bool(a.kuru), gecti=bool(ok_hepsi),
                 beklenen=[f"{v}-test_s{s}" for v, s in TEYIT_BEKLENEN], satirlar=satirlar,
                 not_="Test DEĞERİ hesaplanmadı; preds_test_kilitli.csv yalnız bayt SHA-256 ile karşılaştırıldı.",
                 betik_sha256=sha256(Path(__file__)))
    print(f"hash-teyit (açılış-5): {'GEÇTİ' if ok_hepsi else 'GEÇMEDİ'} — {len(satirlar)} teyit koşumu"
          + (" [KURU: test hash'i alınmadı, dosya yazılmadı]" if a.kuru else ""))
    for r in satirlar:
        print(f"  {r['varyant']} s{r['seed']}: {r['durum']} {r.get('neden', '')} "
              + " ".join(f"{k}={v}" for k, v in (r.get("kontroller") or {}).items()))
    if not a.kuru:
        atomik_yaz(TEYIT_JSON, json.dumps(sonuc, ensure_ascii=False, indent=2, default=str))
        md = ["# v2 açılış-5 (H26) A+ determinizm teyidi (hash)", "", f"*{sonuc['zaman']} · v2_test_ac_h26.py hash-teyit · {sonuc['not_']}*",
              "", f"**Sonuç: {'GEÇTİ' if ok_hepsi else 'GEÇMEDİ'}**", "", "| Teyit | Asıl | kontroller | Durum |", "|---|---|---|---|"]
        for r in satirlar:
            md.append(f"| {r.get('teyit_run', '?')} | {r.get('asil_run', '?')} | "
                      + ", ".join(f"{k}={v}" for k, v in (r.get('kontroller') or {}).items()) + f" | {r['durum']} |")
        atomik_yaz(TEYIT_JSON.with_suffix(".md"), "\n".join(md) + "\n")
        print(f"yazıldı: {TEYIT_JSON} (+ .md)")
    return 0 if ok_hepsi else 2


# ───────────────────────── ön koşullar (kuru ve ac ortak; test dosyası açılmaz) ─────────────────────────
def on_kosullar(veriler):
    sorun = []
    hk_ = sha256(KART)
    if hk_ != KART_SHA256:
        sorun.append(f"kart H26.md sha256 {hk_[:16]}… ≠ sabit {KART_SHA256[:16]}… (kart değişmiş)")
    hm = sha256(MANIFEST_V3)
    if hm != MANIFEST_V3_SHA256:
        sorun.append(f"data_manifest_v3.json sha256 {hm[:16]}… ≠ sabit {MANIFEST_V3_SHA256[:16]}…")
    E = envanter()
    M, satir, s_es, notlar = esleme(E, veriler)
    sorun += s_es
    tam = [v for v in veriler if all(len(M[v][kol]) == len(SEEDLER) for kol in KOLLAR)]
    oz, inc = denetim_0b_0c(M, tam)
    return dict(E=E, M=M, satir=satir, notlar=notlar, ozet0=oz, inc0=inc, tam=tam, sorun=sorun, asamaV=asama_v())


def cmd_kuru(a, O_):
    print("KURU MOD — hiçbir preds_test_kilitli.csv / test_kilitli.json / test.parquet açılmadı (yalnız varlık).")
    print(f"Kilit a5: {'VAR (ac reddedilir)' if KILIT.exists() else 'yok'} · betik sha256 {sha256(Path(__file__))}")
    print(f"Sha: kart {sha256(KART)[:16]}… ({'=' if sha256(KART) == KART_SHA256 else '≠'}); a1 betik {A1_BETIK_SHA256[:16]}… (=); "
          f"a1 json {'=' if sha256(A1_JSON) == A1_JSON_SHA256 else '≠'}; v1 json {'=' if sha256(V1_JSON) == V1_JSON_SHA256 else '≠'}; "
          f"manifest v3 {'=' if sha256(MANIFEST_V3) == MANIFEST_V3_SHA256 else '≠'}")
    print("veri | kol | n/20 | kilitli csv/json | donanım")
    for r in O_["satir"]:
        print(f"{r['veri']} | {r['kol']} | {r['n']}/20 | {r['kilitli_csv']}/{r['kilitli_json']} | {','.join(r['donanim'])}")
    print(f"Aşama V (val): {O_['asamaV']} · yetim/dışlanan: {len(O_['notlar'])}")
    for v, o in O_["ozet0"].items():
        print(f"(0b/0c) {v}: komut {o['komut_ayni']}/{o['n']}, alan {o['alan_ayni']}/{o['n']}, CPU havuz_idx {o['cpu_birebir']}/{o['cpu_n']}, "
              f"8/sınıf {o['n8']}, Jaccard {o['jaccard']}")
    for x in O_["inc0"]:
        print("  İNCELE:", x)
    print(f"--onay: {'var' if a.onay else 'VERİLMEDİ'} · --imdb: {a.imdb or 'VERİLMEDİ'} · hash-teyit json: "
          + (f"VAR, geçti={jyukle(TEYIT_JSON).get('gecti')}, kuru={jyukle(TEYIT_JSON).get('kuru')}" if TEYIT_JSON.exists() else "YOK"))
    # sahte uçtan uca: baseline val ölçümleri (kmeans yoksa da)
    Mb = {v: {"baseline": O_["M"][v]["baseline"], "kmeans": {}} for v in O_["M"]}
    Ov, uy = val_olc(Mb, [v for v in O_["M"] if len(O_["M"][v]["baseline"]) == len(SEEDLER)])
    Ov = {v: {"baseline": x["baseline"]} for v, x in Ov.items() if "baseline" in x}
    for u in uy[:5]:
        print("  UYARI val çapraz:", u)
    sahte_ok = all(v in Ov for v in VERILER_AILE) and kuru_sahte(Ov, {v: True for v in Ov}, a.kuru_md)
    print("Sorunlar: " + ("yok" if not O_["sorun"] else f"{len(O_['sorun'])}\n  " + "\n  ".join(O_["sorun"][:12])
                          + (f"\n  … (+{len(O_['sorun']) - 12})" if len(O_["sorun"]) > 12 else "")))
    gecti = not O_["sorun"] and sahte_ok
    print(f"Sahte analiz yolu: {'GEÇTİ' if sahte_ok else 'GEÇMEDİ'} · KURU SINAMA: {'GEÇTİ' if gecti else 'GEÇMEDİ'}")
    return 0 if gecti else 3


# ───────────────────────── ac ─────────────────────────
def cmd_ac(a):
    if KILIT.exists():
        print(f"HATA: v2 açılış-5 kilidi ZATEN AÇILDI ({KILIT}). İkinci açılış reddedildi.\n"
              f"Kilit içeriği:\n{KILIT.read_text(encoding='utf-8')}", file=sys.stderr)
        return 4
    disla = {}
    for x in a.disla or []:
        v, _, n = x.partition(":")
        if v not in VERILER_AILE + [VERI_EK] or n not in DISLA_NEDENLER:
            raise SystemExit(f"HATA: --disla {x}: veri ∈ {VERILER_AILE + [VERI_EK]}, neden ∈ {DISLA_NEDENLER}")
        disla[v] = n
    veriler = [v for v in VERILER_AILE + [VERI_EK] if v not in disla]
    O_ = on_kosullar(veriler)
    if a.kuru:
        return cmd_kuru(a, O_)
    if a.imdb not in ("aile", "betimsel"):
        raise SystemExit("HATA: --imdb {aile,betimsel} verilmedi (kullanıcı/şef kararı; varsayılan yok).")
    if not a.onay:
        raise SystemExit("HATA: --onay verilmedi (kullanıcı açılış-5 onayı zorunlu; kilide yazılır).")
    sari = set((a.sari_kabul or "").split(",")) - {""}
    for v, d in O_["asamaV"].items():
        if v in veriler and not (d == "YEŞİL" or (d == "SARI" and v in sari)):
            O_["sorun"].append(f"Aşama V {v}: {d} (YEŞİL ya da --sari-kabul {v} gerekir)")
    if O_["sorun"]:
        raise SystemExit("HATA: ön koşul sorunları, test açılmadı:\n  " + "\n  ".join(O_["sorun"]))
    teyit = jyukle(TEYIT_JSON) if TEYIT_JSON.exists() else None
    if not a.teyitsiz and (not teyit or teyit.get("kuru") or not teyit.get("gecti")):
        raise SystemExit("HATA: v2-a5-hash-teyit yok ya da GEÇMEDİ. Önce `hash-teyit`; ya da kullanıcı kararıyla --teyitsiz.")
    imdb_kip = a.imdb if VERI_EK in veriler else "yok"
    M = O_["M"]
    jok = {v: o["jaccard_gecti"] for v, o in O_["ozet0"].items()}
    Ov, uy_val = val_olc(M, veriler)
    onceki = {p.name: sha256(p) for p in sorted(SONUC.glob(".test_kilidi_acildi*")) if p.is_file()}

    # ── KİLİT (münhasır; test bundan SONRA açılır)
    kilit = dict(zaman=datetime.now().isoformat(timespec="seconds"), durum="AÇILIYOR", onay=a.onay, imdb_kip=imdb_kip,
                 veriler=veriler, disla=disla, sari_kabul=sorted(sari), asamaV=O_["asamaV"], teyitsiz=bool(a.teyitsiz),
                 betik=str(Path(__file__)), betik_sha256=sha256(Path(__file__)), kart_sha256=KART_SHA256,
                 a1_betik_sha256=A1_BETIK_SHA256, manifest_v3_sha256=MANIFEST_V3_SHA256, onceki_kilitler_sha256=onceki,
                 secim_denetimi_h26_sha256=sha256(SECIM_DENETIM) if SECIM_DENETIM.exists() else None,
                 hash_teyit=dict(gecti=teyit.get("gecti"), zaman=teyit.get("zaman")) if teyit else None)
    try:
        fd = os.open(KILIT, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("HATA: kilit eşzamanlı oluşturulmuş; reddedildi.", file=sys.stderr); return 4
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(kilit, ensure_ascii=False, indent=2))

    uyari = list(uy_val)
    Ot, RUN = {}, {}
    for v in veriler:
        Ot[v], RUN[v] = {}, {}
        ref = None
        for kol in KOLLAR:
            L, rs = [], {}
            for s in SEEDLER:
                kk = M[v][kol][s]
                r = olc(kk["dir"] / KILITLI_CSV)
                if ref is None:
                    ref = (r["etiket_hash"], r["n"])
                elif (r["etiket_hash"], r["n"]) != ref:
                    raise SystemExit(f"HATA: {kk['run_id']} test etiket dizisi/n veri içinde farklı ({v}).")
                tj = kk["dir"] / KILITLI_JSON
                if tj.exists():
                    tjv = jyukle(tj).get("test_accuracy")
                    if tjv is None or abs(tjv - r["acc"]) > 1e-12:
                        uyari.append(f"{kk['run_id']}: test_kilitli.json test_accuracy {tjv} ≠ csv {r['acc']}")
                L.append(r); rs[f"s{s}"] = kk["run_id"]
            Ot[v][kol], RUN[v][kol] = L, rs
    R = analiz(Ot, imdb_kip, jok, sahte=False)
    R["val"] = analiz(Ov, imdb_kip, jok, sahte=False)
    R["replikasyon_T"] = {}
    for v, (alt, ust, met, kay) in REPLIKASYON_T.items():
        if v in Ot:
            x = float(pts(Ot, v, "baseline", met).mean())
            R["replikasyon_T"][v] = dict(deger=x, alt=alt, ust=ust, metrik=met, icinde=alt <= x <= ust, kaynak=kay)
    R["moderator"] = moderator(R)
    R["meta"] = O_["ozet0"]
    R.update(zaman=kilit["zaman"], onay=a.onay, betik_sha256=kilit["betik_sha256"], kart_sha256=KART_SHA256, run_id=RUN,
             disla=disla, asamaV=O_["asamaV"], yetim_dislanan=O_["notlar"], ince0=O_["inc0"], uyarilar=uyari + O_["inc0"])
    atomik_yaz(CIKTI_JSON, json.dumps(R, ensure_ascii=False, indent=2, default=float))
    atomik_yaz(CIKTI_MD, rapor_md(R))
    kilit.update(durum="AÇILDI", bitis=datetime.now().isoformat(timespec="seconds"),
                 ciktilar=[str(CIKTI_JSON.relative_to(WS)), str(CIKTI_MD.relative_to(WS))], uyari_sayisi=len(R["uyarilar"]),
                 cikti_sha256={CIKTI_JSON.name: sha256(CIKTI_JSON), CIKTI_MD.name: sha256(CIKTI_MD)}, H26=R["birincil"]["karar"])
    atomik_yaz(KILIT, json.dumps(kilit, ensure_ascii=False, indent=2))
    print(f"V2 AÇILIŞ-5 TAMAM. H26 {R['birincil']['karar']}. Yazıldı: {CIKTI_MD.name}/.json; kilit {KILIT.name}. "
          f"Uyarı {len(R['uyarilar'])}, eşik bayrağı {len(R['esikler'])}")
    for u in R["uyarilar"] + R["esikler"]:
        print("  ", u)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hash-teyit", help="açılış-5 A+ determinizm (yalnız SHA-256; test değeri hesaplanmaz)")
    h.add_argument("--kuru", action="store_true", help="test hash'i alma, dosya yazma")
    c = sp.add_parser("ac", help="v2 açılış-5 (H26) test kilidini TEK SEFER aç")
    c.add_argument("--kuru", action="store_true", help="test içeriğine dokunmadan denetim + sahte uçtan uca analiz")
    c.add_argument("--kuru-md", default=None, help="(yalnız --kuru) sahte GENELLENİR raporunu bu yola yaz")
    c.add_argument("--onay", default=None, help="kullanıcı açılış-5 onayı (zorunlu; kilide yazılır)")
    c.add_argument("--imdb", choices=["aile", "betimsel"], default=None, help="imdb Aile 7'de mi (k = 3) yoksa betimsel mi (k = 2); VARSAYILAN YOK")
    c.add_argument("--sari-kabul", default=None, help="Aşama V SARI veriler için kullanıcı kabulü (virgüllü: enron,amzcf)")
    c.add_argument("--disla", nargs="*", default=[], help="k-kuralı: veri:neden (neden ∈ yetersiz_seed, sizinti, replikasyon)")
    c.add_argument("--teyitsiz", action="store_true", help="hash-teyit GEÇTİ olmadan aç (kullanıcı kararı)")
    a = p.parse_args()
    if a.komut == "ac" and a.kuru_md and not a.kuru:
        raise SystemExit("HATA: --kuru-md yalnız --kuru ile.")
    return cmd_hash_teyit(a) if a.komut == "hash-teyit" else cmd_ac(a)


if __name__ == "__main__":
    sys.exit(main())
