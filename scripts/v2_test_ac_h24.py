#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v2_test_ac_h24.py — v2 AÇILIŞ-4 (yalnız H24, 7B ICL — Basamak 3; Holm ailesi 5) test kilidini TEK SEFER açan, önceden
yazılmış betik. deney-tahlilci yazdı (2026-10-17), hiçbir H24 test dosyası açılmadan, Kaggle b3a oturum-2 sonuçları
gelmeden.

Temel: scripts/v2_test_ac_h26.py (açılış-5) ve scripts/v2_test_ac_h21.py (açılış-2) emsali — alt komutlar, kilit mantığı
(O_EXCL, test dosyaları YALNIZ kilitten sonra), kuru mod, çıktı biçimi aynı. Analiz yolu scripts/icl_analiz.py (sha256
sabitiyle içe aktarılır; val tahlili ile AYNI `analiz()`), o da scripts/v2_test_ac.py yardımcılarını sha256 ile kullanır.
Bağlayıcı: hipotezler/H24.md (kart sha256 sabit), kullanıcı kararları 2026-10-12 23:00 (test yolu B = açılış-4; dbpedia14
test 2000 etiketsiz alt örneklem + 128-token), 2026-10-13 06:58 (bütçe merdiveni: dbpedia14 val 500 / test 1000 =
aynı rng çekiminin ilk 1000'i), 2026-10-17 00:03 (koşullu onay: kapılar temizse; İNCELE → kullanıcıya).

Alt komutlar (sıra önemli):
  1) hash-teyit [--kuru]
       (0e) A+ determinizm, test tarafı: `icl_kmeans_emotion_teyitasil` ↔ `_teyit` s3 ve `icl_baseline_ttc4900_teyitasil`
       ↔ `_teyit` s7 için preds_test_kilitli.csv YALNIZ bayt SHA-256 (içerik ayrıştırılmaz). Kart: hash farkı vLLM toplu-
       işlem sayısal belirsizliği olarak BEYAN edilir, açılışı engellemez; engelleyici olan val tahmin uyuşmasıdır (≥ 0.995,
       icl_analiz (0e)). Çıktı: sonuclar/v2-a4-hash-teyit.{json,md}. `ac`tan ÖNCE koşulur.
  2) ac (--kuru | --ac) --onay "<kullanıcı açılış-4 onayı>" [--disla v:neden ...] [--incele-beyan "<teşhis/karar>"] [--teyitsiz]
       Ön koşullar (hepsi test dosyası açmadan): açılış-4 kilidi YOK (sonuclar/ ve WS kökü); açılış-1 kilidi VAR (SetFit
       test tahminleri o kilitle açıldı; Aile 5c SetFit test tarafı onlardan okunur); kart sha256 sabit; eşleme (3 veri ×
       4 kol × s0–9 + sıfır-atış 3) tam, çift yok ((0d); eksik → --disla v:yetersiz_seed); (0c) temiz; (0e) val GEÇTİ ×2
       ve hash-teyit koşulmuş (ya da --teyitsiz); val'de kapı/eşik İNCELE yok (ya da --incele-beyan; kullanıcı koşulu);
       beklenti_kontrol aşama 3 GEÇTİ (v3-icl-ttc4900, v3-icl-dbpedia14, v3-icl-teyit); Kaggle oturum-2 durumlarında
       `engelli` boş ve OTURUM-SINIRI yok; değerlendirme indeksleri günlük/ön-kayıt sha'larıyla aynı; --onay.
       --ac: kilit sonuclar/.test_kilidi_acildi_v2_a4 (O_EXCL) yazılır, test dosyaları YALNIZ ondan sonra açılır:
         ICL: preds_test_kilitli.csv (+ test_kilitli.json: n, idx_sha256, dosya_sha256 teyidi); etiketler
         data/<v>/test.parquet `label` sütunundan idx ile; SetFit (Aile 5c): kaynak koşumun preds_test_kilitli.csv'si aynı
         idx satırlarında (etiketi parquet ile çapraz denetlenir).
       Çıktı: sonuclar/test-sonuclari-v2-a4.{json,md}.
  --kuru: hiçbir preds_test_kilitli.csv / test_kilitli.json / data/*/test.parquet açılmaz ya da hash'lenmez (yalnız
       os.path.exists). Bütün ön koşullar raporlanır; analiz yolu SAHTE test sayılarıyla (val düzeyleri çevresinde, rng
       sabit) uçtan uca koşulur: AKTARILIR / KISMEN / İHMAL / GÖSTERİLEMEDİ / TERS / İNCELE(a). Kilit ve sonuç yazılmaz.

Koşum sayma kuralı (icl_analiz.esleme): varyant BİREBİR `icl_<kol>_<v>` / `icl_sifir_<v>`, seed s0–9, .done rc = 0,
metrics.json + preds_val.csv; adında `_teyit`, `_teyitasil`, `teyitk`, `duman_` geçenler sayılmaz. rc = 0 iki dizin → ÇİFT → DUR.
Çalıştırma: env/.venv/Scripts/python.exe scripts/v2_test_ac_h24.py ac --kuru
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# ───────────────────────── yollar (kok_ayarla yalnız sahte sınama içindir) ─────────────────────────
WS = RUNS = SONUC = DATA = KART = KILIT = KILIT_KOK = KILIT_A1 = TEYIT_JSON = CIKTI_JSON = CIKTI_MD = GUNLUK = BEKLENEN_ONEK = None
IA_BETIK = Path(__file__).resolve().parent / "icl_analiz.py"


def kok_ayarla(ws):
    global WS, RUNS, SONUC, DATA, KART, KILIT, KILIT_KOK, KILIT_A1, TEYIT_JSON, CIKTI_JSON, CIKTI_MD, GUNLUK, BEKLENEN_ONEK
    WS = Path(ws)
    RUNS, SONUC, DATA, KART = WS / "runs", WS / "sonuclar", WS / "data", WS / "hipotezler" / "H24.md"
    KILIT = SONUC / ".test_kilidi_acildi_v2_a4"          # emsal: kilitler sonuclar/ altında (a1, a2, a5)
    KILIT_KOK = WS / ".test_kilidi_acildi_v2_a4"         # şef talimatındaki yol — varsa da reddedilir
    KILIT_A1 = SONUC / ".test_kilidi_acildi_v2_a1"
    TEYIT_JSON = SONUC / "v2-a4-hash-teyit.json"
    CIKTI_JSON, CIKTI_MD = SONUC / "test-sonuclari-v2-a4.json", SONUC / "test-sonuclari-v2-a4.md"
    GUNLUK = WS / "gunluk" / "deney-gunlugu.md"
    BEKLENEN_ONEK = WS / "varyantlar" / "h24" / "beklenen_onek.json"
    if "IA" in globals():
        IA.kok_ayarla(ws)


kok_ayarla(Path(__file__).resolve().parents[1])

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# SABİT BLOK — `ac --ac` sonrası DEĞİŞMEZ (betik sha256'sı açılıştan önce günlüğe yazılır).
# ═════════════════════════════════════════════════════════════════════════════════════════════════
IA_SHA256 = "165ff11b9a50555521b50dfcc59dbe2148ba582da809acacd2407165dca80b07"         # scripts/icl_analiz.py (kart sha, sabitler, analiz yolu onun içinde)
TEST_N = {"emotion": 2000, "ttc4900": 908, "dbpedia14": 5000}          # data/<v>/test.parquet satır sayısı
# Test değerlendirme indeksleri (sablon.sha_obj): günlük 2026-10-12 "H24 ön-koşum kaydı" (ilk koşumdan önce) +
# varyantlar/h24/beklenen_onek.json (küçük merdiven; ilk koşumdan önce yazıldı, günlükte yalnız 2000'lik sha var).
TEST_IDX_SHA = {"emotion": "494b15107deb77d9741606b7bddfecb8b350a486bb5a751655b294d4ebc6f1a4",
                "ttc4900": "76f438cbfe4bd150a2b95d989b2bec4407d82882a5fbe8a0546f36a8e70d987f",
                "dbpedia14": "a83a4b5eea783a281d827b80e9a4b70e8385112514c9039c0ca0fa18d705d467"}
TEST_IDX_SHA_KUCUK = {"dbpedia14": "578bdce844cff550266ff631b3757a12ce740dbf2c716772c80d1ee7f512d937"}
DBP_RNG, DBP_N, DBP_K, DBP_K_KUCUK = 2410, 5000, 2000, 1000
BEKLENTI_KUYRUK = ["v3-icl-ttc4900", "v3-icl-dbpedia14", "v3-icl-teyit"]   # oturum-2 planı §6 adım 5 (aşama 3)
BEKLENTI_UYARI = ["v3-icl-emotion"]                                        # aşama-3 kaydı yoksa yalnız uyarı
KAGGLE_OTURUM = ["b3a2", "b3a3"]
SAHTE_RNG = 20261017
# ═════════════════════════════════════════════════════════════════════════════════════════════════

KILITLI_CSV = "preds_test_kilitli.csv"
KILITLI_JSON = "test_kilitli.json"


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _ia_yukle():
    h = _sha(IA_BETIK)
    if h != IA_SHA256:
        raise SystemExit(f"HATA: {IA_BETIK.name} sha256 {h} ≠ sabit {IA_SHA256} (analiz yolu değişmiş).")
    spec = importlib.util.spec_from_file_location("icl_analiz", IA_BETIK)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


IA = _ia_yukle()
IA.kok_ayarla(WS)
sha256, jyukle, atomik_yaz = IA.sha256, IA.jyukle, IA.atomik_yaz


# ───────────────────────── indeks teyidi (test dosyası açmaz) ─────────────────────────
def beklenen_test_idx(v, kucuk):
    """varyantlar/h24/icl_kos.degerlendirme_idx ile aynı tanım (test kısmı)."""
    import numpy as np
    if v != "dbpedia14":
        return list(range(TEST_N[v]))
    ch = np.random.default_rng(DBP_RNG).choice(DBP_N, DBP_K, replace=False)
    return sorted(int(i) for i in (ch[:DBP_K_KUCUK] if kucuk else ch))


def idx_teyit(K):
    """Döndürür (idx[v], rapor, sorun). dbpedia14: 2000'lik sha = günlük; küçük (1000) sha = beklenen_onek.json."""
    import numpy as np
    sorun, rap, IDX = [], {}, {}
    gun = GUNLUK.read_text(encoding="utf-8") if GUNLUK.exists() else ""
    bo = jyukle(BEKLENEN_ONEK) if BEKLENEN_ONEK.exists() else {}
    tam2000 = [int(i) for i in np.sort(np.random.default_rng(DBP_RNG).choice(DBP_N, DBP_K, replace=False))]
    h2000 = IA.sha_obj(tam2000)
    rap["dbpedia14_2000_sha"] = h2000
    rap["dbpedia14_2000_sha_gunlukte"] = h2000 in gun
    if h2000 != TEST_IDX_SHA["dbpedia14"] or h2000 not in gun:
        sorun.append(f"dbpedia14 2000'lik alt örneklem sha {h2000[:12]}… ≠ sabit ya da günlükte yok")
    for v in IA.VERILER:
        kc = K["veri"][v]["kucuk"]
        if len(kc) != 1:
            sorun.append(f"{v}: koşumlar arasında 'kucuk' bayrağı karışık {kc}"); continue
        kucuk = bool(kc[0])
        idx = beklenen_test_idx(v, kucuk)
        h = IA.sha_obj(idx)
        bek = TEST_IDX_SHA_KUCUK.get(v) if kucuk else TEST_IDX_SHA[v]
        kaynak = "beklenen_onek.json (ön-kayıt)" if kucuk else "günlük 2026-10-12"
        bo_v = ((bo.get("veri") or {}).get(v) or {}).get("test_idx_kucuk_sha256" if kucuk else "test_idx_sha256")
        ok = h == bek and (bo_v in (None, h)) and (kucuk or h in gun or h[:8] in gun)
        if kucuk and v == "dbpedia14" and not set(idx) <= set(tam2000):
            ok = False
        rap[v] = dict(kucuk=kucuk, n=len(idx), sha=h, beklenen=bek, kaynak=kaynak, beklenen_onek=bo_v, ok=ok)
        if not ok:
            sorun.append(f"{v}: test indeks sha {h[:12]}… ≠ beklenen {str(bek)[:12]}… ({kaynak}; beklenen_onek {str(bo_v)[:12]}…)")
        IDX[v] = idx
    return IDX, rap, sorun


# ───────────────────────── beklenti / kaggle durum (test içermez) ─────────────────────────
def beklenti_durum():
    out, sorun, uy = {}, [], []
    for q in BEKLENTI_KUYRUK + BEKLENTI_UYARI:
        ad = f"beklenti-{q}-asama3.md"
        aday = [p for p in [SONUC / ad, *sorted((WS / "runs_kaggle").glob(f"*/sonuclar/{ad}"))] if p.exists()]
        if not aday:
            out[q] = "YOK"
        else:
            p = max(aday, key=lambda x: x.stat().st_mtime)
            bas = p.read_text(encoding="utf-8").splitlines()[0]
            out[q] = ("GEÇTİ" if "GEÇTİ" in bas else "İHLAL/?") + f" ({p.relative_to(WS)})"
        if not out[q].startswith("GEÇTİ"):
            (sorun if q in BEKLENTI_KUYRUK else uy).append(f"beklenti {q} aşama 3: {out[q]}")
    return out, sorun, uy


def kaggle_durum(oturumlar):
    out, sorun = {}, []
    for o in oturumlar:
        fs = sorted((WS / "runs_kaggle" / o).glob("kaggle_durum_g*.json"))
        if not fs:
            out[o] = "YOK"; sorun.append(f"Kaggle oturum {o}: kaggle_durum_g*.json yok"); continue
        for f in fs:
            d = jyukle(f)
            sinir = [x for x in d.get("ozet", []) if "OTURUM-SINIRI" in str(x)]
            out[f"{o}/{f.name}"] = dict(engelli=d.get("engelli"), oturum_siniri=len(sinir))
            if d.get("engelli") or sinir:
                sorun.append(f"Kaggle {o}/{f.name}: engelli {d.get('engelli')} · OTURUM-SINIRI {len(sinir)}")
    return out, sorun


# ───────────────────────── hash-teyit ─────────────────────────
def cmd_hash_teyit(a):
    E = IA.envanter()
    satir, val_ok = [], True
    for kol, v, s in IA.TEYIT:
        def bul(var):
            L = [k for k in E["teyit"].get((var, s), []) if k["rc"] == 0]
            return L[-1] if L else None
        asl, tey = bul(f"icl_{kol}_{v}_teyitasil"), bul(f"icl_{kol}_{v}_teyit")
        r = dict(asil=f"icl_{kol}_{v}_s{s}", teyitasil=asl and asl["run_id"], teyit=tey and tey["run_id"])
        if not (asl and tey):
            r["durum"] = "EKSİK"; val_ok = False; satir.append(r); continue
        pa, pt = asl["dir"] / KILITLI_CSV, tey["dir"] / KILITLI_CSV
        if a.kuru:
            r["test_hash"] = f"KURU: hash alınmadı (varlık teyitasil={pa.exists()}, teyit={pt.exists()})"
        else:
            if pa.exists() and pt.exists():
                ha, ht = sha256(pa), sha256(pt)
                r.update(sha_teyitasil=ha, sha_teyit=ht, test_hash_esit=ha == ht)
            else:
                r["test_hash_esit"] = None
        ev = IA.teyit_denetim(E, kol, v, s, {v: {kol: {}}})
        r.update(val_durum=ev["durum"], val_tahmin_uyusma=ev.get("val_tahmin_uyusma"), teyitk_durum=ev.get("teyitk_durum"))
        val_ok &= ev["durum"] == "GEÇTİ"
        r["durum"] = "AYNI" if r.get("test_hash_esit") else ("FARKLI-hash (beyan; vLLM toplu-işlem belirsizliği)"
                                                             if r.get("test_hash_esit") is False else "hash yok/kuru")
        satir.append(r)
    sonuc = dict(zaman=datetime.now().isoformat(timespec="seconds"), kuru=bool(a.kuru), gecti=bool(val_ok), satirlar=satir,
                 not_="Test DEĞERİ hesaplanmadı; preds_test_kilitli.csv yalnız bayt SHA-256. Kart (0e): hash farkı beyan "
                      "edilir, açılışı engellemez; 'gecti' = val tahmin uyuşması ≥ 0.995 ×2.",
                 betik_sha256=sha256(Path(__file__)))
    print(f"hash-teyit (açılış-4): (0e) val {'GEÇTİ' if val_ok else 'GEÇMEDİ'} — {len(satir)} teyit"
          + (" [KURU: test hash'i alınmadı, dosya yazılmadı]" if a.kuru else ""))
    for r in satir:
        print("  " + " · ".join(f"{k}={v}" for k, v in r.items()))
    if not a.kuru:
        atomik_yaz(TEYIT_JSON, json.dumps(sonuc, ensure_ascii=False, indent=2, default=str))
        md = ["# v2 açılış-4 (H24) A+ determinizm teyidi (hash)", "", f"*{sonuc['zaman']} · v2_test_ac_h24.py hash-teyit · {sonuc['not_']}*",
              "", f"**(0e) val: {'GEÇTİ' if val_ok else 'GEÇMEDİ'}**", "", "| Asıl | teyitasil | teyit | val uyuşma | test hash | Durum |",
              "|---|---|---|---|---|---|"]
        for r in satir:
            md.append(f"| {r['asil']} | {r.get('teyitasil')} | {r.get('teyit')} | {r.get('val_tahmin_uyusma')} | "
                      f"{r.get('test_hash_esit')} | {r['durum']} |")
        atomik_yaz(TEYIT_JSON.with_suffix(".md"), "\n".join(md) + "\n")
        print(f"yazıldı: {TEYIT_JSON} (+ .md)")
    return 0 if val_ok else 2


# ───────────────────────── ön koşullar (kuru ve ac ortak; test dosyası açılmaz) ─────────────────────────
def on_kosullar(a, disla):
    sorun, uy = [], []
    hk = sha256(KART)
    if hk != IA.KART_SHA256:
        sorun.append(f"kart H24.md sha256 {hk[:16]}… ≠ sabit {IA.KART_SHA256[:16]}… (kart değişmiş)")
    if not KILIT_A1.exists():
        sorun.append("açılış-1 kilidi yok (SetFit test tahminleri açılmamış; Aile 5c test tarafı okunamaz)")
    H = IA.hazirla(disla)
    K = H["K"]
    sorun += H["sorun"]
    uy += H["uyari_val"]
    eks = [x for x in H["eksik"] if not any(f"_{v}" in x for v in disla)]
    if eks:
        sorun.append(f"(0d) EKSİK {len(eks)} hücre-seed: {', '.join(eks[:12])}{' …' if len(eks) > 12 else ''} "
                     "(aynı seed yeniden koşulur; yine eksikse --disla v:yetersiz_seed)")
    inc = [x for x in K["inc"] if x.startswith("İNCELE")]
    R_val = IA.analiz(H["O"], H["Os"], H["OSF"], K["k_set"], "val", H["M"])
    inc_es = [x for x in R_val["esikler"] if x.startswith(("İNCELE", "KIRMIZI", "TEŞHİS"))]
    if any(x.startswith("KIRMIZI") for x in inc_es):
        sorun.append("val KIRMIZI eşik → DUR (sızıntı teşhisi; --incele-beyan bunu geçemez)")
    if (inc or inc_es) and not a.incele_beyan:
        sorun.append(f"val'de İNCELE/TEŞHİS {len(inc) + len(inc_es)} bayrak (kullanıcı koşulu: açılmaz, kullanıcıya sorulur; "
                     "teşhis ARIZA YOK ise --incele-beyan)")
    e0 = {x: e["durum"] for x, e in K["e0"].items()}
    teyit = jyukle(TEYIT_JSON) if TEYIT_JSON.exists() else None
    if not a.teyitsiz:
        if any(d != "GEÇTİ" for d in e0.values()):
            sorun.append(f"(0e) val teyidi GEÇMEDİ/EKSİK: {e0} (ya da kullanıcı kararıyla --teyitsiz)")
        if not teyit or teyit.get("kuru"):
            sorun.append("hash-teyit koşulmamış (önce `hash-teyit`, kuru olmadan)")
    for v in IA.VERILER:
        if v not in disla and not (DATA / v / "test.parquet").exists():
            sorun.append(f"data/{v}/test.parquet yok")
    bd, bs, bu = beklenti_durum()
    kd, ks = kaggle_durum(a.kaggle_oturum)
    sorun += bs + ks; uy += bu
    IDX, irap, isor = idx_teyit(K)
    sorun += isor
    if len(K["k_set"]) < IA.K_MIN:
        uy.append(f"k = {len(K['k_set'])} < {IA.K_MIN} → H24 yalnız betimsel (kart)")
    return dict(H=H, K=K, R_val=R_val, sorun=sorun, uyari=uy, inc=inc + inc_es, e0=e0, teyit=teyit, beklenti=bd,
                kaggle=kd, IDX=IDX, idx_rapor=irap)


# ───────────────────────── sahte (kuru) ─────────────────────────
SAHTE_SENARYO = {   # (kmeans kayması σ_v biriminde [veri sırasına göre; "abs:x" = x puan], gürültü sd σ_v biriminde, beklenen önek)
    "AKTARILIR": ((1.0, 1.0, 1.0), 0.3, "AKTARILIR"),
    "KISMEN": ((2.0, "desen", "desen"), 0.2, "KISMEN"),   # desen: 8 seed +0.05σ, 2 seed −0.25σ → Δ_v < 0, sıralar pozitif
    "İHMAL": ((0.0, 0.0, 0.0), 0.05, "GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR)"),
    "GÖSTERİLEMEDİ": ((0.0, 0.0, 0.0), 4.0, "GÖSTERİLEMEDİ"),
    "TERS": ((-1.0, -1.0, -1.0), 0.3, "TERS"),
    "İNCELE": (("abs:8.5", 0.5, 0.5), 0.3, "İNCELE"),
}


def sahte_O(Ov, OSFv, veriler, senaryo, rng):
    """Baseline = val ölçümleri; kmeans = baseline + kayma·σ_v + sd·σ_v·z (z simetrik). typiclust/kcenter = baseline kopya
    (küçük kayma). SetFit = val SetFit (yoksa baseline kopya). Alanlar acc, acc_gecerli, ilk birlikte kaydırılır."""
    import numpy as np
    kay, sd, _ = SAHTE_SENARYO[senaryo]
    O, OSF = {}, {}
    for i, v in enumerate(veriler):
        bs = Ov[v]["baseline"]
        r = np.array([x["acc"] for x in bs]); sg = r.std(ddof=1) or 0.01
        z = rng.normal(0, 1, len(bs) // 2); z = np.concatenate([z, -z])
        ki = kay[i] if i < len(kay) else kay[-1]
        sh = (float(ki.split(":")[1]) / 100.0) if (isinstance(ki, str) and ki.startswith("abs:")) else (0.0 if ki == "desen" else ki * sg)
        dsn = np.array([0.05] * 8 + [-0.25] * 2) * sg if ki == "desen" else None
        O[v] = {"baseline": copy.deepcopy(bs)}
        for kol, ek in (("kmeans", None), ("typiclust", 0.1 * sg), ("kcenter", -1.0 * sg)):
            L = copy.deepcopy(bs)
            for j, x in enumerate(L):
                dlt = ((dsn[j] if dsn is not None else sh + sd * sg * z[j])) if ek is None else ek
                for al in ("acc", "acc_gecerli", "ilk"):
                    if x.get(al) is not None:
                        x[al] = float(min(1.0, max(0.0, x[al] + dlt)))
            O[v][kol] = L
        OSF[v] = {kol: copy.deepcopy(OSFv.get(v, {}).get(kol) or OSFv.get(v, {}).get("baseline") or bs) for kol in IA.KOLLAR}
    return O, OSF


def kuru_sahte(H):
    import numpy as np
    Ov, OSFv = H["O"], H["OSF"]
    veriler = [v for v in IA.VERILER if "baseline" in Ov.get(v, {})]
    if len(veriler) < 2:
        print("SAHTE: baseline val'i tam en az 2 veri yok → sahte sınama atlandı"); return False
    rng = np.random.default_rng(SAHTE_RNG)
    ok_hepsi = True
    for ad, (_, _, bek) in SAHTE_SENARYO.items():
        O, OSF = sahte_O(Ov, OSFv, veriler, ad, rng)
        R = IA.analiz(O, H["Os"], OSF, veriler, "test[SAHTE]", H["M"])
        md = IA.rapor_md(R, None, "# SAHTE")
        json.dumps(R, ensure_ascii=False, default=str)
        kr = R["H24a"]["karar"]
        ok = ("İNCELE" in kr and any(x.startswith("İNCELE (a)") for x in R["esikler"])) if bek == "İNCELE" else kr == bek
        ok_hepsi &= bool(ok)
        T = R["H24a"]["toplu"]
        print(f"SAHTE[{ad}] k={len(veriler)}: karar {kr} (beklenen {bek}) {'OK' if ok else 'HATA'} · P {T['p']:.2e} HL {T['HL']:+.3f} "
              f"· TOST {np.round(R['H24a']['tost']['ga90'], 2).tolist()} · #Δ>0 {R['H24a']['n_pozitif']} · 5b {R['H24b']['karar_Y'][:14]}/"
              f"{R['H24b']['karar_K'][:10]} · 5c {len(R['H24c']['E'])} test · bayrak {len(R['esikler'])} · md {len(md)} kr")
    return ok_hepsi


def cmd_kuru(a, O_):
    print("KURU MOD — hiçbir preds_test_kilitli.csv / test_kilitli.json / test.parquet açılmadı (yalnız varlık).")
    print(f"Kilit a4: {'VAR (ac reddedilir)' if (KILIT.exists() or KILIT_KOK.exists()) else 'yok'} · a1 kilit: "
          f"{'var' if KILIT_A1.exists() else 'YOK'} · betik sha256 {sha256(Path(__file__))} · icl_analiz sha {IA_SHA256[:16]}…")
    K = O_["K"]
    print("veri | b/k/t/c/sıfır | (0a) | (0b) | k içinde | kilitli csv/json (varlık)")
    for v in IA.VERILER:
        d0 = K["d0"][v]; r = K["veri"][v]
        ks = [k for kol in IA.KOLLAR for k in O_["H"]["M"][v][kol].values()] + ([O_["H"]["S"][v]] if v in O_["H"]["S"] else [])
        nc = sum((k["dir"] / KILITLI_CSV).exists() for k in ks); nj = sum((k["dir"] / KILITLI_JSON).exists() for k in ks)
        print(f"{v} | {d0['baseline']}/{d0['kmeans']}/{d0['typiclust']}/{d0['kcenter']}/{d0['sifir']} | {r['a0']} | {r['b0']} | "
              f"{v in K['k_set']} | {nc}/{nj} (/{len(ks)})")
    print(f"(0e): {O_['e0']} · hash-teyit json: " + (f"VAR, gecti={O_['teyit'].get('gecti')}, kuru={O_['teyit'].get('kuru')}"
                                                     if O_["teyit"] else "YOK"))
    print(f"Beklenti: {O_['beklenti']}")
    print(f"Kaggle durum: {O_['kaggle']}")
    print("Test indeksleri: " + "; ".join(f"{v}: {x['n']} satır sha {x['sha'][:12]}… ({x['kaynak']}) {'OK' if x['ok'] else 'UYUŞMUYOR'}"
                                          for v, x in O_["idx_rapor"].items() if isinstance(x, dict))
          + f" · dbpedia14 2000'lik sha {O_['idx_rapor']['dbpedia14_2000_sha'][:12]}… günlükte {O_['idx_rapor']['dbpedia14_2000_sha_gunlukte']}")
    for x in O_["inc"][:10]:
        print("  İNCELE:", x)
    for x in O_["uyari"][:10]:
        print("  UYARI:", x)
    print(f"--onay: {'var' if a.onay else 'VERİLMEDİ'} · --incele-beyan: {a.incele_beyan or '-'} · --teyitsiz: {a.teyitsiz}")
    sahte_ok = kuru_sahte(O_["H"])
    print("Sorunlar: " + ("yok" if not O_["sorun"] else f"{len(O_['sorun'])}\n  " + "\n  ".join(O_["sorun"])))
    gecti = not O_["sorun"] and sahte_ok
    print(f"Sahte analiz yolu: {'GEÇTİ' if sahte_ok else 'GEÇMEDİ'} · KURU SINAMA (açılışa hazır mı): {'GEÇTİ' if gecti else 'GEÇMEDİ'}")
    return 0 if gecti else 3


# ───────────────────────── test okuma (YALNIZ kilitten sonra) ─────────────────────────
def test_olc(O_, veriler):
    """ICL kilitli tahminler + parquet etiketleri; SetFit kaynak koşumların kilitli tahminleri aynı idx satırlarında."""
    import pandas as pd
    H, IDX = O_["H"], O_["IDX"]
    M, S = H["M"], H["S"]
    Ot, Ost, OSFt, RUN, uy = {}, {}, {}, {}, []
    for v in veriler:
        y_all = pd.read_parquet(DATA / v / "test.parquet", columns=["label"])["label"].to_numpy()
        if len(y_all) != TEST_N[v]:
            raise RuntimeError(f"{v}: test.parquet {len(y_all)} satır ≠ {TEST_N[v]}")
        bek_sha = IA.sha_obj(IDX[v])

        def icl_oku(k):
            tj = jyukle(k["dir"] / KILITLI_JSON)
            p = k["dir"] / KILITLI_CSV
            if tj.get("dosya_sha256") != sha256(p):
                raise RuntimeError(f"{k['run_id']}: preds_test_kilitli.csv sha ≠ test_kilitli.json dosya_sha256")
            if tj.get("idx_sha256") != bek_sha or int(tj.get("n", -1)) != len(IDX[v]):
                raise RuntimeError(f"{k['run_id']}: test_kilitli.json idx_sha256/n beklenen alt örneklemle uyuşmuyor")
            df = pd.read_csv(p)
            if IA.sha_obj([int(i) for i in df["idx"].tolist()]) != bek_sha:
                raise RuntimeError(f"{k['run_id']}: csv idx listesi beklenen indekslerle aynı değil")
            df["label"] = y_all[df["idx"].to_numpy()]
            return df
        Ot[v], OSFt[v], RUN[v] = {}, {}, {}
        for kol in IA.KOLLAR:
            if not IA.tam_mi(M, v, kol):
                continue
            L, LS, rs = [], [], {}
            for s in IA.SEEDLER:
                k = M[v][kol][s]
                df = icl_oku(k)
                L.append(IA.olc_df(df, IA.C[v])); rs[f"s{s}"] = k["run_id"]
                sp = IA.kaynak_setfit(k)
                if LS is not None and sp is not None and (sp / KILITLI_CSV).exists():
                    so, sr = IA.setfit_olc(sp / KILITLI_CSV, df["idx"].tolist(), df["label"].tolist())
                    if sr:
                        uy.append(sr)
                    if so is None:
                        LS = None
                    else:
                        so["run_id"] = sp.name; so["m"] = IA.metrics_oku(sp / "metrics.json"); LS.append(so)
                else:
                    if LS is not None:
                        uy.append(f"{k['run_id']}: kaynak SetFit kilitli test tahmini yok ({sp})")
                    LS = None
            Ot[v][kol], RUN[v][kol] = L, rs
            if LS is not None and len(LS) == len(IA.SEEDLER):
                OSFt[v][kol] = LS
        if v in S:
            Ost[v] = IA.olc_df(icl_oku(S[v]), IA.C[v]); RUN[v]["sifir"] = S[v]["run_id"]
    return Ot, Ost, OSFt, RUN, uy


# ───────────────────────── ac ─────────────────────────
def cmd_ac(a):
    for kp in (KILIT, KILIT_KOK):
        if kp.exists():
            print(f"HATA: v2 açılış-4 kilidi ZATEN AÇILDI ({kp}). İkinci açılış reddedildi.\n"
                  f"Kilit içeriği:\n{kp.read_text(encoding='utf-8')}", file=sys.stderr)
            return 4
    if a.kuru == a.ac:
        raise SystemExit("HATA: tam olarak biri gerekli: --kuru (test açmadan sınama) ya da --ac (TEK SEFERLİK açılış).")
    disla = {}
    for x in a.disla or []:
        v, _, n = x.partition(":")
        if v not in IA.VERILER or n not in IA.DISLA_NEDENLER:
            raise SystemExit(f"HATA: --disla {x}: veri ∈ {IA.VERILER}, neden ∈ {IA.DISLA_NEDENLER}")
        disla[v] = n
    O_ = on_kosullar(a, disla)
    if a.kuru:
        return cmd_kuru(a, O_)
    if not a.onay:
        O_["sorun"].append("--onay verilmedi (kullanıcı açılış-4 onayı zorunlu; kilide yazılır)")
    if O_["sorun"]:
        raise SystemExit("HATA: ön koşul sorunları, test açılmadı:\n  " + "\n  ".join(O_["sorun"]))
    H, K = O_["H"], O_["K"]
    veriler = [v for v in IA.VERILER if v not in disla]
    onceki = {p.name: sha256(p) for p in sorted(SONUC.glob(".test_kilidi_acildi*")) if p.is_file()}

    # ── KİLİT (münhasır; test bundan SONRA açılır)
    kilit = dict(zaman=datetime.now().isoformat(timespec="seconds"), durum="AÇILIYOR", onay=a.onay, veriler=veriler,
                 k_set=K["k_set"], dusen=K["dusen"], disla=disla, incele_beyan=a.incele_beyan, teyitsiz=bool(a.teyitsiz),
                 e0=O_["e0"], hash_teyit=dict(gecti=O_["teyit"].get("gecti"), zaman=O_["teyit"].get("zaman")) if O_["teyit"] else None,
                 beklenti=O_["beklenti"], kaggle=O_["kaggle"], idx=O_["idx_rapor"],
                 betik=str(Path(__file__)), betik_sha256=sha256(Path(__file__)), icl_analiz_sha256=IA_SHA256,
                 kart_sha256=IA.KART_SHA256, a1_betik_sha256=IA.A1_BETIK_SHA256, onceki_kilitler_sha256=onceki)
    try:
        fd = os.open(KILIT, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("HATA: kilit eşzamanlı oluşturulmuş; reddedildi.", file=sys.stderr); return 4
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(kilit, ensure_ascii=False, indent=2))

    try:
        Ot, Ost, OSFt, RUN, uy_t = test_olc(O_, veriler)
    except Exception as e:  # noqa: BLE001 — bütünlük hatası: kilit kalır, durum yazılır
        kilit.update(durum=f"HATA (test okuma): {e}", bitis=datetime.now().isoformat(timespec="seconds"))
        atomik_yaz(KILIT, json.dumps(kilit, ensure_ascii=False, indent=2))
        print(f"HATA: test okuma bütünlük hatası — kilit ALINDI, analiz yapılmadı: {e}", file=sys.stderr)
        return 5
    R = IA.analiz(Ot, Ost, OSFt, K["k_set"], "test", H["M"])
    Rv = O_["R_val"]
    R["duyarlilik"]["S4_diger_split"] = dict(split="val", karar=Rv["H24a"]["karar"], toplu=Rv["H24a"]["toplu"],
                                             tost=Rv["H24a"]["tost"]["ga90"], D={v: e["D"] for v, e in Rv["H24a"]["veri"].items()})
    if Rv["H24a"]["karar"].split(" [")[0] != R["H24a"]["karar"].split(" [")[0]:
        R["olcege_duyarli"].append("S4")
    R["val"] = dict(H24a=Rv["H24a"], H24b={k: Rv["H24b"].get(k) for k in ("karar_Y", "karar_K", "Ybar", "Kbar")},
                    H24c={x: dict(D=e["D"], hukum=e["hukum"]) for x, e in Rv["H24c"]["E"].items()}, esikler=Rv["esikler"])
    R.update(zaman=kilit["zaman"], onay=a.onay, betik_sha256=kilit["betik_sha256"], kart_sha256=IA.KART_SHA256, run_id=RUN,
             disla=disla, kapilar=K, idx=O_["idx_rapor"], hash_teyit=O_["teyit"], incele_beyan=a.incele_beyan,
             uyarilar=O_["uyari"] + uy_t + O_["inc"])
    ust = (f"*{R['zaman']} · scripts/v2_test_ac_h24.py ac --ac · onay: {a.onay} · betik sha256 {R['betik_sha256'][:16]}… · "
           f"icl_analiz sha {IA_SHA256[:16]}… · kart sha {IA.KART_SHA256[:12]}… · test yolu B (açılış-4, tek sefer) · k = "
           f"{len(K['k_set'])} ({', '.join(K['k_set'])}) · puan = 100 × doğruluk (geçersiz = yanlış) · test indeksleri: "
           + "; ".join(f"{v} {x['n']} ({x['sha'][:8]}…)" for v, x in O_["idx_rapor"].items() if isinstance(x, dict)) + ".*")
    if R["uyarilar"]:
        ust += "\n\n**Uyarılar / beyanlar:**\n" + "\n".join(f"- {u}" for u in R["uyarilar"])
    if O_["teyit"]:
        ust += "\n\n(0e) test hash (beyan, engelleyici değil): " + "; ".join(
            f"{r['asil']}: {r.get('test_hash_esit')}" for r in O_["teyit"].get("satirlar", [])) + "."
    vb = Rv["H24a"]
    ust += (f"\n\nVal ↔ test (S4; aynı hesap val'de): {vb['karar']} · P_top {IA._p(vb['toplu']['p'])}, HL {vb['toplu']['HL']:+.3f}; Δ_v val "
            + ", ".join(f"{v} {e['D']:+.2f}" for v, e in vb["veri"].items()) + ".")
    md = IA.rapor_md(R, K, "# Test sonuçları v2 — açılış-4 (H24, 7B ICL; Holm ailesi 5; kilit TEK SEFER açıldı)", ust)
    atomik_yaz(CIKTI_JSON, json.dumps(R, ensure_ascii=False, indent=2, default=str))
    atomik_yaz(CIKTI_MD, md)
    kilit.update(durum="AÇILDI", bitis=datetime.now().isoformat(timespec="seconds"),
                 ciktilar=[str(CIKTI_JSON.relative_to(WS)), str(CIKTI_MD.relative_to(WS))], uyari_sayisi=len(R["uyarilar"]),
                 cikti_sha256={CIKTI_JSON.name: sha256(CIKTI_JSON), CIKTI_MD.name: sha256(CIKTI_MD)},
                 H24a=R["H24a"]["karar"], H24b_Y=R["H24b"]["karar_Y"], H24b_K=R["H24b"]["karar_K"],
                 H24c={x: e["hukum"] for x, e in R["H24c"]["E"].items()})
    atomik_yaz(KILIT, json.dumps(kilit, ensure_ascii=False, indent=2))
    print(f"V2 AÇILIŞ-4 TAMAM. H24a {R['H24a']['karar']} · H24b Y {R['H24b']['karar_Y']} / K {R['H24b']['karar_K']}. "
          f"Yazıldı: {CIKTI_MD.name}/.json; kilit {KILIT.name}. Uyarı {len(R['uyarilar'])}, eşik bayrağı {len(R['esikler'])}")
    for u in R["esikler"]:
        print("  ", u)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hash-teyit", help="açılış-4 (0e) test tarafı: yalnız SHA-256 (test değeri hesaplanmaz)")
    h.add_argument("--kuru", action="store_true", help="test hash'i alma, dosya yazma")
    c = sp.add_parser("ac", help="v2 açılış-4 (H24) test kilidini TEK SEFER aç")
    c.add_argument("--kuru", action="store_true", help="test içeriğine dokunmadan denetim + sahte uçtan uca analiz")
    c.add_argument("--ac", action="store_true", help="GERÇEK açılış: kilit yazılır, test dosyaları okunur (tek sefer)")
    c.add_argument("--onay", default=None, help="kullanıcı açılış-4 onayı (zorunlu; kilide yazılır)")
    c.add_argument("--disla", nargs="*", default=[], help="k-kuralı: veri:neden (neden ∈ yetersiz_seed, isleyis_0a, bicim_0b)")
    c.add_argument("--incele-beyan", default=None, help="val İNCELE bayrakları teşhis edildi, ARIZA YOK (kullanıcı kararı + teşhis dosyası)")
    c.add_argument("--teyitsiz", action="store_true", help="(0e) GEÇTİ olmadan aç (kullanıcı kararı)")
    c.add_argument("--kaggle-oturum", nargs="*", default=KAGGLE_OTURUM, help="durum dosyaları denetlenecek runs_kaggle/<oturum>")
    a = p.parse_args()
    return cmd_hash_teyit(a) if a.komut == "hash-teyit" else cmd_ac(a)


if __name__ == "__main__":
    sys.exit(main())
