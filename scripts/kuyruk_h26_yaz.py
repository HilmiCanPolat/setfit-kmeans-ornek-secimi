# -*- coding: utf-8 -*-
"""H26 kuyrukları `h26-g0`, `h26-r`, `h26-k` + beklenti dosyaları (hipotezler/H26.md "Uygulama notu", "Ek A";
bütçe S-D, kullanıcı kararı 2026-10-15 19:41). Deney-geliştirici yazar, koşum BAŞLATMAZ (şef başlatır).
Var olan dosyanın üzerine yazılmaz.

S-D = S-A + imdb × {baseline, kmeans} × s0–19 (imdb çıpasız → KAPISIZ: Aşama V'ye ve beklenti 'aralik' kurallarına girmez;
kartta imdb için türetilmiş sınır yok, uydurulmadı).
  h26-g0 : gömme önbelleği enron, amzcf, imdb (scripts/gomme_kur_v2.py; v2-g0-yerel emsali; tek aşama, kademeli değil)
  h26-r  : aşama 1 duman_baseline_{enron,amzcf} s0 --hizli (2) · aşama 3 baseline_{enron,amzcf,imdb} s0–19 (60)
  h26-k  : aşama 1 duman_kmeans_{enron,amzcf} s0 --hizli (2) · aşama 3 kmeans_{enron,amzcf,imdb} s0–19 (60)
           — yalnız Aşama V (val) replikasyon kapısı GEÇTİKTEN (ya da kullanıcı SARI'yı kabul ettikten) sonra başlatılır.
Komut gövdesi H19 ile birebir (--n 8 --grad-ckpt; num_iterations 20, batch 16, body lr 2e-5, max_length 256, LogReg);
iki kol arasında değişen yalnız --secim (rastgele → kmeans).

Beklenti = Ek A birebir; S-D ve beklenti_kontrol.py uyarlamaları (sınırlar DEĞİŞMEDİ):
  (1) Ek A tek dosyadır, '3_h26r' / '3_h26k' anahtarları beklenti_kontrol.py'de okunmaz (str(asama) arar) → her kuyruğun
      kendi dosyasında '3' anahtarı.
  (2) 'ikincil_aralik' + 'varyant' (amzcf val_macro_f1 [0.45, 0.95]) beklenti_kontrol.py'de varyanta bağlanmıyor (bütün
      koşumlara uygulanır) → kartın izniyle '_tek_kosum'a taşındı (val_macro_f1_alt 0.45, val_macro_f1_ust 0.95).
  (3) enron tek koşum alt: kartın kuralı "çoğunluk oranı − 0.05 (≈ 0.45; manifest önseline göre güncellenir, sonuç
      görülmeden)" → val çoğunluk 519/1000 = 0.519 (data_manifest_v3) → 0.469.
  (4) imdb (S-D): '_tek_kosum' alt = aynı kural (val çoğunluk 502/1000 − 0.05 = 0.452), üst 1.0 (kart KIRMIZI tanımlamıyor);
      '_alan' enron ile aynı (kart bütçesi imdb eğitimini enron ile aynı 186 s tahmin ediyor); 'aralik' YOK (kapısız).
  (5) min_kosum S-D'ye göre 60 (40 + imdb 20).
Canlı kesici: nan_kes / min_adim / sabit_sn / ilerleme_zorunlu_sn; alt_sinir YOK (tek-koşum alt sınırı tahlilde '_tek_kosum'dan
okunur; kart amzcf için "teşhis; ölçüm geçerli kalır" der; H21 notu: v2-teyit rc=95 dersi).
Kullanım: python scripts/kuyruk_h26_yaz.py            (h26-g0, h26-r, h26-k — 2026-10-16 01:00'de yazıldı)
          python scripts/kuyruk_h26_yaz.py --teyit   (yalnız h26-teyit: 2 satır A+ determinizm; deney-yürütücü eki)
"""
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
WSF = str(WS).replace("\\", "/")
PY = f"{WSF}/env/.venv/Scripts/python.exe"
RK = f"{WSF}/scripts/rakip_kos.py"
GK = f"{WSF}/scripts/gomme_kur_v2.py"
SK = Path(__file__).resolve().parents[1] / "tools"
KART_SHA = "2c9d98f463183ccfc88d3b18dc144e792157854c0410c64994850c9e1180f9d3"

VERI = ("enron", "amzcf", "imdb")         # aşama 3 sırası (kart sırası; imdb S-D eki en sonda)
DUMAN_VERI = ("enron", "amzcf")           # kart: "duman 2" (yeni veri adları; imdb S-D'ye duman eklemiyor)
SEED = list(range(20))
ZAMAN_DK = {"enron": 12.0, "amzcf": 5.0, "imdb": 16.0}   # ≈ 2.2 × projeksiyon (sonuclar/h26-uygulama.md §Bütçe)
GOMME_DK = {"enron": 30.0, "amzcf": 10.0, "imdb": 30.0}
KURAL = json.dumps({"nan_kes": True, "min_adim": 1, "sabit_sn": 600, "ilerleme_zorunlu_sn": 300})
ETIKET = {"rastgele": "H26 baseline (SetFit rastgele 8/sinif, sample_dataset; N=8, mpnet, grad-ckpt) — Aile 7 (test kilitli, acilis-5)",
          "kmeans": "H26 kmeans (sinif ici %50 alt orneklem, k=8 KMeans, merkeze en yakin; N=8, mpnet, grad-ckpt) — Aile 7 (test kilitli, acilis-5)"}
KOL = {"rastgele": "baseline", "kmeans": "kmeans"}

ACIKLAMA = ("ÖN-KAYIT H26 (Aile 7; S-D). hipotezler/H26.md (sha256 " + KART_SHA[:8] + "…, 2026-10-14) mtime'ından SONRA, "
            "hiçbir H26 koşumundan ÖNCE yazıldı (scripts/kuyruk_h26_yaz.py). test_kilitli.json / preds_test_kilitli.csv yazılır "
            "ama OKUNMAZ (açılış-5). amzcf birincil metriği MCC: metrics.json 'val_mcc' (rakip_kos.py, preds_val ile aynı tahmin); "
            "Aşama V kapısı tahlilde. imdb (S-D eki) çıpasız → KAPISIZ: aralik kuralı yok.")
UYARLAMA = ("Ek A birebir; uyarlamalar (sınırlar değişmedi): (1) '3_h26r'/'3_h26k' → her kuyruğun dosyasında '3'; "
            "(2) amzcf val_macro_f1 [0.45, 0.95] 'ikincil_aralik'+'varyant' beklenti_kontrol.py'de desteklenmediği için kartın izniyle "
            "'_tek_kosum'a taşındı; (3) enron tek koşum alt 0.469 = val çoğunluk 0.519 − 0.05 (kart: manifest önseline göre güncellenir); "
            "(4) imdb tek koşum alt 0.452 = val çoğunluk 0.502 − 0.05, üst 1.0 (KIRMIZI tanımsız), _alan enron ile aynı; "
            "(5) min_kosum S-D: 60.")

ORTAK3 = [
    {"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
    {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096, "kaynak": "v2-plan §3 genel"},
    {"tur": "ikincil_aralik", "metrik": "max_seq_length", "alt": 256, "ust": 256},
    {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
    {"tur": "ikincil_aralik", "metrik": "n_shot", "alt": 8, "ust": 8},
    {"tur": "ikincil_aralik", "metrik": "govde_adim", "alt": 40, "ust": 40},
    {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "v2-plan §3"},
]


def asama1(kol):
    return {
        "aciklama": f"DUMAN --hizli duman_{kol}_{{enron,amzcf}} s0 (yeni veri adları + şema + süre projeksiyonu)",
        "kurallar": [
            {"tur": "sonlu"},
            {"tur": "min_kosum", "n": 2},
            {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"},
            {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 1, "ust": 1},
            {"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
            {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096, "kaynak": "v2-plan §3 genel"},
            {"tur": "ikincil_aralik", "metrik": "max_seq_length", "alt": 256, "ust": 256},
            {"tur": "ikincil_aralik", "metrik": "sinif_sayisi", "alt": 2, "ust": 2},
        ]}


def alan(kol, v):
    d = {"hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 16, "govde_adim": 40, "max_seq_length": 256,
         "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 80 if v == "amzcf" else 400]}
    return ({"tani.strateji": "kmeans"} | d) if kol == "kmeans" else d


def tek(kol):
    p = KOL[kol]
    return {
        f"duman_{p}_enron": {"alt": 0.0, "ust": 1.0},
        f"duman_{p}_amzcf": {"alt": 0.0, "ust": 1.0},
        f"{p}_enron": {"alt": 0.469, "ust": 0.990, "kaynak": "alt: val çoğunluk 519/1000 − 0.05 (Ek A kuralı, data_manifest_v3); üst: KIRMIZI tam veri FT 0.990 (T2)"},
        f"{p}_amzcf": {"alt": 0.0, "ust": 0.995, "val_macro_f1_alt": 0.45, "val_macro_f1_ust": 0.95,
                       "kaynak": "Ek A; val_macro_f1 [0.45, 0.95] Ek A 'ikincil_aralik' satırından taşındı (sabit tahmin makro-F1 ≈ 0.474 → teşhis; ölçüm geçerli)"},
        f"{p}_imdb": {"alt": 0.452, "ust": 1.0, "kaynak": "S-D: alt = val çoğunluk 502/1000 − 0.05 (Ek A kuralının mekanik uygulaması); üst: kartta KIRMIZI yok (çıpasız, kapısız)"},
    }


BEK_R = {
    "metrik": "val_accuracy", "yon": "max",
    "_aciklama": ACIKLAMA + " h26-r: duman 2 + baseline_{enron,amzcf,imdb} s0–19 (60). Aşama 3 sonunda Aşama V (val) replikasyon kapısı: "
                 "enron val_accuracy YEŞİL [0.8635, 0.9385] SARI [0.826, 0.976]; amzcf val_mcc YEŞİL [0.2905, 0.5155] SARI [0.178, 0.628]; imdb kapısız.",
    "_butce_secenegi": "S-D — KULLANICI KARARI 2026-10-15 19:41 (hiçbir H26 verisi/sonucu görülmeden). k = 3 → Holm3, sayım 2/2.",
    "_uyarlama": UYARLAMA,
    "_donanim": "yerel GTX 1650",
    "_beklenti_merkez": {"baseline_enron": [0.90, 0.86, 0.93],
                         "baseline_amzcf": {"val_mcc": [0.40, 0.30, 0.50], "val_accuracy": [0.84, 0.75, 0.92]}},
    "_tek_kosum": tek("rastgele"),
    "_alan": {f"baseline_{v}": alan("rastgele", v) for v in VERI},
    "asama": {
        "1": asama1("baseline"),
        "3": {
            "aciklama": "TAM baseline_{enron,amzcf,imdb} s0–19 = 60 (kuyruk h26-r; S-D). Sonunda Aşama V replikasyon kapısı (karttaki pencereler; amzcf val_mcc).",
            "kurallar": [
                {"tur": "sonlu"},
                {"tur": "min_kosum", "n": 60},
                {"tur": "aralik", "varyant": "baseline_enron", "alt": 0.826, "ust": 0.976, "kaynak": "H26 Aşama V SARI penceresi (Tunstall 2022 T2 90.1 ± 3.4; tolerans 0.05 × 1.5)"},
                {"tur": "aralik", "varyant": "baseline_amzcf", "alt": 0.50, "ust": 0.97, "kaynak": "mekanik: doğruluk sabit tahmin ≈ 0.90; asıl kapı MCC [0.178, 0.628] tahlilde"},
                *ORTAK3,
                {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 400, "kaynak": "2 × tahmin (enron 186 s); veri başına sınır '_alan'da"},
            ]}}}

BEK_K = {
    "metrik": "val_accuracy", "yon": "max",
    "_aciklama": ACIKLAMA + " h26-k: duman 2 + kmeans_{enron,amzcf,imdb} s0–19 (60); yalnız Aşama V GEÇTİ/SARI-onaylı veriler "
                 "(kapıyı geçemeyen veri k-kuralıyla kuyruktan çıkarılırsa min_kosum şefçe düşülür, sınırlar değişmez).",
    "_butce_secenegi": "S-D — KULLANICI KARARI 2026-10-15 19:41. k = 3 → Holm3.",
    "_uyarlama": UYARLAMA,
    "_donanim": "yerel GTX 1650",
    "_beklenti_merkez": {"kmeans_enron": [0.91, 0.86, 0.94],
                         "kmeans_amzcf": {"val_mcc": [0.43, 0.30, 0.55], "val_accuracy": [0.85, 0.75, 0.92]}},
    "_tek_kosum": tek("kmeans"),
    "_alan": {f"kmeans_{v}": alan("kmeans", v) for v in VERI},
    "asama": {
        "1": asama1("kmeans"),
        "3": {
            "aciklama": "TAM kmeans_{enron,amzcf,imdb} s0–19 = 60 (kuyruk h26-k; S-D; yalnız Aşama V GEÇTİ/SARI-onaylı veriler)",
            "kurallar": [
                {"tur": "sonlu"},
                {"tur": "kollar_farkli"},
                {"tur": "min_kosum", "n": 60},
                {"tur": "aralik", "varyant": "kmeans_enron", "alt": 0.776, "ust": 0.961, "kaynak": "alt: baseline SARI alt 0.826 − 0.05 (boru hattı alt sınırı); üst: SetFit N=64 0.961 (görülmemiş b, İNCELE)"},
                {"tur": "aralik", "varyant": "kmeans_amzcf", "alt": 0.50, "ust": 0.97, "kaynak": "mekanik; asıl üst sınır MCC 0.619 (N=64) tahlilde"},
                *ORTAK3,
                {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 400, "kaynak": "2 × tahmin"},
            ]}}}

BEK_G0 = {
    "metrik": "n_onbellek", "yon": "max",
    "_aciklama": "ÖN-KAYIT h26-g0 (H26 kart sırası: h26-g0 → duman → h26-r): enron, amzcf, imdb MPNet gömme önbelleği "
                 "(varyantlar/_ortak/gomme.py kur, DEĞİŞTİRİLMEDEN; v2-g0-yerel emsali). Kademeli değil (tek aşama). Önbellek varsa "
                 "yeniden kurulmaz; npz sha256 metrics.json'a yazılır ve h26-k boyunca sabit kalır. Havuz > 20000 (enron, imdb): "
                 "ana_idx 20k (RandomState 1234) ∪ ref 2000 = 20000 (ref ⊂ ana; CPU'da önceden hesaplandı).",
    "asama": {"3": {"aciklama": "3 önbellek", "kurallar": [
        {"tur": "sonlu"},
        {"tur": "min_kosum", "n": 3},
        {"tur": "aralik", "varyant": "gomme_enron", "alt": 20000, "ust": 20000, "kaynak": "data_manifest_v3 havuz 27156 > 20000 → gomme.ana_idx 20k ∪ ref_idx 2000 (CPU hesabı 20000)"},
        {"tur": "aralik", "varyant": "gomme_amzcf", "alt": 4497, "ust": 4497, "kaynak": "data_manifest_v3 havuz boyu 4497 (tam havuz)"},
        {"tur": "aralik", "varyant": "gomme_imdb", "alt": 20000, "ust": 20000, "kaynak": "data_manifest_v3 havuz 23781 > 20000 → 20k ∪ ref (CPU hesabı 20000)"},
    ]}}}


def ekle(ad, varyant, seed, asama, etiket, zaman, kural, govde, ebeveyn=None):
    cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", ad, "--varyant", varyant, "--seed", str(seed),
           "--etiket", etiket, "--gpu-zorunlu", "--asama", str(asama), "--zaman-siniri-dk", str(zaman)]
    if ad != "h26-g0":
        cmd += ["--hipotez", "H26"]
    if ebeveyn:
        cmd += ["--ebeveyn", ebeveyn]
    if kural:
        cmd += ["--kural", kural]
    cmd += ["--", PY] + govde + ["--out", "{RUN_DIR}/metrics.json"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"ekle hatası ({ad} {varyant} s{seed}): {r.stderr}")


def kol_kuyrugu(ad, secim, bek):
    p = KOL[secim]
    for v in DUMAN_VERI:
        ekle(ad, f"duman_{p}_{v}", 0, 1, ETIKET[secim] + " DUMAN --hizli", 8.0, KURAL,
             [RK, "--veri", v, "--seed", "0", "--n", "8", "--secim", secim, "--hizli", "--grad-ckpt"],
             ebeveyn=None if secim == "rastgele" else f"baseline_{v}/s0 (duman, h26-r)")
    for v in VERI:
        for s in SEED:
            ekle(ad, f"{p}_{v}", s, 3, ETIKET[secim], ZAMAN_DK[v], KURAL,
                 [RK, "--veri", v, "--seed", str(s), "--n", "8", "--secim", secim, "--grad-ckpt"],
                 ebeveyn=None if secim == "rastgele" else f"baseline_{v}/s{s} (h26-r; tek değişken --secim)")


# ───────────── h26-teyit (deney-yürütücü eki 2026-10-16; yukarıdaki üç kuyruğun davranışı DEĞİŞMEDİ) ─────────────
# Kart "Test açma kuralı": A+ determinizm = `baseline_enron-test` s10 ve `kmeans_amzcf-test` s10 ↔ asıl s10:
# val bit-bit, preds_val.csv ve preds_test_kilitli.csv bayt SHA-256 (içerik okunmaz). Bütçe: "Teyit (2 `-test` koşum) ≈ 0.1 sa".
# Komut asıl kuyruk satırından BİREBİR kopyalanır (yalnız --out farklı). Teyit asılla aynı donanımda (yerel GTX 1650) ve
# asıl kuyruk (h26-k) BİTTİKTEN sonra koşulur. Bit-bit eşitlik bağlayıcı olarak `v2_test_ac_h26.py hash-teyit` ve
# `denetim_h26_kosum.py` (g)'de sınanır; asıl kmeans_amzcf s10 bu dosya yazılırken henüz koşulmadığından beklentide
# asılın val değeri YOK (v2-teyit-yerel emsalindeki 'aralik alt=ust' satırı yerine mekanik sınır + '_teyit' eşlemesi).
TEYIT = [("baseline_enron", 10, "h26-r"), ("kmeans_amzcf", 10, "h26-k")]


def _asil_satir(kuyruk, varyant, seed):
    satir = [json.loads(l) for l in open(WS / "kuyruk" / f"{kuyruk}.jsonl", encoding="utf-8") if l.strip()]
    s = [d for d in satir if d["varyant"] == varyant and int(d["seed"]) == seed]
    if len(s) != 1:
        raise SystemExit(f"HATA: {kuyruk}.jsonl içinde {varyant} s{seed} satırı {len(s)} adet (1 beklenir)")
    return s[0]


def teyit_yaz(ad="h26-teyit"):
    bp, qp = WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{ad}.jsonl"
    if bp.exists() or qp.exists():
        print("VAR (üzerine yazılmaz):", ad)
        return 1
    tk_r, tk_k, al_r, al_k = tek("rastgele"), tek("kmeans"), BEK_R["_alan"], BEK_K["_alan"]
    TK, AL, TM, kur, satirlar = {}, {}, {}, [], []
    for var, s, kq in TEYIT:
        q = _asil_satir(kq, var, s)
        komut = list(q["komut"])
        i = komut.index("--out")
        govde = komut[:i]                                    # yorumlayıcı + argümanlar, --out hariç (aşağıda --out eklenir)
        tv = f"{var}-test"
        TK[tv] = (tk_r | tk_k)[var]
        AL[tv] = (al_r | al_k)[var]
        TM[f"{tv}/s{s}"] = f"{var}/s{s}"
        kur.append({"tur": "aralik", "varyant": tv, "alt": TK[tv]["alt"], "ust": TK[tv]["ust"],
                    "kaynak": f"mekanik: asıl {var} '_tek_kosum' sınırı ({kq}.beklenti.json); bit-bit eşitlik hash-teyit + denetim (g)'de"})
        satirlar.append((tv, s, q, govde, kq))
    B = {
        "metrik": "val_accuracy", "yon": "max",
        "_aciklama": ("ÖN-KAYIT h26-teyit (H26 A+ determinizm; kart 'Test açma kuralı'). Asıl kuyruklar h26-r/h26-k'dan SONRA koşulur; "
                      "komutlar asıl satırla birebir (yalnız --out). test_kilitli.json / preds_test_kilitli.csv yazılır ama OKUNMAZ; "
                      "eşitlik yalnız bayt SHA-256 ile (scripts/v2_test_ac_h26.py hash-teyit). Yazan: scripts/kuyruk_h26_yaz.py --teyit."),
        "_kart_sha256": KART_SHA,
        "_donanim": "yerel GTX 1650 (asılla aynı)",
        "_teyit": TM,
        "_teyit_kuyruk": {f"{v}/s{s}": kq for v, s, kq in TEYIT},
        "_teyit_notu": ("Bağlayıcı eşitlik: val_accuracy, val_macro_f1, val_mcc bit-bit; preds_val.csv SHA-256; secim.json havuz_idx; "
                        "komut (--out hariç); donanım; preds_test_kilitli.csv bayt SHA-256 (içerik okunmaz) → v2_test_ac_h26.py hash-teyit. "
                        "'kollar_farkli' KONMADI (iki teyit farklı veri). 'aralik' alt=ust konmadı: asıl kmeans_amzcf s10 bu dosya yazılırken yoktu."),
        "_tek_kosum": TK,
        "_alan": AL,
        "asama": {"3": {"aciklama": "A+ teyit — 2 koşum (baseline_enron-test s10, kmeans_amzcf-test s10)",
                        "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 2}] + kur + ORTAK3}},
    }
    bp.write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
    print("beklenti →", bp)
    for tv, s, q, govde, kq in satirlar:
        v = tv.replace("-test", "").split("_", 1)[1]
        cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", ad, "--varyant", tv, "--seed", str(s),
               "--etiket", f"H26 A+ determinizm teyidi: {tv[:-5]} s{s} ({kq}) birebir yeniden kosum (yalniz --out farkli)",
               "--gpu-zorunlu", "--asama", "3", "--zaman-siniri-dk", str(ZAMAN_DK[v]), "--hipotez", "H26",
               "--ebeveyn", f"{tv[:-5]}/s{s} ({kq})", "--kural", q["kural"], "--", PY] + govde[1:] + ["--out", "{RUN_DIR}/metrics.json"]
        if govde[0] != PY:
            raise SystemExit(f"HATA: asıl yorumlayıcı {govde[0]} ≠ {PY}")
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"ekle hatası ({ad} {tv} s{s}): {r.stderr}")
    # komut birebirliği (yazılandan geri okunarak)
    kq_ad = {f"{v}-test": kq for v, _, kq in TEYIT}
    for d in (json.loads(l) for l in open(qp, encoding="utf-8") if l.strip()):
        q = _asil_satir(kq_ad[d["varyant"]], d["varyant"].replace("-test", ""), int(d["seed"]))
        if d["komut"] != q["komut"] or d["kural"] != q["kural"]:
            raise SystemExit(f"HATA: {d['varyant']} komut/kural asıl satırdan farklı")
    n = sum(1 for _ in open(qp, encoding="utf-8"))
    print(f"{ad}: {n} satır (komut + kural asıl satırlarla birebir)")
    return 0


def main():
    if "--teyit" in sys.argv[1:]:
        return teyit_yaz()
    hedef = {"h26-g0": BEK_G0, "h26-r": BEK_R, "h26-k": BEK_K}
    for ad in hedef:
        for uz in (".beklenti.json", ".jsonl"):
            if (WS / "kuyruk" / f"{ad}{uz}").exists():
                print("VAR (üzerine yazılmaz):", WS / "kuyruk" / f"{ad}{uz}")
                return 1
    for ad, b in hedef.items():
        (WS / "kuyruk" / f"{ad}.beklenti.json").write_text(json.dumps(b, ensure_ascii=False, indent=2), encoding="utf-8")
    for v in VERI:
        ekle("h26-g0", f"gomme_{v}", 0, 3, "H26 gomme onbellegi (varyantlar/_ortak/gomme.py kur; mpnet @6cc9279)", GOMME_DK[v], None,
             [GK, "--veri", v])
    kol_kuyrugu("h26-r", "rastgele", BEK_R)
    kol_kuyrugu("h26-k", "kmeans", BEK_K)
    for ad in hedef:
        n = sum(1 for _ in open(WS / "kuyruk" / f"{ad}.jsonl", encoding="utf-8"))
        print(f"{ad}: {n} satır")
    return 0


if __name__ == "__main__":
    sys.exit(main())
