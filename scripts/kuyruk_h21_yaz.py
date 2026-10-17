# -*- coding: utf-8 -*-
"""H21 (v2 Basamak 2, gövde aktarımı) kuyrukları + ön-kayıtlı beklentiler (deney-yürütücü; koşum BAŞLATMAZ, şef başlatır).
Beklenti dosyaları kuyruk satırlarından ÖNCE, kart hipotezler/H21.md mtime'ından SONRA ve hiçbir v2-gd/v2-g koşumundan ÖNCE
yazılır; var olan dosyanın üzerine yazılmaz. Satırlar SK/kuyruk.py `ekle` ile eklenir.

  v2-gd : gövde ön-uçuşu (kart kural 0a) — onucus_<b>_baseline_<v> s0, tam protokol, 7 satır, tek aşama (2).
          Kapı ELLE: beklenti_kontrol.py --kuyruk v2-gd --asama 2  +  varyantlar/h21/denetim_h21.py --kuyruk v2-gd --asama 2.
          İHLAL eden hücre v2-g'ye GİRMEZ (kmeans görülmeden); o zaman v2-g yerine
          `python scripts/kuyruk_h21_yaz.py --ad v2-g-v2 --disla <b>_<v> ...` ile yeni kuyruk yazılır.
  v2-g  : aşama 2 = 7 hücre × {baseline, kmeans} × s0 (14; otomatik kapı) → aşama 3 = s1–9 (126) + 2 teyit = 128.
Kullanım: python scripts/kuyruk_h21_yaz.py [--yalniz v2-gd|v2-g] [--ad v2-g] [--disla bge_emotion ...]"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
WSF = str(WS).replace("\\", "/")
PY = f"{WSF}/env/.venv/Scripts/python.exe"
RK = f"{WSF}/scripts/rakip_kos.py"
KQ = WS / "tools" / "kuyruk.py"
sys.path.insert(0, str(WS / "varyantlar" / "h21"))
from secim_denetimi_h21 import h19_kosum  # noqa: E402

# Hücreler (kart: 7) — (kısa ad, --govde, veri)
HUCRELER = [("bge", "bge_small", "banking77"), ("bge", "bge_small", "emotion"), ("bge", "bge_small", "dbpedia14"),
            ("e5", "e5_small", "banking77"), ("e5", "e5_small", "emotion"), ("e5", "e5_small", "dbpedia14"),
            ("mminilm", "mminilm12", "ttc4900")]
REV = {"bge_small": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "e5_small": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
       "mminilm12": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"}
ONEK = {"bge_small": None, "e5_small": "query: ", "mminilm12": None}
HAVUZ = {"bge_small": "cls", "e5_small": "mean", "mminilm12": "mean"}           # modelin ST yapılandırması (1_Pooling/config.json)
NORM = {"bge_small": 1, "e5_small": 1, "mminilm12": 0}                          # modules.json'da Normalize modülü
SEQ = {"bge_small": 256, "e5_small": 256, "mminilm12": 128}                     # kart: bge/e5 256, mMiniLM 128
PARAM = {"bge_small": [33.0e6, 33.7e6], "e5_small": [33.0e6, 33.7e6], "mminilm12": [117.0e6, 118.3e6]}  # duman ölçümü 33.36M / 117.65M
C = {"emotion": 6, "dbpedia14": 14, "ttc4900": 7, "banking77": 77}
COGUNLUK = {"emotion": 0.352, "banking77": 19 / 999, "dbpedia14": 0.072, "ttc4900": 55 / 363}   # data_manifest_v2 (val)
KIRMIZI = {"banking77": 0.9057, "emotion": 0.926, "dbpedia14": 0.99, "ttc4900": 0.97}            # v2-plan §3 tek koşum → DUR
MUTLAK = {"banking77": 0.872, "emotion": 0.762, "dbpedia14": 0.973, "ttc4900": 0.934}            # H19 (b) = H21 kart mutlak tavanlar
# H19 MPNet val (s0–9; runs/ ve runs_kaggle/b77a; 2026-10-13 ölçüldü — yalnız val): kmeans ortalaması (kart "+3 puan" kuralı)
# ve eşli kmeans−baseline fark std'si (tek-seed gürültüsü; ön-uçuş yön/tavan toleransı)
H19_KM_ORT = {"banking77": 0.8232, "emotion": 0.5780, "dbpedia14": 0.9728, "ttc4900": 0.5967}
H19_D_SD = {"banking77": 0.0111, "emotion": 0.0750, "dbpedia14": 0.0037, "ttc4900": 0.0650}
G_ALT = {"banking77": 0.005, "emotion": -0.02, "dbpedia14": 0.0, "ttc4900": -0.01}                # kart "Beklenen etki" alt uçları
# Duman (runs/20261012-2354..2358_duman_<b>_baseline_<v>_s0, --hizli, 2 iterasyon) eğitim s/adım → tam projeksiyon
DUMAN_S_ADIM = {("bge_small", "banking77"): 36.82 / 154, ("e5_small", "banking77"): 39.11 / 154,
                ("bge_small", "emotion"): 3.54 / 12, ("e5_small", "emotion"): 3.45 / 12,
                ("bge_small", "dbpedia14"): 15.98 / 28, ("e5_small", "dbpedia14"): 16.47 / 28,
                ("mminilm12", "ttc4900"): 10.39 / 14}
ZAMAN_DK = {"banking77": 20.0, "emotion": 8.0, "dbpedia14": 12.0, "ttc4900": 10.0}
KURAL = json.dumps({"nan_kes": True, "min_adim": 1, "sabit_sn": 600, "ilerleme_zorunlu_sn": 300})  # canlı alt_sinir YOK (v1 tur4f ders 5; v2-teyit rc=95 dersi)
TEYIT = [("e5", "e5_small", "emotion", "kmeans", 5), ("mminilm", "mminilm12", "ttc4900", "baseline", 5)]


def adim(v):
    return int(2.5 * 8 * C[v])


def egitim_ust(g, v, kol):
    return round(2 * (1.03 if kol == "kmeans" else 1.0) * DUMAN_S_ADIM[(g, v)] * adim(v), 1)


def kaynak_yolu(kol, v, s):
    """banking77: H19 Kaggle seçimi (platform eşitlik bozması; varyantlar/_ortak/denetim/secim_denetimi_h21.json)."""
    if v != "banking77":
        return None
    r = h19_kosum(f"{kol}_{v}", s, v)
    assert len(r) == 1, (kol, v, s, r)
    return (r[0] / "secim.json").relative_to(WS).as_posix()


def ebeveyn(kol, v, s):
    r = h19_kosum(f"{kol}_{v}", s, v)
    assert len(r) == 1, (kol, v, s, r)
    return r[0].relative_to(WS).as_posix() if v == "banking77" else r[0].name


def komut(g, v, kol, s):
    args = ["--veri", v, "--seed", str(s), "--n", "8", "--secim", "rastgele" if kol == "baseline" else "kmeans",
            "--govde", g] + (["--onek"] if ONEK[g] else []) + ["--grad-ckpt"]
    ky = kaynak_yolu(kol, v, s)
    if ky:
        args += ["--secim-kaynak", ky]
    return [PY, RK] + args + ["--out", "{RUN_DIR}/metrics.json"]


def alan(g, v, kol):
    a = {"govde": g, "govde_rev": REV[g], "onek": ONEK[g], "havuzlama": HAVUZ[g], "normalize": NORM[g],
         "max_seq_length": SEQ[g], "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 8 * C[v], "govde_adim": adim(v),
         "num_iterations": 20, "body_lr": 2e-05, "secim": "rastgele" if kol == "baseline" else "kmeans",
         "param_sayisi": PARAM[g], "egitim_sure_sn": [1, egitim_ust(g, v, kol)], "secim_sure_sn": [0, 120]}
    if v != "banking77":
        a["secim_kaynak"] = None  # yerel seçim (H19 ile birebir yeniden üretildi); banking77'de yol seed'e bağlı → denetim (d) havuz_idx
    return a


def tek(v):
    return {"alt": round(COGUNLUK[v] + 0.05, 4), "ust": KIRMIZI[v]}


def ekle(ad, varyant, s, asama, eb, etiket, kmt, zaman):
    cmd = [sys.executable, str(KQ), "--kok", str(WS), "ekle", ad, "--varyant", varyant, "--seed", str(s), "--asama", str(asama),
           "--hipotez", "H21", "--ebeveyn", eb, "--etiket", etiket, "--gpu-zorunlu", "--zaman-siniri-dk", str(zaman),
           "--kural", KURAL, "--"] + kmt
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"ekle HATA {varyant} s{s}: {r.stderr[-400:]}")


IK_ORTAK = [{"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
            {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
            {"tur": "ikincil_aralik", "metrik": "n_shot", "alt": 8, "ust": 8},
            {"tur": "ikincil_aralik", "metrik": "num_iterations", "alt": 20, "ust": 20, "kaynak": "H21 kart: H19 ile aynı"},
            {"tur": "ikincil_aralik", "metrik": "val_tek_sinif_orani", "alt": 0.0, "ust": 0.90, "kaynak": "H21 kart kural 0a (tek sınıfa çöküş > %90)"},
            {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "v2-plan §3"}]


def ortak_meta(ad, aciklama):
    return {
        "metrik": "val_accuracy", "yon": "max",
        "_aciklama": aciklama,
        "_kart": "hipotezler/H21.md (2026-10-07 ön-kayıt; üst kısım değiştirilmedi). Kullanıcı kararı 2026-10-12 23:00: H21 TEST ayrı açılış-2'de (bu kuyruklar yalnız val okur; test kilitli dosyalara yazılır, açılış-2'ye kadar OKUNMAZ).",
        "_donanim": "yerel GTX 1650 4 GB (banking77 dahil; H21 karşılaştırması gövde içi eşli, H19 MPNet yalnız betimsel referans)",
        "_secim_notu": ("Kural 0c: havuz_idx = H19 aynı kol + aynı seed. emotion/dbpedia14/ttc4900 (rastgele+kmeans) ve banking77 rastgele "
                        "yerelde H19 ile 70/70 BİREBİR yeniden üretildi; banking77 kmeans 0/10 (∩ 587–606/616; kaggle/README.md: 2 üyeli "
                        "kümelerde platforma bağlı eşitlik bozma) → banking77 satırları --secim-kaynak <H19 secim.json> ile H19 havuz_idx'ini "
                        "kullanır (seçim yine hesaplanır, secim.json'a 'havuz_idx_yerel' olarak yazılır). Denetim: "
                        "varyantlar/_ortak/denetim/secim_denetimi_h21.json + varyantlar/h21/denetim_h21.py (d)."),
        "_dersler": ("(1) Ortalama tavanları yalnız aşama 3 ortalamasına; tek koşum ayrı kapıda (varyantlar/h21/denetim_h21.py: "
                     "'_tek_kosum' alt = çoğunluk + 0.05 [kart 0a], üst = KIRMIZI → DUR; ∩val = ∩test = ∅; havuz_idx = H19; '_alan'). "
                     "(2) 'farkli_seedler_farkli' KONMADI (v1 tur2b yanlış alarmı). (3) Canlı kesicide alt_sinir YOK (v1 tur4f ders 5; "
                     "v2-teyit-yerel rc=95). (4) 'sure_orani' KONMADI: tek referans varyant 7 hücrenin farklı adım sayılarını "
                     "karşılaştıramaz; süre sınırı hücre başına '_alan' egitim_sure_sn (2 × duman projeksiyonu). (5) Kapı yalnız "
                     f"config.kuyruk == {ad} koşumlarını okur; kesilirse {ad}-v2 + scripts/kapi_birlesik.py --yetim-disla."),
    }


def yaz_gd(ad="v2-gd"):
    bp, qp = WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{ad}.jsonl"
    if bp.exists() or qp.exists():
        print("VAR (üzerine yazılmaz):", ad); return 1
    tk, al, kur = {}, {}, []
    for b, g, v in HUCRELER:
        var = f"onucus_{b}_baseline_{v}"
        tk[var] = tek(v)
        al[var] = alan(g, v, "baseline")
        kur.append({"tur": "aralik", "varyant": var, "alt": tk[var]["alt"], "ust": KIRMIZI[v],
                    "kaynak": f"alt: H21 kart kural 0a (val < çoğunluk {COGUNLUK[v]:.4f} + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); "
                              f"üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı {KIRMIZI[v]} → DUR"})
    eg = max(egitim_ust(g, v, "baseline") for _, g, v in HUCRELER)
    B = ortak_meta(ad, (f"ÖN-KAYIT ({ad}: H21 gövde ön-uçuşu, kart kural 0a; 7 satır, tek aşama 2 → kapı ELLE). Kart hipotezler/H21.md "
                        "mtime'ından SONRA, hiçbir v2-gd/v2-g koşumundan ÖNCE yazıldı (2026-10-13). Tam protokol baseline s0 (rastgele, "
                        "N=8, num_iterations 20, grad-ckpt); bu koşumlar SONUÇTA SAYILMAZ. İHLAL → yalnız ilgili hücre v2-g'den çıkarılır "
                        "(kmeans kolu görülmeden; 'gövde-veri uyumsuz' beyanı; k düşer; eşik gevşetilmez). Ölçülen süreler bütçe "
                        "teyidinin (kart: 140 koşum ≈ 6 GPU-sa, 4.5–9) girdisidir."))
    B.update({"_tek_kosum": tk, "_alan": al,
              "asama": {"2": {"aciklama": "Gövde ön-uçuşu: 7 hücre × baseline s0 (tam protokol)",
                              "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 7}] + kur + IK_ORTAK + [
                                  {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 3800, "kaynak": "v2-plan §3: ön-uçuşta > 3800 MB → DUR"},
                                  {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": eg,
                                   "kaynak": "v2-plan §3: < 2 × duman projeksiyonu; hücre başına sınır '_alan'da"}]}}})
    bp.write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
    print("beklenti →", bp)
    for b, g, v in HUCRELER:
        ekle(ad, f"onucus_{b}_baseline_{v}", 0, 2, ebeveyn("baseline", v, 0),
             f"H21 gövde ön-uçuşu (kural 0a): {g} baseline {v} s0 tam protokol (sonuçta sayılmaz)", komut(g, v, "baseline", 0), ZAMAN_DK[v])
    print(f"{ad}: 7 satır (a2=7)")
    return 0


def yaz_g(ad="v2-g", disla=()):
    bp, qp = WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{ad}.jsonl"
    if bp.exists() or qp.exists():
        print("VAR (üzerine yazılmaz):", ad); return 1
    H = [h for h in HUCRELER if f"{h[0]}_{h[2]}" not in disla]
    tk, al, a2, a3 = {}, {}, [], []
    for b, g, v in H:
        for kol in ("baseline", "kmeans"):
            var = f"{b}_{kol}_{v}"
            tk[var] = tek(v)
            al[var] = alan(g, v, kol)
            a2.append({"tur": "aralik", "varyant": var, "alt": tk[var]["alt"], "ust": KIRMIZI[v],
                       "kaynak": f"tek seed (s0): alt H21 kural 0a (çoğunluk {COGUNLUK[v]:.4f} + 0.05); üst v2-plan §3 KIRMIZI {KIRMIZI[v]} → DUR"})
            ust3 = round(min(MUTLAK[v], H19_KM_ORT[v] + 0.03), 4)
            a3.append({"tur": "aralik", "varyant": var, "alt": tk[var]["alt"], "ust": ust3,
                       "kaynak": f"ortalama (s1–9): alt H21 kart 0a düzeyi; üst = min(H19/H21 mutlak tavan {MUTLAK[v]}, H19 MPNet kmeans val "
                                 f"ort s0–9 {H19_KM_ORT[v]} + 0.03) — kart 'Literatürde görülmemiş' (İNCELE; kart (c): TTC çok dilli gövdede "
                                 f"yüksek seviye beklenir, İNCELE teşhisle çözülür, eşik gevşetilmez)"})
        tol = max(2 * H19_D_SD[v], 0.02)
        a2.append({"tur": "yon_vs", "varyant": f"{b}_kmeans_{v}", "referans": f"{b}_baseline_{v}", "beklenen": "+",
                   "en_az": round(G_ALT[v] - tol, 4),
                   "kaynak": f"kart beklenen G alt ucu {G_ALT[v] * 100:+.1f} puan − tek-seed gürültüsü max(2 × H19 MPNet eşli fark std {H19_D_SD[v]}, 0.02)"})
        a2.append({"tur": "tavan", "varyant": f"{b}_kmeans_{v}", "referans": f"{b}_baseline_{v}", "en_cok": round(0.06 + tol, 4),
                   "kaynak": f"kart görülmemiş eşiği G > +6.0 puan + tek-seed gürültüsü max(2 × {H19_D_SD[v]}, 0.02) (yalnız s0)"})
        a3.append({"tur": "tavan", "varyant": f"{b}_kmeans_{v}", "referans": f"{b}_baseline_{v}", "en_cok": 0.06,
                   "kaynak": "H21 kart: herhangi bir hücrede G > +6.0 puan → İNCELE (burada s1–9 ortalaması; s0 dahil kesin G tahlilde)"})
    teyit_map = {}
    for b, g, v, kol, s in TEYIT:
        if f"{b}_{v}" in disla:
            continue
        var = f"{b}_{kol}_{v}-test"
        tk[var] = tek(v)
        al[var] = alan(g, v, kol)
        teyit_map[f"{var}/s{s}"] = f"{b}_{kol}_{v}/s{s}"
    eg = max(egitim_ust(g, v, k) for _, g, v in H for k in ("baseline", "kmeans"))
    n2, n3 = 2 * len(H), 2 * len(H) * 9 + len(teyit_map)
    IK = IK_ORTAK + [{"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096, "kaynak": "v2-plan §3 genel"},
                     {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": eg,
                      "kaynak": "v2-plan §3: < 2 × duman projeksiyonu (kmeans ×1.03); hücre başına sınır '_alan'da"}]
    B = ortak_meta(ad, (f"ÖN-KAYIT ({ad}: H21 tam koşum; {len(H)} hücre × {{baseline, kmeans}} × s0–9 + {len(teyit_map)} teyit = "
                        f"{n2 + n3}). Kart hipotezler/H21.md mtime'ından SONRA, hiçbir v2-gd/v2-g koşumundan ÖNCE yazıldı (2026-10-13). "
                        f"Aşama 2 (s0, {n2}) otomatik kapı; aşama 3 (s1–9 + teyit, {n3}) kapısı ELLE (son aşama). Ön koşul: v2-gd kapısı "
                        f"(kural 0a) GEÇTİ + bütçe teyidi; v2-gd'de düşen hücre varsa bu kuyruk BAŞLATILMAZ, --disla ile yeni ad yazılır. "
                        f"Dışlanan: {list(disla) or 'yok'}."))
    B.update({"_tek_kosum": tk, "_alan": al, "_teyit": teyit_map,
              "_teyit_notu": ("A+ determinizm (kart Bütçe 'Determinizm teyidi 2 koşum'): '<asıl>-test' komutu asılla birebir; asıldan SONRA, "
                              "aynı kuyrukta. Eşitlik (val, F1 bit-bit; preds_val + preds_test_kilitli SHA — içerik okunmaz; havuz_idx) "
                              "denetim_h21.py (g)'de; 'kollar_farkli' bu yüzden aşama 3'e KONMADI (asıl = teyit beklenir)."),
              "asama": {
                  "2": {"aciklama": f"ÖN-UÇUŞ: {len(H)} hücre × {{baseline, kmeans}} × s0 = {n2} (P: çökme yok, sonlu, kollar farklı; E: yön toleranslı)",
                        "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": n2}] + a2 + IK},
                  "3": {"aciklama": f"TAM: s1–9 × {n2} kol-hücre = {n3 - len(teyit_map)} + teyit {len(teyit_map)}",
                        "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": n3}] + a3 + IK}}})
    bp.write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
    print("beklenti →", bp)
    n = 0
    for b, g, v in H:
        for kol in ("baseline", "kmeans"):
            ekle(ad, f"{b}_{kol}_{v}", 0, 2, ebeveyn(kol, v, 0), f"H21 {g} {kol} {v} (secim H19 ile birebir; grad-ckpt) — on-ucus s0",
                 komut(g, v, kol, 0), ZAMAN_DK[v]); n += 1
    for s in range(1, 10):
        for b, g, v in H:
            for kol in ("baseline", "kmeans"):
                ekle(ad, f"{b}_{kol}_{v}", s, 3, ebeveyn(kol, v, s), f"H21 {g} {kol} {v} (secim H19 ile birebir; grad-ckpt)",
                     komut(g, v, kol, s), ZAMAN_DK[v]); n += 1
    for b, g, v, kol, s in TEYIT:
        if f"{b}_{v}" in disla:
            continue
        ekle(ad, f"{b}_{kol}_{v}-test", s, 3, f"{b}_{kol}_{v}/s{s} ({ad})",
             f"H21 A+ determinizm teyidi: {b}_{kol}_{v} s{s} birebir yeniden kosum (yalniz --out farkli)", komut(g, v, kol, s), ZAMAN_DK[v]); n += 1
    print(f"{ad}: {n} satır (a2={n2}, a3={n3})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yalniz", choices=["v2-gd", "v2-g"])
    ap.add_argument("--ad", default=None, help="v2-g yerine yeni ad (düşen hücre sonrası)")
    ap.add_argument("--disla", nargs="*", default=[], help="<b>_<v> (örn. e5_emotion)")
    a = ap.parse_args()
    rc = 0
    if a.yalniz in (None, "v2-gd"):
        rc |= yaz_gd()
    if a.yalniz in (None, "v2-g"):
        rc |= yaz_g(a.ad or "v2-g", tuple(a.disla))
    sys.exit(rc)
