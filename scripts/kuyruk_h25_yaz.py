# -*- coding: utf-8 -*-
"""H25 kuyruğu `h25-yerel` + beklenti dosyası (hipotezler/H25.md "Uygulama notu", "Ek A"; bütçe S-D).
Deney-yürütücü yazar, koşum BAŞLATMAZ (şef başlatır). Var olan dosyanın üzerine yazılmaz.

Bütçe seçeneği S-D (kullanıcı kararı, orkestrasyon_durumu.md "2026-10-14 07:46"): havuzkm + havuztc ×
{emotion, ttc4900, ng20, dbpedia14} × s0–9 = 80 tam + duman 2.
Beklenti: Ek A'dan birebir; kartın izniyle yalnız varyant listesi ve min_kosum S-D'ye göre değişir, sınırlar değişmez.
  havuztc_ng20: Ek A'nın sınır KAYNAKLARI ng20 için (çoğunluk − 0.05 / KIRMIZI 0.85 / baseline − 0.10 / H19 (b) 0.77) aynen;
               egitim_sure_sn üstü Ek A kuralıyla 2 × ölçülmüş typiclust_ng20 toplam_sure_sn (2039.6) = 4079.2.
  dbpedia14: kartta H25 için türetilmiş sınır YOK → beklenti dosyasına satır EKLENMEDİ (şef kararı; rapor edildi).
Komut gövdesi v2 kol kuyruklarıyla birebir (--n 8 --grad-ckpt); değişen yalnız --secim.
Canlı kural: nan_kes / sabit_sn / ilerleme_zorunlu_sn v2 ile aynı; alt_sinir = Ek A `_tek_kosum` alt (duman: alt 0.0 → yok;
dbpedia14: Ek A satırı yok → yok).
Kullanım: python scripts/kuyruk_h25_yaz.py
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
SK = Path(__file__).resolve().parents[1] / "tools"
AD = "h25-yerel"

SIRA = [("havuzkm", "emotion"), ("havuztc", "emotion"), ("havuzkm", "ttc4900"), ("havuztc", "ttc4900"),
        ("havuzkm", "ng20"), ("havuztc", "ng20"), ("havuzkm", "dbpedia14"), ("havuztc", "dbpedia14")]
ZAMAN_DK = {"emotion": 10.0, "dbpedia14": 25.0, "ttc4900": 30.0, "ng20": 70.0}  # v2 kol kuyruklarıyla aynı
TEK_ALT = {"emotion": 0.302, "ttc4900": 0.1015, "ng20": 0.004}  # Ek A _tek_kosum alt (çoğunluk − 0.05)
EBEVEYN = {"havuzkm": ("kmeans", "v2-k-yerel"), "havuztc": ("typiclust", "v2-t1-yerel")}
ETIKET = {"havuzkm": "H25 havuzkm (sinif-kosulsuz havuz k-means k=C*N, merkeze en yakin; etiket secimden sonra; N=8, mpnet, grad-ckpt) — VAL Aile 6",
          "havuztc": "H25 havuztc (sinif-kosulsuz TypiClust, havuzkm ile ayni alt orneklem+kumeler; kume ici max kNN tipiklik; grad-ckpt) — VAL Aile 6b"}

BEKLENTI = {
    "metrik": "val_accuracy",
    "yon": "max",
    "_aciklama": "ÖN-KAYIT H25 (Aile 6; kuyruk h25-yerel; S-D: havuzkm + havuztc × {emotion, ttc4900, ng20, dbpedia14}, s0–9 = 80 + duman 2). hipotezler/H25.md (2026-10-14) mtime'ından SONRA, hiçbir havuz düzeyi seçim koşumundan ÖNCE yazılır. YALNIZ VAL; test_kilitli.json / preds_test_kilitli.csv yazılır ama OKUNMAZ (açılış yok). Ebeveyn kollar (kmeans, baseline, typiclust s0–9) bu kuyrukta KOŞMAZ; U/V/Π ve 'baseline − 10 puan' alt sınırı tahlilde kartın kuralıyla.",
    "_butce_secenegi": "S-D — KULLANICI KARARI 2026-10-14 07:46 (orkestrasyon_durumu.md; hiçbir H25 sonucu/önizlemesi görülmeden). k = 4 → Holm(8), toplu 40 değer; 6b k_T = 4.",
    "_sd_uyarlamasi": "Ek A (S-A) birebir; kartın 'Uygulama notu' izniyle yalnız varyant listesi ve min_kosum değişti, sınırlar DEĞİŞMEDİ. Eklenen havuztc_ng20 satırları Ek A'nın ng20 sınırlarıyla aynıdır (kartın (b)/KIRMIZI eşikleri 'herhangi bir havuz kolu' için); _alan egitim_sure_sn üstü Ek A kuralıyla 2 × typiclust_ng20 2039.6 = 4079.2 (aşama 3 genel ikincil sınır 4076.8 değişmedi). _beklenti_merkez'e havuztc_ng20 eklenmedi (kartta merkez yok).",
    "_dbpedia14_notu": "havuzkm_dbpedia14 / havuztc_dbpedia14 (20 koşum) kuyrukta VAR, bu dosyada sınır satırı YOK: H25 kartında dbpedia14 için türetilmiş beklenti/eşik bulunmuyor (Ek A, (b) ve KIRMIZI yalnız emotion/ttc4900/ng20). Uydurulmadı; şef kararı bekleniyor. Aşama 3 'aralik' kuralları varyanta bağlı olduğundan dbpedia14 koşumları yalnız sonlu / kollar_farkli / min_kosum / genel ikincil kurallarla sınanır.",
    "_donanim": "yerel GTX 1650",
    "_beklenti_merkez": {
        "havuzkm_emotion": [0.523, 0.46, 0.60],
        "havuzkm_ttc4900": [0.562, 0.51, 0.62],
        "havuzkm_ng20": [0.619, 0.59, 0.65],
        "havuztc_emotion": [0.50, 0.43, 0.57],
        "havuztc_ttc4900": [0.565, 0.50, 0.62]
    },
    "_tek_kosum": {
        "duman_havuzkm_emotion": {"alt": 0.0, "ust": 1.0},
        "duman_havuztc_emotion": {"alt": 0.0, "ust": 1.0},
        "havuzkm_emotion": {"alt": 0.302, "ust": 0.926},
        "havuztc_emotion": {"alt": 0.302, "ust": 0.926},
        "havuzkm_ttc4900": {"alt": 0.1015, "ust": 0.97},
        "havuztc_ttc4900": {"alt": 0.1015, "ust": 0.97},
        "havuzkm_ng20": {"alt": 0.004, "ust": 0.85},
        "havuztc_ng20": {"alt": 0.004, "ust": 0.85}
    },
    "_alan": {
        "havuzkm_emotion": {"tani.strateji": "havuzkm", "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 48, "govde_adim": 120, "max_seq_length": 256, "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 187.2]},
        "havuztc_emotion": {"tani.strateji": "havuztc", "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 48, "govde_adim": 120, "max_seq_length": 256, "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 180.4]},
        "havuzkm_ttc4900": {"tani.strateji": "havuzkm", "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 56, "govde_adim": 140, "max_seq_length": 256, "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 1442.6]},
        "havuztc_ttc4900": {"tani.strateji": "havuztc", "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 56, "govde_adim": 140, "max_seq_length": 256, "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 1440.4]},
        "havuzkm_ng20": {"tani.strateji": "havuzkm", "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 160, "govde_adim": 400, "max_seq_length": 256, "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 4076.8]},
        "havuztc_ng20": {"tani.strateji": "havuztc", "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 160, "govde_adim": 400, "max_seq_length": 256, "num_iterations": 20, "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, 4079.2]}
    },
    "asama": {
        "1": {
            "aciklama": "DUMAN --hizli duman_havuz{km,tc}_emotion s0 (yeni seçim kodu + şema + boş sınıf yolu)",
            "kurallar": [
                {"tur": "sonlu"},
                {"tur": "min_kosum", "n": 2},
                {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"},
                {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 1, "ust": 1},
                {"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
                {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096, "kaynak": "v2-plan §3 genel"},
                {"tur": "ikincil_aralik", "metrik": "max_seq_length", "alt": 256, "ust": 256}
            ]
        },
        "3": {
            "aciklama": "TAM havuzkm_{emotion,ttc4900,ng20,dbpedia14} + havuztc_{emotion,ttc4900,ng20,dbpedia14} s0–9 = 80 (S-D)",
            "kurallar": [
                {"tur": "sonlu"},
                {"tur": "kollar_farkli"},
                {"tur": "min_kosum", "n": 80},
                {"tur": "aralik", "varyant": "havuzkm_emotion", "alt": 0.3853, "ust": 0.762, "kaynak": "alt: baseline_emotion s0–19 val ort 0.4853 − 0.10 (H25 boru hattı alt sınırı); üst: H19 (b) 0.762 SetFit N=64 (İNCELE)"},
                {"tur": "aralik", "varyant": "havuztc_emotion", "alt": 0.3853, "ust": 0.762, "kaynak": "aynı"},
                {"tur": "aralik", "varyant": "havuzkm_ttc4900", "alt": 0.4415, "ust": 0.934, "kaynak": "alt: baseline_ttc4900 s0–19 val ort 0.5415 − 0.10; üst: H19 (b) 0.934 (İNCELE)"},
                {"tur": "aralik", "varyant": "havuztc_ttc4900", "alt": 0.4415, "ust": 0.934, "kaynak": "aynı"},
                {"tur": "aralik", "varyant": "havuzkm_ng20", "alt": 0.4788, "ust": 0.77, "kaynak": "alt: baseline_ng20 s0–19 val ort 0.5788 − 0.10; üst: H19 (b) 0.77 (İNCELE)"},
                {"tur": "aralik", "varyant": "havuztc_ng20", "alt": 0.4788, "ust": 0.77, "kaynak": "aynı (havuzkm_ng20 ile aynı kaynak; S-D eklemesi, sınır değişmedi)"},
                {"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
                {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096, "kaynak": "v2-plan §3 genel"},
                {"tur": "ikincil_aralik", "metrik": "max_seq_length", "alt": 256, "ust": 256},
                {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
                {"tur": "ikincil_aralik", "metrik": "n_shot", "alt": 8, "ust": 8},
                {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "v2-plan §3"},
                {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 4076.8, "kaynak": "2 × ölçülmüş toplam_sure_sn; veri başına sınır '_alan'da"}
            ]
        }
    }
}


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ebeveyn_run(varyant, seed, kuyruk):
    """Yalnız config.json + .done okunur (metrik okunmaz)."""
    bul = []
    for d in (WS / "runs").glob(f"*_{varyant}_s{seed}"):
        c, dn = d / "config.json", d / ".done"
        if c.exists() and dn.exists():
            cfg = _j(c)
            if cfg.get("varyant") == varyant and cfg.get("kuyruk") == kuyruk and str(cfg.get("seed")) == str(seed) \
                    and _j(dn).get("rc") == 0 and int(cfg.get("asama", 3)) == 3:
                bul.append(d.name)
    if len(bul) != 1:
        raise SystemExit(f"ebeveyn {varyant} s{seed} ({kuyruk}): {len(bul)} koşum")
    return bul[0]


def kural(v, duman):
    k = {"nan_kes": True, "min_adim": 1}
    if not duman and v in TEK_ALT and TEK_ALT[v] > 0:
        k["alt_sinir"] = {"val_accuracy": TEK_ALT[v]}
    k.update({"sabit_sn": 600, "ilerleme_zorunlu_sn": 300})
    return json.dumps(k)


def ekle(varyant, seed, asama, ebeveyn, etiket, zaman, kr, args):
    cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", AD, "--varyant", varyant, "--seed", str(seed),
           "--etiket", etiket, "--hipotez", "H25", "--ebeveyn", ebeveyn, "--gpu-zorunlu", "--asama", str(asama),
           "--zaman-siniri-dk", str(zaman), "--kural", kr, "--", PY, RK] + args + ["--out", "{RUN_DIR}/metrics.json"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"ekle hatası: {r.stderr}")


def main():
    bp, qp = WS / "kuyruk" / f"{AD}.beklenti.json", WS / "kuyruk" / f"{AD}.jsonl"
    if bp.exists() or qp.exists():
        print("VAR (üzerine yazılmaz):", bp if bp.exists() else qp)
        return 1
    bp.write_text(json.dumps(BEKLENTI, ensure_ascii=False, indent=2), encoding="utf-8")
    print("beklenti yazıldı:", bp)
    for kol in ("havuzkm", "havuztc"):
        ekle(f"duman_{kol}_emotion", 0, 1, f"{EBEVEYN[kol][0]}_emotion/s0 (duman)", ETIKET[kol] + " DUMAN --hizli", 8.0,
             kural("emotion", True),
             ["--veri", "emotion", "--seed", "0", "--n", "8", "--secim", kol, "--hizli", "--grad-ckpt"])
    for kol, v in SIRA:
        ek, kq = EBEVEYN[kol]
        for s in range(10):
            rid = ebeveyn_run(f"{ek}_{v}", s, kq)
            ekle(f"{kol}_{v}", s, 3, f"{rid} ({ek}_{v}/s{s}, {kq})", ETIKET[kol], ZAMAN_DK[v], kural(v, False),
                 ["--veri", v, "--seed", str(s), "--n", "8", "--secim", kol, "--grad-ckpt"])
    n = sum(1 for _ in open(qp, encoding="utf-8"))
    print(f"{AD}: {n} satır")
    return 0


if __name__ == "__main__":
    sys.exit(main())
