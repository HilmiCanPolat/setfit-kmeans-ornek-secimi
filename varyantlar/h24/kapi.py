# -*- coding: utf-8 -*-
"""H24 kernel-içi kapılar (kart "Öldürme kuralı" (0a)/(0b)/(0d)) — kmeans/typiclust/kcenter kollarından ÖNCE, veri başına.

(0a) ICL işlerlik: icl_baseline_<v> 10-seed val ortalaması ≥ icl_sifir_<v> val − 0.020 VE ≥ çoğunluk + 0.10
     (kart (d): emotion 0.448, ttc4900 0.252, dbpedia14 0.171).
(0b) Biçim: icl_baseline_<v> ortalama geçersiz oranı > 0.10 → "biçim başarısızlığı". Tek koşumda > 0.05 → İNCELE
     (listelenir; kararı engellemez).
(0d) n = 10 baseline (rc=0, metrics.json); eksikse kapı GEÇMEZ ("YETERSİZ SEED": aynı seed yeniden koşulur).
Kapı geçmezse rc=3 → kaggle_kos aynı kuyruğun kalan işlerini (diğer kollar) BAŞLATMAZ (aşama 1 rc≠0 → ENGELLİ).
Okunan: {--runs}/<varyant>_s<seed>/{.done,metrics.json} + (önceki oturumlar) {--ek-kok}/<varyant>_s<seed>/.
Yalnız val metrikleri okunur; test dosyalarına bakılmaz.
Kullanım: python varyantlar/h24/kapi.py --kapi-veri emotion --runs {RUN_DIR}/.. --ek-kok {WS}/h24_onceki --out {RUN_DIR}/metrics.json
"""
import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
ALT_SINIR = {"emotion": 0.448, "ttc4900": 0.252, "dbpedia14": 0.171}  # kart (d): çoğunluk + 0.10
SIFIR_PAYI = 0.020   # (0a): baseline ≥ sıfır-atış − 2.0 puan
GECERSIZ_ORT = 0.10  # (0b)
GECERSIZ_TEK = 0.05  # tek koşum İNCELE
N_SEED = 10


def oku(koklar, ad):
    for k in koklar:
        d = Path(k) / ad
        dn, m = d / ".done", d / "metrics.json"
        if dn.exists() and m.exists():
            try:
                if json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0:
                    return json.loads(m.read_text(encoding="utf-8")), str(d)
            except Exception:  # noqa: BLE001
                pass
    return None, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # --kapi-veri: kaggle_kos süre tahmini "--veri" anahtarıyla gruplar; kapı işi (saniyeler) ICL koşum süresini ezmesin
    p.add_argument("--kapi-veri", "--veri", dest="veri", required=True, choices=sorted(ALT_SINIR))
    p.add_argument("--runs", required=True)
    p.add_argument("--ek-kok", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--onek", default="icl", help="varyant öneki (duman sınaması için 'duman_icl')")
    a = p.parse_args()
    koklar = [a.runs] + ([a.ek_kok] if a.ek_kok and os.path.isdir(a.ek_kok) else [])
    v = a.veri
    sifir, sifir_yol = oku(koklar, f"{a.onek}_sifir_{v}_s0")
    base = {}
    for s in range(N_SEED):
        m, yol = oku(koklar, f"{a.onek}_baseline_{v}_s{s}")
        if m is not None:
            base[s] = (m, yol)
    neden = []
    n = len(base)
    if sifir is None:
        neden.append("icl_sifir yok/rc≠0")
    if n < N_SEED:
        neden.append(f"YETERSİZ SEED (0d): baseline {n}/{N_SEED} (eksik: {[s for s in range(N_SEED) if s not in base]})")
    b_ort = mean(m["val_accuracy"] for m, _ in base.values()) if base else None
    g_ort = mean(m["gecersiz_oran"] for m, _ in base.values()) if base else None
    tek_incele = {f"s{s}": m["gecersiz_oran"] for s, (m, _) in base.items() if m["gecersiz_oran"] > GECERSIZ_TEK}
    s_acc = sifir["val_accuracy"] if sifir else None
    k0a = (b_ort is not None and s_acc is not None and b_ort >= s_acc - SIFIR_PAYI and b_ort >= ALT_SINIR[v])
    k0b = (g_ort is not None and g_ort <= GECERSIZ_ORT)
    if b_ort is not None and not k0a:
        neden.append(f"(0a) ICL demo kullanımı başarısız: baseline ort {b_ort:.4f} vs sıfır {s_acc} − {SIFIR_PAYI} / alt {ALT_SINIR[v]}")
    if g_ort is not None and not k0b:
        neden.append(f"(0b) biçim başarısızlığı: baseline ort geçersiz {g_ort:.4f} > {GECERSIZ_ORT}")
    gecti = not neden
    kontam = (s_acc is not None and b_ort is not None and s_acc > b_ort + 0.03) or (v == "emotion" and s_acc is not None and s_acc > 0.80)
    sonuc = {"kapi_gecti": gecti, "kapi_0a": bool(k0a), "kapi_0b": bool(k0b), "veri": v, "n_baseline": n,
             "baseline_val_ort": b_ort, "sifir_val": s_acc, "baseline_gecersiz_ort": g_ort,
             "esik": {"alt_sinir": ALT_SINIR[v], "sifir_payi": SIFIR_PAYI, "gecersiz_ort": GECERSIZ_ORT, "gecersiz_tek": GECERSIZ_TEK},
             "incele_tek_kosum_gecersiz": tek_incele,
             "incele_kontaminasyon_c": bool(kontam),
             "nedenler": neden, "kaynaklar": {"sifir": sifir_yol, **{f"baseline_s{s}": y for s, (_, y) in base.items()}},
             "egitim_sure_sn": 0.0, "cihaz": "cpu (kapı)", "param_sayisi": 0, "alt_grup": {}}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[kapi] {v}: {'GEÇTİ' if gecti else 'GEÇMEDİ'} · baseline ort {b_ort} (n={n}) · sıfır {s_acc} · geçersiz ort {g_ort}"
          + ("" if gecti else " · " + " | ".join(neden)) + (f" · İNCELE tek koşum geçersiz>{GECERSIZ_TEK}: {tek_incele}" if tek_incele else "")
          + (" · İNCELE (c) kontaminasyon işareti" if kontam else ""))
    return 0 if gecti else 3


if __name__ == "__main__":
    sys.exit(main())
