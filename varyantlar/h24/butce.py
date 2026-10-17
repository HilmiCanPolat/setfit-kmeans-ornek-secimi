# -*- coding: utf-8 -*-
"""H24 bütçe merdiveni projeksiyonu — YALNIZ duman SÜRE ölçümünden (kart "Bütçe"; doğruluk okunmaz/kullanılmaz).

Girdi: duman koşumları {--runs}/duman_icl_baseline_<v>_s0/metrics.json (val'in ilk 100'ü; ilk geçiş val_sure_sn,
önek doldurma, sabit ek yük) + isteğe bağlı kurulum süreleri (--kurulum: kernel'in motor_secimi.json'u).
Tam koşum başına süre_v = n_sorgu_v × (val_sure_sn / n_val) + onek_doldurma_sn + ek_yuk_sn, n_sorgu = val + kilitli test
(emotion 1000+2000, ttc4900 363+908, dbpedia14 1000+2000; küçük: 500+1000). 100 sorguluk duman partisi tam partiden
(256) daha az verimli → projeksiyon ihtiyatlı (yukarı yanlı).
Koşum sayısı/veri: 4 kol × 10 seed + sıfır-atış 1 (+ teyit: emotion 1, ttc4900 1).
P (T4-sa) = Σ_v koşum GPU süresi + oturum kurulumu × oturum sayısı (T4×2'de iki GPU ayrı sayılır).
Merdiven (kart): P ≤ 13 → TAM · 13 < P ≤ 20 → KÜÇÜK (dbpedia14 val 500 / test 1000) · P > 20 → KULLANICIYA SOR.
Kullanım: python varyantlar/h24/butce.py --runs /kaggle/working/runs [--kurulum motor_secimi.json] --out butce.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
N = {"emotion": (1000, 2000), "ttc4900": (363, 908), "dbpedia14": (1000, 2000)}
N_KUCUK = {"dbpedia14": (500, 1000)}
TEYIT = {"emotion": 1, "ttc4900": 1, "dbpedia14": 0}
GPU = {"emotion": 0, "ttc4900": 0, "dbpedia14": 1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--kurulum", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--onek", default="duman_icl")
    a = p.parse_args()
    kur = json.loads(Path(a.kurulum).read_text(encoding="utf-8")) if a.kurulum and Path(a.kurulum).exists() else {}
    kurulum_sn = float(kur.get("oturum_kurulum_sn") or 900.0)
    sonuc = {"kaynak": "duman süreleri (doğruluk kullanılmadı)", "kurulum_sn_oturum": kurulum_sn, "veri": {}}
    eksik = []
    for kucuk in (False, True):
        top, gpu_sn = 0.0, {0: 0.0, 1: 0.0}
        for v, (nv, nt) in N.items():
            d = Path(a.runs) / f"{a.onek}_baseline_{v}_s0" / "metrics.json"
            if not d.exists():
                eksik.append(v); continue
            m = json.loads(d.read_text(encoding="utf-8"))
            spq = m["val_sure_sn"] / max(1, m["n_val"])
            ek = max(0.0, m["toplam_sure_sn"] - m["cikarim_sure_sn"])  # yükleme + önek + kalibrasyon + istem hazırlığı
            if kucuk and v in N_KUCUK:
                nv, nt = N_KUCUK[v]
            kosum_sn = (nv + nt) * spq + ek
            n_kosum = 40 + 1 + TEYIT[v]
            v_sn = kosum_sn * n_kosum
            top += v_sn
            gpu_sn[GPU[v]] += v_sn
            if not kucuk:
                sonuc["veri"][v] = {"sn_sorgu": round(spq, 4), "ek_yuk_sn": round(ek, 1), "onek_token": m.get("onek_token"),
                                    "tok_s": m.get("onbelleksiz_tok_s"), "kosum_sn": round(kosum_sn, 1), "n_kosum": n_kosum,
                                    "toplam_sa": round(v_sn / 3600, 3), "gecersiz_oran_duman": m.get("gecersiz_oran"),
                                    "motor": m.get("motor"), "motor_surum": m.get("motor_surum")}
        oturum = 1 + int(max(gpu_sn.values()) / (11.0 * 3600))
        P = (top + 2 * kurulum_sn * oturum) / 3600
        duvar = (max(gpu_sn.values()) + kurulum_sn * oturum) / 3600
        sonuc["kucuk" if kucuk else "tam"] = {"P_t4_sa": round(P, 2), "duvar_sa_t4x2": round(duvar, 2), "oturum": oturum,
                                              "gpu_sa": {f"gpu{g}": round(s / 3600, 2) for g, s in gpu_sn.items()}}
    if eksik:
        sonuc["karar"] = f"VERİ YOK: {sorted(set(eksik))}"
        rc = 3
    else:
        P = sonuc["tam"]["P_t4_sa"]
        sonuc["karar"] = "TAM" if P <= 13 else ("KÜÇÜK (dbpedia14 val 500 / test 1000)" if P <= 20 else "KULLANICIYA SOR (P > 20)")
        rc = 0
    Path(a.out).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[butce] P_tam={sonuc.get('tam', {}).get('P_t4_sa')} T4-sa (duvar T4×2 ≈ {sonuc.get('tam', {}).get('duvar_sa_t4x2')} sa) · "
          f"P_küçük={sonuc.get('kucuk', {}).get('P_t4_sa')} → {sonuc['karar']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
