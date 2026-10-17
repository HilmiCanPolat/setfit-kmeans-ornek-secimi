# -*- coding: utf-8 -*-
"""H24 (0e) A+ determinizm teyidi — kernel içinde, asıl koşumla AYNI oturumda.

Asıl: {--runs}/<asil>/ ; teyit: {--runs}/<teyit>/ (ikisi de .done rc=0). Karşılaştırılan:
  - preds_val.csv: tahmin sütunu uyuşması (kart eşiği ≥ 0.995) + ham çıktı uyuşması (bilgi).
  - preds_test_kilitli.csv: YALNIZ dosya sha256 eşitliği (bayt özeti; içerik ayrıştırılmaz/okunmaz — kart (0e)).
Hash farkı → vLLM toplu-işlem sayısal belirsizliği olarak beyan edilir (karar değil). Val uyuşması < 0.995 → İNCELE
(rc=3; kuyruğun sonunda olduğu için başka işi engellemez). Asıl bu oturumda yoksa (önceki oturumda koştuysa)
"AYNI OTURUM DEĞİL" yazılır ve rc=3 (kart: aynı oturum şartı).
Kullanım: python varyantlar/h24/teyit.py --runs {RUN_DIR}/.. --asil icl_kmeans_emotion_s3 --teyit icl_kmeans_emotion_teyit_s3
          --out {RUN_DIR}/metrics.json
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
ESIK = 0.995


def tamam(d):
    try:
        return json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") == 0
    except Exception:  # noqa: BLE001
        return False


def val_oku(d):
    with open(d / "preds_val.csv", encoding="utf-8", newline="") as fh:
        return {r["idx"]: (r["tahmin"], r["ham_cikti"]) for r in csv.DictReader(fh)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--asil", required=True)
    p.add_argument("--teyit", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    runs = Path(a.runs)
    A, T = runs / a.asil, runs / a.teyit
    m = {"asil": a.asil, "teyit": a.teyit, "esik": ESIK, "egitim_sure_sn": 0.0, "cihaz": "cpu (teyit)", "param_sayisi": 0,
         "alt_grup": {}}
    if not (tamam(A) and tamam(T)):
        m.update({"durum": "AYNI OTURUM DEĞİL / eksik", "asil_var": tamam(A), "teyit_var": tamam(T)})
        rc = 3
    else:
        va, vt = val_oku(A), val_oku(T)
        ortak = sorted(set(va) & set(vt))
        n = len(ortak)
        tah = sum(va[i][0] == vt[i][0] for i in ortak) / max(1, n)
        ham = sum(va[i][1] == vt[i][1] for i in ortak) / max(1, n)
        ha, ht = sha(A / "preds_test_kilitli.csv"), sha(T / "preds_test_kilitli.csv")
        m.update({"n_val": n, "n_val_asil": len(va), "n_val_teyit": len(vt), "val_tahmin_uyusma": tah, "val_ham_uyusma": ham,
                  "kilitli_dosya_hash_esit": (ha == ht) if (ha and ht) else None,
                  "durum": "GEÇTİ" if (tah >= ESIK and n == len(va) == len(vt)) else "İNCELE",
                  "not": "kilitli dosya hash farkı = vLLM toplu-işlem sayısal belirsizliği (beyan; karar değil)"})
        rc = 0 if m["durum"] == "GEÇTİ" else 3
    Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[teyit] {a.asil} ↔ {a.teyit}: {m['durum']} val uyuşma {m.get('val_tahmin_uyusma')} "
          f"(ham {m.get('val_ham_uyusma')}) kilitli hash eşit {m.get('kilitli_dosya_hash_esit')}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
