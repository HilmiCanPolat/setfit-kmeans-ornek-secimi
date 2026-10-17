"""v2 kuyruğunu donanıma göre böler (2026-10-07, şef kararı, sonuçlar görülmeden).

Adil karşılaştırma ilkesi: bir verinin bütün kolları AYNI makinede koşar.
Yerel (GTX 1650): emotion, dbpedia14, ttc4900, ng20.  Kaggle (T4): banking77, clinc150.

Kullanım: python scripts/kuyruk_bol_v2.py <kaynak_ad> <hedef_ad> <veri1,veri2,...>
"""
import json
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
kaynak, hedef, veriler = sys.argv[1], sys.argv[2], sys.argv[3].split(",")


def veri_mi(varyant):
    return any(re.search(r"_" + re.escape(v) + r"$", varyant) for v in veriler)


satirlar = [json.loads(l) for l in (KOK / "kuyruk" / f"{kaynak}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
secilen = [s for s in satirlar if veri_mi(s["varyant"])]
(KOK / "kuyruk" / f"{hedef}.jsonl").write_text(
    "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in secilen), encoding="utf-8")

B = json.loads((KOK / "kuyruk" / f"{kaynak}.beklenti.json").read_text(encoding="utf-8"))
for asama, blok in B.get("asama", {}).items():
    n_asama = sum(1 for s in secilen if str(s.get("asama")) == str(asama))
    yeni = []
    for r in blok.get("kurallar", []):
        if "varyant" in r and not veri_mi(r["varyant"]):
            continue
        if r.get("tur") == "min_kosum":
            r = dict(r, n=n_asama)
        yeni.append(r)
    blok["kurallar"] = yeni
B["_bolme_notu"] = (f"{kaynak} kuyruğundan bölündü; veriler: {','.join(veriler)}. "
                    "Bir verinin bütün kolları aynı donanımda koşar (adil karşılaştırma). Karar sonuçlardan önce.")
(KOK / "kuyruk" / f"{hedef}.beklenti.json").write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{hedef}: {len(secilen)} satır;", {a: sum(1 for s in secilen if str(s.get('asama')) == a) for a in ('1', '2', '3')})
