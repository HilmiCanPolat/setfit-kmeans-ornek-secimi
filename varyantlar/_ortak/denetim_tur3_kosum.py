# -*- coding: utf-8 -*-
"""Tur 3 TEK-KOŞUM kapısı (tur 2 dersleri; beklenti_kontrol.py'nin ifade edemediği kurallar). Eğitimsiz, CPU, saniyeler.

beklenti_kontrol.py 'aralik' kuralını varyant ORTALAMASINA, 'farkli_seedler_farkli'yi val_accuracy eşitliğine
uygular. Kartlar (H07–H10 Bütçe satırları) ise şunları TEK KOŞUM düzeyinde ister:
  (a) sızıntı yakalayıcı: her koşumun val_accuracy ≤ beklenti["_tek_kosum"][varyant]["ust"]
      (o verideki tüm geçerli koşumların maksimumu + 3 puan; koşumdan önce hesaplandı);
  (b) alt sınır: her koşumun val_accuracy ≥ beklenti["_tek_kosum"][varyant]["alt"] (manipülasyonun beklenen
      zararını kapsar; aşılması aşama 2'de İHLAL, aşama 3'te İNCELE notu);
  (c) secim.json havuz_idx metinleri ∩ val = ∩ test = ∅ (metin eşleşmesi; test etiketi/tahmini OKUNMAZ);
  (d) seed bağlılığı havuz_idx ile: aynı varyantın farklı seed'lerinin kümeleri farklı (val_accuracy ile DEĞİL);
      val_accuracy'si eşit çıkan seed çiftleri için val_macro_f1 ve preds_val farkı bilgi olarak raporlanır.
Kullanım: python denetim_tur3_kosum.py --kuyruk tur3b --asama 2   (şef, beklenti_kontrol kapısının yanında)
Çıkış: 0 GEÇTİ · 2 İHLAL · 3 veri yok. Rapor: sonuclar/tek-kosum-<kuyruk>-asama<k>.md"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kuyruk", required=True)
    p.add_argument("--asama", type=int, required=True)
    a = p.parse_args()
    B = json.loads((WS / "kuyruk" / f"{a.kuyruk}.beklenti.json").read_text(encoding="utf-8"))
    TK = B["_tek_kosum"]
    K = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cfg = json.loads(c.read_text(encoding="utf-8"))
        if cfg.get("kuyruk") != a.kuyruk or int(cfg.get("asama", 3)) != a.asama:
            continue
        K.append((d, cfg, json.loads(dn.read_text(encoding="utf-8"))))
    if not K:
        print("VERİ YOK"); return 3
    bul, metin = [], {}
    grup = {}
    for d, cfg, dn in sorted(K, key=lambda x: (x[1]["varyant"], int(x[1]["seed"]))):
        v, s = cfg["varyant"], int(cfg["seed"])
        if dn.get("rc") != 0 or not (d / "metrics.json").exists():
            bul.append(("İHLAL", f"{v}/s{s}", f"rc={dn.get('rc')} (metrik yok)")); continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        sj = json.loads((d / "secim.json").read_text(encoding="utf-8"))
        veri = sj["veri"]
        if veri not in metin:
            havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
            metin[veri] = (havuz.text.values, set(pd.read_parquet(WS / "data" / veri / "val.parquet").text),
                           set(pd.read_parquet(WS / "data" / veri / "test.parquet").text))
        txt, vt, tt = metin[veri]
        t = set(txt[sj["havuz_idx"]])
        kv, kt = len(t & vt), len(t & tt)
        bul.append(("İHLAL" if kv or kt else "OK", f"{v}/s{s}", f"seçilen∩val={kv}, ∩test={kt}"))
        acc = float(m["val_accuracy"])
        sinir = TK.get(v)
        if sinir is None:
            bul.append(("İHLAL", f"{v}/s{s}", "beklentide _tek_kosum sınırı yok"))
        else:
            if acc > sinir["ust"]:
                bul.append(("İHLAL", f"{v}/s{s}", f"val_accuracy {acc:.4f} > tek-koşum sızıntı tavanı {sinir['ust']} → DUR, sızıntı soruşturması"))
            elif acc < sinir["alt"]:
                bul.append(("İHLAL", f"{v}/s{s}", f"val_accuracy {acc:.4f} < alt sınır {sinir['alt']} → önce seçim tanısı (H06 emsali)"))
            else:
                bul.append(("OK", f"{v}/s{s}", f"val_accuracy {acc:.4f} ∈ [{sinir['alt']}, {sinir['ust']}]"))
        pv = d / "preds_val.csv"
        grup.setdefault(v, []).append((s, set(sj["havuz_idx"]), acc, m.get("val_macro_f1"),
                                       pd.read_csv(pv) if pv.exists() else None))
    for v, L in grup.items():
        for (s1, k1, a1, f1, p1), (s2, k2, a2, f2, p2) in combinations(L, 2):
            if k1 == k2:
                bul.append(("İHLAL", v, f"s{s1} ve s{s2} seçim kümesi BİREBİR aynı → seed bağlanmamış (R5)"))
            elif abs(a1 - a2) < 1e-12:
                nf = None
                if p1 is not None and p2 is not None and len(p1) == len(p2):
                    kol = [c for c in p1.columns if "pred" in c.lower() or "tahmin" in c.lower()]
                    if kol:
                        nf = int((p1[kol[0]].values != p2[kol[0]].values).sum())
                bul.append(("BİLGİ", v, f"s{s1}=s{s2} val_accuracy eşit ({a1:.4f}) ama kümeler farklı (tur 2 dersi: tesadüfi eşitlik); "
                                        f"macro-F1 {f1} vs {f2}; farklı val tahmini: {nf}"))
        if len(L) >= 2 and all(L[0][1] != x[1] for x in L[1:]):
            bul.append(("OK", v, f"{len(L)} seed, havuz_idx kümeleri farklı"))
    ihlal = [b for b in bul if b[0] == "İHLAL"]
    karar = "İHLAL" if ihlal else "GEÇTİ"
    L = [f"# Tek-koşum kapısı — kuyruk `{a.kuyruk}` aşama {a.asama} → **{karar}**", "",
         "| seviye | koşum | bulgu |", "|---|---|---|"] + [f"| {x} | {y} | {z} |" for x, y, z in bul if x != "OK"] + \
        ["", f"OK satırı: {sum(1 for b in bul if b[0] == 'OK')}"]
    out = WS / "sonuclar" / f"tek-kosum-{a.kuyruk}-asama{a.asama}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print("rapor:", out)
    return 2 if ihlal else 0


if __name__ == "__main__":
    sys.exit(main())
