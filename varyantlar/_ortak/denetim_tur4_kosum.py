# -*- coding: utf-8 -*-
"""Tur 4–5 TEK-KOŞUM kapısı (denetim_tur3_kosum.py'nin genişletilmişi; eğitimsiz, CPU, saniyeler).
Şef her aşama kapısında beklenti_kontrol.py'nin YANINDA koşar:
    python varyantlar/_ortak/denetim_tur4_kosum.py --kuyruk tur4b --asama 2

Kurallar (beklenti dosyasının '_' alanlarından):
  (a) sızıntı yakalayıcı: her koşumun val_accuracy ≤ _tek_kosum[varyant].ust (o verideki geçerli koşumların maks + 3 puan);
  (b) alt sınır: val_accuracy ≥ _tek_kosum[varyant].alt (manipülasyonun beklenen zararını kapsar);
  (c) secim.json havuz_idx metinleri ∩ val = ∩ test = ∅ (metin eşleşmesi; test etiketi/tahmini OKUNMAZ);
  (d) seed bağlılığı havuz_idx ile: aynı varyantın FARKLI SEÇİM SEED'li koşumlarının kümeleri farklı
      (H15: aynı seçim seed'li koşumlar aynı küme olmalı — '_egitim_seed_grubu');
  (e) '_ebeveyn_secim' {varyant: ref_varyant}: havuz_idx = ref_varyant'ın secim_seed'li aşama-3 koşumu (H13/H15 tek değişken);
  (f) '_plasebo' {"varyant/sSEED": ref_run_id}: val_accuracy, val_macro_f1 ve preds_val tahminleri BİREBİR (regresyon/plasebo);
  (g) '_alan' {varyant: {anahtar: değer | [alt, üst]}}: metrics.json (yoksa secim.json, 'tani.x' → secim.json tani)
      alanları (govde_rev, param_sayisi, n_shot, n_egitim, govde_adim, secim_seed, egitim_sure_sn, tani.secilen_k ...);
  (h) '_egitim_seed_grubu' [varyant...]: aynı (varyant, secim_seed) içindeki koşumların ve ebeveyn koşumunun preds_val'i
      bit-bit aynı OLMAMALI (H15 kırmızı bayrak (a): eğitim seed'i bağlanmamış).
Çıkış: 0 GEÇTİ · 2 İHLAL · 3 veri yok. Rapor: sonuclar/tek-kosum-<kuyruk>-asama<k>.md"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[2]


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _ref_run(varyant, seed):
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}"), reverse=True):
        c, dn = d / "config.json", d / ".done"
        if c.exists() and dn.exists() and _j(dn).get("rc") == 0 and int(_j(c).get("asama", 3)) == 3 \
                and _j(c).get("varyant") == varyant and (d / "secim.json").exists():
            return d
    return None


def _pred(d):
    p = d / "preds_val.csv"
    return pd.read_csv(p)["pred"].to_numpy() if p.exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kuyruk", required=True)
    p.add_argument("--asama", type=int, required=True)
    a = p.parse_args()
    B = _j(WS / "kuyruk" / f"{a.kuyruk}.beklenti.json")
    TK, ALAN, PLS = B.get("_tek_kosum", {}), B.get("_alan", {}), B.get("_plasebo", {})
    EBS, EGR = B.get("_ebeveyn_secim", {}), set(B.get("_egitim_seed_grubu", []))
    K = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cfg = _j(c)
        if cfg.get("kuyruk") != a.kuyruk or int(cfg.get("asama", 3)) != a.asama:
            continue
        K.append((d, cfg, _j(dn)))
    if not K:
        print("VERİ YOK"); return 3
    bul, metin, grup = [], {}, {}
    for d, cfg, dn in sorted(K, key=lambda x: (x[1]["varyant"], int(x[1]["seed"]))):
        v, s = cfg["varyant"], int(cfg["seed"])
        if dn.get("rc") != 0 or not (d / "metrics.json").exists():
            bul.append(("İHLAL", f"{v}/s{s}", f"rc={dn.get('rc')} (metrik yok)")); continue
        m, sj = _j(d / "metrics.json"), _j(d / "secim.json")
        ss = int(m.get("secim_seed", sj.get("secim_seed", s)))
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
        elif acc > sinir["ust"]:
            bul.append(("İHLAL", f"{v}/s{s}", f"val_accuracy {acc:.4f} > tek-koşum sızıntı tavanı {sinir['ust']} → DUR, sızıntı soruşturması"))
        elif acc < sinir["alt"]:
            bul.append(("İHLAL", f"{v}/s{s}", f"val_accuracy {acc:.4f} < alt sınır {sinir['alt']} → önce seçim/boru hattı tanısı"))
        else:
            bul.append(("OK", f"{v}/s{s}", f"val_accuracy {acc:.4f} ∈ [{sinir['alt']}, {sinir['ust']}]"))
        # (g) alanlar
        for k, beklenen in ALAN.get(v, {}).items():
            if k.startswith("tani."):
                x = (sj.get("tani") or {}).get(k[5:])
            else:
                x = m.get(k, sj.get(k))
            if isinstance(beklenen, list):
                ok = x is not None and beklenen[0] <= float(x) <= beklenen[1]
            else:
                ok = x == beklenen
            bul.append(("OK" if ok else "İHLAL", f"{v}/s{s}", f"{k}={x} (beklenen {beklenen})"))
        # (e) ebeveyn seçimi
        if v in EBS:
            rd = _ref_run(EBS[v], ss)
            if rd is None:
                bul.append(("İHLAL", f"{v}/s{s}", f"ebeveyn {EBS[v]} s{ss} koşumu bulunamadı"))
            else:
                ok = _j(rd / "secim.json")["havuz_idx"] == sj["havuz_idx"]
                bul.append(("OK" if ok else "İHLAL", f"{v}/s{s}", f"havuz_idx {'=' if ok else '≠'} ebeveyn {rd.name} (tek değişken)"))
        # (f) plasebo / regresyon
        key = f"{v}/s{s}"
        if key in PLS:
            rd = WS / "runs" / PLS[key]
            mr = _j(rd / "metrics.json")
            p1, p2 = _pred(d), _pred(rd)
            ayni = (abs(acc - float(mr["val_accuracy"])) < 1e-12 and abs(float(m["val_macro_f1"]) - float(mr["val_macro_f1"])) < 1e-12
                    and p1 is not None and p2 is not None and len(p1) == len(p2) and (p1 == p2).all())
            bul.append(("OK" if ayni else "İHLAL", key,
                        f"plasebo/regresyon vs {PLS[key]}: val {acc:.6f} / {float(mr['val_accuracy']):.6f}, "
                        f"F1 {float(m['val_macro_f1']):.6f} / {float(mr['val_macro_f1']):.6f} → {'BİREBİR' if ayni else 'FARKLI'}"))
        grup.setdefault(v, []).append((s, ss, set(sj["havuz_idx"]), acc, m.get("val_macro_f1"), _pred(d)))
    # (d) seed bağlılığı / (h) eğitim seed'i
    for v, L in grup.items():
        for (s1, q1, k1, a1, f1, p1), (s2, q2, k2, a2, f2, p2) in combinations(L, 2):
            if q1 == q2:
                if v in EGR:
                    if k1 != k2:
                        bul.append(("İHLAL", v, f"s{s1}/s{s2} aynı seçim seed'i {q1} ama kümeler farklı"))
                    if p1 is not None and p2 is not None and len(p1) == len(p2) and (p1 == p2).all() and a1 == a2:
                        bul.append(("İHLAL", v, f"s{s1}/s{s2} (seçim {q1}) preds_val bit-bit aynı → eğitim seed'i bağlanmamış"))
                continue
            if k1 == k2:
                bul.append(("İHLAL", v, f"s{s1} ve s{s2} (seçim seed {q1}≠{q2}) kümesi BİREBİR aynı → seed bağlanmamış (R5)"))
            elif abs(a1 - a2) < 1e-12:
                nf = int((p1 != p2).sum()) if p1 is not None and p2 is not None and len(p1) == len(p2) else None
                bul.append(("BİLGİ", v, f"s{s1}=s{s2} val_accuracy eşit ({a1:.4f}) ama kümeler farklı (tesadüfi eşitlik); "
                                        f"macro-F1 {f1} vs {f2}; farklı val tahmini: {nf}"))
        if v in EGR:
            for s, q, _, acc, _, pp in L:
                ebv = EBS.get(v)
                rd = _ref_run(ebv, q) if ebv else None
                if rd is not None and pp is not None:
                    pr = _pred(rd)
                    if pr is not None and len(pr) == len(pp) and (pr == pp).all():
                        bul.append(("İHLAL", f"{v}/s{s}", f"preds_val ebeveyn {rd.name} ile bit-bit aynı (eğitim seed'i {s} ≠ {q})"))
        elif len(L) >= 2 and len({x[1] for x in L}) == len(L) and all(L[0][2] != x[2] for x in L[1:]):
            bul.append(("OK", v, f"{len(L)} seed, havuz_idx kümeleri farklı"))
    ihlal = [b for b in bul if b[0] == "İHLAL"]
    karar = "İHLAL" if ihlal else "GEÇTİ"
    L = [f"# Tek-koşum kapısı (tur 4–5) — kuyruk `{a.kuyruk}` aşama {a.asama} → **{karar}**", "",
         "| seviye | koşum | bulgu |", "|---|---|---|"] + [f"| {x} | {y} | {z} |" for x, y, z in bul if x != "OK"] + \
        ["", f"OK satırı: {sum(1 for b in bul if b[0] == 'OK')}"]
    out = WS / "sonuclar" / f"tek-kosum-{a.kuyruk}-asama{a.asama}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print("rapor:", out)
    return 2 if ihlal else 0


if __name__ == "__main__":
    sys.exit(main())
