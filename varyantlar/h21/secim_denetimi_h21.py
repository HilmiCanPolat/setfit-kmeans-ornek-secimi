# -*- coding: utf-8 -*-
"""H21 seçim denetimi (kart kural 0c ön-denetimi; CPU, eğitimsiz). Koşumdan ÖNCE koşulur.
rakip_kos.SECIMLER (--govde genişletmesinden SONRA) ile {banking77, emotion, dbpedia14, ttc4900} × {rastgele, kmeans} × s0–9
seçimlerini yeniden üretir ve H19'un aynı seed'li MPNet koşumlarının secim.json havuz_idx'iyle karşılaştırır.
H19 koşumları: runs/ (yerel: v2-rakip-yerel, v2-k-yerel) ve runs_kaggle/*/runs/ (banking77: v2-rakip-kaggle, v2-k-kaggle).
Ayrıca seçilen ∩ val = ∩ test = ∅ (metin eşleşmesi; test etiketi/tahmini OKUNMAZ).
Çıktı: varyantlar/_ortak/denetim/secim_denetimi_h21.json
Kullanım: CUDA_VISIBLE_DEVICES= python varyantlar/h21/secim_denetimi_h21.py"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import rakip_kos  # noqa: E402

VERI = ("banking77", "emotion", "dbpedia14", "ttc4900")
KOL = {"rastgele": "baseline", "kmeans": "kmeans"}
H19_KUYRUK = {("rastgele", "yerel"): "v2-rakip-yerel", ("kmeans", "yerel"): "v2-k-yerel",
              ("rastgele", "kaggle"): "v2-rakip-kaggle", ("kmeans", "kaggle"): "v2-k-kaggle"}


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def h19_kosum(varyant, seed, veri):
    """H19 MPNet koşumu (aşama 3, rc 0 / metrics var) — tek ve kesin olmalı."""
    yer = "kaggle" if veri == "banking77" else "yerel"
    kol = "rastgele" if varyant.startswith("baseline") else "kmeans"
    kq = H19_KUYRUK[(kol, yer)]
    adaylar = []
    kokler = [WS / "runs"] if yer == "yerel" else sorted((WS / "runs_kaggle").glob("*/runs"))
    for k in kokler:
        for d in k.glob(f"*{varyant}_s{seed}"):
            c, mf, sj = d / "config.json", d / "metrics.json", d / "secim.json"
            if not (c.exists() and mf.exists() and sj.exists()):
                continue
            cfg = _j(c)
            if cfg.get("varyant") != varyant or str(cfg.get("seed")) != str(seed) or cfg.get("kuyruk") != kq:
                continue
            if int(cfg.get("asama", 3)) != 3:
                continue
            if (d / ".done").exists() and _j(d / ".done").get("rc") != 0:
                continue
            m = _j(mf)
            if m.get("govde", "mpnet") != "mpnet" or m.get("hizli"):
                continue
            adaylar.append(d)
    return adaylar


def main():
    out, ozet = [], {}
    for v in VERI:
        dk = WS / "data" / v
        havuz = pd.read_parquet(dk / "pool.parquet").reset_index(drop=True)
        havuz.attrs["veri"] = v
        vt = set(pd.read_parquet(dk / "val.parquet").text)
        tt = set(pd.read_parquet(dk / "test.parquet").text)
        for kol, ad in KOL.items():
            for s in range(10):
                sec = [int(i) for i in rakip_kos.SECIMLER[kol](havuz, 8, s)]
                ref = h19_kosum(f"{ad}_{v}", s, v)
                kayit = {"veri": v, "secim": kol, "seed": s, "n": len(sec), "h19_kosum_sayisi": len(ref)}
                if len(ref) != 1:
                    kayit["durum"] = "REF_YOK_YA_DA_COKLU"
                    kayit["h19"] = [str(r.relative_to(WS)) for r in ref]
                else:
                    hidx = [int(i) for i in _j(ref[0] / "secim.json")["havuz_idx"]]
                    kayit["h19"] = str(ref[0].relative_to(WS))
                    kayit["birebir"] = hidx == sec
                    kayit["kesisim"] = len(set(hidx) & set(sec))
                    kayit["durum"] = "BIREBIR" if hidx == sec else "FARKLI"
                    t = set(havuz.text.values[hidx])
                    kayit["h19_kesisim_val"] = len(t & vt)
                    kayit["h19_kesisim_test"] = len(t & tt)
                out.append(kayit)
                k = f"{v}/{kol}"
                ozet.setdefault(k, {"BIREBIR": 0, "FARKLI": 0, "REF_YOK_YA_DA_COKLU": 0})[kayit["durum"]] += 1
                print(f"{v:10s} {kol:9s} s{s}: {kayit['durum']}" + (f" (∩ {kayit.get('kesisim')}/{len(sec)})" if kayit.get("durum") == "FARKLI" else ""))
    yol = WS / "varyantlar" / "_ortak" / "denetim" / "secim_denetimi_h21.json"
    yol.write_text(json.dumps({"ozet": ozet, "kayitlar": out,
                               "not": "rakip_kos.SECIMLER (H21 --govde genişletmesi sonrası), CPU; H19 havuz_idx ile karşılaştırma"},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    print("→", yol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
