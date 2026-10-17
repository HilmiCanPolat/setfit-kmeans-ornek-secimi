# -*- coding: utf-8 -*-
"""Kaggle ↔ yerel seçim determinizmi (CPU, model yüklemez, eğitim yok; test dosyası okunmaz).
Kaggle duman çıktısındaki secim.json'ların havuz_idx'ini yerelde AYNI önbellekle (kaggle/onbellek/) üretilen seçimle
karşılaştırır. Yerel üretim geçici bir ws kopyasında yapılır (DW/varyantlar/_ortak/cache'e YAZILMAZ; ortak koda dokunulmaz):
  kmeans/typiclust/kcenter : varyantlar/kmeans|typiclust|kcenter/secim.py (numpy + sklearn; CUDA gizli)
  rastgele                 : yerel koşum secim.json'u varsa onunla (runs/*_duman2_<v>_s0), yoksa setfit.data.create_samples
Kullanım: python kaggle/secim_karsilastir.py [--kaynak DW/runs_kaggle/duman]
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
K = Path(__file__).resolve().parent
DW = K.parent


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", default=str(DW / "runs_kaggle" / "duman"))
    a = p.parse_args()
    import pandas as pd
    kay = Path(a.kaynak) / "runs"
    tmp = Path(tempfile.mkdtemp(prefix="secimws_"))
    try:
        for rel in ("varyantlar/_ortak/gomme.py", "varyantlar/kmeans/secim.py", "varyantlar/typiclust/secim.py",
                    "varyantlar/kcenter/secim.py"):
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DW / rel, tmp / rel)
        for f in (K / "onbellek").glob("gomme_havuz_*.npz"):
            (tmp / "varyantlar/_ortak/cache").mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, tmp / "varyantlar/_ortak/cache" / f.name)
        for v in ("banking77", "clinc150"):
            (tmp / "data" / v).mkdir(parents=True, exist_ok=True)
            shutil.copy2(DW / "data" / v / "pool.parquet", tmp / "data" / v / "pool.parquet")
        mod = {}
        for s in ("kmeans", "typiclust", "kcenter"):
            sp = importlib.util.spec_from_file_location(f"sec_{s}", tmp / "varyantlar" / s / "secim.py")
            m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); mod[s] = getattr(m, f"sec_{s}")
        sonuc, ihlal = [], 0
        for d in sorted(kay.glob("*/")):
            sj = d / "secim.json"
            if not sj.exists():
                continue
            k = _j(sj)
            v, s, sec = k["veri"], int(k["secim_seed"]), k["secim"]
            havuz = pd.read_parquet(DW / "data" / v / "pool.parquet").reset_index(drop=True)
            havuz.attrs["veri"] = v
            if sec == "rastgele":
                yer = sorted((DW / "runs").glob(f"*_duman2_{v}_s{s}"))
                if yer:
                    y_idx, kaynak = _j(yer[-1] / "secim.json")["havuz_idx"], yer[-1].name
                else:
                    from setfit.data import create_samples
                    y_idx, kaynak = [int(i) for i in create_samples(havuz[["text", "label"]], k["n_shot"], s).index], "create_samples (yerel)"
            else:
                y_idx, kaynak = [int(i) for i in mod[sec](havuz, k["n_shot"], s)], "yerel CPU, aynı önbellek"
            ayni = list(y_idx) == list(k["havuz_idx"])
            ihlal += not ayni
            sonuc.append({"kaggle": d.name, "secim": sec, "veri": v, "seed": s, "n": len(k["havuz_idx"]),
                          "birebir": ayni, "kesisim": len(set(y_idx) & set(k["havuz_idx"])), "yerel_kaynak": kaynak})
            print(f"{'BİREBİR' if ayni else 'FARKLI '} {d.name:<34} {sec:<9} {v:<9} s{s} n={len(y_idx)} ∩={sonuc[-1]['kesisim']} ({kaynak})")
        out = K / "secim_karsilastirma.json"
        out.write_text(json.dumps({"sonuc": sonuc, "farkli": ihlal}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(sonuc)} karşılaştırma, farklı {ihlal} → {out}")
        return 2 if ihlal else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
