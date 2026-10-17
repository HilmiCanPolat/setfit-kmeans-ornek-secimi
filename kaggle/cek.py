# -*- coding: utf-8 -*-
"""Kaggle kernel çıktısını çeker ve DW/runs/ düzenine uyarlar (koşum BAŞLATMAZ; test dosyalarını OKUMAZ — yalnız kopyalar).

1) python -m kaggle kernels output hilmicanpolat/fsv2-<ad> -p DW/runs_kaggle/<ad>/ -o
2) runs_kaggle/<ad>/runs/<varyant>_s<seed>/ (config.json + .done) → DW/runs/<YYYYmmdd-HHMMSS>_<varyant>_s<seed>/
   (kosum.py adlandırması; zaman = config.baslangic). config.json'a: run_id (yeni), donanim "kaggle-T4", kaggle_kernel,
   kaggle_is_adi, kuyruk (iş listesindeki ad; zaten var). Var olan hedef üzerine yazılmaz. ckpt/ kopyalanmaz.
   Seçim-kontrol işleri (kuyruk kaggle-secim-kontrol; metrics yok) DW/runs'a ALINMAZ, runs_kaggle'da kalır.
3) rc=0 işler kaggle/tamamlanan.json'a eklenir (sonraki paket sürümü → kernel bunları atlar; kaldığı yerden devam).
4) runs_kaggle/<ad>/cache/gomme_havuz_*.npz → kaggle/onbellek/ (yoksa; varsa ve sha farklıysa UYARI, üzerine yazmaz).
Kullanım: python kaggle/cek.py <ad> [--indirme-yok]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
K = Path(__file__).resolve().parent
DW = K.parent
KULLANICI = "hilmicanpolat"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ad")
    p.add_argument("--indirme-yok", action="store_true")
    a = p.parse_args()
    hedef = DW / "runs_kaggle" / a.ad
    hedef.mkdir(parents=True, exist_ok=True)
    if not a.indirme_yok:
        r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", f"{KULLANICI}/fsv2-{a.ad}", "-p", str(hedef), "-o"],
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        if r.returncode != 0:
            print(f"UYARI: kernels output rc={r.returncode}; indirilen dosyalarla devam")
            if not (hedef / "runs").exists():
                return r.returncode
    tp = K / "tamamlanan.json"
    tam = _j(tp) if tp.exists() else {"isler": []}
    alinan, atlanan, basarisiz = [], [], []
    for d in sorted((hedef / "runs").glob("*/")) if (hedef / "runs").exists() else []:
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            atlanan.append(f"{d.name} (damgasız)"); continue
        cfg, done = _j(c), _j(dn)
        if cfg.get("kuyruk") == "kaggle-secim-kontrol":
            continue
        if done.get("rc") != 0:
            basarisiz.append(f"{d.name} rc={done.get('rc')}"); continue
        z = datetime.fromisoformat(cfg["baslangic"]).strftime("%Y%m%d-%H%M%S")
        rid = f"{z}_{cfg['varyant']}_s{cfg['seed']}"
        hd = DW / "runs" / rid
        if hd.exists():
            atlanan.append(f"{rid} (zaten var)")
        else:
            shutil.copytree(d, hd, ignore=shutil.ignore_patterns("ckpt", "*.tmp"))
            cfg.update({"run_id": rid, "donanim": "kaggle-T4", "kaggle_kernel": f"{KULLANICI}/fsv2-{a.ad}",
                        "kaggle_is_adi": d.name, "alindi": datetime.now().isoformat(timespec="seconds")})
            (hd / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            alinan.append(rid)
        if d.name not in tam["isler"]:
            tam["isler"].append(d.name)
    tp.write_text(json.dumps(tam, ensure_ascii=False, indent=2), encoding="utf-8")
    for f in (hedef / "cache").glob("gomme_havuz_*.npz") if (hedef / "cache").exists() else []:
        o = K / "onbellek" / f.name
        o.parent.mkdir(exist_ok=True)
        if not o.exists():
            shutil.copy2(f, o); print("önbellek alındı:", o.name, sha(o)[:16])
        elif sha(o) != sha(f):
            print("UYARI: önbellek farklı, üzerine yazılmadı:", f.name)
    print(f"alınan {len(alinan)} · atlanan {len(atlanan)} · başarısız {len(basarisiz)} · tamamlanan toplam {len(tam['isler'])}")
    for x in basarisiz + atlanan:
        print("  ", x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
