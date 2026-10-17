# -*- coding: utf-8 -*-
"""v2 gömme önbelleği kurucusu (kuyruk satırı olarak koşar; v2-plan.md §2 sıra 0 `v2-g0`).

`varyantlar/_ortak/gomme.py::kur(veri)` fonksiyonunu DEĞİŞTİRMEDEN çağırır (ortak kod import edilir, yazılmaz) ve
kosum.py sözleşmesine uygun {RUN_DIR}/metrics.json yazar (önbellek boyu, süre, npz sha256, cihaz).
Var olan önbellek yeniden kurulmaz (--zorla yoksa): seçimlerin bütün kollarda AYNI önbellekle yapılması için
önbellek bir kez kurulur; sha256'sı metrics.json'a ve kuyruk beklentisine girer.

Kullanım: python scripts/gomme_kur_v2.py --veri emotion,dbpedia14 --out {RUN_DIR}/metrics.json [--zorla]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf17"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "varyantlar" / "_ortak"))
import gomme  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zorla", action="store_true")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    import torch
    cihaz = f"cuda:0 / {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "cpu"
    kayit, t0 = {}, time.time()
    for v in a.veri.split(","):
        yol = gomme.CACHE / f"gomme_havuz_{v}.npz"
        t = time.time()
        kuruldu = False
        if a.zorla or not yol.exists():
            gomme.kur(v)
            kuruldu = True
        z = gomme.yukle(v)  # anahtar denetimi (pool sha + model rev)
        kayit[v] = {"npz_sha256": sha(yol), "n_onbellek": int(len(z["idx"])), "n_ana": int(len(z["ana_idx"])),
                    "kuruldu": kuruldu, "sure_sn": round(time.time() - t, 2)}
        print(f"[gomme_kur_v2] {v}: {kayit[v]}", flush=True)
    m = {"n_onbellek": sum(x["n_onbellek"] for x in kayit.values()), "n_veri": len(kayit),
         "toplam_sure_sn": round(time.time() - t0, 2), "cihaz": cihaz, "model_rev": gomme.MODEL_REV, "veriler": kayit}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
