# -*- coding: utf-8 -*-
"""Kaggle Dataset yükleme (private): DW/kaggle/paket/ → hilmicanpolat/fsv2-paket.
Önce `python kaggle/paket_hazirla.py`. Dataset yoksa `datasets create`, varsa `datasets version`.
-r zip: ws/ klasörü zip olarak gider (Kaggle açar; açmazsa kernel ws.zip'i kendisi açar). -t: parquet CSV'ye ÇEVRİLMEZ.
Kullanım: python kaggle/yukle.py [-m "mesaj"]
          H24: python kaggle/yukle.py --paket kaggle/paket_h24 --dataset hilmicanpolat/fsv3-icl-paket -m "<mesaj>"
"""
import argparse
import subprocess
import sys
from pathlib import Path

K = Path(__file__).resolve().parent
DATASET = "hilmicanpolat/fsv2-paket"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--mesaj", default="paket güncellemesi")
    p.add_argument("--paket", default=str(K / "paket"), help="paket klasörü (içinde ws/ + dataset-metadata.json)")
    p.add_argument("--dataset", default=DATASET)
    a = p.parse_args()
    paket = Path(a.paket).resolve()
    if not (paket / "ws" / "paket_manifest.json").exists():
        print("paket yok: önce python kaggle/paket_hazirla.py"); return 2
    var = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "status", a.dataset], capture_output=True, text=True)
    if var.returncode == 0 and "ready" in var.stdout.lower():
        cmd = [sys.executable, "-m", "kaggle", "datasets", "version", "-p", str(paket), "-m", a.mesaj, "-r", "zip", "-t"]
    else:
        cmd = [sys.executable, "-m", "kaggle", "datasets", "create", "-p", str(paket), "-r", "zip", "-t"]
    print("$", " ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
