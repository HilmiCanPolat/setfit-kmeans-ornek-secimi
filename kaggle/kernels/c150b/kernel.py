# -*- coding: utf-8 -*-
"""Kaggle kernel önyükleyicisi (kernel_hazirla.py bu şablondan kernels/<ad>/kernel.py üretir; __IS__ yer tutucusu).
1) paketi /kaggle/input altında bul (paket_manifest.json; yoksa ws.zip'i aç) → /tmp/ws'e kopyala (yazılabilir)
2) pinli paketleri kur (env/requirements.lock'tan: torch 2.6.0+cu124, setfit 1.2.0, sentence-transformers 6.1.0,
   transformers 5.18.0 ...) → /kaggle/working/ortam.json + pip_freeze.txt
3) kaggle_kos.py ile iş listesini koş → /kaggle/working/runs/<varyant>_s<seed>/
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
IS = "c150b"
OUT = Path("/kaggle/working")
WS = Path("/tmp/ws")


def sh(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def paket_bul():
    for kok, _, dosyalar in os.walk("/kaggle/input"):
        if "paket_manifest.json" in dosyalar:
            return Path(kok)
    for kok, _, dosyalar in os.walk("/kaggle/input"):
        if "ws.zip" in dosyalar:
            hedef = Path("/tmp/ws_zip")
            with zipfile.ZipFile(Path(kok) / "ws.zip") as z:
                z.extractall(hedef)
            for k2, _, d2 in os.walk(hedef):
                if "paket_manifest.json" in d2:
                    return Path(k2)
    raise SystemExit("paket bulunamadı (/kaggle/input altında paket_manifest.json / ws.zip yok)")


def main():
    kaynak = paket_bul()
    print("[kernel] paket:", kaynak, flush=True)
    if WS.exists():
        shutil.rmtree(WS)
    shutil.copytree(kaynak, WS)
    t_kur = time.time()
    py = sys.executable
    sh([py, "-m", "pip", "install", "-q", "torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu124"])
    sh([py, "-m", "pip", "install", "-q", "-r", str(WS / "requirements-kaggle.txt")])
    subprocess.run([py, "-m", "pip", "uninstall", "-y", "-q", "torchvision", "torchaudio"])  # torch 2.6 ile uyumsuz sürümler
    kur_sn = round(time.time() - t_kur, 1)
    frz = subprocess.run([py, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (OUT / "pip_freeze.txt").write_text(frz, encoding="utf-8")
    dog = subprocess.run([py, "-c", "import sys,torch,setfit,sentence_transformers as st,transformers as tf,sklearn,numpy,pandas;"
                          "print(sys.version.split()[0],torch.__version__,torch.version.cuda,torch.cuda.is_available(),"
                          "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-',setfit.__version__,st.__version__,"
                          "tf.__version__,sklearn.__version__,numpy.__version__,pandas.__version__)"],
                         capture_output=True, text=True)
    print("[kernel] ortam:", dog.stdout.strip(), dog.stderr[-2000:], flush=True)
    (OUT / "ortam.json").write_text(json.dumps({"is": IS, "kurulum_sn": kur_sn, "dogrulama": dog.stdout.strip(),
                                                "hata": dog.stderr[-2000:]}, ensure_ascii=False, indent=2), encoding="utf-8")
    if dog.returncode != 0:
        raise SystemExit("ortam doğrulaması başarısız")
    rc = subprocess.run([py, str(WS / "kaggle_kos.py"), "--ws", str(WS), "--is", f"isler/{IS}.jsonl", "--cikti", str(OUT),
                         "--t0", str(T0)]).returncode
    print(f"[kernel] bitti rc={rc} toplam {(time.time() - T0) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
