# -*- coding: utf-8 -*-
"""H24 Kaggle motor yönetimi (YALNIZ stdlib; kernel önyükleyicisi Kaggle sistem Python'uyla içe aktarır).

- venv_kur(aday): uv ile ayrı sanal ortam (Python aday["python"]) + pinli paketler (vllm==X, pandas, pyarrow,
  scikit-learn). Kaggle'ın önkurulu torch'una dokunulmaz; her aday kendi ortamında.
- model_indir(py, model): huggingface_hub.snapshot_download(repo, revision=pin) — indirme süresi ayrı ölçülür.
- baslat(py, gpu, port, aday): vLLM OpenAI sunucusu, CUDA_VISIBLE_DEVICES=gpu. Ayarlar (kart): dtype float16,
  quantization awq|gptq, enable_prefix_caching, max_model_len 16384, gpu_memory_utilization 0.90, seed 0,
  max_num_seqs = parti (256). vLLM < 0.10.2'de istek günlüğü varsayılan açık → --disable-log-requests (günlük şişmesin).
- hazir_bekle(url, proc): /v1/models 200 olana dek (süreç ölürse hata).
Kart: motor seçimi YALNIZ dumanda (sm75 denetimi), tam koşumda pinli tek aday.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODELLER = {"awq": ("Qwen/Qwen2.5-7B-Instruct-AWQ", "b25037543e9394b818fdfca67ab2a00ecc7dd641", "awq"),
            "gptq": ("Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "e9c932ac1893a49ae0fc497ad6e1e86e2e39af20", "gptq")}
TEMEL_PAKET = ["pandas", "pyarrow", "scikit-learn"]


def sh(cmd, **kw):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def surum_tuple(s):
    out = []
    for p in str(s).split("."):
        d = "".join(ch for ch in p if ch.isdigit())
        out.append(int(d) if d else 0)
    return tuple(out)


def uv_yolu():
    u = shutil.which("uv")
    if not u:
        sh([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        u = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    return u


def venv_kur(aday, kok="/tmp"):
    """Dönüş: (python_yolu, kurulum_sn, rc)."""
    t0 = time.time()
    tag = aday["ad"]
    vd = Path(kok) / f"venv_{tag}"
    py = vd / "bin" / "python"
    if py.exists():
        return str(py), 0.0, 0
    uv = uv_yolu()
    r = sh([uv, "venv", str(vd), "--python", aday.get("python", "3.12"), "--seed"])
    if r.returncode != 0:
        return None, time.time() - t0, r.returncode
    paket = list(aday.get("paketler") or [f"vllm=={aday['vllm']}"]) + TEMEL_PAKET
    r = sh([uv, "pip", "install", "--python", str(py)] + paket)
    return (str(py) if r.returncode == 0 else None), round(time.time() - t0, 1), r.returncode


def model_indir(py, model, env):
    repo, rev, _ = MODELLER[model]
    t0 = time.time()
    r = sh([py, "-c", f"from huggingface_hub import snapshot_download as s; print(s({repo!r}, revision={rev!r}))"], env=env)
    return round(time.time() - t0, 1), r.returncode


def baslat(py, gpu, port, aday, log_yolu, env, parti=256):
    repo, rev, nicem = MODELLER[aday["model"]]
    cmd = [py, "-m", "vllm.entrypoints.openai.api_server", "--model", repo, "--revision", rev, "--tokenizer-revision", rev,
           "--served-model-name", "qwen", "--host", "127.0.0.1", "--port", str(port), "--dtype", "float16",
           "--quantization", nicem, "--enable-prefix-caching", "--max-model-len", "16384",
           "--gpu-memory-utilization", "0.88", "--seed", "0", "--max-num-seqs", str(min(parti, 128)), "--max-logprobs", "20"]
    if surum_tuple(aday.get("vllm", "0")) < (0, 10, 2):  # 0.10.2'den sonra istek günlüğü varsayılan kapalı (bayrak kaldırıldı)
        cmd.append("--disable-log-requests")
    cmd += list(aday.get("ek_arg") or [])
    e = {**env, **{k: str(v) for k, v in (aday.get("env") or {}).items()}, "CUDA_VISIBLE_DEVICES": str(gpu)}
    fh = open(log_yolu, "w", encoding="utf-8", errors="replace")
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=e)
    return proc, " ".join(cmd)


def hazir_bekle(url, proc, zaman_sn=1500):
    t0 = time.time()
    while time.time() - t0 < zaman_sn:
        if proc.poll() is not None:
            return False, round(time.time() - t0, 1), f"sunucu süreci bitti rc={proc.returncode}"
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
                if r.status == 200:
                    return True, round(time.time() - t0, 1), "hazır"
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return False, round(time.time() - t0, 1), "zaman aşımı"


def durdur(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def log_kuyrugu(yol, n=200):
    try:
        return Path(yol).read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def yaz(yol, veri):
    Path(yol).write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")


def ortam(hf_home):
    return {**os.environ, "HF_HOME": hf_home, "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
