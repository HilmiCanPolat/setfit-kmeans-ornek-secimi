# -*- coding: utf-8 -*-
"""Kaggle paketi + iş listeleri + kernel klasörleri üretir (yerelde, CPU, saniyeler; koşum BAŞLATMAZ).

Paket (DW/kaggle/paket/ws/ → Kaggle Dataset `hilmicanpolat/fsv2-paket`, private):
  scripts/rakip_kos.py, scripts/gomme_kur_v2.py      (DW/scripts'ten birebir kopya; sha256 manifestte)
  varyantlar/**                                      (*.py, *.md, *.json; cache/, denetim/, __pycache__ HARİÇ)
  varyantlar/_ortak/cache/gomme_havuz_{banking77,clinc150}.npz  (YALNIZ kaggle/onbellek/'te varsa: duman kernelinde
                                                     T4'te kurulup çekilen önbellek; bütün Kaggle kolları AYNI önbellekle seçer)
  data/{banking77,clinc150}/{pool,val,test}.parquet + splits.json
  kuyruk/<kaggle kuyrukları>.beklenti.json           (ön-kayıtlı; aşama kapısı Kaggle'da da aynı betikle)
  sk/kosum.py, sk/beklenti_kontrol.py               (SK kopyası; damga + kapı aynı kod)
  kaggle_kos.py, requirements-kaggle.txt (env/requirements.lock − torch; torch 2.6.0+cu124 ayrı index'ten)
  isler/<kernel>.jsonl, tamamlanan.json, paket_manifest.json
Kerneller (DW/kaggle/kernels/<ad>/kernel.py + kernel-metadata.json; GPU T4, internet açık, private):
  duman : v2-g0-kaggle önbellek (banking77, clinc150) + duman_banking77 s0 (rastgele --hizli) + duman_kmeans_banking77 s0
          (--hizli) + seçim-kontrol (--yalniz-secim; 4 strateji × banking77 s0–2 + clinc150 s0)
  b77a  : v2-rakip-kaggle banking77 (duman, ön-uçuş 2, tam 20) + v2-k-kaggle banking77 (duman + 20) + v2-teyit-kaggle
          (kmeans_banking77-test s10; asılla aynı oturum/CPU)
  b77b  : v2-t1-kaggle + v2-t2-kaggle banking77 (duman + 20 her biri)
  c150a : v2-rakip-kaggle clinc150 (duman, ön-uçuş 2, tam 20) + v2-k-kaggle clinc150 (20)
  c150b : v2-t1-kaggle + v2-t2-kaggle clinc150 (20 + 20)
Kullanım: python kaggle/paket_hazirla.py
"""
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DW = Path(__file__).resolve().parents[1]
DWF = str(DW).replace("\\", "/")
SK = DW.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
K = Path(__file__).resolve().parent
PAKET = K / "paket"
WS = PAKET / "ws"
KULLANICI = "hilmicanpolat"
DATASET = f"{KULLANICI}/fsv2-paket"
VERI = ("banking77", "clinc150")
KUYRUKLAR = ("v2-rakip-kaggle", "v2-k-kaggle", "v2-t1-kaggle", "v2-t2-kaggle", "v2-teyit-kaggle")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def oku(ad):
    return [json.loads(l) for l in (DW / "kuyruk" / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def veri_of(j):
    k = j["komut"]
    return k[k.index("--veri") + 1] if "--veri" in k else None


def is_cevir(j, kuyruk):
    k = list(j["komut"])
    komut = ["{PY}"] + [c.replace(DWF, "{WS}") for c in k[1:]]
    assert all("C:/" not in c and "C:\\" not in c for c in komut), komut
    return {"kuyruk": kuyruk, "varyant": j["varyant"], "seed": str(j["seed"]), "asama": int(j.get("asama", 3)),
            "hipotez": j.get("hipotez"), "ebeveyn": j.get("ebeveyn"), "etiket": j.get("etiket", ""),
            "zaman_siniri_dk": j.get("zaman_siniri_dk"), "kural": j.get("kural"), "komut": komut}


def secim_kontrol():
    L = []
    for v, seedler in (("banking77", (0, 1, 2)), ("clinc150", (0,))):
        for sec in ("rastgele", "kmeans", "typiclust", "kcenter"):
            for s in seedler:
                L.append({"kuyruk": "kaggle-secim-kontrol", "varyant": f"secimk_{sec}_{v}", "seed": str(s), "asama": 3,
                          "hipotez": None, "ebeveyn": None, "etiket": "Kaggle seçim determinizmi (--yalniz-secim; yerelle havuz_idx)",
                          "zaman_siniri_dk": 10.0, "kural": None, "yalniz_secim": True,
                          "komut": ["{PY}", "{WS}/scripts/rakip_kos.py", "--veri", v, "--seed", str(s), "--n", "8",
                                    "--secim", sec, "--yalniz-secim", "--out", "{RUN_DIR}/metrics.json"]})
    return L


def is_listeleri():
    Q = {q: [is_cevir(j, q) for j in oku(q)] for q in KUYRUKLAR}
    sec = lambda q, v, **kw: [j for j in Q[q] if veri_of(j) == v and all(j.get(a) == b for a, b in kw.items())]  # noqa: E731
    g0 = {"kuyruk": "v2-g0-kaggle", "varyant": "gomme_kaggle", "seed": "0", "asama": 3, "hipotez": None, "ebeveyn": None,
          "etiket": "v2 gomme onbellegi banking77+clinc150 (T4; bir kez, bütün Kaggle kolları bunu kullanır)",
          "zaman_siniri_dk": 20.0, "kural": None,
          "komut": ["{PY}", "{WS}/scripts/gomme_kur_v2.py", "--veri", "banking77,clinc150", "--out", "{RUN_DIR}/metrics.json"]}
    duman = [g0] + sec("v2-rakip-kaggle", "banking77", asama=1) + sec("v2-k-kaggle", "banking77", asama=1) + secim_kontrol()
    return {
        "duman": duman,
        # teyit asılla AYNI oturumda (aynı makine/CPU): kmeans merkez seçiminde 2 üyeli kümelerin kesin eşitliği float32
        # yuvarlamasıyla kırılıyor (|ΔS| ≤ 5e-7; secim_karsilastirma.json) → farklı CPU'da seçim değişebilir
        "b77a": sec("v2-rakip-kaggle", "banking77") + sec("v2-k-kaggle", "banking77") + Q["v2-teyit-kaggle"],
        "b77b": sec("v2-t1-kaggle", "banking77") + sec("v2-t2-kaggle", "banking77"),
        "c150a": sec("v2-rakip-kaggle", "clinc150") + sec("v2-k-kaggle", "clinc150"),
        "c150b": sec("v2-t1-kaggle", "clinc150") + sec("v2-t2-kaggle", "clinc150"),
    }


def kopya(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if WS.exists():
        shutil.rmtree(WS)
    WS.mkdir(parents=True)
    for f in ("rakip_kos.py", "gomme_kur_v2.py"):
        kopya(DW / "scripts" / f, WS / "scripts" / f)
    for f in (DW / "varyantlar").rglob("*"):
        r = f.relative_to(DW / "varyantlar")
        if f.is_dir() or {"cache", "denetim", "__pycache__"} & set(r.parts) or f.suffix not in (".py", ".md", ".json"):
            continue
        kopya(f, WS / "varyantlar" / r)
    onb = {}
    for v in VERI:
        npz = K / "onbellek" / f"gomme_havuz_{v}.npz"
        if npz.exists():
            kopya(npz, WS / "varyantlar" / "_ortak" / "cache" / npz.name)
            onb[v] = sha(npz)
    for v in VERI:
        for f in ("pool.parquet", "val.parquet", "test.parquet", "splits.json"):
            kopya(DW / "data" / v / f, WS / "data" / v / f)
    for q in KUYRUKLAR:
        b = DW / "kuyruk" / f"{q}.beklenti.json"
        if b.exists():
            kopya(b, WS / "kuyruk" / b.name)
    for f in ("kosum.py", "beklenti_kontrol.py"):
        kopya(SK / f, WS / "sk" / f)
    kopya(K / "kaggle_kos.py", WS / "kaggle_kos.py")
    req = [l for l in (DW / "env" / "requirements.lock").read_text(encoding="utf-8").splitlines()
           if l.strip() and not l.lower().startswith("torch==")]
    (WS / "requirements-kaggle.txt").write_text("\n".join(req) + "\n", encoding="utf-8")
    IL = is_listeleri()
    (WS / "isler").mkdir()
    for ad, L in IL.items():
        with open(WS / "isler" / f"{ad}.jsonl", "w", encoding="utf-8") as fh:
            for j in L:
                fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    tp = K / "tamamlanan.json"
    tam = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {"isler": []}
    kopya(tp, WS / "tamamlanan.json") if tp.exists() else (WS / "tamamlanan.json").write_text(json.dumps(tam), encoding="utf-8")
    man = {"olusturma": datetime.now().isoformat(timespec="seconds"), "dataset": DATASET, "onbellek_sha256": onb,
           "isler": {a: len(L) for a, L in IL.items()}, "tamamlanan": len(tam.get("isler", [])),
           "dosyalar": {str(f.relative_to(WS)).replace("\\", "/"): sha(f) for f in sorted(WS.rglob("*")) if f.is_file()},
           "kaynak_sha": {"rakip_kos.py": sha(DW / "scripts" / "rakip_kos.py"), "requirements.lock": sha(DW / "env" / "requirements.lock")}}
    (WS / "paket_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    (PAKET / "dataset-metadata.json").write_text(json.dumps(
        {"title": "fsv2-paket", "id": DATASET, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    sablon = (K / "kernel_sablon.py").read_text(encoding="utf-8")
    for ad in IL:
        kd = K / "kernels" / ad
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "kernel.py").write_text(sablon.replace('"__IS__"', json.dumps(ad)), encoding="utf-8")
        (kd / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{KULLANICI}/fsv2-{ad}", "title": f"fsv2-{ad}", "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": [], "model_sources": [],
            "machine_shape": "NvidiaTeslaT4"}, indent=2), encoding="utf-8")
    print("paket:", WS, f"({sum(1 for f in WS.rglob('*') if f.is_file())} dosya)", "önbellek:", list(onb) or "YOK (duman kurar)")
    for a, L in IL.items():
        print(f"  iş listesi {a}: {len(L)} iş", {q: sum(1 for j in L if j['kuyruk'] == q) for q in sorted({j['kuyruk'] for j in L})})
    return 0


if __name__ == "__main__":
    sys.exit(main())
