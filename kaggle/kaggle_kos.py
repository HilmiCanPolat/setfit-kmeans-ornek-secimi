# -*- coding: utf-8 -*-
"""Kaggle koşucusu — iş listesini (isler/<ad>.jsonl) sırayla koşar; kosum.py ile AYNI damga sözleşmesi.

Her iş → {CIKTI}/runs/<varyant>_s<seed>/ : config.json (kosum.py alanları + donanim/kaggle), stdout.log, .heartbeat,
progress.json, metrics.json, secim.json, preds_val.csv, test_kilitli.json, preds_test_kilitli.csv, .done
({"rc","sure_sn","bitis","metrics_var","metrics"}). Erken durdurma kuralı ve kalp atışı SK/kosum.py'nin kendi
fonksiyonlarıyla (kural_denetle / heartbeat_dongusu; import, kopya değil).

Kaldığı yerden devam: (i) {CIKTI}/runs/<ad>/.done rc=0 olan iş atlanır (aynı oturum); (ii) paketteki tamamlanan.json
(önceki oturumlardan çekilip yerelde damgası doğrulanan işler) atlanır.
Aşama kapısı (kuyruk.py --kademeli eşdeğeri): bir kuyruğun aşama-k işleri bu oturumda koştuysa, aynı kuyruğun daha
yüksek aşamalı ilk işinden önce SK/beklenti_kontrol.py (paketteki ön-kayıtlı beklenti) çalışır; rc=2 (İHLAL) → o
kuyruğun kalan işleri BAŞLATILMAZ. Oturum sınırı: geçen süre + tahmini iş süresi × 1.15 > --oturum-sn ise yeni iş
başlatılmaz (çıktılar kaydedilsin diye kernel temiz biter).
Test dosyaları yazılır ama bu betik OKUMAZ (yalnız dosya varlığı).

Kullanım (kernel içinden): python kaggle_kos.py --ws /tmp/ws --is isler/b77a.jsonl --cikti /kaggle/working
                            [--oturum-sn 40500] [--t0 <epoch>]
"""
import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def atomik(yol, veri):
    yol = Path(yol)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def gpu_adi():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi yok: {e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ws", required=True)
    p.add_argument("--is", dest="is_", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--oturum-sn", type=float, default=40500.0)  # 11.25 sa (Kaggle GPU oturumu 12 sa)
    p.add_argument("--t0", type=float, default=None, help="kernel başlangıcı (epoch); kurulum süresi bütçeye dahil")
    p.add_argument("--durum", default="kaggle_durum.json", help="özet dosyası adı (T4×2'de iki süreç: süreç başına ayrı)")
    a = p.parse_args()
    t_bas = a.t0 or time.time()
    ws, cikti = Path(a.ws).resolve(), Path(a.cikti).resolve()
    runs = cikti / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ws / "sk"))
    import kosum  # SK/kosum.py — heartbeat + kural (aynı kod)

    isler = [json.loads(l) for l in (ws / a.is_).read_text(encoding="utf-8").splitlines() if l.strip()]
    tp = ws / "tamamlanan.json"
    tamamlanan = set(json.loads(tp.read_text(encoding="utf-8")).get("isler", [])) if tp.exists() else set()
    manifest = json.loads((ws / "paket_manifest.json").read_text(encoding="utf-8"))
    gpu = gpu_adi()
    print(f"[kaggle_kos] {len(isler)} iş · tamamlanan (paket) {len(tamamlanan)} · GPU {gpu} · paket {manifest.get('olusturma')}")

    # önbellek denetimi: iş listesi önbellek kurmuyorsa paketteki npz sha256 manifestle aynı olmalı
    kuran = any("gomme_kur_v2.py" in " ".join(j["komut"]) for j in isler)
    if not kuran:
        import hashlib
        for v, beklenen in (manifest.get("onbellek_sha256") or {}).items():
            yol = ws / "varyantlar" / "_ortak" / "cache" / f"gomme_havuz_{v}.npz"
            gercek = hashlib.sha256(yol.read_bytes()).hexdigest() if yol.exists() else None
            if gercek != beklenen:
                print(f"[kaggle_kos] DUR: önbellek {v} sha {gercek} ≠ manifest {beklenen}")
                return 4
        gerekli = {j["komut"][j["komut"].index("--veri") + 1] for j in isler
                   if "--secim" in j["komut"] and j["komut"][j["komut"].index("--secim") + 1] != "rastgele"}
        eksik = sorted(v for v in gerekli if v not in (manifest.get("onbellek_sha256") or {}))
        if eksik:
            print(f"[kaggle_kos] DUR: önbellek gerektiren veri için pakette önbellek yok: {eksik} (önce duman kernelinin önbelleğini çek)")
            return 4

    env = {**os.environ, "HF_HOME": os.environ.get("HF_HOME", "/root/hf17"), "TOKENIZERS_PARALLELISM": "false",
           "WANDB_DISABLED": "true", "PYTHONIOENCODING": "utf-8",
           # Kaggle "T4 x2": Trainer iki GPU görürse DataParallel'e geçer (duman v1: cuda:0/cuda:1 hatası) ve yerel
           # tek-GPU protokolünden sapar → tek GPU
           # H24 (T4×2, iki bağımsız süreç): süreç başına GPU env KAGGLE_KOS_GPU ile verilir; varsayılan "0" (v2 ile aynı)
           "CUDA_VISIBLE_DEVICES": os.environ.get("KAGGLE_KOS_GPU", "0")}
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:  # noqa: BLE001
        cpu = platform.processor()
    kosan_asamalar, kapilanan, engelli, sureler = {}, set(), {}, {}
    ozet = []
    for i_is, j in enumerate(isler):  # (yeniden denemeler listeye i_is+1'e eklenir; liste yineleyicisi onları da görür)
        ad = f"{j['varyant']}_s{j['seed']}"
        kq, asama = j["kuyruk"], int(j.get("asama", 3))
        rd = runs / ad
        if ad in tamamlanan:
            ozet.append((ad, "ATLANDI-paket")); continue
        if (rd / ".done").exists() and json.loads((rd / ".done").read_text(encoding="utf-8")).get("rc") == 0:
            ozet.append((ad, "ATLANDI-oturum")); kosan_asamalar.setdefault(kq, set()).add(asama); continue
        if kq in engelli:
            ozet.append((ad, f"ENGELLİ ({engelli[kq]})")); continue
        # aşama kapısı
        for b in sorted(x for x in kosan_asamalar.get(kq, set()) if x < asama and (kq, x) not in kapilanan):
            bek = ws / "kuyruk" / f"{kq}.beklenti.json"
            r = subprocess.run([sys.executable, str(ws / "sk" / "beklenti_kontrol.py"), "--kok", str(cikti), "--kuyruk", kq,
                                "--asama", str(b), "--beklenti", str(bek)], capture_output=True, text=True, env=env)
            kapilanan.add((kq, b))
            print(f"[kaggle_kos] KAPI {kq} aşama {b} rc={r.returncode}")
            if r.returncode == 2:
                engelli[kq] = f"aşama {b} beklenti İHLAL"
        if kq in engelli:
            ozet.append((ad, f"ENGELLİ ({engelli[kq]})")); continue
        # oturum sınırı
        anahtar = (j["komut"][j["komut"].index("--veri") + 1] if "--veri" in j["komut"] else "?", "--hizli" in j["komut"])
        tahmin = sureler.get(anahtar, float(j.get("zaman_siniri_dk") or 30) * 60 * 0.6)
        gecen = time.time() - t_bas
        if gecen + tahmin * 1.15 > a.oturum_sn:
            print(f"[kaggle_kos] OTURUM SINIRI: geçen {gecen/3600:.2f} sa + tahmin {tahmin/60:.1f} dk > {a.oturum_sn/3600:.2f} sa → dur")
            ozet.append((ad, "OTURUM-SINIRI")); break
        if rd.exists():
            shutil.rmtree(rd)  # yarım (damgasız ya da rc≠0) iş: temiz yeniden (kosum.py'de yeni run_id eşdeğeri)
        rd.mkdir(parents=True)
        komut = [c.replace("{PY}", sys.executable).replace("{WS}", str(ws)).replace("{RUN_DIR}", str(rd)) for c in j["komut"]]
        kural = json.loads(j["kural"]) if isinstance(j.get("kural"), str) else j.get("kural")
        cfg = {"run_id": ad, "varyant": j["varyant"], "seed": str(j["seed"]), "etiket": j.get("etiket", ""),
               "ebeveyn": j.get("ebeveyn"), "hipotez": j.get("hipotez"), "kuyruk": kq, "asama": asama, "kural": kural,
               "komut": komut, "cwd": str(ws), "baslangic": simdi(), "makine": platform.node(),
               "donanim": "kaggle-T4", "gpu": gpu, "cpu": cpu, "kaggle_is_listesi": a.is_, "paket_olusturma": manifest.get("olusturma"),
               "yalniz_secim": bool(j.get("yalniz_secim"))}
        atomik(rd / "config.json", cfg)
        t0 = time.time()
        dur = threading.Event()
        with open(rd / "stdout.log", "w", encoding="utf-8", errors="replace") as log:
            log.write(f"# {simdi()} $ {' '.join(shlex.quote(c) for c in komut)}\n"); log.flush()
            proc = subprocess.Popen(komut, cwd=str(ws), stdout=log, stderr=subprocess.STDOUT,
                                    env={**env, "RUN_DIR": str(rd), "SEED": str(j["seed"])})
            (rd / ".pid").write_text(str(proc.pid), encoding="utf-8")
            hb = threading.Thread(target=kosum.heartbeat_dongusu, args=(rd, t0, dur, proc, kural), daemon=True)
            hb.start()
            print(f"[kaggle_kos] BAŞLADI {ad} ({kq} a{asama})")
            zs = float(j["zaman_siniri_dk"]) * 60 if j.get("zaman_siniri_dk") else None
            try:
                rc = proc.wait(timeout=zs)
            except subprocess.TimeoutExpired:
                proc.kill(); rc = 98
                log.write(f"\n# {simdi()} ZAMAN SINIRI AŞILDI ({j['zaman_siniri_dk']} dk) — öldürüldü\n")
        dur.set()
        sure = round(time.time() - t0, 1)
        if (rd / ".erken_durdurma.json").exists():
            rc = 95
        mf = rd / "metrics.json"
        metrics_var, metrics = False, None
        if mf.exists():
            try:
                metrics = json.loads(mf.read_text(encoding="utf-8")); metrics_var = isinstance(metrics, dict) and bool(metrics)
            except Exception as e:  # noqa: BLE001
                metrics = {"_hata": str(e)}
        if j.get("yalniz_secim"):
            if rc == 0 and not (rd / "secim.json").exists():
                rc = 99
        elif rc == 0 and not metrics_var:
            rc = 99
        shutil.rmtree(rd / "ckpt", ignore_errors=True)
        try:
            (rd / ".pid").unlink()
        except OSError:
            pass
        atomik(rd / ".done", {"rc": rc, "sure_sn": sure, "bitis": simdi(), "metrics_var": metrics_var,
                              "metrics": metrics if metrics_var else None})
        kosan_asamalar.setdefault(kq, set()).add(asama)
        if rc == 0 and not j.get("yalniz_secim"):
            sureler[anahtar] = sure
        m = metrics or {}
        print(f"[kaggle_kos] BİTTİ {ad} rc={rc} sure={sure}s val={m.get('val_accuracy')} egitim={m.get('egitim_sure_sn')} "
              f"vram={m.get('max_vram_mb')}")
        ozet.append((ad, f"rc={rc} {sure}s"))
        if rc != 0 and int(j.get("yeniden") or 0) > 0:
            # iş alanı "yeniden": n → aynı iş (aynı seed) temiz klasörle en çok n kez yeniden (H24 kart (0d))
            isler.insert(i_is + 1, {**j, "yeniden": int(j["yeniden"]) - 1})
            print(f"[kaggle_kos] YENİDEN {ad} (rc={rc}; kalan hak {int(j['yeniden']) - 1})")
        elif rc != 0 and asama < 3:
            engelli[kq] = f"aşama {asama} {ad} rc={rc}"

    # yeni kurulan önbellekleri dışarı al (çekme betiği paketlemeye taşır)
    onb = ws / "varyantlar" / "_ortak" / "cache"
    for f in onb.glob("gomme_havuz_*.npz"):
        if f.name.replace("gomme_havuz_", "").replace(".npz", "") not in (manifest.get("onbellek_sha256") or {}):
            (cikti / "cache").mkdir(exist_ok=True)
            shutil.copy2(f, cikti / "cache" / f.name)
    atomik(cikti / a.durum, {"bitis": simdi(), "sure_sa": round((time.time() - t_bas) / 3600, 3), "gpu": gpu,
                                         "is_listesi": a.is_, "ozet": ozet, "engelli": engelli})
    print("[kaggle_kos] ÖZET:", json.dumps(ozet, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
