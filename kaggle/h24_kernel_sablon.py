# -*- coding: utf-8 -*-
"""H24 Kaggle kernel önyükleyicisi (h24_paket_hazirla.py bu şablondan kernels/<ad>/kernel.py üretir; __KERNEL__/__MOD__).

1) Paketi /kaggle/input altında bul (paket_manifest.json, paket_turu "h24"; yoksa ws.zip'i aç) → /tmp/ws.
2) MOTOR DENETİMİ (kernel başında, otomatik, loglanır → /kaggle/working/motor_secimi.json + motor_denetim_<aday>.json):
   - duman: varyantlar/h24/motor_adaylari.json sırayla: uv venv + pinli paket → model indirme (HF, revizyon pinli) →
     GPU0'da vLLM sunucusu → motor_denetim.py (AWQ çekirdeği, NaN yok, prefix caching). İlk GEÇEN seçilir.
     hf adayı: sunucu yok; icl_kos.py --motor hf ile 16 sorguluk işlerlik sınaması.
   - tam: YALNIZ varyantlar/h24/motor_secimi.json'daki pinli aday (dumandan); denetimden geçmezse DUR (sessiz geçiş yok).
3) T4×2: GPU başına bir sunucu (port 8000+g) ve bir kaggle_kos.py süreci (isler/<kernel>_g<g>.jsonl; bir verinin bütün
   kolları aynı GPU'da). Tek GPU görünürse iki liste sırayla GPU0'da.
4) duman sonu: butce.py (merdiven projeksiyonu, yalnız süre) + beklenti_kontrol (v3-icl-duman aşama 1).
Test etiketleri hiçbir adımda okunmaz; kilitli tahmin dosyaları yalnız yazılır.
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
KERNEL = "__KERNEL__"
MOD = "__MOD__"
OUT = Path("/kaggle/working")
WS = Path("/tmp/ws")
HF_HOME = "/tmp/hf"
SURUM_KODU = ("import importlib.metadata as m, json\n"
              "d = {}\n"
              "for p in ('torch', 'transformers', 'tokenizers', 'vllm', 'autoawq', 'xformers'):\n"
              "    try:\n"
              "        d[p] = m.version(p)\n"
              "    except Exception:\n"
              "        pass\n"
              "print(json.dumps(d))")


def paket_bul():
    for kok, _, dosyalar in os.walk("/kaggle/input"):
        if "paket_manifest.json" in dosyalar and (Path(kok) / "varyantlar" / "h24").exists():
            return Path(kok)
    for kok, _, dosyalar in os.walk("/kaggle/input"):
        if "ws.zip" in dosyalar:
            hedef = Path("/tmp/ws_zip")
            with zipfile.ZipFile(Path(kok) / "ws.zip") as z:
                z.extractall(hedef)
            for k2, _, d2 in os.walk(hedef):
                if "paket_manifest.json" in d2 and (Path(k2) / "varyantlar" / "h24").exists():
                    return Path(k2)
    raise SystemExit("H24 paketi bulunamadı (/kaggle/input altında varyantlar/h24 + paket_manifest.json yok)")


def yaz(ad, veri):
    (OUT / ad).write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")


def gpu_sayisi():
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return sum(1 for l in r.stdout.splitlines() if l.startswith("GPU "))
    except Exception:  # noqa: BLE001
        return 0


def main():
    kaynak = paket_bul()
    print("[h24-kernel]", KERNEL, MOD, "paket:", kaynak, flush=True)
    if WS.exists():
        shutil.rmtree(WS)
    shutil.copytree(kaynak, WS)
    sys.path.insert(0, str(WS / "varyantlar" / "h24"))
    import sunucu as S  # yalnız stdlib

    env = S.ortam(HF_HOME)
    ngpu = gpu_sayisi()
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    print(smi, flush=True)
    H = WS / "varyantlar" / "h24"
    if MOD == "duman":
        adaylar = json.loads((H / "motor_adaylari.json").read_text(encoding="utf-8"))["adaylar"]
    else:
        ms = H / "motor_secimi.json"
        if not ms.exists():
            yaz("motor_secimi.json", {"gecti": False, "neden": "pakette motor_secimi.json yok (önce b3duman)"})
            raise SystemExit("DUR: pinli motor seçimi yok — tam koşum dumansız başlamaz")
        adaylar = [json.loads(ms.read_text(encoding="utf-8"))["aday"]]
    denetim, secilen, sunucular, model_hazir = [], None, {}, set()
    for aday in adaylar:
        t_a = time.time()
        kayit = {"aday": aday, "baslangic_sn": round(t_a - T0, 1)}
        py, kur_sn, rc = S.venv_kur(aday)
        kayit.update({"venv_python": py, "kurulum_sn": kur_sn, "kurulum_rc": rc})
        if not py:
            kayit["sonuc"] = "kurulum başarısız"; denetim.append(kayit); continue
        if aday["model"] not in model_hazir:
            ind_sn, rc = S.model_indir(py, aday["model"], env)
            kayit.update({"model_indirme_sn": ind_sn, "model_indirme_rc": rc})
            if rc != 0:
                kayit["sonuc"] = "model indirilemedi"; denetim.append(kayit); continue
            model_hazir.add(aday["model"])
        env_a = {**env, **{k: str(v) for k, v in (aday.get("env") or {}).items()}, "HF_HUB_OFFLINE": "1"}
        surum = subprocess.run([py, "-c", SURUM_KODU], capture_output=True, text=True, env=env_a)
        kayit["surumler"] = surum.stdout.strip() or surum.stderr[-500:]
        if aday.get("motor", "vllm-sunucu") == "vllm-sunucu":
            log = OUT / f"sunucu_{aday['ad']}_g0.log"
            proc, cmd = S.baslat(py, 0, 8000, aday, log, env_a)
            ok, yuk_sn, neden = S.hazir_bekle("http://127.0.0.1:8000", proc)
            kayit.update({"sunucu_komut": cmd, "sunucu_hazir": ok, "sunucu_yukleme_sn": yuk_sn, "sunucu_neden": neden})
            if ok:
                r = subprocess.run([py, str(H / "motor_denetim.py"), "--sunucu", "http://127.0.0.1:8000",
                                    "--out", str(OUT / f"motor_denetim_{aday['ad']}.json")], env=env_a, cwd=str(WS), timeout=2400)
                kayit["denetim_rc"] = r.returncode
                ok = r.returncode == 0
            if not ok:
                kayit["sonuc"] = "BAŞARISIZ"; kayit["sunucu_log_kuyrugu"] = S.log_kuyrugu(log, 80)
                S.durdur(proc); denetim.append(kayit)
                time.sleep(10)
                continue
            sunucular[0] = proc
        else:
            d = OUT / "motor_denetim_hf"
            d.mkdir(exist_ok=True)
            r = subprocess.run([py, str(H / "icl_kos.py"), "--motor", "hf", "--model", aday["model"], "--veri", "emotion",
                                "--kol", "sifir", "--seed", "0", "--val-ilk", "16", "--out", str(d / "metrics.json")],
                               env={**env_a, "CUDA_VISIBLE_DEVICES": "0", "H24_GPU": "0"}, cwd=str(WS), timeout=3600)
            kayit["denetim_rc"] = r.returncode
            try:
                g = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["gecersiz_oran"]
            except Exception:  # noqa: BLE001
                g = None
            kayit["hf_gecersiz_oran_16"] = g
            if not (r.returncode == 0 and g is not None and g < 0.5):
                kayit["sonuc"] = "BAŞARISIZ"; denetim.append(kayit); continue
        kayit["sonuc"] = "GEÇTİ"; kayit["sure_sn"] = round(time.time() - t_a, 1)
        denetim.append(kayit)
        secilen = (aday, py, env_a)
        break
    secim = {"kernel": KERNEL, "mod": MOD, "gecti": secilen is not None, "aday": secilen[0] if secilen else None,
             "venv_python": secilen[1] if secilen else None, "oturum_kurulum_sn": round(time.time() - T0, 1),
             "gpu_sayisi": ngpu, "nvidia_smi": smi[-3000:], "denetimler": denetim}
    yaz("motor_secimi.json", secim)
    print("[h24-kernel] motor seçimi:", json.dumps({k: secim[k] for k in ("gecti", "aday", "oturum_kurulum_sn")}, ensure_ascii=False), flush=True)
    if not secilen:
        raise SystemExit("DUR: hiçbir motor adayı denetimi geçmedi (motor_secimi.json)")
    aday, py, env_a = secilen
    motor = aday.get("motor", "vllm-sunucu")
    gpular = [0, 1] if ngpu >= 2 else [0]
    if motor == "vllm-sunucu" and 1 in gpular:
        log = OUT / f"sunucu_{aday['ad']}_g1.log"
        proc, _ = S.baslat(py, 1, 8001, aday, log, env_a)
        ok, yuk_sn, neden = S.hazir_bekle("http://127.0.0.1:8001", proc)
        print(f"[h24-kernel] GPU1 sunucusu: {ok} {yuk_sn}s {neden}", flush=True)
        if ok:
            sunucular[1] = proc
        else:
            S.durdur(proc); gpular = [0]
    listeler = {0: [WS / "isler" / f"{KERNEL}_g0.jsonl"], 1: [WS / "isler" / f"{KERNEL}_g1.jsonl"]}
    if gpular == [0]:
        listeler = {0: listeler[0] + listeler[1]}
    surecler = {}
    for g in gpular:
        birlesik = WS / "isler" / f"{KERNEL}_kos_g{g}.jsonl"
        birlesik.write_text("".join(p.read_text(encoding="utf-8") for p in listeler[g] if p.exists()), encoding="utf-8")
        env_k = {**env_a, "H24_SUNUCU": f"http://127.0.0.1:{8000 + g}", "H24_GPU": str(g), "KAGGLE_KOS_GPU": str(g),
                 "H24_MOTOR": motor, "H24_MODEL": aday["model"], "H24_PARTI": "256"}
        fh = open(OUT / f"kaggle_kos_g{g}.log", "w", encoding="utf-8", errors="replace")
        surecler[g] = (subprocess.Popen([py, str(WS / "kaggle_kos.py"), "--ws", str(WS), "--is", f"isler/{birlesik.name}",
                                         "--cikti", str(OUT), "--t0", str(T0), "--durum", f"kaggle_durum_g{g}.json"],
                                        cwd=str(WS), env=env_k, stdout=fh, stderr=subprocess.STDOUT), fh)
        print(f"[h24-kernel] kaggle_kos GPU{g} başladı: {birlesik.name}", flush=True)
    rcs, yeniden_bas = {}, {}
    while surecler:
        for g, sp in list(sunucular.items()):  # b3a-1 dersi: sampler OOM ile ölen sunucu → yeniden başlat (iş, istemci tekrarında sürer)
            if g in surecler and sp.poll() is not None and yeniden_bas.get(g, 0) < 3:
                yeniden_bas[g] = yeniden_bas.get(g, 0) + 1
                print(f"[h24-kernel] GPU{g} sunucusu öldü rc={sp.returncode}; yeniden başlatılıyor ({yeniden_bas[g]}/3)", flush=True)
                proc, _ = S.baslat(py, g, 8000 + g, aday, OUT / f"sunucu_{aday['ad']}_g{g}_r{yeniden_bas[g]}.log", env_a)
                sunucular[g] = proc
        for g in list(surecler):
            p, fh = surecler[g]
            if p.poll() is not None:
                rcs[g] = p.returncode; fh.close(); del surecler[g]
                print(f"[h24-kernel] kaggle_kos GPU{g} bitti rc={rcs[g]} ({(time.time() - T0) / 3600:.2f} sa)", flush=True)
        time.sleep(30)
    for proc in sunucular.values():
        S.durdur(proc)
    ozet = {"kernel": KERNEL, "mod": MOD, "gpular": gpular, "kaggle_kos_rc": rcs, "toplam_sa": round((time.time() - T0) / 3600, 3)}
    if MOD == "duman":
        r = subprocess.run([py, str(H / "butce.py"), "--runs", str(OUT / "runs"), "--kurulum", str(OUT / "motor_secimi.json"),
                            "--out", str(OUT / "butce_projeksiyon.json")], cwd=str(WS))
        ozet["butce_rc"] = r.returncode
        r = subprocess.run([py, str(WS / "sk" / "beklenti_kontrol.py"), "--kok", str(OUT), "--kuyruk", "v3-icl-duman", "--asama", "1",
                            "--beklenti", str(WS / "kuyruk" / "v3-icl-duman.beklenti.json")], cwd=str(WS))
        ozet["duman_beklenti_rc"] = r.returncode
    yaz("kernel_ozet.json", ozet)
    print("[h24-kernel] ÖZET", json.dumps(ozet, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
