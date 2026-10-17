# -*- coding: utf-8 -*-
"""Tur 4f (H13b: MiniLM body lr 2e-5 → 1e-4, SST-2/CR, kmeans ↔ rastgele, s10–19) kuyruğunu ve ön-kayıtlı
beklentisini yazar (deney-yürütücü; koşum BAŞLATMAZ). Beklenti kuyruktan ÖNCE yazılır; var olan dosyaların üzerine yazmaz.
Referans sayılar koşum klasörlerinden (yalnız val_accuracy / süre; test okunmaz) ve teşhis önbelleğinden hesaplanır.
Kullanım: python scripts/kuyruk_tur4f_yaz.py"""
import json
import sys
from pathlib import Path
from statistics import mean

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe")
RK = str(WS / "scripts" / "rakip_kos.py")
AD = "tur4f"
VERI = ("sst2", "cr")
KOLLAR = ("rastgele", "kmeans")
SEEDLER = range(10, 20)
LR = 1e-4
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COGUNLUK = {"sst2": 0.5092, "cr": 0.6361}
SIZINTI_TEK = {"sst2": (0.9348, "maks 0.9048 (temiz10_sst2 s8) + 3 puan"), "cr": (0.962, "maks 0.9320 (kmeans_cr s5) + 3 puan")}
MPNET_KOL = {"rastgele": "rastgele_taze", "kmeans": "kmeans"}
TAVAN_G = {"sst2": 0.04, "cr": 0.05}
KURAL = json.dumps({"nan_kes": True, "min_adim": 1, "sabit_sn": 600, "ilerleme_zorunlu_sn": 300})


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def runs(varyant, kuyruk=None):
    out = {}
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s*")):
        c, dn, mf = d / "config.json", d / ".done", d / "metrics.json"
        if not (c.exists() and dn.exists() and mf.exists()):
            continue
        cfg = _j(c)
        if cfg.get("varyant") != varyant or _j(dn).get("rc") != 0 or int(cfg.get("asama", 3)) != 3:
            continue
        if kuyruk and cfg.get("kuyruk") != kuyruk:
            continue
        s = int(cfg["seed"])
        if s in SEEDLER:
            out[s] = (d.name, _j(mf))
    return out


def main():
    bp, qp = WS / "kuyruk" / f"{AD}.beklenti.json", WS / "kuyruk" / f"{AD}.jsonl"
    if bp.exists() or qp.exists():
        print("VAR: üzerine yazılmaz", bp, qp); return 1
    donuk = _j(WS / "sonuclar" / "analiz_cache" / "teshis_tur4b.json")["donuk"]
    E = {}  # (kol, v) -> {seed: run_id}
    tk, alan, ebs, a3 = {}, {}, {}, []
    for v in VERI:
        dmin = min(min(donuk[f"{v}/minilm6/{k}"]["logreg_varsayilan"]) for k in KOLLAR)
        for k in KOLLAR:
            h13 = runs(f"minilm_{k}_{v}", "tur4b"); assert len(h13) == 10, (k, v, len(h13))
            E[(k, v)] = {s: rid for s, (rid, _) in h13.items()}
            mp = runs(f"{MPNET_KOL[k]}_{v}"); assert len(mp) == 10
            mp_ort = mean(m["val_accuracy"] for _, m in mp.values())
            h13_ort = mean(m["val_accuracy"] for _, m in h13.values())
            d_ort = donuk[f"{v}/minilm6/{k}"]["ort"]
            var = f"minilm_lr_{k}_{v}"
            alt_ort = round(min(d_ort, h13_ort) - 0.05, 4)
            ust_ort = round(min(mp_ort, 0.909) if v == "cr" else mp_ort, 4)
            a3.append({"tur": "aralik", "varyant": var, "alt": alt_ort, "ust": ust_ort,
                       "kaynak": f"H13b kart: alt = min(donuk MiniLM ort {d_ort:.4f}, H13 ort {h13_ort:.4f}) − 5 puan (donuk düzeyi kapsar); "
                                 f"ust = MPNet aynı kol ({MPNET_KOL[k]}_{v}) s10–19 ort {mp_ort:.4f} (kart (a) alarm)"
                                 + ("; CR mutlak 0.909 (kart (b), kullanıcı onaylı)" if v == "cr" else "")})
            tk[var] = {"alt": round(dmin - 0.03, 4), "ust": SIZINTI_TEK[v][0]}
            alan[var] = {"govde": "minilm6", "govde_rev": MINILM_REV, "body_lr": LR, "hizli": 0, "grad_ckpt": 1,
                         "param_sayisi": [22.0e6, 23.5e6], "n_egitim": 16, "govde_adim": [40, 40]}
            ebs[var] = f"minilm_{k}_{v}"
        a3.append({"tur": "tavan", "varyant": f"minilm_lr_kmeans_{v}", "referans": f"minilm_lr_rastgele_{v}", "en_cok": TAVAN_G[v],
                   "kaynak": "H13b kart (c): G^lr SST-2 > +4 (H03 kuralı) / CR > +5 (literatur-cipa §5) → İNCELE"})
    dmin_cr = min(min(donuk[f"cr/minilm6/{k}"]["logreg_varsayilan"]) for k in KOLLAR)
    regr_rid = E[("kmeans", "cr")][10]
    regr_val = _j(WS / "runs" / regr_rid / "metrics.json")["val_accuracy"]
    tk["regr_minilm_kmeans_cr"] = {"alt": round(dmin_cr - 0.03, 4), "ust": SIZINTI_TEK["cr"][0]}
    tk["duman_minilm_lr_kmeans_cr"] = {"alt": 0.0, "ust": 1.0}
    alan["regr_minilm_kmeans_cr"] = {"govde": "minilm6", "govde_rev": MINILM_REV, "body_lr": 2e-5, "hizli": 0, "govde_adim": [40, 40]}
    alan["duman_minilm_lr_kmeans_cr"] = {"govde": "minilm6", "govde_rev": MINILM_REV, "body_lr": LR, "hizli": 1,
                                         "param_sayisi": [22.0e6, 23.5e6]}
    ebs["regr_minilm_kmeans_cr"] = ebs["duman_minilm_lr_kmeans_cr"] = "minilm_kmeans_cr"
    egit_maks = max(m["egitim_sure_sn"] for k in KOLLAR for v in VERI for _, m in runs(f"minilm_{k}_{v}", "tur4b").values())
    ikincil = [{"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
               {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096}]
    B = {
        "_CR_VAL_TAVANI": {"deger": 0.909, "durum": "KULLANICI ONAYLADI 2026-10-04",
                           "kaynak": "tur4b.beklenti.json _CR_VAL_TAVANI (R20_CR 0.8901 + Tunstall 2022 T2 +1.9)"},
        "_tur1_4_dersleri": "(1) Ortalama tavanları/alarmları yalnız aşama 3 'aralik' ortalamasına; tek koşum ayrı kapıda "
                            "(varyantlar/_ortak/denetim_tur4_kosum.py --kuyruk tur4f, '_tek_kosum' maks + 3 puan sızıntı / donuk min − 3 puan alt). "
                            "(2) 'farkli_seedler_farkli' KONMADI (tur2b yanlış alarmı); seed bağlılığı havuz_idx ile (denetim (d)) ve "
                            "'_ebeveyn_secim' ile (e). (3) Kapı yalnız config.kuyruk == tur4f koşumlarını okur. (4) Bayrak regresyonu hem "
                            "'aralik' (±1e-9) hem '_plasebo' (preds_val birebir). (5) Canlı kesicide alt_sinir YOK: MiniLM donuk düzeyi CR'de "
                            "çoğunluk oranının altına inebiliyor (tur4b: alt_sinir 0.6861 ↔ koşumlar 0.615; yarış koşulunda yanlış rc=95 riski).",
        "_on_denetim": "Seçim düzeyi koşumdan ÖNCE GEÇTİ (CPU, CUDA_VISIBLE_DEVICES boş): varyantlar/_ortak/denetim/secim_denetimi_tur4f.json "
                       "— rakip_kos.SECIMLER (--body-lr eklendikten sonra) sst2/cr × rastgele/kmeans × s10–19 = tur4b minilm_<kol>_<v> "
                       "secim.json 40/40 birebir; CLI --yalniz-secim --body-lr 1e-4 kmeans CR s10 = tur4b birebir.",
        "metrik": "val_accuracy", "yon": "max",
        "_aciklama": f"ÖN-KAYIT (K4b, kuyruk tur4f: H13b MiniLM body lr 1e-4; aşama 1 = regresyon 1 + duman 1, aşama 3 = 40). "
                     f"Kart hipotezler/H13b.md mtime'ından SONRA, hiçbir tur4f koşumundan ÖNCE yazıldı. Tek değişken --body-lr 1e-4; "
                     f"komut tur4b ile aynı. Aşama 3 'aralik'/'tavan' İHLAL'i kartın (1) İNCELE tetiğidir; karar kuralları kartta.",
        "_tek_kosum": tk, "_alan": alan, "_ebeveyn_secim": ebs,
        "_plasebo": {"regr_minilm_kmeans_cr/s10": regr_rid},
        "asama": {
            "1": {"aciklama": "REGRESYON (--body-lr 2e-5 açık, MiniLM kmeans CR s10 = tur4b birebir) + DUMAN (--hizli --body-lr 1e-4, kmeans CR s10)",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 2},
                               {"tur": "aralik", "varyant": "regr_minilm_kmeans_cr", "alt": regr_val - 1e-9, "ust": regr_val + 1e-9,
                                "kaynak": f"H13b uygulama notu: --body-lr varsayılanı eski davranış bit-bit → {regr_rid} val_accuracy (±1e-9)"},
                               {"tur": "aralik", "varyant": "duman_minilm_lr_kmeans_cr", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"},
                               {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 1},
                               {"tur": "ikincil_aralik", "metrik": "body_lr", "alt": 2e-5, "ust": LR}] + ikincil},
            "3": {"aciklama": "TAM minilm_lr_{rastgele,kmeans}_{sst2,cr} s10–19 = 40",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 40}] + a3 + ikincil + [
                      {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
                      {"tur": "ikincil_aralik", "metrik": "body_lr", "alt": LR, "ust": LR, "kaynak": "H13b tek değişken"},
                      {"tur": "ikincil_aralik", "metrik": "govde_adim", "alt": 40, "ust": 40, "kaynak": "SST-2/CR 2.5·N·C = 40 (tur4b)"},
                      {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": 22.0e6, "ust": 23.5e6, "kaynak": "all-MiniLM-L6-v2 22.7M"},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": round(4 * egit_maks, 2),
                       "kaynak": f"4 × tur4b MiniLM SST-2/CR eğitim maks {egit_maks} s (adım sayısı aynı; takılma yakalayıcı)"}]},
        },
    }
    bp.write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
    print("beklenti →", bp)

    def satir(varyant, seed, asama, ebeveyn, etiket, args, sinir):
        return {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": "H13b", "ebeveyn": ebeveyn,
                "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": sinir, "kural": KURAL,
                "komut": [PY, RK] + args + ["--out", "{RUN_DIR}/metrics.json", "--grad-ckpt"]}

    L = [satir("regr_minilm_kmeans_cr", 10, 1, regr_rid, "H13b regresyon: --body-lr 2e-5 acik, MiniLM kmeans CR s10 = tur4b birebir beklenir",
               ["--veri", "cr", "--seed", "10", "--n", "8", "--secim", "kmeans", "--govde", "minilm6", "--body-lr", "2e-05"], 10.0),
         satir("duman_minilm_lr_kmeans_cr", 10, 1, regr_rid, "H13b MiniLM body lr 1e-4 DUMAN --hizli",
               ["--veri", "cr", "--seed", "10", "--n", "8", "--secim", "kmeans", "--govde", "minilm6", "--hizli", "--body-lr", "0.0001"], 5.0)]
    for s in SEEDLER:
        for v in VERI:
            for k in KOLLAR:
                L.append(satir(f"minilm_lr_{k}_{v}", s, 3, E[(k, v)][s],
                               "H13b MiniLM govde body lr 2e-5 -> 1e-4 (tek degisken); secim tur4b ile birebir (grad-ckpt)",
                               ["--veri", v, "--seed", str(s), "--n", "8", "--secim", k, "--govde", "minilm6", "--body-lr", "0.0001"], 10.0))
    with open(qp, "w", encoding="utf-8") as f:
        for j in L:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print("kuyruk →", qp, len(L), "satır")
    return 0


if __name__ == "__main__":
    sys.exit(main())
