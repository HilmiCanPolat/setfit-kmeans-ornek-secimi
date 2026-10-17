# -*- coding: utf-8 -*-
"""Tur 6 (dış baseline, hakem tur 1 §M7; YALNIZ VAL): H17 `typiclust` (ebeveyn kmeans) + H18 `kcenter` (ebeveyn K0 =
rastgele_taze), 4 veri × s10–19. Kuyruk ve ön-kayıtlı beklentiyi yazar (deney-yürütücü; koşum BAŞLATMAZ).
Beklenti kuyruktan ÖNCE yazılır; var olan dosyaların üzerine yazmaz. Referans sayılar koşum klasörlerinden (yalnız val_accuracy
/ süre; test okunmaz). Sınırlar kartlardan (hipotezler/H17.md, H18.md) birebir.
Aşamalar: 1 duman (CR s10 --hizli, iki kol = 2) · 2 ön-uçuş (CR+AG s10, iki kol = 4) · 3 tam (2 kol × 4 veri × s10–19 = 80).
Kullanım: python scripts/kuyruk_tur6_yaz.py"""
import json
import sys
from pathlib import Path
from statistics import mean

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe")
RK = str(WS / "scripts" / "rakip_kos.py")
AD = "tur6"
VERI = ("sst2", "cr", "trec", "agnews")
KOLLAR = ("typiclust", "kcenter")
HIP = {"typiclust": "H17", "kcenter": "H18"}
EBEVEYN = {"typiclust": "kmeans", "kcenter": "rastgele_taze"}
SEEDLER = range(10, 20)
N_EGITIM = {"sst2": 16, "cr": 16, "trec": 48, "agnews": 32}
# Kartlardan (H17/H18 "Literatürde görülmemiş" ve "Bütçe" satırları) — birebir
SIZINTI_TEK = {"sst2": 0.9417, "cr": 0.962, "trec": 0.8882, "agnews": 0.906}
SIZINTI_KAYNAK = {"sst2": "maks 0.9117 (vekil8_sst2 s14) + 3 puan", "cr": "maks 0.9320 (kmeans_cr s5) + 3 puan",
                  "trec": "maks 0.8582 (rastgele_taze_trec s19) + 3 puan", "agnews": "maks 0.8760 (kmeans_agnews s14) + 3 puan"}
TEK_ALT = {"typiclust": {"sst2": 0.8009, "cr": 0.8169, "trec": 0.6179, "agnews": 0.7050},
           "kcenter": {"sst2": 0.7009, "cr": 0.7169, "trec": 0.5571, "agnews": 0.6050}}
ORT_ALT = {"typiclust": {"sst2": 0.8556, "cr": 0.8647, "trec": 0.6790, "agnews": 0.7917},
           "kcenter": {"sst2": 0.7691, "cr": 0.7770, "trec": 0.6610, "agnews": 0.7017}}
ORT_UST = {"typiclust": {"sst2": 0.9156, "cr": 0.909, "trec": 0.8238, "agnews": 0.880},
           "kcenter": {"sst2": 0.9258, "cr": 0.909, "trec": 0.8210, "agnews": 0.8617}}
KAYNAK_ALT = {"typiclust": ("H17 Bütçe: tek koşum ≥ min(K0, kmeans, tipik8 s10–19 min) − 5 puan",
                            "H17 Bütçe: ort ≥ min(K0, kmeans, tipik8 ort) − 3 puan (tipik8 TREC çöküşünü kapsar)"),
              "kcenter": ("H18 Bütçe: tek koşum ≥ max(çoğunluk oranı, K0 s10–19 min − 15 puan) (k-center beklenen zararı −6/−8, 2× pay)",
                          "H18 Bütçe: ort ≥ K0 ort − 12 puan")}
KAYNAK_UST = {"typiclust": "H17 görülmemiş: min(kmeans ort + 3 (Y_v > +3); CR 0.909 / AG 0.880 kullanıcı onaylı; TREC R20 0.7838 + 4)",
              "kcenter": "H18 görülmemiş: min(K0 ort + 4 (K_v > +4); CR 0.909 / AG 0.880 kullanıcı onaylı; SST-2 R20 0.8858 + 4)"}
EGIT_KAT = {"typiclust": 2.0, "kcenter": 2.5}
ALT_SINIR_2A = {"sst2": 0.609, "cr": 0.736, "trec": 0.331, "agnews": 0.35}  # tur2a kmeans s10–19 erken durdurma alt sınırı


def kural(kol, v):
    """tur2a kmeans ile aynı kural; alt_sinir = min(tur2a değeri, kartın tek-koşum alt sınırı) — kcenter CR'de kartın
    beklenen zararını (0.7169) erken durdurmanın öldürmemesi için."""
    return json.dumps({"nan_kes": True, "min_adim": 1, "alt_sinir": {"val_accuracy": min(ALT_SINIR_2A[v], TEK_ALT[kol][v])},
                       "sabit_sn": 600, "ilerleme_zorunlu_sn": 300})


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def runs(varyant):
    out = {}
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s*")):
        c, dn, mf = d / "config.json", d / ".done", d / "metrics.json"
        if not (c.exists() and dn.exists() and mf.exists()):
            continue
        cfg = _j(c)
        if cfg.get("varyant") != varyant or _j(dn).get("rc") != 0 or int(cfg.get("asama", 3)) != 3:
            continue
        s = int(cfg["seed"])
        if s in SEEDLER:
            out[s] = (d.name, _j(mf))
    return out


def main():
    bp, qp = WS / "kuyruk" / f"{AD}.beklenti.json", WS / "kuyruk" / f"{AD}.jsonl"
    if bp.exists() or qp.exists():
        print("VAR: üzerine yazılmaz", bp, qp); return 1
    REF, ozet = {}, {}
    for kol in ("kmeans", "rastgele_taze"):
        for v in VERI:
            r = runs(f"{kol}_{v}"); assert len(r) == 10, (kol, v, len(r))
            REF[(kol, v)] = r
            ozet[f"{kol}_{v}"] = {"ort": round(mean(m["val_accuracy"] for _, m in r.values()), 4),
                                  "min": round(min(m["val_accuracy"] for _, m in r.values()), 4),
                                  "egitim_maks": max(m["egitim_sure_sn"] for _, m in r.values())}
    tk, alan, a2, a3 = {}, {}, [], []
    for k in KOLLAR:
        tk[f"duman_{k}_cr"] = {"alt": 0.0, "ust": 1.0}
        alan[f"duman_{k}_cr"] = {"tani.strateji": k, "hizli": 1, "grad_ckpt": 1, "n_egitim": 16}
        for v in VERI:
            sinir = {"alt": TEK_ALT[k][v], "ust": SIZINTI_TEK[v]}
            eg = round(EGIT_KAT[k] * ozet[f"kmeans_{v}"]["egitim_maks"], 2)
            al = {"tani.strateji": k, "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": N_EGITIM[v],
                  "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, eg]}
            for ad in (f"{k}_{v}",) + ((f"onucus_{k}_{v}",) if v in ("cr", "agnews") else ()):
                tk[ad], alan[ad] = dict(sinir), dict(al)
            if v in ("cr", "agnews"):
                a2.append({"tur": "aralik", "varyant": f"onucus_{k}_{v}", "alt": TEK_ALT[k][v], "ust": SIZINTI_TEK[v],
                           "kaynak": f"alt: {KAYNAK_ALT[k][0]}; ust: tek-koşum sızıntı tavanı {SIZINTI_KAYNAK[v]} (n=1: ortalama = tek koşum)"})
            a3.append({"tur": "aralik", "varyant": f"{k}_{v}", "alt": ORT_ALT[k][v], "ust": ORT_UST[k][v],
                       "kaynak": f"alt: {KAYNAK_ALT[k][1]}; ust: {KAYNAK_UST[k]}"})
    eg_glob = round(max(EGIT_KAT[k] * ozet[f"kmeans_{v}"]["egitim_maks"] for k in KOLLAR for v in VERI), 2)
    ikincil = [{"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
               {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096}]
    ikincil_tam = ikincil + [
        {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
        {"tur": "ikincil_aralik", "metrik": "n_shot", "alt": 8, "ust": 8},
        {"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 16, "ust": 48},
        {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "H17/H18 Bütçe"},
        {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": eg_glob,
         "kaynak": f"H18 Bütçe: 2.5 × kmeans s10–19 eğitim maks (AG {ozet['kmeans_agnews']['egitim_maks']} s); veri başına sınır '_alan'da"}]
    B = {
        "_CR_VAL_TAVANI": {"deger": 0.909, "durum": "KULLANICI ONAYLADI 2026-10-04 (CR 0.909 / AG 0.880)",
                           "kaynak": "tur5c.beklenti.json _CR_VAL_TAVANI (R20_CR 0.8901 + Tunstall 2022 T2 +1.9; AG 0.8290 + 5.1)"},
        "_tur2_5_dersleri": "(1) Ortalama tavanları/alt sınırları YALNIZ aşama 3 'aralik' ortalamasına; tek koşum ayrı kapıda "
                            "(varyantlar/_ortak/denetim_tur4_kosum.py --kuyruk tur6 --asama <k>: '_tek_kosum' üst = o verideki geçerli "
                            "N=8 MPNet koşumlarının maks + 3 puan sızıntı yakalayıcı, alt = kartın tek-koşum alt sınırı). Aşama 2'de "
                            "n=1/varyant olduğundan 'aralik' = tek-koşum sınırı. (2) 'farkli_seedler_farkli' KONMADI (tur2b yanlış alarmı); "
                            "seed bağlılığı havuz_idx ile: koşumdan önce denetim_tur6.py (s10–19 kümeleri farklı, 0/45 birebir), sonra "
                            "denetim_tur4_kosum.py (d) (aşama 3). (3) Alt sınırlar kartların beklenen zararını kapsar (k-center −6/−8 → "
                            "tek koşum K0 min − 15, ort K0 ort − 12; typiclust TREC tipik8 çöküşü 0.709 → ort 0.679). (4) Kapı yalnız "
                            "config.kuyruk == tur6 koşumlarını okur; kesilirse tur6-v2 + scripts/kapi_birlesik.py --yetim-disla. "
                            "(5) Ebeveynler (kmeans, rastgele_taze) bu kuyrukta koşmaz → 'tavan'/'yon_vs' kuralları ebeveyni göremeyeceği "
                            "için konmadı; Y_v > +3 / K_v > +4 tetikleri aşama 3 'aralik' üst sınırına (min(...)) gömülü, Δ'lar "
                            "scripts/tahlil_tur6.py'de kartın karar kuralıyla.",
        "_on_denetim": "Seçim düzeyi koşumdan ÖNCE GEÇTİ (CPU, CUDA_VISIBLE_DEVICES boş; model yüklenmedi): "
                       "varyantlar/_ortak/denetim/secim_denetimi_tur6_<veri>.json — regresyon rastgele(K0)/kmeans s10–19 (4 veri) ve "
                       "kmeansrast/tipik8/kmeanstam s10–19 (CR/TREC/AG) koşum secim.json'larıyla BİREBİR; typiclust: 8/sınıf, ∩val=∅, "
                       "alt örneklem + küme etiketleri = kmeans, tipiklik bağımsız yeniden hesap (sklearn NN) tuttu; kcenter: ilk nokta + "
                       "açgözlü bağımsız döngüyle tuttu, yarıçap tekdüze; s10–19 birebir aynı küme 0/45 (her iki kol, 4 veri). "
                       "typiclust ∩ kmeans aynı seed ortalama: SST-2 6.6/16, CR 5.3/16, TREC 23.5/48, AG 7.6/32 (birebir aynı küme 0/40 → "
                       "ebeveynle bit-bit aynı koşum beklenmez). Foreground duman (CR s10 --hizli; kosum.py, kuyruksuz): typiclust 0.865 "
                       "(20261005-235346_duman_typiclust_cr_s10), kcenter 0.815 (20261005-235454_duman_kcenter_cr_s10), rc 0, test_ anahtarı yok, "
                       "grad_ckpt 1, VRAM ≤ 2117 MB. rakip_kos.py --yalniz-secim kmeans/rastgele s10 × 4 veri = tur2a/tur1-v3 secim.json BİREBİR.",
        "_referans_s10_19": ozet,
        "metrik": "val_accuracy", "yon": "max",
        "_aciklama": "ÖN-KAYIT (K4b tur 6, kuyruk tur6: H17 typiclust + H18 kcenter; duman 2 + ön-uçuş 4 + tam 80 = 86). "
                     "Kartlar hipotezler/H17.md, H18.md mtime'ından SONRA, hiçbir tur6 koşumundan ÖNCE yazıldı. YALNIZ VAL; test açılmaz. "
                     "Komut kmeans s10–19 (tur2a) ile aynı (--n 8 --grad-ckpt), değişen yalnız --secim.",
        "_tek_kosum": tk, "_alan": alan,
        "asama": {
            "1": {"aciklama": "DUMAN --hizli CR s10 × 2 kol",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 2},
                               {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"},
                               {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 1, "ust": 1}] + ikincil},
            "2": {"aciklama": "ÖN-UÇUŞ onucus_{typiclust,kcenter}_{cr,agnews} s10 = 4 (tek-koşum sızıntı yakalayıcı + alt sınır; "
                              "AG süre ölçümü)",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 4}] + a2 + ikincil_tam},
            "3": {"aciklama": "TAM {typiclust,kcenter}_{sst2,cr,trec,agnews} s10–19 = 80",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 80}] + a3 + ikincil_tam},
        },
    }
    bp.write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
    print("beklenti →", bp)

    def satir(varyant, kol, v, seed, asama, etiket, hizli, sinir):
        ebv = REF[(EBEVEYN[kol], v)][seed][0]
        args = ["--veri", v, "--seed", str(seed), "--n", "8", "--secim", kol] + (["--hizli"] if hizli else [])
        return {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": HIP[kol], "ebeveyn": ebv,
                "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": sinir, "kural": kural(kol, v),
                "komut": [PY, RK] + args + ["--out", "{RUN_DIR}/metrics.json", "--grad-ckpt"]}

    ET = {"typiclust": "H17 typiclust (dis baseline M7): kmeans kumeleri, kume ici max kNN tipiklik (grad-ckpt)",
          "kcenter": "H18 kcenter (dis baseline M7): ayni alt orneklem, k-center greedy (grad-ckpt)"}
    L = [satir(f"duman_{k}_cr", k, "cr", 10, 1, ET[k] + " DUMAN --hizli", True, 5.0) for k in KOLLAR]
    L += [satir(f"onucus_{k}_{v}", k, v, 10, 2, ET[k] + " ON-UCUS", False, 15.0) for v in ("cr", "agnews") for k in KOLLAR]
    for s in SEEDLER:
        for v in VERI:
            for k in KOLLAR:
                L.append(satir(f"{k}_{v}", k, v, s, 3, ET[k] + " YALNIZ VAL", False, 15.0))
    with open(qp, "w", encoding="utf-8") as f:
        for j in L:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print("kuyruk →", qp, len(L), "satır")
    return 0


if __name__ == "__main__":
    sys.exit(main())
