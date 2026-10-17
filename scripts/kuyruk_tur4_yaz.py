# -*- coding: utf-8 -*-
"""Tur 4–5 kuyruklarını ve ön-kayıtlı beklentilerini yazar (deney-yürütücü; koşum BAŞLATMAZ).
Kartlar: H13 (tur4b), H16 (tur4d), H15 (tur4e), H14 (tur5a AG+TREC, tur5b CR), H11 (tur5c). H12 (tur4a) aşama 0'da
k_v = 0 (4 veri, s0–19) → kart (0) gereği GPU kuyruğu YOK. H10 (tur3d) tur 3'te yazıldı, dokunulmaz.
Referans sayılar (min/ort/maks, süre) koşum klasörlerinden hesaplanır (yalnız val_accuracy ve süre; test okunmaz).
Her beklenti dosyası kuyruktan ÖNCE yazılır; var olan dosyanın üzerine yazmaz.
Kullanım: python scripts/kuyruk_tur4_yaz.py"""
import json
import sys
from pathlib import Path
from statistics import mean

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe")
RK = str(WS / "scripts" / "rakip_kos.py")
V4 = ("sst2", "cr", "trec", "agnews")
TAZE = list(range(10, 20))
ESKI_KURAL_ALT = {"sst2": 0.609, "cr": 0.736, "trec": 0.331, "agnews": 0.35}  # tur 1–3 canlı şans-düzeyi kesicisi
R20 = {"sst2": 0.8858, "cr": 0.8901, "trec": 0.7838, "agnews": 0.8290}       # dondurulmuş (H03b/H16)
SIZINTI_ORT = {"cr": 0.924, "agnews": 0.938}                                 # kesin sızıntı tavanı (ortalamaya; tur 1 dersi)
TAVAN = {"cr": 0.909, "agnews": 0.880}                                       # kullanıcı onaylı val-kalibre tavan
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ── koşum dizini (aşama 3, rc=0, hizli=0)
RUNS = {}
for d in sorted((WS / "runs").iterdir()):
    c, dn, mf = d / "config.json", d / ".done", d / "metrics.json"
    if not (c.exists() and dn.exists() and mf.exists()):
        continue
    cfg, done, m = _j(c), _j(dn), _j(mf)
    if done.get("rc") != 0 or int(cfg.get("asama", 3)) != 3 or m.get("hizli"):
        continue
    RUNS[(cfg["varyant"], int(cfg["seed"]))] = (d.name, m)


def rid(v, s):
    return RUNS[(v, s)][0]


def stat(v, seeds):
    L = [RUNS[(v, s)][1] for s in seeds]
    a = [x["val_accuracy"] for x in L]
    return {"ort": mean(a), "min": min(a), "max": max(a), "egit_max": max(x["egitim_sure_sn"] for x in L),
            "top_ort": mean(x["toplam_sure_sn"] for x in L)}


MAXV = {v: max(m["val_accuracy"] for (vv, s), (_, m) in RUNS.items() if vv.endswith("_" + v)) for v in V4}
MAXV_KAYNAK = {v: max(((vv, s) for (vv, s), (_, m) in RUNS.items() if vv.endswith("_" + v)),
                      key=lambda k: RUNS[k][1]["val_accuracy"]) for v in V4}
UST = {v: round(MAXV[v] + 0.03, 4) for v in V4}
K0 = {v: stat(f"rastgele_taze_{v}", TAZE) for v in V4}
KM = {v: stat(f"kmeans_{v}", TAZE) for v in V4}
COG = {v: float(pd.read_parquet(WS / "data" / v / "val.parquet", columns=["label"]).label.value_counts(normalize=True).max())
       for v in V4}
C = {"sst2": 2, "cr": 2, "trec": 6, "agnews": 4}
EG_MAX = {v: max(K0[v]["egit_max"], KM[v]["egit_max"]) for v in V4}


def r4(x):
    return round(x, 4)


def ust_kaynak(v):
    return (f"tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı {MAXV[v]:.4f} "
            f"({MAXV_KAYNAK[v][0]} s{MAXV_KAYNAK[v][1]}) + 3 puan")


def kural(alt=None):
    k = {"nan_kes": True, "min_adim": 1, "sabit_sn": 600, "ilerleme_zorunlu_sn": 300}
    if alt is not None:
        k["alt_sinir"] = {"val_accuracy": alt}
    return json.dumps(k, separators=(",", ":"))


def canli_alt(v, kart_alt):
    """canlı kesici yalnız boru hattı çöküşü içindir: kartın alt sınırının 5 puan altı, eski şans eşiğini aşmaz."""
    return r4(min(ESKI_KURAL_ALT[v], kart_alt - 0.05))


def satir(varyant, seed, etiket, hip, ebeveyn, asama, dk, kural_, args):
    return {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": hip, "ebeveyn": ebeveyn,
            "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(dk), "kural": kural_,
            "komut": [PY, RK] + [str(x) for x in args] + ["--out", "{RUN_DIR}/metrics.json", "--grad-ckpt"]}


def ikincil(asama, extra=()):
    k = [{"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
         {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096}]
    if asama == 1:
        k.append({"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 1})
    else:
        k.append({"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0})
    return k + list(extra)


ORTAK = {
    "_CR_VAL_TAVANI": {"deger": 0.909, "durum": "KULLANICI ONAYLADI 2026-10-04 (CR 0.909 / AG 0.880; N=4/16 göreli +8/+5; "
                       "gövde B_v > +3; H16 CR 0.909)", "kaynak": "orkestrasyon_durumu.md 2026-10-04 K4a tur 4–6 kaydı; "
                       "tur2-plan.md + H03b: R20_CR 0.8901 + Tunstall 2022 T2 (+1.9) = 0.909; AG 0.8290 + 5.1 = 0.880"},
    "_tur1_3_dersleri": "(1) Ortalama tavanları (CR 0.909/AG 0.880, göreli eşikler, kesin sızıntı CR 0.924/AG 0.938) YALNIZ "
                        "aşama 3 ortalamasına; tek koşuma uygulanmaz (tur 1: K0 CR s10 0.929 yanlış alarmı) — kartlardaki "
                        "'her koşum' ifadesi tek-koşumda 'maks + 3 puan' yakalayıcısıyla uygulanır. (2) Aşama 2 'aralik' "
                        "alt = kartın tek-koşum alt sınırı (beklenen zararı kapsar), ust = tek-koşum sızıntı tavanı; aynı "
                        "sınırlar '_tek_kosum'da ve varyantlar/_ortak/denetim_tur4_kosum.py ile TEK KOŞUM düzeyinde. "
                        "(3) 'farkli_seedler_farkli' KONMADI (tur2b yanlış alarmı); seed bağlılığı havuz_idx ile "
                        "(denetim_tur4.py koşumdan önce, denetim_tur4_kosum.py (d) sonra). (4) Kapı yalnız config.kuyruk == "
                        "<ad> koşumlarını okur; kesilirse -v2 + scripts/kapi_birlesik.py --yetim-disla. (5) Regresyon/plasebo "
                        "birebirliği hem 'aralik' (alt=ust=ebeveyn değeri ±1e-9) hem '_plasebo' (preds_val) ile.",
    "_on_denetim": "Seçim düzeyi koşumdan ÖNCE GEÇTİ (CPU, model yüklenmeden): varyantlar/_ortak/denetim/secim_denetimi_tur4_<veri>.json "
                   "— regresyon rastgele s0–19, kmeans s0–19, kmeansrast s10–19, vekil8 s0–9 (SST-2/CR/TREC; AG ertelendi) "
                   "koşum secim.json'larıyla BİREBİR; rakip_kos.py --yalniz-secim: varsayılan kmeans CR s10 = tur2a, "
                   "--secim-seed 10 --seed 110 --govde minilm6 = tur2a.",
    "metrik": "val_accuracy", "yon": "max"}


def yaz(ad, satirlar, beklenti):
    bp, jp = WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{ad}.jsonl"
    if bp.exists() or jp.exists():
        raise SystemExit(f"{ad}: dosya zaten var — üzerine yazılmaz")
    bp.write_text(json.dumps({**ORTAK, **beklenti}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(jp, "w", encoding="utf-8") as f:
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{ad}: {len(satirlar)} satır (aşama 1/2/3: "
          f"{sum(s['asama'] == 1 for s in satirlar)}/{sum(s['asama'] == 2 for s in satirlar)}/{sum(s['asama'] == 3 for s in satirlar)})")


def tek(v_ad, alt, ust):
    return {v_ad: {"alt": r4(alt), "ust": r4(ust)}}


def dk(v, n=8):
    if v == "agnews":
        return 20.0 if n >= 16 else 15.0
    return 10.0


# ════════════════ tur4b — H13 MiniLM ════════════════
def tur4b():
    S, TK, AL, EBS = [], {}, {}, {}
    ref = rid("kmeans_cr", 10)
    alt = {v: max(K0[v]["min"] - 0.15, COG[v] + 0.10) for v in V4}
    et = "H13 MiniLM govde (all-MiniLM-L6-v2@1110a24); secim MPNet ile birebir (grad-ckpt)"
    # aşama 1: regresyon (--govde mpnet, tam) + duman 2
    S.append(satir("regr_mpnet_kmeans_cr", 10, "H13 regresyon: --govde mpnet acik, kmeans CR s10 = tur2a birebir beklenir",
                   "H13", ref, 1, 10, kural(canli_alt("cr", KM["cr"]["min"] - 0.05)),
                   ["--veri", "cr", "--seed", 10, "--n", 8, "--secim", "kmeans", "--govde", "mpnet"]))
    TK.update(tek("regr_mpnet_kmeans_cr", KM["cr"]["min"] - 0.05, UST["cr"]))
    AL["regr_mpnet_kmeans_cr"] = {"govde": "mpnet", "govde_rev": "6cc9279c672dc57f94445ef259b28a1b736fec8f", "hizli": 0}
    for kol, ebv in (("rastgele", "rastgele_taze"), ("kmeans", "kmeans")):
        S.append(satir(f"duman_minilm_{kol}_cr", 10, et + " DUMAN --hizli", "H13", rid(f"{ebv}_cr", 10), 1, 5, kural(),
                       ["--veri", "cr", "--seed", 10, "--n", 8, "--secim", kol, "--govde", "minilm6", "--hizli"]))
        TK.update(tek(f"duman_minilm_{kol}_cr", 0.0, 1.0))
        AL[f"duman_minilm_{kol}_cr"] = {"govde": "minilm6", "govde_rev": MINILM_REV, "param_sayisi": [22.0e6, 23.5e6]}
        EBS[f"duman_minilm_{kol}_cr"] = f"{ebv}_cr"
    # aşama 2: ön-uçuş s10 × 4 veri × 2 kol
    for v in V4:
        for kol, ebv in (("rastgele", "rastgele_taze"), ("kmeans", "kmeans")):
            n = f"onucus_minilm_{kol}_{v}"
            S.append(satir(n, 10, et + " ON-UCUS", "H13", rid(f"{ebv}_{v}", 10), 2, dk(v),
                           kural(canli_alt(v, alt[v])), ["--veri", v, "--seed", 10, "--n", 8, "--secim", kol, "--govde", "minilm6"]))
            TK.update(tek(n, alt[v], UST[v]))
            EBS[n] = f"{ebv}_{v}"
            AL[n] = {"govde": "minilm6", "govde_rev": MINILM_REV, "param_sayisi": [22.0e6, 23.5e6], "n_egitim": 8 * C[v],
                     "egitim_sure_sn": [1, r4(2 * EG_MAX[v])]}
    # aşama 3: tam 80 (seed sırası: her seed'de iki kol, eşli)
    for v in V4:
        for s in TAZE:
            for kol, ebv in (("rastgele", "rastgele_taze"), ("kmeans", "kmeans")):
                n = f"minilm_{kol}_{v}"
                S.append(satir(n, s, et, "H13", rid(f"{ebv}_{v}", s), 3, dk(v), kural(canli_alt(v, alt[v])),
                               ["--veri", v, "--seed", s, "--n", 8, "--secim", kol, "--govde", "minilm6"]))
                TK.update(tek(n, alt[v], UST[v]))
                EBS[n] = f"{ebv}_{v}"
                AL[n] = AL[f"onucus_minilm_{kol}_{v}"]
    a1 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 3},
          {"tur": "aralik", "varyant": "regr_mpnet_kmeans_cr", "alt": RUNS[("kmeans_cr", 10)][1]["val_accuracy"] - 1e-9,
           "ust": RUNS[("kmeans_cr", 10)][1]["val_accuracy"] + 1e-9,
           "kaynak": f"H13 uygulama notu: --govde mpnet varsayılan davranışla bit-bit aynı → {ref} val_accuracy (±1e-9)"},
          {"tur": "aralik", "varyant": "duman_minilm_rastgele_cr", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"},
          {"tur": "aralik", "varyant": "duman_minilm_kmeans_cr", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"}] + ikincil(1)
    a2 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 8}]
    for v in V4:
        for kol in ("rastgele", "kmeans"):
            a2.append({"tur": "aralik", "varyant": f"onucus_minilm_{kol}_{v}", "alt": r4(alt[v]), "ust": UST[v],
                       "kaynak": f"alt: H13 Bütçe: max(K0 s10–19 min {K0[v]['min']:.4f} − 15 puan; çoğunluk {COG[v]:.4f} + 10 puan) "
                                 f"(daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: {ust_kaynak(v)}"})
    a2 += ikincil(2, [{"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": 22.0e6, "ust": 23.5e6,
                       "kaynak": "H13 Bütçe: all-MiniLM-L6-v2 22.7M"},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2 * EG_MAX["agnews"]),
                       "kaynak": "2 × MPNet ebeveyn (K0/kmeans s10–19) eğitim maks (AG)"}])
    a3 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 80}]
    for v in V4:
        ust_r = min(K0[v]["ort"] + 0.03, TAVAN.get(v, 9), UST[v])
        a3.append({"tur": "aralik", "varyant": f"minilm_rastgele_{v}", "alt": r4(alt[v]), "ust": r4(ust_r),
                   "kaynak": f"alt: kart Bütçe (tek-koşum alt ortalamaya da); ust: min(K0 ort {K0[v]['ort']:.4f} + 3 puan (B_v > +3, kart (c))"
                             + (f"; mutlak {TAVAN[v]} (kart (b), kullanıcı onaylı)" if v in TAVAN else "") + f"; sızıntı {UST[v]})"})
        ust_k = min(TAVAN.get(v, 9), UST[v])
        a3.append({"tur": "aralik", "varyant": f"minilm_kmeans_{v}", "alt": r4(alt[v]), "ust": r4(ust_k),
                   "kaynak": "alt: kart Bütçe; ust: " + (f"mutlak {TAVAN[v]} (kart (b), kullanıcı onaylı)" if v in TAVAN
                                                        else f"tek-koşum sızıntı {UST[v]} (SST-2/TREC'te mutlak tavan yok; göreli eşik 'tavan' kuralında)")})
        a3.append({"tur": "tavan", "varyant": f"minilm_kmeans_{v}", "referans": f"minilm_rastgele_{v}",
                   "en_cok": 0.05 if v in ("cr", "agnews") else 0.04,
                   "kaynak": "H13 kart (a): G^m_v > +5 (CR/AG; literatur-cipa §5 k-means 'görülmemiş') / > +4 (SST-2/TREC; H03 kuralı) → İNCELE"})
    a3 += ikincil(3, [{"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": 22.0e6, "ust": 23.5e6, "kaynak": "H13 Bütçe"},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2 * EG_MAX["agnews"]),
                       "kaynak": "2 × MPNet ebeveyn eğitim maks (AG)"}])
    yaz("tur4b", S, {"_aciklama": "ÖN-KAYIT (K4b tur 4, kuyruk tur4b: H13 MiniLM gövdesi; regresyon 1 + duman 2 + ön-uçuş 8 + tam 80 = 91). "
                     "Kart mtime'ından SONRA, hiçbir minilm_* koşumundan ÖNCE yazıldı (2026-10-04). Model all-MiniLM-L6-v2 @"
                     + MINILM_REV + " (env/KURULUM.md). Seçim MPNet önbelleğiyle → havuz_idx = ebeveyn (_ebeveyn_secim). "
                     "Kapısız (replikasyon çıpası yok). Aşama 3 'aralik'/'tavan' İHLAL'i kartın (1) İNCELE tetiğidir.",
                     "_tek_kosum": TK, "_alan": AL, "_ebeveyn_secim": EBS,
                     "_plasebo": {"regr_mpnet_kmeans_cr/s10": ref},
                     "asama": {"1": {"aciklama": "regresyon (--govde mpnet, tam) + DUMAN (MiniLM --hizli, CR s10, 2 kol)", "kurallar": a1},
                               "2": {"aciklama": "ÖN-UÇUŞ onucus_minilm_{rastgele,kmeans}_<v> s10 × 4 veri = 8 (bütün kollar, en zor rejim AG)", "kurallar": a2},
                               "3": {"aciklama": "TAM minilm_{rastgele,kmeans}_<v> s10–19 × 4 = 80", "kurallar": a3}}})


# ════════════════ tur4d — H16 vekil8 taze-seed ════════════════
def tur4d():
    S, TK, AL = [], {}, {}
    et = "H16 vekil8 taze-seed s10-19 (H02 kapanisi; kod degismedi) (grad-ckpt)"
    alt = {v: K0[v]["min"] - 0.05 for v in V4}
    for v in V4:
        for s in TAZE:
            S.append(satir(f"vekil8_{v}", s, et, "H16", rid(f"rastgele_taze_{v}", s), 3, dk(v), kural(canli_alt(v, alt[v])),
                           ["--veri", v, "--seed", s, "--n", 8, "--secim", "vekil8"]))
        TK.update(tek(f"vekil8_{v}", alt[v], UST[v]))
        AL[f"vekil8_{v}"] = {"tani.secilen_k": [0, 7], "n_egitim": 8 * C[v], "secim_sure_sn": [0, 120]}
    a3 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 40}]
    for v in V4:
        ust = min(K0[v]["ort"] + 0.03, TAVAN.get(v, 9), UST[v])
        a3.append({"tur": "aralik", "varyant": f"vekil8_{v}", "alt": r4(alt[v]), "ust": r4(ust),
                   "kaynak": f"alt: H16 Bütçe: K0 s10–19 min {K0[v]['min']:.4f} − 5 puan; ust: min(K0 ort {K0[v]['ort']:.4f} + 3 puan "
                             "(Δ_v > +3, H02 kuralı)" + (f"; {TAVAN[v]} (CR 0.909 KULLANICI ONAYLI, H16 seçenek; AG 0.880)" if v in TAVAN else "")
                             + f"; sızıntı {UST[v]})"})
    a3 += ikincil(3, [{"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 16, "ust": 48},
                      {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "H16 Bütçe ≤ 15 s/koşum"},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2 * EG_MAX["agnews"]),
                       "kaynak": "2 × K0/kmeans s10–19 eğitim maks (AG)"}])
    yaz("tur4d", S, {"_aciklama": "ÖN-KAYIT (K4b tur 4, kuyruk tur4d: H16 vekil8 s10–19 × 4 = 40, doğrudan aşama 3 — kod değişmedi, "
                     "vekil8 tur 1'de aşama 2/3 kapılarını geçti). Kart mtime'ından SONRA, hiçbir vekil8 s10–19 koşumundan ÖNCE yazıldı. "
                     "CR ortalama tavanı 0.909 (KULLANICI ONAYLI, H16 'seçenek'; 0.904 değil). Aşama 3 son aşama → kapıyı şef elle koşar; "
                     "İHLAL kartın (1) İNCELE tetiğidir. AG seçimi anlık MPNet gömmesi (GPU) kullanır; vekil8 AG s0–9 regresyonu CPU'da ertelendi.",
                     "_tek_kosum": TK, "_alan": AL,
                     "asama": {"3": {"aciklama": "TAM vekil8_<v> s10–19 × 4 = 40 (eşli ebeveyn K0 rastgele_taze s10–19)", "kurallar": a3}}})


# ════════════════ tur4e — H15 varyans ayrıştırması ════════════════
def tur4e():
    S, TK, AL, EBS, PLS = [], {}, {}, {}, {}
    V3 = ("cr", "trec", "agnews")
    et = "H15 varyans ayristirmasi: secim seed sabit, egitim seed degisir (--secim-seed) (grad-ckpt)"
    S.append(satir("duman_varayr_kmeans_cr", 110, et + " DUMAN --hizli", "H15", rid("kmeans_cr", 10), 1, 5, kural(),
                   ["--veri", "cr", "--seed", 110, "--secim-seed", 10, "--n", 8, "--secim", "kmeans", "--hizli"]))
    TK.update(tek("duman_varayr_kmeans_cr", 0.0, 1.0))
    AL["duman_varayr_kmeans_cr"] = {"secim_seed": 10, "seed": 110}
    EBS["duman_varayr_kmeans_cr"] = "kmeans_cr"
    a2 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 3}]
    for v in V3:
        n = f"onucus_varayr_kmeans_{v}"
        ref = rid(f"kmeans_{v}", 10)
        x = RUNS[(f"kmeans_{v}", 10)][1]["val_accuracy"]
        S.append(satir(n, 10, "H15 regresyon: --secim-seed 10 --seed 10 = kmeans s10 birebir", "H15", ref, 2, dk(v),
                       kural(canli_alt(v, KM[v]["min"] - 0.05)),
                       ["--veri", v, "--seed", 10, "--secim-seed", 10, "--n", 8, "--secim", "kmeans"]))
        TK.update(tek(n, KM[v]["min"] - 0.05, UST[v]))
        AL[n] = {"secim_seed": 10, "seed": 10}
        EBS[n] = f"kmeans_{v}"
        PLS[f"{n}/s10"] = ref
        a2.append({"tur": "aralik", "varyant": n, "alt": x - 1e-9, "ust": x + 1e-9,
                   "kaynak": f"H15 kırmızı bayrak (b): secim-seed = seed = 10 → {ref} ile birebir (±1e-9)"})
    a2 += ikincil(2, [{"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 16, "ust": 48}])
    a3 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 36}]
    for v in V3:
        for kol, ebv, st in (("rastgele", "rastgele_taze", K0), ("kmeans", "kmeans", KM)):
            n = f"varayr_{kol}_{v}"
            for q in (10, 11, 12):
                for e in (100 + q, 200 + q):
                    S.append(satir(n, e, et, "H15", rid(f"{ebv}_{v}", q), 3, dk(v), kural(canli_alt(v, st[v]["min"] - 0.05)),
                                   ["--veri", v, "--seed", e, "--secim-seed", q, "--n", 8, "--secim", kol]))
            TK.update(tek(n, st[v]["min"] - 0.05, UST[v]))
            EBS[n] = f"{ebv}_{v}"
            AL[n] = {"secim_seed": [10, 12], "n_egitim": 8 * C[v]}
            ust = min(SIZINTI_ORT.get(v, 9), UST[v])
            a3.append({"tur": "aralik", "varyant": n, "alt": r4(st[v]["min"] - 0.05), "ust": r4(ust),
                       "kaynak": f"alt: H15 Bütçe: ebeveyn ({ebv} s10–19) min {st[v]['min']:.4f} − 5 puan; ust: "
                                 + (f"kesin sızıntı tavanı {SIZINTI_ORT[v]} (ortalamaya; tek koşum maks+3 _tek_kosum'da)" if v in SIZINTI_ORT
                                    else f"tek-koşum sızıntı {UST[v]}")})
    a3 += ikincil(3, [{"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 16, "ust": 48},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2 * EG_MAX["agnews"]),
                       "kaynak": "2 × ebeveyn eğitim maks (AG)"}])
    yaz("tur4e", S, {"_aciklama": "ÖN-KAYIT (K4b tur 4, kuyruk tur4e: H15; duman 1 + regresyon 3 + tam 36 = 40). Kart mtime'ından SONRA, "
                     "hiçbir varayr_* koşumundan ÖNCE yazıldı. Koşum 'seed' alanı EĞİTİM seed'idir (100+s, 200+s); seçim seed'i "
                     "--secim-seed (metrics/secim.json 'secim_seed'). Küme-içi 3'lü = ebeveyn (seed = seçim seed) + 2 yeni. Kırmızı "
                     "bayraklar: (a) _egitim_seed_grubu (preds_val bit-bit aynı → İHLAL), (b) aşama 2 regresyon birebir, (d) _ebeveyn_secim. "
                     "Kartın 'CR ≥ 0.924 / AG ≥ 0.938 (her koşum)' tavanı tur 1 dersiyle ortalamaya uygulanır (K0 CR s10–19 maks 0.929 "
                     "tek koşumda zaten > 0.924 → yanlış alarm); tek koşum maks + 3 puan yakalayıcısı korunur. VARSAYIM/sapma beyanı.",
                     "_tek_kosum": TK, "_alan": AL, "_ebeveyn_secim": EBS, "_plasebo": PLS,
                     "_egitim_seed_grubu": [f"varayr_{k}_{v}" for k in ("rastgele", "kmeans") for v in V3],
                     "asama": {"1": {"aciklama": "DUMAN --hizli CR secim-seed 10 / seed 110 (kmeans)",
                                     "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 1},
                                                  {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"}] + ikincil(1)},
                               "2": {"aciklama": "REGRESYON onucus_varayr_kmeans_<v> secim-seed = seed = 10 × 3 veri (kmeans s10 ile birebir)", "kurallar": a2},
                               "3": {"aciklama": "TAM varayr_{rastgele,kmeans}_<v> × seçim seed 10–12 × eğitim seed {100+s, 200+s} = 36", "kurallar": a3}}})


# ════════════════ tur5a / tur5b — H14 N ∈ {4, 16} ════════════════
def h14_alt(v, n):
    return K0[v]["min"] - (0.15 if n == 4 else 0.08)


def h14_satirlar(v, n, S, TK, AL, et, asama=3, ad_on=""):
    for s in TAZE:
        for kol, ebv in (("rastgele", "rastgele_taze"), ("kmeans", "kmeans")):
            ad = f"{ad_on}{kol}_n{n}_{v}"
            S.append(satir(ad, s, et, "H14", rid(f"{ebv}_{v}", s), asama, dk(v, n), kural(canli_alt(v, h14_alt(v, n))),
                           ["--veri", v, "--seed", s, "--n", n, "--secim", kol]))
            TK.update(tek(ad, h14_alt(v, n), UST[v]))
            AL[ad] = {"n_shot": n, "n_egitim": n * C[v], "govde_adim": int(2.5 * n * C[v]),
                      "egitim_sure_sn": [1, r4(2.5 * (n / 8) * EG_MAX[v])]}


def h14_a3(v, n):
    k = []
    for kol in ("rastgele", "kmeans"):
        ust = UST[v]
        kay = f"tek-koşum sızıntı {UST[v]}"
        if kol == "kmeans" and v in TAVAN:
            ust, kay = min(TAVAN[v], UST[v]), f"mutlak {TAVAN[v]} (H14 (a), kmeans kolu; kullanıcı onaylı)"
        elif v in SIZINTI_ORT:
            ust, kay = min(SIZINTI_ORT[v], UST[v]), f"kesin sızıntı {SIZINTI_ORT[v]} (rastgele kolunda mutlak tavan yalnız UYARI → şef/tahlilci)"
        k.append({"tur": "aralik", "varyant": f"{kol}_n{n}_{v}", "alt": r4(h14_alt(v, n)), "ust": r4(ust),
                  "kaynak": f"alt: H14 Bütçe: K0 s10–19 min {K0[v]['min']:.4f} − {15 if n == 4 else 8} puan; ust: {kay}"})
    k.append({"tur": "tavan", "varyant": f"kmeans_n{n}_{v}", "referans": f"rastgele_n{n}_{v}", "en_cok": 0.08 if n == 4 else 0.05,
              "kaynak": "H14 (b): G_v(4) > +8 (PATRON prompt en büyük +3.4 × ≈2) / G_v(16) > +5 (literatur-cipa §5) → İNCELE (kullanıcı onaylı)"})
    return k


def tur5a():
    S, TK, AL = [], {}, {}
    et = "H14 N-olcekleme (protokol degisikligi KULLANICI ONAYLI 2026-10-04): sinif basina N, kmeans k=N (grad-ckpt)"
    for v, n in (("trec", 4), ("trec", 16), ("agnews", 4), ("agnews", 16)):
        ad = f"duman_kmeans_n{n}_{v}"
        S.append(satir(ad, 10, et + " DUMAN --hizli", "H14", rid(f"kmeans_{v}", 10), 1, 5, kural(),
                       ["--veri", v, "--seed", 10, "--n", n, "--secim", "kmeans", "--hizli"]))
        TK.update(tek(ad, 0.0, 1.0))
        AL[ad] = {"n_shot": n, "n_egitim": n * C[v]}
    for kol, ebv in (("rastgele", "rastgele_taze"), ("kmeans", "kmeans")):
        ad = f"onucus_{kol}_n16_agnews"
        S.append(satir(ad, 10, et + " ON-UCUS (VRAM/sure)", "H14", rid(f"{ebv}_agnews", 10), 2, dk("agnews", 16),
                       kural(canli_alt("agnews", h14_alt("agnews", 16))), ["--veri", "agnews", "--seed", 10, "--n", 16, "--secim", kol]))
        TK.update(tek(ad, h14_alt("agnews", 16), UST["agnews"]))
        AL[ad] = {"n_shot": 16, "n_egitim": 64, "govde_adim": 160, "egitim_sure_sn": [1, r4(2.5 * 2 * EG_MAX["agnews"])]}
    for v, n in (("agnews", 16), ("agnews", 4), ("trec", 16), ("trec", 4)):
        h14_satirlar(v, n, S, TK, AL, et)
    a1 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 4}, {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"}] + ikincil(1)
    a2 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 2}]
    for kol in ("rastgele", "kmeans"):
        a2.append({"tur": "aralik", "varyant": f"onucus_{kol}_n16_agnews", "alt": r4(h14_alt("agnews", 16)), "ust": UST["agnews"],
                   "kaynak": f"alt: H14 Bütçe: K0 s10–19 min {K0['agnews']['min']:.4f} − 8 puan (N=16); ust: {ust_kaynak('agnews')}"})
    a2 += [{"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
           {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
           {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 3500,
            "kaynak": "H14 Bütçe: ön-uçuşta AG N16 VRAM > 3500 MB → DUR (N=8 grad-ckpt maks 2157 MB; batch N'den bağımsız)"},
           {"tur": "ikincil_aralik", "metrik": "n_shot", "alt": 16, "ust": 16},
           {"tur": "ikincil_aralik", "metrik": "govde_adim", "alt": 160, "ust": 160, "kaynak": "2.5·N·C = 2.5·16·4"},
           {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2.5 * 2 * EG_MAX["agnews"]),
            "kaynak": "H14 Bütçe: eğitim < 2.5 × (N/8) × ebeveyn maks (AG)"}]
    a3 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 80}]
    for v in ("agnews", "trec"):
        for n in (16, 4):
            a3 += h14_a3(v, n)
    a3 += ikincil(3, [{"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 16, "ust": 96},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2.5 * 2 * EG_MAX["agnews"]),
                       "kaynak": "H14 Bütçe: 2.5 × (16/8) × ebeveyn maks (AG); varyant başına sınır _alan'da"}])
    yaz("tur5a", S, {"_aciklama": "ÖN-KAYIT (K4b tur 5, kuyruk tur5a: H14 AG + TREC; duman 4 + ön-uçuş 2 + tam 80 = 86; sıra AG N16 → AG N4 → "
                     "TREC N16 → TREC N4, her seed'de iki kol eşli). PROTOKOL DEĞİŞİKLİĞİ (sınıf başına 8 → 4/16) KULLANICI ONAYLI "
                     "(2026-10-04 'evet hepsini ekle'); şef başlatmadan önce kaydı teyit eder. Yeni tavanlar kullanıcı onaylı. Kart mtime'ından "
                     "SONRA, hiçbir *_n4_*/*_n16_* koşumundan ÖNCE yazıldı. Ön-denetim: N/sınıf tekrarsız, ∩val/test = ∅, kmeans_N alt örneklemi "
                     "= kmeans_8 (alt_hash 30/30 × 2 N), tani k = N, rastgele_16 ⊇ rastgele_8 ve rastgele_4 ⊆ rastgele_8 (10/10).",
                     "_tek_kosum": TK, "_alan": AL,
                     "asama": {"1": {"aciklama": "DUMAN --hizli kmeans N4/N16 × TREC/AG s10", "kurallar": a1},
                               "2": {"aciklama": "ÖN-UÇUŞ onucus_{rastgele,kmeans}_n16_agnews s10 (VRAM/süre, en zor rejim)", "kurallar": a2},
                               "3": {"aciklama": "TAM {rastgele,kmeans}_n{16,4}_{agnews,trec} s10–19 = 80", "kurallar": a3}}})


def tur5b():
    S, TK, AL = [], {}, {}
    et = "H14 N-olcekleme CR (kod yolu tur5a'da kanitlandi; protokol KULLANICI ONAYLI) (grad-ckpt)"
    for n in (4, 16):
        h14_satirlar("cr", n, S, TK, AL, et)
    a3 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 40}]
    for n in (4, 16):
        a3 += h14_a3("cr", n)
    a3 += ikincil(3, [{"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 8, "ust": 32},
                      {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2.5 * 2 * EG_MAX["cr"]),
                       "kaynak": "H14 Bütçe: 2.5 × (16/8) × ebeveyn maks (CR)"}])
    yaz("tur5b", S, {"_aciklama": "ÖN-KAYIT (K4b tur 5, kuyruk tur5b: H14 CR; tam 40, sıra N4 → N16; doğrudan aşama 3 — kod yolu tur5a'da "
                     "kanıtlanır, tur5a geçmeden başlatılmaz). Bütçe bekçisi (tur4-plan §4) düşürebilir → H14 yedek tanımı (TREC + AG). "
                     "CR kmeans ortalama tavanı 0.909 (kullanıcı onaylı); rastgele kolunda yalnız sızıntı 0.924 (0.909 yalnız UYARI).",
                     "_tek_kosum": TK, "_alan": AL,
                     "asama": {"3": {"aciklama": "TAM {rastgele,kmeans}_n{4,16}_cr s10–19 = 40", "kurallar": a3}}})


# ════════════════ tur5c — H11 kmeanstam ════════════════
def tur5c():
    S, TK, AL = [], {}, {}
    V3 = ("cr", "trec", "agnews")
    et = "H11 kmeanstam: alt orneklemsiz k-means (m_c = |P_c|) (grad-ckpt)"
    alt = {v: KM[v]["min"] - 0.05 for v in V3}
    for v in V3:
        S.append(satir(f"duman_kmeanstam_{v}", 10, et + " DUMAN --hizli", "H11", rid(f"kmeans_{v}", 10), 1, 5, kural(),
                       ["--veri", v, "--seed", 10, "--n", 8, "--secim", "kmeanstam", "--hizli"]))
        TK.update(tek(f"duman_kmeanstam_{v}", 0.0, 1.0))
    for v in V3:
        for s in (10, 11):
            S.append(satir(f"onucus_kmeanstam_{v}", s, et + " ON-UCUS", "H11", rid(f"kmeans_{v}", s), 2, dk(v),
                           kural(canli_alt(v, alt[v])), ["--veri", v, "--seed", s, "--n", 8, "--secim", "kmeanstam"]))
        TK.update(tek(f"onucus_kmeanstam_{v}", alt[v], UST[v]))
    for v in V3:
        for s in TAZE:
            S.append(satir(f"kmeanstam_{v}", s, et, "H11", rid(f"kmeans_{v}", s), 3, dk(v), kural(canli_alt(v, alt[v])),
                           ["--veri", v, "--seed", s, "--n", 8, "--secim", "kmeanstam"]))
        TK.update(tek(f"kmeanstam_{v}", alt[v], UST[v]))
        for ad in (f"onucus_kmeanstam_{v}", f"kmeanstam_{v}"):
            AL[ad] = {"n_egitim": 8 * C[v], "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, r4(2 * KM[v]["egit_max"])]}
    a2 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 6}]
    for v in V3:
        a2.append({"tur": "aralik", "varyant": f"onucus_kmeanstam_{v}", "alt": r4(alt[v]), "ust": UST[v],
                   "kaynak": f"alt: H11 Bütçe: kmeans s10–19 min {KM[v]['min']:.4f} − 5 puan; ust: {ust_kaynak(v)}"})
    ek = [{"tur": "ikincil_aralik", "metrik": "n_egitim", "alt": 16, "ust": 48},
          {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "H11 Bütçe"},
          {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": r4(2 * KM["agnews"]["egit_max"]),
           "kaynak": f"H11 Bütçe: 2 × kmeans s10–19 eğitim maks {KM['agnews']['egit_max']} s (AG)"}]
    a3 = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 30}]
    for v in V3:
        ust = min(KM[v]["ort"] + 0.03, TAVAN.get(v, 9), R20[v] + 0.04 if v == "trec" else 9, UST[v])
        a3.append({"tur": "aralik", "varyant": f"kmeanstam_{v}", "alt": r4(alt[v]), "ust": r4(ust),
                   "kaynak": f"alt: H11 Bütçe; ust: min(kmeans s10–19 ort {KM[v]['ort']:.4f} + 3 puan (H_v > +3)"
                             + (f"; {TAVAN[v]} kullanıcı onaylı" if v in TAVAN else "")
                             + ("; R20 0.7838 + 4 puan (H03 kuralı)" if v == "trec" else "") + ") (H11 görülmemiş)"})
    yaz("tur5c", S, {"_aciklama": "ÖN-KAYIT (K4b tur 5, kuyruk tur5c: H11 kmeanstam; duman 3 + ön-uçuş 6 + tam 30 = 39). Kart mtime'ından "
                     "SONRA, hiçbir kmeanstam koşumundan ÖNCE yazıldı. Ön-denetim (denetim_tur4.py): 8/sınıf, ∩val/test = ∅, tani m = |P_c|, "
                     "k = 8, R5 yok; ikili Jaccard CR 0.30 / TREC 0.30 / AG 0.31 (> 0.25 → kart (0c): std/kuyruk iddiası geçersiz, yalnız "
                     "ortalama; beklenen). Bütçe bekçisinin ilk düşürme kalemidir (tur4-plan §4).",
                     "_tek_kosum": TK, "_alan": AL,
                     "asama": {"1": {"aciklama": "DUMAN --hizli s10 × 3 veri",
                                     "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 3},
                                                  {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"}] + ikincil(1)},
                               "2": {"aciklama": "ÖN-UÇUŞ onucus_kmeanstam_<v> s10–11 = 6 (seed bağlılığı havuz_idx: s10 ≠ s11)",
                                     "kurallar": a2 + ikincil(2, ek)},
                               "3": {"aciklama": "TAM kmeanstam_<v> s10–19 × 3 = 30", "kurallar": a3 + ikincil(3, ek)}}})


if __name__ == "__main__":
    print("MAXV", {v: round(x, 4) for v, x in MAXV.items()}, "ÇOĞUNLUK", {v: round(x, 4) for v, x in COG.items()})
    for f in (tur4b, tur4d, tur4e, tur5a, tur5b, tur5c):
        f()
