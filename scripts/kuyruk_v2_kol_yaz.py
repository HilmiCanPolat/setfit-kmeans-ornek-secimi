# -*- coding: utf-8 -*-
"""v2 kol kuyrukları (H19 kmeans, H20a typiclust, H20b kcenter) + v2-g0 gömme önbelleği + v2-teyit (A+ determinizm).
Deney-yürütücü yazar, koşum BAŞLATMAZ (şef başlatır). Beklenti dosyaları kuyruktan ÖNCE ve hiçbir v2 kol
koşumundan ÖNCE yazılır; var olan dosyanın üzerine yazılmaz. Sınırlar YALNIZ kartlardan (hipotezler/H19.md, H20.md)
ve v2-plan.md §3–4'ten (kaynak alanlarında); hiçbir v2 val/test sonucu kullanılmaz (rakip kuyruğu henüz koşuyor).

Donanım bölünmesi (şef kararı 2026-10-07, sonuçlardan önce; scripts/kuyruk_bol_v2.py): bir verinin bütün kolları
aynı donanımda. YEREL (GTX 1650): emotion, dbpedia14, ttc4900, ng20. KAGGLE (T4): banking77, clinc150.

Kuyruklar:
  v2-g0-yerel                 : gömme önbelleği 4 yerel veri (kol kuyruklarından ÖNCE; seçim için şart)
  v2-k-yerel / v2-k-kaggle    : kmeans  (H19)   aşama 1 duman 1 satır + aşama 3 veri × s0–19
  v2-t1-yerel / v2-t1-kaggle  : typiclust (H20a) aynı
  v2-t2-yerel / v2-t2-kaggle  : kcenter (H20b)  aynı
  v2-teyit-yerel (5) / v2-teyit-kaggle (1): A+ determinizm (v2-plan.md §2 sıra 5) — '<asıl>-test' adı, komut
      asılla birebir. Teyit, asılla AYNI donanımda koşmak zorunda (kmeans_banking77 s10 → Kaggle).
      Teyit beklentisi asıl koşumların val değerine bağlı → `teyit-beklenti` alt komutu asıllar bitince yazar.

Kullanım:
  python scripts/kuyruk_v2_kol_yaz.py yaz              # bütün kol + g0 + teyit jsonl'leri ve (teyit hariç) beklentiler
  python scripts/kuyruk_v2_kol_yaz.py teyit-beklenti   # asıl s10 koşumları bitince (DW/runs'tan val + F1 okur)
"""
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
WSF = str(WS).replace("\\", "/")
PY = f"{WSF}/env/.venv/Scripts/python.exe"
RK = f"{WSF}/scripts/rakip_kos.py"

YEREL = ("emotion", "dbpedia14", "ttc4900", "ng20")      # ucuzdan pahalıya (v2-plan §2)
KAGGLE = ("banking77", "clinc150")
C = {"emotion": 6, "dbpedia14": 14, "ttc4900": 7, "ng20": 20, "banking77": 77, "clinc150": 150}
ZAMAN_DK = {"emotion": 10.0, "dbpedia14": 25.0, "ttc4900": 30.0, "ng20": 70.0, "banking77": 40.0, "clinc150": 45.0}
# val çoğunluk oranı (data_manifest_v2.md; v2-rakip.beklenti.json aşama 3 kaynakları)
COGUNLUK = {"emotion": 0.352, "banking77": 19 / 999, "clinc150": 0.007, "dbpedia14": 0.072, "ng20": 0.054,
            "ttc4900": 55 / 363}
# v2-plan.md §3 tek koşum val alt sınırı → teşhis (rastgele/kmeans/typiclust)
TEK_ALT = {"banking77": 0.623, "clinc150": 0.740, "dbpedia14": 0.789, "emotion": 0.33, "ng20": 0.162, "ttc4900": 0.455}
# v2-plan.md §3 / H19 (c) tek koşum sızıntı yakalayıcı → DUR (DBpedia/20NG/TTC [ÖNERİ, kaynak yok])
KIRMIZI = {"banking77": 0.9057, "clinc150": 0.9613, "emotion": 0.926, "dbpedia14": 0.99, "ng20": 0.85, "ttc4900": 0.97}
# H19 (b) mutlak "görülmemiş" eşikleri (20-seed ortalaması; İNCELE) — H20 aynı tavanları kullanır
MUTLAK = {"banking77": 0.872, "clinc150": 0.9418, "emotion": 0.762, "dbpedia14": 0.973, "ng20": 0.77, "ttc4900": 0.934}
MUTLAK_KAYNAK = {"banking77": "CPFT 10-shot (Zhang 2021 T2)", "clinc150": "CPFT 10-shot (Zhang 2021 T2)",
                 "emotion": "SetFit N=64 (Tunstall 2022 T2)", "dbpedia14": "HAST öz-eğitimli 130 etiket makro-F1 (T3); val dengeli → acc≈F1",
                 "ng20": "sklearn başlıksız tam veri F1 referansı", "ttc4900": "Yıldırım 2024 tam veri BERT F1"}
# Yerel duman (runs/20261007-21*_duman2_<v>_s0, --hizli, num_iterations 2) eğitim s/adım × tam adım (2.5·8·C) → projeksiyon;
# v2-plan §3 "eğitim süresi < 2 × duman projeksiyonu"; kmeans ×1.03 (v2-plan §4). Kaggle verileri için de yerel
# projeksiyon kullanılır (T4 ≥ GTX 1650; ölçüm kaggle/README.md duman bölümünde).
DUMAN_S_ADIM = {"emotion": 9.86 / 12, "ttc4900": 67.5 / 14, "ng20": 189.71 / 40, "banking77": 108.99 / 154,
                "dbpedia14": 53.41 / 28, "clinc150": 126.27 / 300}

KOLLAR = {"kmeans": {"kuyruk": "v2-k", "hipotez": "H19", "ebeveyn": "baseline",
                     "etiket": "H19 kmeans (sinif ici k-means, merkeze en yakin; N=8, mpnet, grad-ckpt) — v2"},
          "typiclust": {"kuyruk": "v2-t1", "hipotez": "H20", "ebeveyn": "kmeans",
                        "etiket": "H20a typiclust (kmeans kumeleri, kume ici max kNN tipiklik; grad-ckpt) — v2"},
          "kcenter": {"kuyruk": "v2-t2", "hipotez": "H20", "ebeveyn": "baseline",
                      "etiket": "H20b kcenter (ayni alt orneklem, k-center greedy; grad-ckpt) — v2"}}


def adim(v):
    return int(2.5 * 8 * C[v])


def egitim_ust(v):
    return round(2 * 1.03 * DUMAN_S_ADIM[v] * adim(v), 1)


def kural(kol, v):
    k = {"nan_kes": True, "min_adim": 1}
    alt = (COGUNLUK[v] + 0.10) if kol != "kcenter" else (COGUNLUK[v] - 0.05)
    if alt > 0:
        k["alt_sinir"] = {"val_accuracy": round(alt, 4)}
    k.update({"sabit_sn": 600, "ilerleme_zorunlu_sn": 300})
    return json.dumps(k)


def tek_alt(kol, v):
    return round(max(0.0, COGUNLUK[v] - 0.05), 4) if kol == "kcenter" else TEK_ALT[v]


def satir(varyant, kol, v, seed, asama, hizli, ebeveyn, etiket, hipotez, zaman):
    args = ["--veri", v, "--seed", str(seed), "--n", "8", "--secim", kol] + (["--hizli"] if hizli else []) + ["--grad-ckpt"]
    return {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": hipotez, "ebeveyn": ebeveyn,
            "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": zaman, "kural": kural(kol, v),
            "komut": [PY, RK] + args + ["--out", "{RUN_DIR}/metrics.json"]}


def yaz_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def yaz_jsonl(p, L):
    with open(p, "w", encoding="utf-8") as f:
        for j in L:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")


def kol_kuyrugu(kol, yer):
    K = KOLLAR[kol]
    ad = f"{K['kuyruk']}-{yer}"
    veriler = YEREL if yer == "yerel" else KAGGLE
    dv = veriler[0] if yer == "yerel" else "banking77"   # duman verisi (H20 Bütçe: emotion, banking77)
    L = [satir(f"duman_{kol}_{dv}", kol, dv, 0, 1, True, f"{K['ebeveyn']}_{dv}/s0 (duman)",
               K["etiket"] + " DUMAN --hizli", K["hipotez"], 8.0)]
    for v in veriler:
        for s in range(20):
            L.append(satir(f"{kol}_{v}", kol, v, s, 3, False, f"{K['ebeveyn']}_{v}/s{s}",
                           K["etiket"], K["hipotez"], ZAMAN_DK[v]))
    tk = {f"duman_{kol}_{dv}": {"alt": 0.0, "ust": 1.0}}
    alan = {f"duman_{kol}_{dv}": {"tani.strateji": kol, "hizli": 1, "grad_ckpt": 1, "n_egitim": 8 * C[dv],
                                  "govde_adim": adim(dv) // 10, "max_seq_length": 256}}
    a3 = []
    for v in veriler:
        tk[f"{kol}_{v}"] = {"alt": tek_alt(kol, v), "ust": KIRMIZI[v]}
        alan[f"{kol}_{v}"] = {"tani.strateji": kol, "hizli": 0, "grad_ckpt": 1, "n_shot": 8, "n_egitim": 8 * C[v],
                              "govde_adim": adim(v), "max_seq_length": 256, "num_iterations": 20,
                              "secim_sure_sn": [0, 120], "egitim_sure_sn": [1, egitim_ust(v)]}
        alt_kaynak = ("H20b: kcenter tek koşum alt sınırı yalnız 'çoğunluk oranı − 0.05' (v1 CR s11 emsali; ortalama için "
                      "kart alt sınırı 'rakip ort − 15 puan' tahlilde sınanır)" if kol == "kcenter" else
                      "v2-plan §3 tek koşum val alt sınırı (çıpa alt ucu − 15 puan ya da 3 × çoğunluk); kart alt sınırı "
                      f"'{'kmeans' if kol == 'typiclust' else 'rastgele'} ort − 5 puan' ebeveyn bu kuyrukta olmadığından tahlilde sınanır")
        a3.append({"tur": "aralik", "varyant": f"{kol}_{v}", "alt": tek_alt(kol, v), "ust": MUTLAK[v],
                   "kaynak": f"alt: {alt_kaynak}; üst: H19 (b) mutlak görülmemiş eşiği {MUTLAK[v]} = {MUTLAK_KAYNAK[v]} "
                             f"(İNCELE; H20 aynı tavan). Test eşiği val ortalamasına uygulanır (gevşetilmedi)"})
    eg_glob = max(egitim_ust(v) for v in veriler)
    ik = [{"tur": "ikincil_aralik", "metrik": "grad_ckpt", "alt": 1, "ust": 1},
          {"tur": "ikincil_aralik", "metrik": "max_vram_mb", "alt": 100, "ust": 4096, "kaynak": "v2-plan §3 genel"},
          {"tur": "ikincil_aralik", "metrik": "max_seq_length", "alt": 256, "ust": 256}]
    ik3 = ik + [{"tur": "ikincil_aralik", "metrik": "hizli", "alt": 0, "ust": 0},
                {"tur": "ikincil_aralik", "metrik": "n_shot", "alt": 8, "ust": 8},
                {"tur": "ikincil_aralik", "metrik": "secim_sure_sn", "alt": 0, "ust": 120, "kaynak": "v2-plan §3"},
                {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": eg_glob,
                 "kaynak": "v2-plan §3: < 2 × duman projeksiyonu (×1.03); veri başına sınır '_alan'da"}]
    n3 = 20 * len(veriler)
    B = {
        "metrik": "val_accuracy", "yon": "max",
        "_aciklama": (f"ÖN-KAYIT (v2 Basamak 1, kuyruk {ad}: {kol} = {K['hipotez']}; duman 1 + tam {n3} = {n3 + 1}). "
                      f"Kartlar hipotezler/H19.md, H20.md ve v2-plan.md mtime'ından SONRA, hiçbir v2 {kol} koşumundan ve "
                      "hiçbir v2 rakip sonucundan bakılmadan ÖNCE yazıldı (2026-10-07; v2-rakip-yerel koşarken). YALNIZ VAL; "
                      "test dosyaları (test_kilitli.json, preds_test_kilitli.csv) yazılır ama açılış-1'e kadar okunmaz. "
                      "Komut v2 rakip kuyruğuyla aynı (--n 8 --grad-ckpt), değişen yalnız --secim. Bütçe S1 (kullanıcı 2026-10-07)."),
        "_donanim": ("yerel GTX 1650 (emotion, dbpedia14, ttc4900, ng20)" if yer == "yerel" else
                     "Kaggle T4 (banking77, clinc150) — kaggle/README.md; aynı verinin bütün kolları aynı donanımda (şef kararı)"),
        "_dersler": ("(1) Ortalama sınırları YALNIZ aşama 3 'aralik'; tek koşum ayrı kapıda: "
                     f"varyantlar/_ortak/denetim_tur4_kosum.py --kuyruk {ad} --asama <k> ('_tek_kosum' alt = v2-plan §3 tek koşum "
                     "alt sınırı / kcenter çoğunluk − 0.05; üst = KIRMIZI sızıntı tavanı → DUR; ∩val = ∩test = ∅; seed bağlılığı "
                     "havuz_idx ile; '_alan' alanları). (2) 'farkli_seedler_farkli' KONMADI (v1 tur2b yanlış alarmı). "
                     "(3) Ebeveyn kol bu kuyrukta koşmaz → 'yon_vs'/'tavan' konmadı; Δ eşikleri (H19 Δ_v > +5, H20 Y_v > +3, "
                     "K_v > +4) ve 'ebeveyn ort − 5/15 puan' alt sınırları tahlil betiğinde kartın kuralıyla. (4) Kapı yalnız "
                     f"config.kuyruk == {ad} koşumlarını okur; kesilirse {ad}-v2 + scripts/kapi_birlesik.py --yetim-disla. "
                     "(5) Seçim gömmesi önbellekten (v2-g0); önbellek koşum ortasında değişirse seçim değişir → sha256 v2-g0 "
                     "metrics.json'da, kuyruk boyunca önbellek YENİDEN KURULMAZ."),
        "_ebeveyn_notu": ("'ebeveyn' alanı sembolik '<varyant>/s<seed>' (ebeveyn koşumlar henüz koşmadı/koşuyor); run_id "
                          "eşlemesi tahlilde (config.varyant + seed + kuyruk)."),
        "_tek_kosum": tk, "_alan": alan,
        "asama": {
            "1": {"aciklama": f"DUMAN --hizli duman_{kol}_{dv} s0 (kod v1'de doğrulandı; v2 veri yolu + önbellek + şema)",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 1},
                               {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı [0,1]"},
                               {"tur": "ikincil_aralik", "metrik": "hizli", "alt": 1, "ust": 1}] + ik},
            "3": {"aciklama": f"TAM {kol}_{{{','.join(veriler)}}} s0–19 = {n3}",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": n3}] + a3 + ik3},
        },
    }
    return ad, L, B


def g0_kuyrugu():
    ad = "v2-g0-yerel"
    L = [{"varyant": f"gomme_{v}", "seed": "0", "etiket": "v2 gomme onbellegi (varyantlar/_ortak/gomme.py kur; mpnet @6cc9279)",
          "hipotez": None, "ebeveyn": None, "gpu_zorunlu": True, "asama": 3, "zaman_siniri_dk": 40.0 if v == "dbpedia14" else 20.0,
          "kural": None, "komut": [PY, f"{WSF}/scripts/gomme_kur_v2.py", "--veri", v, "--out", "{RUN_DIR}/metrics.json"]}
         for v in YEREL]
    n_bek = {"emotion": 15956, "dbpedia14": 20000 + 2000, "ttc4900": 3268, "ng20": 9957}
    B = {"metrik": "n_onbellek", "yon": "max",
         "_aciklama": ("ÖN-KAYIT v2-g0-yerel (v2-plan §2 sıra 0): 4 yerel veri gömme önbelleği; kol kuyruklarından ÖNCE koşar. "
                       "Kademeli değil (tek aşama). Önbellek varsa yeniden kurulmaz; npz sha256 metrics.json'a yazılır ve "
                       "kol kuyrukları boyunca sabit kalır. DBpedia: ana_idx 20k (RandomState 1234) ∪ ref 2000 (birleşim ≤ 22000)."),
         "asama": {"3": {"aciklama": "4 önbellek", "kurallar": [
             {"tur": "sonlu"}, {"tur": "min_kosum", "n": 4}] + [
             {"tur": "aralik", "varyant": f"gomme_{v}", "alt": (20000 if v == "dbpedia14" else n_bek[v]), "ust": n_bek[v],
              "kaynak": "data_manifest_v2.md havuz boyu (DBpedia: 20k ana ∪ 2k ref)"} for v in YEREL]}}}
    return ad, L, B


TEYIT = [  # (asıl varyant, veri, kol/secim, asıl kuyruk, yer) — v2-plan.md §2 sıra 5, s10
    ("baseline_emotion", "emotion", "rastgele", "v2-rakip-yerel", "yerel"),
    ("kmeans_emotion", "emotion", "kmeans", "v2-k-yerel", "yerel"),
    ("baseline_dbpedia14", "dbpedia14", "rastgele", "v2-rakip-yerel", "yerel"),
    ("typiclust_ttc4900", "ttc4900", "typiclust", "v2-t1-yerel", "yerel"),
    ("kcenter_ttc4900", "ttc4900", "kcenter", "v2-t2-yerel", "yerel"),
    ("kmeans_banking77", "banking77", "kmeans", "v2-k-kaggle", "kaggle"),
]


def teyit_kuyruklari():
    out = {}
    for asil, v, kol, kq, yer in TEYIT:
        args = ["--veri", v, "--seed", "10", "--n", "8", "--secim", kol, "--grad-ckpt"]
        if kol == "rastgele":
            kr = json.dumps({"nan_kes": True, "min_adim": 1, "alt_sinir": {"val_accuracy": round(COGUNLUK[v] + 0.10, 3)},
                             "sabit_sn": 600, "ilerleme_zorunlu_sn": 300})
        else:
            kr = kural(kol, v)
        out.setdefault(f"v2-teyit-{yer}", []).append({
            "varyant": f"{asil}-test", "seed": "10",
            "etiket": f"v2 A+ determinizm teyidi: {asil} s10 ({kq}) birebir yeniden kosum (yalniz --out farkli)",
            "hipotez": "v2-teyit", "ebeveyn": f"{asil}/s10 ({kq})", "gpu_zorunlu": True, "asama": 3,
            "zaman_siniri_dk": ZAMAN_DK[v], "kural": kr, "komut": [PY, RK] + args + ["--out", "{RUN_DIR}/metrics.json"]})
    return out


def yaz():
    K = WS / "kuyruk"
    isler = [g0_kuyrugu()] + [kol_kuyrugu(k, y) for k in KOLLAR for y in ("yerel", "kaggle")]
    for ad, L, B in isler:
        bp, qp = K / f"{ad}.beklenti.json", K / f"{ad}.jsonl"
        if bp.exists() or qp.exists():
            print("VAR (üzerine yazılmaz):", ad); continue
        yaz_json(bp, B)
        yaz_jsonl(qp, L)
        print(f"{ad}: {len(L)} satır (a1={sum(1 for j in L if j['asama'] == 1)}, a3={sum(1 for j in L if j['asama'] == 3)})")
    for ad, L in teyit_kuyruklari().items():
        qp = K / f"{ad}.jsonl"
        if qp.exists():
            print("VAR (üzerine yazılmaz):", ad); continue
        yaz_jsonl(qp, L)
        print(f"{ad}: {len(L)} satır (beklenti: asıllar bitince `teyit-beklenti`)")
    return 0


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def asil_bul(varyant, kuyruk):
    bulunan = []
    for d in (WS / "runs").glob(f"*_{varyant}_s10"):
        c, dn, mf = d / "config.json", d / ".done", d / "metrics.json"
        if not (c.exists() and dn.exists() and mf.exists()):
            continue
        cfg = _j(c)
        if cfg.get("varyant") == varyant and cfg.get("kuyruk") == kuyruk and _j(dn).get("rc") == 0 and str(cfg.get("seed")) == "10":
            bulunan.append((d, cfg))
    return bulunan


def teyit_beklenti():
    K = WS / "kuyruk"
    rc = 0
    for yer in ("yerel", "kaggle"):
        ad = f"v2-teyit-{yer}"
        bp = K / f"{ad}.beklenti.json"
        if bp.exists():
            print("VAR (üzerine yazılmaz):", bp); continue
        asil, kur = {}, []
        eksik = []
        for a_, v, kol, kq, y in TEYIT:
            if y != yer:
                continue
            b = asil_bul(a_, kq)
            if len(b) != 1:
                eksik.append(f"{a_} s10 ({kq}): {len(b)} geçerli koşum")
                continue
            d, cfg = b[0]
            m = _j(d / "metrics.json")  # yalnız val; test dosyası OKUNMAZ
            asil[a_] = {"run_id": d.name, "val": m["val_accuracy"], "f1": m["val_macro_f1"], "kuyruk": kq,
                        "donanim": cfg.get("donanim", "yerel GTX 1650"), "komut_asil": cfg.get("komut")}
            kur.append({"tur": "aralik", "varyant": f"{a_}-test", "alt": m["val_accuracy"], "ust": m["val_accuracy"],
                        "kaynak": f"asıl {d.name} val_accuracy (bit-bit eşitlik; JSON float round-trip kayıpsız)"})
        if eksik:
            print(f"{ad}: BEKLENTİ YAZILMADI — asıl koşum eksik: {eksik}"); rc = 3; continue
        B = {"metrik": "val_accuracy", "yon": "max",
             "_aciklama": (f"ÖN-KAYIT ({ad}: v2 A+ determinizm, v2-plan §2 sıra 5). Teyit koşumlarından ÖNCE, asıllar bittikten "
                           "sonra yazıldı (v1 k5-teyit emsali). Komutlar asılla birebir (yalnız --out); varyant '<asıl>-test'. Kural: "
                           "val_accuracy asılla BİT-BİT aynı ('aralik' alt=ust). Teyit asılla AYNI donanımda koşar."),
             "_ek_denetim": ("preds_val.csv SHA-256, val_macro_f1 bit-bit, secim.json havuz_idx ve preds_test_kilitli.csv SHA-256 "
                             "(içerik okunmadan) eşitliği: scripts/v2_test_ac.py hash-teyit (v2-plan §6; açılış-1'den ÖNCE)."),
             "_asil": asil,
             "asama": {"3": {"aciklama": f"A+ teyit — {len(kur)} koşum, val bit-bit eşitliği",
                             "kurallar": [{"tur": "sonlu"}, {"tur": "min_kosum", "n": len(kur)}] + kur}}}
        yaz_json(bp, B)
        print(f"{ad}: beklenti yazıldı ({len(kur)} kural)")
    return rc


if __name__ == "__main__":
    komut = sys.argv[1] if len(sys.argv) > 1 else "yaz"
    sys.exit(yaz() if komut == "yaz" else teyit_beklenti() if komut == "teyit-beklenti" else 2)
