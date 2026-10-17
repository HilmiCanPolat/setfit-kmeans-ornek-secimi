# -*- coding: utf-8 -*-
"""H24 (Basamak 3, ICL) Kaggle paketi + iş listeleri + kernel klasörleri (yerelde, CPU, saniyeler; koşum BAŞLATMAZ).

v2 paketinden (paket_hazirla.py → fsv2-paket) AYRI: paket DW/kaggle/paket_h24/ws/ → private Dataset
`hilmicanpolat/fsv3-icl-paket`; kerneller DW/kaggle/kernels/{b3duman,b3a}/ (id hilmicanpolat/fsv2-<ad>: cek.py aynen çalışır).

Paket içeriği:
  varyantlar/h24/*.py, *.json, demolar/*.json     (120 SetFit secim.json kopyası + manifest; sha denetimi aşağıda)
  varyantlar/h24/beklenen_onek.json               (yerel ön-hesap; (0c) — kernelde icl_kos.py karşılaştırır)
  varyantlar/h24/motor_secimi.json                (b3duman çıktısından; yalnız varsa — b3a bunsuz BAŞLAMAZ)
  data/<v>/{val,test}.parquet, splits.json        (test: yalnız metni okunur, kilitli tahmin için)
  data/<v>/demo_havuz.parquet                     (pool.parquet'in YALNIZ 40 demo dosyasındaki satırları; havuz_idx,text,label)
  kuyruk/v3-icl-*.beklenti.json, sk/{kosum,beklenti_kontrol}.py, kaggle_kos.py
  h24_onceki/<is_adi>/{config.json,.done,metrics.json}  (önceki oturumlardan çekilmiş ICL koşumları; kapi.py --ek-kok; test YOK)
  isler/{b3duman,b3a}_g{0,1}.jsonl, tamamlanan.json, paket_manifest.json (paket_turu "h24")
İş listeleri (kart sırası): g0 = emotion → ttc4900 → (0e) teyit; g1 = dbpedia14. Veri başına kuyruk v3-icl-<v>:
  icl_sifir (a1) → icl_baseline s0–9 (a2, yeniden 1) → icl_kapi (a2; (0a)/(0b)/(0d), rc=3 → kalan kollar BAŞLAMAZ) →
  icl_kmeans → icl_typiclust → icl_kcenter s0–9 (a3, yeniden 1). Bütün ICL koşumları --test (yol B: kilitli tahmin).
Kullanım: python kaggle/h24_paket_hazirla.py [--kucuk-dbpedia] [--hedef DIR]   (--hedef: sınama için başka klasöre)
          [--oturum2 [--oturum2-kerneller b3a2,b3a3]]  (b3a oturum-2: kalan işler 2 eşzamanlı kernel × 2 GPU, LPT;
          ek isler/<kernel>_g{0,1}.jsonl + kernels/<kernel>/; manifest "oturum2" planı. Bayraksız davranış DEĞİŞMEDİ.)
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
K = Path(__file__).resolve().parent
DW = K.parent
SK = DW.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
H24 = DW / "varyantlar" / "h24"
KULLANICI = "hilmicanpolat"
DATASET = f"{KULLANICI}/fsv3-icl-paket"
VERILER = ("emotion", "ttc4900", "dbpedia14")
KOLLAR = ("baseline", "kmeans", "typiclust", "kcenter")
GPU = {"emotion": 0, "ttc4900": 0, "dbpedia14": 1}
KURAL = {"sabit_sn": 900, "nan_kes": True}
KUYRUKLAR = ("v3-icl-duman", "v3-icl-emotion", "v3-icl-ttc4900", "v3-icl-dbpedia14", "v3-icl-teyit")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kopya(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def is_(kuyruk, varyant, seed, asama, komut, zaman_dk, etiket, ebeveyn=None, yeniden=0, kural=None):
    return {"kuyruk": kuyruk, "varyant": varyant, "seed": str(seed), "asama": asama, "hipotez": "H24", "ebeveyn": ebeveyn,
            "etiket": etiket, "zaman_siniri_dk": zaman_dk, "kural": kural, "yeniden": yeniden, "komut": komut}


def icl(v, kol, s, ek):
    return ["{PY}", "{WS}/varyantlar/h24/icl_kos.py", "--veri", v, "--kol", kol, "--seed", str(s), "--out", "{RUN_DIR}/metrics.json"] + ek


def is_listeleri(kucuk, hf):
    z_tam, z_duman = (150.0, 60.0) if hf else (80.0, 30.0)
    D = {0: [], 1: []}
    for v in VERILER:
        for kol in ("sifir", "baseline"):
            D[GPU[v]].append(is_("v3-icl-duman", f"duman_icl_{kol}_{v}", 0, 1, icl(v, kol, 0, ["--val-ilk", "100", "--tekrar"]),
                                 z_duman, f"H24 duman: {kol} {v} s0, val ilk 100 + tekrar (süre/geçersiz/determinizm)", kural=KURAL))
    T = {0: [], 1: []}
    for v in VERILER:
        q = f"v3-icl-{v}"
        ek = ["--test"] + (["--kucuk"] if (kucuk and v == "dbpedia14") else [])
        L = T[GPU[v]]
        L.append(is_(q, f"icl_sifir_{v}", 0, 1, icl(v, "sifir", 0, ek), z_tam, f"H24 kontrol kolu: sıfır-atış {v} (kapı referansı)",
                     kural=KURAL, yeniden=1))
        for s in range(10):
            L.append(is_(q, f"icl_baseline_{v}", s, 2, icl(v, "baseline", s, ek), z_tam,
                         f"H24 ebeveyn: rastgele demolar (SetFit baseline_{v} s{s} secim.json)", kural=KURAL, yeniden=1))
        L.append(is_(q, f"icl_kapi_{v}", 0, 2, ["{PY}", "{WS}/varyantlar/h24/kapi.py", "--kapi-veri", v, "--runs", "{RUN_DIR}/..",
                                                "--ek-kok", "{WS}/h24_onceki", "--out", "{RUN_DIR}/metrics.json"],
                     5.0, f"H24 kapı (0a) işlerlik + (0b) biçim + (0d) n=10 — {v}; geçmezse diğer kollar koşulmaz"))
        for kol in KOLLAR[1:]:
            for s in range(10):
                L.append(is_(q, f"icl_{kol}_{v}", s, 3, icl(v, kol, s, ek), z_tam,
                             f"H24 tek değişken: demo kimliği = SetFit {kol}_{v} s{s} secim.json", ebeveyn=f"icl_baseline_{v}",
                             kural=KURAL, yeniden=1))
    for v, kol, s in (("emotion", "kmeans", 3), ("ttc4900", "baseline", 7)):
        T[0].append(is_("v3-icl-teyit", f"icl_{kol}_{v}_teyit", s, 3, icl(v, kol, s, ["--test"]), z_tam,
                        f"H24 (0e) A+ teyit: icl_{kol}_{v} s{s} aynı oturumda yeniden", ebeveyn=f"icl_{kol}_{v}", kural=KURAL))
        T[0].append(is_("v3-icl-teyit", f"icl_teyitk_{kol}_{v}", s, 3,
                        ["{PY}", "{WS}/varyantlar/h24/teyit.py", "--runs", "{RUN_DIR}/..", "--asil", f"icl_{kol}_{v}_s{s}",
                         "--teyit", f"icl_{kol}_{v}_teyit_s{s}", "--out", "{RUN_DIR}/metrics.json"],
                        5.0, f"H24 (0e) val tahmin uyuşması ≥ 0.995 + kilitli dosya hash (içerik okunmaz)"))
    return {"b3duman_g0": D[0], "b3duman_g1": D[1], "b3a_g0": T[0], "b3a_g1": T[1]}


TEYIT = (("emotion", "kmeans", 3), ("ttc4900", "baseline", 7))  # kart (0e)
KURULUM_DK = {0: 10.0, 1: 12.0}  # oturum kurulumu (b3a o1 7.8 / v2 9.7 dk; GPU1 ayrıca sunucu yüklemesi ≈ 2 dk)


def _komut_cekirdek(komut):
    """İş komutunun yol/çıktı dışı çekirdeği (--veri'den sonrası, --out değeri hariç) — asıl ↔ yeniden koşum birebirlik denetimi."""
    k = list(komut[komut.index("--veri"):])
    if "--out" in k:
        i = k.index("--out"); del k[i:i + 2]
    return k


def oturum2_listeleri(T, tam, onceki_kok, kerneller):
    """OTURUM-2 (geriye uyumlu ek; --oturum2): b3a'nın kalan işleri İKİ eşzamanlı kernel × T4×2 = 4 GPU kuyruğuna süre-dengeli
    (LPT) dağıtılır. Kart/komutlar/seçimler aynı; yalnız iş→GPU→kernel ataması değişir.
    - Aşama-3 işi alan her listede o verinin aşama 1/2 işleri (icl_sifir, icl_baseline s0–9, icl_kapi) önek olarak yer alır
      (paket tamamlanan.json'da → ATLANDI-paket; metrikleri h24_onceki/'de). Bunlardan biri eksikse DUR (kapı geçmemiş/eksik).
    - (0e) teyit: kart "aynı oturumda yeniden koşulur"; teyit.py asıl koşumu aynı runs/ altında arar. Asıllar önceki oturumda
      koştuğundan asılın kendisi (komut birebir) aynı kernel + aynı GPU sırasında `icl_<kol>_<v>_teyitasil` adıyla yeniden koşulur,
      ardından teyit ve teyitk (--asil ..._teyitasil). Analizdeki asıl koşum DEĞİŞMEZ (çift kayıt yok).
    Süre tahmini: h24_onceki .done sure_sn ortalaması (veri, kol); ölçüm yoksa aynı verinin kmeans ortalaması (tahmin)."""
    gerekli, eksik = {}, []
    kalan = [j for v in VERILER for j in T[GPU[v]] if j["kuyruk"] == f"v3-icl-{v}"]
    for j in kalan:
        ad = f"{j['varyant']}_s{j['seed']}"
        v = j["kuyruk"].replace("v3-icl-", "")
        if ad in tam:
            continue
        if j["asama"] < 3:
            eksik.append(ad)
        gerekli.setdefault(v, [])
    for v in gerekli:
        for j in T[GPU[v]]:
            if j["kuyruk"] == f"v3-icl-{v}" and j["asama"] < 3:
                ad = f"{j['varyant']}_s{j['seed']}"
                if ad not in tam or not (onceki_kok / ad / ".done").exists():
                    eksik.append(f"{ad} (önek: tamamlanan/h24_onceki)")
    if eksik:
        raise SystemExit(f"DUR (--oturum2): aşama 1/2 işleri tamamlanmamış/h24_onceki'de yok → kapı geçmemiş sayılır: {eksik[:8]}")
    # süreler (dk)
    sure = {}
    for d in onceki_kok.glob("icl_*"):
        try:
            dn = json.loads((d / ".done").read_text(encoding="utf-8"))
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if dn.get("rc") == 0 and cfg.get("varyant", "").count("_") == 2:
            sure.setdefault(cfg["varyant"], []).append(dn["sure_sn"] / 60)
    def tahmin(v, kol):
        x = sure.get(f"icl_{kol}_{v}") or sure.get(f"icl_kmeans_{v}")
        return (sum(x) / len(x), f"icl_{kol}_{v}" in sure) if x else (60.0, False)
    # birimler: tek a3 işi ya da teyit bloğu (asıl-yeniden + teyit + teyitk; bölünmez)
    birimler = []
    for v in VERILER:
        for j in T[GPU[v]]:
            ad = f"{j['varyant']}_s{j['seed']}"
            if j["kuyruk"] == f"v3-icl-{v}" and j["asama"] == 3 and ad not in tam:
                kol = j["varyant"].split("_")[1]
                dk, olcum = tahmin(v, kol)
                birimler.append({"isler": [j], "dk": dk, "olcum": olcum, "veri": v, "sira": (VERILER.index(v), KOLLAR.index(kol), int(j["seed"]))})
    teyit_isleri = [j for j in T[0] if j["kuyruk"] == "v3-icl-teyit"]
    for v, kol, s in TEYIT:
        asil_ad = f"icl_{kol}_{v}_s{s}"
        t_is = next(j for j in teyit_isleri if j["varyant"] == f"icl_{kol}_{v}_teyit")
        k_is = next(j for j in teyit_isleri if j["varyant"] == f"icl_teyitk_{kol}_{v}")
        if f"{t_is['varyant']}_s{s}" in tam and f"{k_is['varyant']}_s{s}" in tam:
            continue
        asil_cfg = json.loads((onceki_kok / asil_ad / "config.json").read_text(encoding="utf-8"))
        if _komut_cekirdek(asil_cfg["komut"]) != _komut_cekirdek(t_is["komut"]):
            raise SystemExit(f"DUR (--oturum2): teyit komutu asılla birebir değil: {asil_cfg['komut']} ↔ {t_is['komut']}")
        a_is = {**t_is, "varyant": f"icl_{kol}_{v}_teyitasil", "ebeveyn": f"icl_{kol}_{v}",
                "etiket": f"H24 (0e) A+ teyit: asıl icl_{kol}_{v} s{s} (önceki oturumda koştu) aynı oturumda yeniden — komut birebir"}
        k2 = {**k_is, "komut": [c if c != asil_ad else f"icl_{kol}_{v}_teyitasil_s{s}" for c in k_is["komut"]]}
        assert k2["komut"] != k_is["komut"]
        dk, olcum = tahmin(v, kol)
        birimler.append({"isler": [a_is, t_is, k2], "dk": 2 * dk, "olcum": olcum, "veri": v, "teyit": True,
                         "sira": (len(VERILER), [t[0] for t in TEYIT].index(v), s)})
    # LPT: uzun birim önce, en az yüklü kuyruğa (başlangıç yükü = kurulum)
    kuyruklar = [(kn, g) for kn in kerneller for g in (0, 1)]
    yuk = {q: KURULUM_DK[q[1]] for q in kuyruklar}
    atama = {q: [] for q in kuyruklar}
    for b in sorted(birimler, key=lambda b: (-b["dk"], b["sira"])):
        q = min(kuyruklar, key=lambda q: (yuk[q], kuyruklar.index(q)))
        atama[q].append(b); yuk[q] += b["dk"]
    listeler, plan = {}, {}
    for (kn, g), bs in atama.items():
        bs.sort(key=lambda b: b["sira"])
        L = []
        for v in VERILER:  # önek: aşama 1/2 (ATLANDI-paket) — her listede, o veriden a3 işi varsa
            if any(b["veri"] == v and not b.get("teyit") for b in bs):
                L += [j for j in T[GPU[v]] if j["kuyruk"] == f"v3-icl-{v}" and j["asama"] < 3]
        for b in bs:
            L += b["isler"]
        listeler[f"{kn}_g{g}"] = L
        plan[f"{kn}_g{g}"] = {"tahmini_dk": round(yuk[(kn, g)], 1), "kurulum_dk": KURULUM_DK[g],
                              "isler": [{"ad": f"{j['varyant']}_s{j['seed']}", "kuyruk": j["kuyruk"], "asama": j["asama"],
                                         "atlanir": f"{j['varyant']}_s{j['seed']}" in tam,
                                         "tahmini_dk": (0.0 if (f"{j['varyant']}_s{j['seed']}" in tam or "teyitk" in j["varyant"])
                                                        else round(next(b["dk"] / len([i for i in b["isler"] if "teyitk" not in i["varyant"]])
                                                                        for b in bs if j in b["isler"]), 1)),
                                         "sure_kaynagi": ("atlanir" if f"{j['varyant']}_s{j['seed']}" in tam else
                                                          next(("ölçüm" if b["olcum"] else "tahmin (aynı verinin kmeans ort.)")
                                                               for b in bs if j in b["isler"]))} for j in L]}
    return listeler, plan, {k: round(sum(x) / len(x), 1) for k, x in sorted(sure.items())}


def demo_havuzu(v, man):
    import pandas as pd
    idx = set()
    for kol in KOLLAR:
        for s in range(10):
            e = man[f"{kol}_{v}_s{s}"]
            idx |= {int(i) for i in json.loads((H24 / "demolar" / e["dosya"]).read_text(encoding="utf-8"))["havuz_idx"]}
    pool = pd.read_parquet(DW / "data" / v / "pool.parquet", columns=["text", "label"]).reset_index(drop=True)
    s = sorted(idx)
    df = pd.DataFrame({"havuz_idx": s, "text": pool["text"].iloc[s].tolist(), "label": pool["label"].iloc[s].astype(int).tolist()})
    return df, sha(DW / "data" / v / "pool.parquet")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kucuk-dbpedia", action="store_true", help="bütçe merdiveni 13<P≤20: dbpedia14 val 500 / test 1000")
    p.add_argument("--hedef", default=None, help="paket + kernel klasörlerinin kökü (varsayılan: kaggle/paket_h24 + kaggle/kernels)")
    p.add_argument("--oturum2", action="store_true",
                   help="b3a kalan işleri iki eşzamanlı kernel × T4×2'ye LPT ile böl (isler/<kernel>_g{0,1}.jsonl + kernels/<kernel>/); "
                        "verilmezse davranış eskisiyle aynı")
    p.add_argument("--oturum2-kerneller", default="b3a2,b3a3", help="--oturum2 kernel adları (virgülle, 2 adet)")
    a = p.parse_args()
    paket = Path(a.hedef) / "paket_h24" if a.hedef else K / "paket_h24"
    kernels = Path(a.hedef) / "kernels" if a.hedef else K / "kernels"
    WS = paket / "ws"
    sys.path.insert(0, str(H24))
    import sablon

    # ── ön denetimler (eksikse paket ÜRETİLMEZ)
    man = json.loads((H24 / "demolar" / "manifest.json").read_text(encoding="utf-8"))["girdiler"]
    sorun = []
    for v in VERILER:
        for kol in KOLLAR:
            for s in range(10):
                e = man.get(f"{kol}_{v}_s{s}")
                if not e or e.get("kaynak") != "setfit" or sha(H24 / "demolar" / e["dosya"]) != e["sha256"]:
                    sorun.append(f"demo {kol}_{v}_s{s}")
    bek = json.loads((H24 / "beklenen_onek.json").read_text(encoding="utf-8")) if (H24 / "beklenen_onek.json").exists() else None
    if not bek or bek.get("hatalar") or bek.get("sablon_sha256") != sablon.sablon_sha256() or len(bek.get("girdiler", {})) != 123:
        sorun.append("beklenen_onek.json yok/eski/hatalı → python varyantlar/h24/beklenen_hazirla.py")
    for q in KUYRUKLAR:
        if not (DW / "kuyruk" / f"{q}.beklenti.json").exists():
            sorun.append(f"beklenti yok: kuyruk/{q}.beklenti.json")
    if sorun:
        print("DUR — paket üretilmedi:", sorun[:10]); return 2

    # ── motor seçimi (b3duman çıktısı) → varyantlar/h24/motor_secimi.json
    ms_kaggle = DW / "runs_kaggle" / "b3duman" / "motor_secimi.json"
    ms = H24 / "motor_secimi.json"
    if ms_kaggle.exists():
        j = json.loads(ms_kaggle.read_text(encoding="utf-8"))
        if j.get("gecti") and (not ms.exists() or sha(ms) != sha(ms_kaggle)):
            kopya(ms_kaggle, ms)
            print("motor seçimi alındı:", j["aday"]["ad"])
    secim = json.loads(ms.read_text(encoding="utf-8")) if ms.exists() else None
    hf = bool(secim and secim["aday"].get("motor") == "hf")

    if WS.exists():
        shutil.rmtree(WS)
    WS.mkdir(parents=True)
    for f in H24.rglob("*"):
        r = f.relative_to(H24)
        if f.is_dir() or "__pycache__" in r.parts or f.suffix not in (".py", ".json", ".md") or f.name.startswith("_"):
            continue
        kopya(f, WS / "varyantlar" / "h24" / r)
    havuz_sha = {}
    for v in VERILER:
        for f in ("val.parquet", "test.parquet", "splits.json"):
            kopya(DW / "data" / v / f, WS / "data" / v / f)
        df, havuz_sha[v] = demo_havuzu(v, man)
        df.to_parquet(WS / "data" / v / "demo_havuz.parquet", index=False)
    for q in KUYRUKLAR:
        kopya(DW / "kuyruk" / f"{q}.beklenti.json", WS / "kuyruk" / f"{q}.beklenti.json")
    for f in ("kosum.py", "beklenti_kontrol.py"):
        kopya(SK / f, WS / "sk" / f)
    kopya(K / "kaggle_kos.py", WS / "kaggle_kos.py")
    tp = K / "tamamlanan.json"
    tam = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {"isler": []}
    (WS / "tamamlanan.json").write_text(json.dumps(tam, ensure_ascii=False, indent=2), encoding="utf-8")
    onceki = 0
    for d in sorted((DW / "runs").glob("*_icl_*")):
        c = d / "config.json"
        if not (c.exists() and (d / ".done").exists() and (d / "metrics.json").exists()):
            continue
        cfg = json.loads(c.read_text(encoding="utf-8"))
        ad = cfg.get("kaggle_is_adi")
        if ad and ad in tam["isler"] and str(cfg.get("kuyruk", "")).startswith("v3-icl-"):
            for f in ("config.json", ".done", "metrics.json"):
                kopya(d / f, WS / "h24_onceki" / ad / f)
            onceki += 1
    IL = is_listeleri(a.kucuk_dbpedia, hf)
    o2_plan, o2_sure, o2_kerneller = None, None, []
    if a.oturum2:
        o2_kerneller = [x.strip() for x in a.oturum2_kerneller.split(",") if x.strip()]
        if len(o2_kerneller) != 2 or set(o2_kerneller) & {"b3duman", "b3a"}:
            print("DUR: --oturum2-kerneller iki yeni ad olmalı (b3duman/b3a hariç)"); return 2
        kucuk_onceki = {("--kucuk" in k) for k in (json.loads((d / "config.json").read_text(encoding="utf-8"))["komut"]
                                                   for d in (WS / "h24_onceki").glob("icl_*_dbpedia14_s*"))
                        if any(str(c).endswith("icl_kos.py") for c in k)}
        if kucuk_onceki != {bool(a.kucuk_dbpedia)}:
            print(f"DUR: dbpedia14 önceki koşumlar --kucuk={kucuk_onceki} ↔ bu paket --kucuk-dbpedia={a.kucuk_dbpedia}"); return 2
        T = {0: IL["b3a_g0"], 1: IL["b3a_g1"]}
        o2, o2_plan, o2_sure = oturum2_listeleri(T, set(tam["isler"]), WS / "h24_onceki", o2_kerneller)
        IL.update(o2)
    (WS / "isler").mkdir()
    for ad, L in IL.items():
        with open(WS / "isler" / f"{ad}.jsonl", "w", encoding="utf-8") as fh:
            for j in L:
                fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    pm = {"paket_turu": "h24", "olusturma": datetime.now().isoformat(timespec="seconds"), "dataset": DATASET,
          "kart": "hipotezler/H24.md", "kart_sha256": sha(DW / "hipotezler" / "H24.md"),
          "sablon_sha256": sablon.sablon_sha256(), "model": [sablon.MODEL_REPO, sablon.MODEL_REV],
          "motor_secimi": secim["aday"] if secim else None, "kucuk_dbpedia": bool(a.kucuk_dbpedia),
          "eval_idx_sha256": {v: {k: bek["veri"][v][k] for k in ("val_idx_sha256", "test_idx_sha256")} for v in VERILER},
          "pool_parquet_sha256": havuz_sha, "onceki_kosum": onceki, "tamamlanan": len(tam["isler"]),
          "isler": {ad: len(L) for ad, L in IL.items()},
          **({"oturum2": {"kerneller": o2_kerneller, "sure_olcum_dk": o2_sure, "plan": o2_plan}} if a.oturum2 else {}),
          "dosyalar": {str(f.relative_to(WS)).replace("\\", "/"): sha(f) for f in sorted(WS.rglob("*")) if f.is_file()}}
    (WS / "paket_manifest.json").write_text(json.dumps(pm, ensure_ascii=False, indent=2), encoding="utf-8")
    (paket / "dataset-metadata.json").write_text(json.dumps(
        {"title": "fsv3-icl-paket", "id": DATASET, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    sab = (K / "h24_kernel_sablon.py").read_text(encoding="utf-8")
    for ad, mod in (("b3duman", "duman"), ("b3a", "tam")) + tuple((k, "tam") for k in o2_kerneller):
        kd = kernels / ad
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "kernel.py").write_text(sab.replace('"__KERNEL__"', json.dumps(ad)).replace('"__MOD__"', json.dumps(mod)), encoding="utf-8")
        (kd / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{KULLANICI}/fsv2-{ad}", "title": f"fsv2-{ad}", "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": [], "model_sources": [],
            "machine_shape": "NvidiaTeslaT4"}, indent=2), encoding="utf-8")
    boyut = sum(f.stat().st_size for f in WS.rglob("*") if f.is_file()) / 2**20
    print(f"paket: {WS} ({len(pm['dosyalar'])} dosya, {boyut:.1f} MB) · motor seçimi: {secim['aday']['ad'] if secim else 'YOK (yalnız b3duman push edilebilir)'}"
          f" · önceki ICL koşumu {onceki} · küçük dbpedia {bool(a.kucuk_dbpedia)}")
    for ad, L in IL.items():
        print(f"  iş listesi {ad}: {len(L)} iş", {q: sum(1 for j in L if j['kuyruk'] == q) for q in sorted({j['kuyruk'] for j in L})})
    return 0


if __name__ == "__main__":
    sys.exit(main())
