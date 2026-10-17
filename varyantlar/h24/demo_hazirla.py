# -*- coding: utf-8 -*-
"""H24 demo kümeleri: SetFit koşumlarının secim.json dosyaları → varyantlar/h24/demolar/<kol>_<veri>_s<k>.json.

Kart H24 "Değişen tek şey": seçim YENİDEN ÜRETİLMEZ; SetFit koşumundaki secim.json BAYT-BAYT kopyalanır
(sha256 manifestte). SetFit koşumu henüz yoksa (kcenter 3 veri, typiclust ttc4900; yerel GPU kuyruğunda)
seçim yerel CPU'da AYNI kodla üretilir: scripts/rakip_kos.py::SECIMLER[<secim>](havuz, 8, s) — rakip_kos.main()'in
seçim satırlarıyla birebir (havuz = pool.parquet.reset_index(drop=True), attrs['veri']; secim_seed = seed) ve aynı
secim.json alan düzeniyle. CUDA kullanılmaz (CUDA_VISIBLE_DEVICES=""), iş parçacığı ≤ 2.
SetFit koşumu sonradan gelince `--guncelle`: havuz_idx karşılaştırılır (demo_capraz.py ile aynı fonksiyon);
eşitse dosya SetFit kopyasıyla değiştirilir (kaynak=setfit), farklıysa yine SetFit kopyası kanonik alınır ve
UYUŞMAZLIK manifeste + çıkış kodu 2 (şef kararı).

SetFit koşumu = DW/runs/*/ : config.varyant == "<kol>_<veri>" (kol baseline = rastgele), config.seed == s,
config.asama == 3 (yoksa 3), komutta --hizli yok, .done rc == 0, secim.json var. Birden çok aday → HATA.

Kullanım (DW kökünden, deney Python'u):
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python varyantlar/h24/demo_hazirla.py [--uret] [--guncelle] [--kuru]
    (bayraksız: yalnız SetFit kopyaları + durum raporu; --uret: eksikleri yerel CPU'da üret)
Çıkış: 0 tamam · 1 eksik kaldı · 2 çapraz denetim UYUŞMAZ / çoklu aday
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
H = Path(__file__).resolve().parent
DW = H.parents[1]
DEMO = H / "demolar"
MANIFEST = DEMO / "manifest.json"
KOLLAR = {"baseline": "rastgele", "kmeans": "kmeans", "typiclust": "typiclust", "kcenter": "kcenter"}
VERILER = ("emotion", "ttc4900", "dbpedia14")
SEEDLER = tuple(range(10))
N_SHOT = 8


def sha_dosya(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_liste(x):
    """havuz_idx kimlik özeti: json.dumps(list[int]) (boşluksuz) sha256 — (0c) karşılaştırmasının anahtarı."""
    return hashlib.sha256(json.dumps([int(i) for i in x], separators=(",", ":")).encode()).hexdigest()


def anahtar(kol, v, s):
    return f"{kol}_{v}_s{s}"


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def setfit_kosumlari(kol, v, s):
    """Uygun SetFit koşumları (run_dir listesi)."""
    out = []
    for d in sorted((DW / "runs").glob(f"*_{kol}_{v}_s{s}")):
        c, dn, sj = d / "config.json", d / ".done", d / "secim.json"
        if not (c.exists() and dn.exists() and sj.exists()):
            continue
        try:
            cfg, done = _j(c), _j(dn)
        except Exception:  # noqa: BLE001
            continue
        if cfg.get("varyant") != f"{kol}_{v}" or str(cfg.get("seed")) != str(s):
            continue
        if int(cfg.get("asama", 3)) != 3 or "--hizli" in (cfg.get("komut") or []) or done.get("rc") != 0:
            continue
        out.append(d)
    return out


def secim_ozet(p):
    j = _j(p)
    return {"secim": j.get("secim"), "veri": j.get("veri"), "seed": j.get("seed"), "n_shot": j.get("n_shot"),
            "havuz_idx": [int(i) for i in j["havuz_idx"]], "etiketler": [int(i) for i in j["etiketler"]]}


def capraz(yerel_json, setfit_json):
    """Yerel üretilen seçim ↔ SetFit secim.json: havuz_idx (sıra dahil), etiketler, secim/veri/seed/n_shot."""
    a, b = secim_ozet(yerel_json), secim_ozet(setfit_json)
    farkli = [k for k in a if a[k] != b[k]]
    kesisim = len(set(a["havuz_idx"]) & set(b["havuz_idx"]))
    return {"eslesme": not farkli, "farkli_alanlar": farkli, "kesisim": kesisim, "n": len(a["havuz_idx"]),
            "yerel_havuz_idx_sha256": sha_liste(a["havuz_idx"]), "setfit_havuz_idx_sha256": sha_liste(b["havuz_idx"]),
            "dosya_sha_esit": sha_dosya(yerel_json) == sha_dosya(setfit_json)}


_RK = None


def rakip_kos():
    global _RK
    if _RK is None:
        sp = importlib.util.spec_from_file_location("rakip_kos_h24", DW / "scripts" / "rakip_kos.py")
        _RK = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(_RK)
    return _RK


_HAVUZ = {}


def havuz_oku(v):
    import pandas as pd
    if v not in _HAVUZ:
        _HAVUZ.clear()  # bellek: tek veri tutulur (dbpedia14 havuzu 559k satır)
        h = pd.read_parquet(DW / "data" / v / "pool.parquet").reset_index(drop=True)
        h.attrs["veri"] = v
        _HAVUZ[v] = h
    return _HAVUZ[v]


def yerel_uret(kol, v, s, hedef):
    """rakip_kos.main() satır 160–188 ile birebir (yalnız seçim + secim.json)."""
    rk = rakip_kos()
    secim = KOLLAR[kol]
    havuz = havuz_oku(v)
    C = len(sorted(int(x) for x in havuz["label"].unique()))
    t_sec = time.time()
    secilen = rk.SECIMLER[secim](havuz, N_SHOT, s)
    secim_sure = time.time() - t_sec
    tr = havuz.loc[secilen, ["text", "label"]]
    hf_idx = None
    try:
        spj = _j(DW / "data" / v / "splits.json")
        pti = spj.get("pool_train_idx")
        if pti and len(pti) == len(havuz):
            hf_idx = [int(pti[i]) for i in secilen]
    except Exception:  # noqa: BLE001
        pass
    rk.atomik_json(hedef, {
        "secim": secim, "veri": v, "seed": s, "secim_seed": s, "n_shot": N_SHOT, "sinif_sayisi": C,
        "havuz_idx": secilen, "hf_train_idx": hf_idx,
        "etiketler": [int(x) for x in tr["label"]],
        "sinif_basina": {str(k): int(x) for k, x in tr["label"].value_counts().sort_index().items()},
        "not": "havuz_idx = data/<veri>/pool.parquet satır sırası; hf_train_idx = HF train satırı (splits.json pool_train_idx)",
        "secim_sure_sn": round(secim_sure, 3), "tani": getattr(rk.SECIMLER[secim], "TANI", None)})
    return secim_sure


def uretim_ortami():
    import numpy
    import pandas
    import sklearn
    return {"makine": platform.node(), "python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "sklearn": sklearn.__version__, "cpu": platform.processor(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "rakip_kos_sha256": sha_dosya(DW / "scripts" / "rakip_kos.py"),
            "secim_kodu_sha256": {k: sha_dosya(DW / "varyantlar" / k / "secim.py") for k in ("kmeans", "typiclust", "kcenter")},
            "gomme_onbellek_sha256": {v: sha_dosya(DW / "varyantlar" / "_ortak" / "cache" / f"gomme_havuz_{v}.npz") for v in VERILER}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uret", action="store_true", help="SetFit koşumu olmayanları yerel CPU'da üret")
    p.add_argument("--guncelle", action="store_true", help="yerel üretilenleri, SetFit koşumu geldiyse SetFit kopyasıyla değiştir")
    p.add_argument("--kuru", action="store_true", help="hiçbir dosya yazma; yalnız rapor")
    p.add_argument("--regresyon", default="", help="virgüllü anahtarlar: SetFit'i OLAN seçimleri yerelde yeniden üretip karşılaştır "
                                                  "(örn. typiclust_emotion_s0,kmeans_dbpedia14_s0) → demolar/_regresyon.json")
    a = p.parse_args()
    DEMO.mkdir(parents=True, exist_ok=True)
    man = _j(MANIFEST) if MANIFEST.exists() else {"aciklama": __doc__.split("\n")[0], "girdiler": {}}
    G = man.setdefault("girdiler", {})
    rc = 0
    sayac = {"setfit": 0, "yerel-cpu": 0, "eksik": 0}
    ortam = None

    if a.regresyon:
        ortam = uretim_ortami()
        reg = {"zaman": datetime.now().isoformat(timespec="seconds"), "ortam": ortam, "sonuc": {}}
        tmp = DEMO / "_regresyon_tmp"
        tmp.mkdir(exist_ok=True)
        for k in a.regresyon.split(","):
            s = int(k.rsplit("_s", 1)[1])
            kol = k.split("_")[0]
            v = k[len(kol) + 1:k.rindex("_s")]
            ad = setfit_kosumlari(kol, v, s)
            if len(ad) != 1:
                reg["sonuc"][k] = {"hata": f"{len(ad)} SetFit adayı"}; continue
            t = tmp / f"{k}.json"
            sure = yerel_uret(kol, v, s, t)
            reg["sonuc"][k] = {**capraz(t, ad[0] / "secim.json"), "setfit_run": ad[0].name, "yerel_sure_sn": round(sure, 2)}
            print(f"[regresyon] {k}: eşleşme={reg['sonuc'][k]['eslesme']} ∩={reg['sonuc'][k]['kesisim']}/{reg['sonuc'][k]['n']} ({ad[0].name})")
        shutil.rmtree(tmp, ignore_errors=True)
        (DEMO / "_regresyon.json").write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        if not all(x.get("eslesme") for x in reg["sonuc"].values()):
            rc = 2

    for v in VERILER:
        for kol in KOLLAR:
            for s in SEEDLER:
                k = anahtar(kol, v, s)
                hedef = DEMO / f"{k}.json"
                e = G.get(k)
                ad = setfit_kosumlari(kol, v, s)
                if len(ad) > 1:
                    print(f"[HATA] {k}: {len(ad)} SetFit adayı: {[d.name for d in ad]}"); rc = 2; continue
                if ad:
                    src = ad[0] / "secim.json"
                    src_sha = sha_dosya(src)
                    if e and e.get("kaynak") == "setfit":
                        if e["kaynak_run_id"] != ad[0].name or e["sha256"] != src_sha or sha_dosya(hedef) != src_sha:
                            print(f"[HATA] {k}: setfit kopyası tutarsız (manifest {e['kaynak_run_id']} / {ad[0].name})"); rc = 2
                        sayac["setfit"] += 1
                        continue
                    if e and e.get("kaynak") == "yerel-cpu":
                        c = capraz(hedef, src)
                        e["capraz"] = {**c, "setfit_run": ad[0].name, "zaman": datetime.now().isoformat(timespec="seconds")}
                        if not c["eslesme"]:
                            print(f"[UYUŞMAZ] {k}: yerel ↔ SetFit {ad[0].name}: {c['farkli_alanlar']} ∩={c['kesisim']}/{c['n']}"); rc = 2
                        if not a.guncelle:
                            sayac["yerel-cpu"] += 1
                            continue
                    if a.kuru:
                        sayac["setfit"] += 1; continue
                    onceki = e
                    shutil.copy2(src, hedef)
                    assert sha_dosya(hedef) == src_sha
                    so = secim_ozet(hedef)
                    G[k] = {"dosya": hedef.name, "sha256": src_sha, "havuz_idx_sha256": sha_liste(so["havuz_idx"]),
                            "kaynak": "setfit", "kaynak_run_id": ad[0].name, "kaynak_sha256": src_sha,
                            "kopyalama": datetime.now().isoformat(timespec="seconds")}
                    if onceki and onceki.get("kaynak") == "yerel-cpu":
                        G[k]["onceki_yerel"] = {kk: onceki.get(kk) for kk in ("sha256", "havuz_idx_sha256", "uretim_zaman", "capraz")}
                    sayac["setfit"] += 1
                    continue
                # SetFit koşumu yok
                if e and e.get("kaynak") == "yerel-cpu" and hedef.exists() and sha_dosya(hedef) == e["sha256"]:
                    sayac["yerel-cpu"] += 1; continue
                if not a.uret or a.kuru:
                    sayac["eksik"] += 1; continue
                ortam = ortam or uretim_ortami()
                sure = yerel_uret(kol, v, s, hedef)
                so = secim_ozet(hedef)
                G[k] = {"dosya": hedef.name, "sha256": sha_dosya(hedef), "havuz_idx_sha256": sha_liste(so["havuz_idx"]),
                        "kaynak": "yerel-cpu", "kaynak_run_id": None, "kaynak_sha256": None,
                        "uretim_zaman": datetime.now().isoformat(timespec="seconds"), "uretim_sure_sn": round(sure, 2),
                        "uretim_ortami": ortam,
                        "not": "SetFit koşumu gelince demo_capraz.py / demo_hazirla.py --guncelle ile havuz_idx teyidi"}
                print(f"[yerel] {k}: {len(so['havuz_idx'])} örnek, {sure:.1f}s")
                sayac["yerel-cpu"] += 1
                if not a.kuru:
                    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")  # ara kayıt
    man["guncelleme"] = datetime.now().isoformat(timespec="seconds")
    man["ozet"] = sayac
    if not a.kuru:
        MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[demo_hazirla] setfit {sayac['setfit']} · yerel-cpu {sayac['yerel-cpu']} · eksik {sayac['eksik']} (toplam {len(VERILER) * len(KOLLAR) * len(SEEDLER)})")
    if rc == 0 and sayac["eksik"]:
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
