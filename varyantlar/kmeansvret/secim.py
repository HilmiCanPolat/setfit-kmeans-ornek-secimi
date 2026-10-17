# -*- coding: utf-8 -*-
"""H12 `kmeansvret` — kmeans + vekil-ret filtresi (hipotezler/H12.md).

Ebeveyn `kmeans` (H03b) seçimi `kmeans/secim.py::_kmeans_sec(uye="merkez", don_ara=True)` ile AYNEN alınır
(alt örneklem, KMeans, küme etiketleri, S = üye×merkez kosinüsü). Kümenin vekil skoru H02 tanımıyla hesaplanır
(`vekil_skor`: dondurulmuş MPNet gömmesi (L2), LogisticRegression(max_iter=1000, C=1.0), doğruluk R \\ S üzerinde,
R = gomme.ref_idx: REF_N=2000, REF_SEED=1234 — vekil8/secim.py::_vekil_sec ile aynı tanım; eşdeğerlik
denetim_tur4.py'de vekil8 s0–9 aday skorlarının yeniden hesabıyla sınanır).

Eşik τ_v (veri başına, SABİT): vekil8_<v> s0–9 koşumlarının secim.json["tani"]["skorlar"] birleşimi (80 rastgele aday
skoru, yalnız havuz) üzerinde np.quantile(·, 0.125). `esik_hesapla()` bir kez yazar → esik.json; seçim yalnız okur.

Algoritma (deterministik, RNG yok): s0 = skor(S). s0 ≥ τ_v → S. Değilse her konum p (sınıf c, küme j) için
r_p = km.labels_ == j olan, S'de olmayan, S[:, j] azalan (kararlı) sıradaki ilk alt örneklem üyesi;
d_p = skor(S − x_p + r_p) − s0; p* = argmax d_p (eşitlikte küçük p); d_{p*} > 0 → takas, s0 güncellenir.
s0 ≥ τ_v, pozitif d kalmaması ya da takas sayısı = C olana dek; bir konum en çok bir kez takas edilir.
Yalnız `havuz` (+ vekil8 koşumlarının havuz-skorları); val/test ve sonuclar/analiz_cache OKUNMAZ.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_K / "_ortak"))
import gomme  # noqa: E402

ESIK = Path(__file__).resolve().parent / "esik.json"
Q = 0.125
VERILER = ("sst2", "cr", "trec", "agnews")


def _yukle(ad, dosya):
    sp = importlib.util.spec_from_file_location(ad, _K / dosya / "secim.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


_km = _yukle("varyant_secim_kmeans_ortak_kvr", "kmeans")


def vekil_skor(veri, havuz, A):
    """H02 vekil skoru: LR(max_iter=1000) A'nın gömmeleriyle; doğruluk R \\ A (vekil8/secim.py ile aynı tanım)."""
    from sklearn.linear_model import LogisticRegression
    z = gomme.yukle(veri)
    r = z["ref_idx"]
    RE = z["emb"][[z["konum"][int(i)] for i in r]]
    ry = havuz.label.values[r]
    E, _ = gomme.gom(veri, havuz, A)
    y = havuz.label.values[A]
    maske = ~np.isin(r, A)
    lr = LogisticRegression(max_iter=1000).fit(E, y)
    return float(np.mean(lr.predict(RE[maske]) == ry[maske]))


def esik_hesapla(yaz=True):
    """τ_v = alt 1/8 kuantil, vekil8_<v> s0–9 (aşama 3, rc=0, hizli=0) aday skorlarından. → dict"""
    ws = gomme.WS
    out = {"_aciklama": "H12 τ_v: np.quantile(vekil8_<v> s0–9 secim.json tani.skorlar (80 rastgele aday), 0.125). "
                        "Bir kez yazılır, sonra DEĞİŞMEZ (kart (0c)). Val okunmadı.",
           "q": Q, "esik": {}}
    for v in VERILER:
        skor, kaynak = [], []
        for d in sorted((ws / "runs").glob(f"*_vekil8_{v}_s*")):
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            dn = d / ".done"
            if cfg.get("varyant") != f"vekil8_{v}" or not dn.exists() or int(cfg.get("asama", 3)) != 3:
                continue
            if json.loads(dn.read_text(encoding="utf-8")).get("rc") != 0 or not (0 <= int(cfg["seed"]) <= 9):
                continue
            sj = json.loads((d / "secim.json").read_text(encoding="utf-8"))
            skor += [float(x) for x in sj["tani"]["skorlar"]]
            kaynak.append(d.name)
        if len(kaynak) != 10 or len(skor) != 80:
            raise RuntimeError(f"{v}: vekil8 s0–9 eksik ({len(kaynak)} koşum, {len(skor)} skor)")
        out["esik"][v] = {"tau": float(np.quantile(skor, Q)), "n_skor": len(skor), "skor_min": min(skor),
                          "skor_medyan": float(np.median(skor)), "skor_maks": max(skor), "kaynak_kosumlar": kaynak}
    if yaz:
        if ESIK.exists():
            raise RuntimeError("esik.json zaten var — τ_v sabittir, yeniden yazılmaz")
        ESIK.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def tau_al(veri):
    return float(json.loads(ESIK.read_text(encoding="utf-8"))["esik"][veri]["tau"])


def sec_kmeansvret(havuz, n, seed):
    t0 = time.time()
    sel0, tani_km, ara = _km._kmeans_sec(havuz, n, seed, uye="merkez", don_ara=True)
    veri = _km._veri_adi(havuz)
    tau = tau_al(veri)
    siniflar = sorted(ara)
    C = len(siniflar)
    sel = list(sel0)
    s0 = vekil_skor(veri, havuz, sel)
    skor_once = s0
    # konum → (sınıf, küme j, alt, labels, S, alt_konum)
    kon = {}
    for c in siniflar:
        A = ara[c]
        alt_konum = {int(x): k for k, x in enumerate(A["alt"])}
        for j, p in enumerate(A["konum"]):
            kon[p] = (c, j, A, alt_konum)
    takaslar, turlar, takasli = [], [], set()
    while s0 < tau and len(takaslar) < C:
        secili = set(sel)
        adaylar = []
        for p in sorted(kon):
            if p in takasli:
                continue
            c, j, A, alt_konum = kon[p]
            alt, lab, S = A["alt"], A["labels"], A["S"]
            uyeler = np.flatnonzero(lab == j)
            uyeler = uyeler[np.argsort(-S[uyeler, j], kind="stable")]
            r = next((int(t) for t in uyeler if int(alt[t]) not in secili), None)
            if r is None:
                continue
            yeni = list(sel)
            yeni[p] = int(alt[r])
            sc = vekil_skor(veri, havuz, yeni)
            adaylar.append((p, r, sc - s0, sc))
        turlar.append(len(adaylar))
        if not adaylar:
            break
        p, r, d, sc = max(adaylar, key=lambda x: (x[2], -x[0]))  # argmax d, eşitlikte küçük p
        if not d > 0:
            break
        c, j, A, alt_konum = kon[p]
        te = alt_konum[sel[p]]
        takaslar.append({"konum": int(p), "sinif": int(c), "kume": int(j), "eski_idx": int(sel[p]),
                         "yeni_idx": int(A["alt"][r]), "d": round(float(d), 6),
                         "eski_kume": int(A["labels"][te]), "yeni_kume": int(A["labels"][r]),
                         "eski_merkez_cos": round(float(A["S"][te, j]), 5), "yeni_merkez_cos": round(float(A["S"][r, j]), 5)})
        sel[p] = int(A["alt"][r])
        takasli.add(p)
        s0 = sc
    gomme._model_birak()
    tani = {"strateji": "kmeansvret", "q": Q, "tau": round(tau, 6), "skor_once": round(skor_once, 6),
            "skor_sonra": round(s0, 6), "tetiklendi": bool(skor_once < tau), "n_takas": len(takaslar),
            "takas_tavani_C": C, "takaslar": takaslar, "tur_aday_sayisi": turlar,
            "ebeveyn_havuz_idx": [int(i) for i in sel0],
            "kume_boylari": {k: v["kume_boylari"] for k, v in tani_km["sinif"].items()},
            "aday_evreni": tani_km["aday_evreni"], "secim_sure_sn": round(time.time() - t0, 3)}
    sec_kmeansvret.TANI = tani
    return sel


if __name__ == "__main__":
    # python secim.py esik  → esik.json'u bir kez yazar (CPU, val'siz)
    if sys.argv[1:] == ["esik"]:
        print(json.dumps(esik_hesapla(), ensure_ascii=False, indent=2))
