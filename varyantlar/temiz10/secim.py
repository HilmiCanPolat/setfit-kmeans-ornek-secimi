# -*- coding: utf-8 -*-
"""H01 `temiz10` — sınıf içi alt %10 marj eleme + seed'li yeniden çekim (hipotezler/H01.md).

Ebeveyn kümesi sel = create_samples(havuz, n, s) (= baseline `rastgele`). Gömme-uzayı marjı
marj(x) = cos(x, μ_y) − max_{c≠y} cos(x, μ_c) (μ_c: R'deki c-örneklerinin L2-normalize ortalaması)
kendi sınıfının eşiği τ_y'nin (R içindeki c-marjlarının 10. yüzdeliği) ALTINDA kalan örnekler
"işaretli"dir; her biri rng = default_rng(10_000 + s) ile aynı sınıfın aday permütasyonunda ilk
"seçilmemiş ve işaretsiz" örnekle AYNI LİSTE KONUMUNDA değiştirilir (değişmeyen küme → eğitim birebir aynı).
Aday evreni: SST-2/CR/TREC tam havuz; AG News sabit 20k önbellek alt örneklemi.

`temizrast10` (koşullu onay kolu, kart ablasyon (a)): aynı seed'de sınıf başına işaretli SAYISI kadar
konum, o sınıfın işaretsiz konumları arasından aynı rng ile rastgele seçilir ve aynı kuralla yedeklenir.

Yalnız `havuz` (pool.parquet) kullanılır; val/test ve sonuclar/analiz_cache okunmaz.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import gomme  # noqa: E402

Q = 10  # alt yüzdelik (%)


def _rastgele(havuz, n, s):
    from setfit.data import create_samples
    return [int(i) for i in create_samples(havuz[["text", "label"]], n, s).index]


def _marj(E, y, M, siniflar):
    S = E @ M.T  # (k, C)
    pos = np.array([siniflar.index(int(c)) for c in y])
    kendi = S[np.arange(len(y)), pos]
    S2 = S.copy()
    S2[np.arange(len(y)), pos] = -np.inf
    return kendi - S2.max(1)


def _hazirla(havuz, n, seed):
    veri = _veri_adi(havuz)
    z = gomme.yukle(veri)
    M, siniflar, RE, ry = gomme.sinif_merkezleri(veri, havuz)
    rmarj = _marj(RE, ry, M, siniflar)
    tau = {c: float(np.percentile(rmarj[ry == c], Q)) for c in siniflar}
    sel = _rastgele(havuz, n, seed)
    E_sel, n_anlik = gomme.gom(veri, havuz, sel)
    y_sel = havuz.label.values[sel]
    m_sel = _marj(E_sel, y_sel, M, siniflar)
    isaretli = [bool(m_sel[i] < tau[int(y_sel[i])]) for i in range(len(sel))]
    # aday evreni ve marjları (önbellekten)
    ana = z["ana_idx"]
    E_ana = z["emb"][[z["konum"][int(i)] for i in ana]]
    m_ana = _marj(E_ana, havuz.label.values[ana], M, siniflar)
    return dict(veri=veri, z=z, M=M, siniflar=siniflar, tau=tau, sel=sel, y_sel=y_sel, m_sel=m_sel,
                isaretli=isaretli, ana=ana, m_ana=m_ana, n_anlik=n_anlik)


def _veri_adi(havuz):
    # seçim imzası f(havuz, n, seed) veri adını taşımaz → havuz boyutundan çöz (pool.parquet satır sayısı benzersiz)
    import pandas as pd
    for v in ("sst2", "cr", "trec", "agnews"):
        if len(pd.read_parquet(gomme.WS / "data" / v / "pool.parquet", columns=["label"])) == len(havuz):
            return v
    raise RuntimeError("havuz hangi veri setine ait çözülemedi")


def _degistir(H, konumlar, rng_perm):
    """konumlar (liste konumu) → aynı sınıftan seçilmemiş ve işaretsiz ilk aday; sıra korunur."""
    sel = list(H["sel"])
    secili = set(sel)
    ana, m_ana = H["ana"], H["m_ana"]
    yh = None
    perm = {}
    for c in H["siniflar"]:  # sabit sıra: sıralı etiketler; her sınıf için bir permütasyon (rng tüketimi sabit)
        ac = ana[H["_y_ana"] == c]
        perm[c] = (ac[rng_perm.permutation(len(ac))], set(ac[m_ana[H["_y_ana"] == c] < H["tau"][c]].tolist()))
    imlec = {c: 0 for c in H["siniflar"]}
    degisim = []
    for p in konumlar:
        c = int(H["y_sel"][p])
        pc, isaretli_c = perm[c]
        while True:
            yeni = int(pc[imlec[c]])
            imlec[c] += 1
            if yeni not in secili and yeni not in isaretli_c:
                break
        secili.add(yeni)
        degisim.append({"konum": int(p), "sinif": c, "eski_idx": int(sel[p]), "yeni_idx": yeni,
                        "eski_marj": float(H["m_sel"][p]),
                        "yeni_marj": float(m_ana[H["_konum_ana"][yeni]])})
        sel[p] = yeni
    return sel, degisim


def _calistir(havuz, n, seed, kontrol):
    t0 = time.time()
    H = _hazirla(havuz, n, seed)
    H["_y_ana"] = havuz.label.values[H["ana"]]
    H["_konum_ana"] = {int(i): k for k, i in enumerate(H["ana"])}
    rng = np.random.default_rng(10_000 + seed)
    isaretli_konum = [i for i, f in enumerate(H["isaretli"]) if f]
    if not kontrol:
        konumlar = isaretli_konum
    else:
        konumlar = []
        for c in H["siniflar"]:
            k_c = sum(1 for i in isaretli_konum if int(H["y_sel"][i]) == c)
            temiz_c = [i for i, f in enumerate(H["isaretli"]) if not f and int(H["y_sel"][i]) == c]
            if k_c:
                konumlar += sorted(rng.choice(temiz_c, size=min(k_c, len(temiz_c)), replace=False).tolist())
    sel, degisim = _degistir(H, konumlar, rng)
    gomme._model_birak()
    tani = {"strateji": "temizrast10" if kontrol else "temiz10", "q_yuzdelik": Q,
            "tau": {str(c): round(t, 6) for c, t in H["tau"].items()},
            "ebeveyn_havuz_idx": [int(i) for i in H["sel"]],
            "ebeveyn_marj": [round(float(x), 6) for x in H["m_sel"]],
            "isaretli_konumlar": isaretli_konum, "n_isaretli": len(isaretli_konum),
            "degisen_konumlar": [d["konum"] for d in degisim], "n_degisen": len(degisim),
            "degisim": degisim, "rng_seed": 10_000 + seed, "aday_evreni": int(len(H["ana"])),
            "anlik_gomulen": int(H["n_anlik"]), "secim_sure_sn": round(time.time() - t0, 3)}
    return sel, tani


def sec_temiz10(havuz, n, seed):
    sel, tani = _calistir(havuz, n, seed, kontrol=False)
    sec_temiz10.TANI = tani
    return sel


def sec_temizrast10(havuz, n, seed):
    sel, tani = _calistir(havuz, n, seed, kontrol=True)
    sec_temizrast10.TANI = tani
    return sel
