# -*- coding: utf-8 -*-
"""H02 `vekil8` — vekil-güdümlü en iyi-K rastgele küme (hipotezler/H02.md).

Seed s için K=8 aday: A_k = create_samples(havuz[[text,label]], n, 1000 + 100·s + k), k=0..7
(ebeveynin 0–9'u, K0'ın 10–19'u ve diğer s'lerin adaylarıyla çakışmaz). Her aday için dondurulmuş
gövde gömmeleri (paraphrase-mpnet-base-v2 @6cc9279, L2-normalize) üzerinde
LogisticRegression(max_iter=1000) (C=1.0) eğitilir; skor_k = R \\ A_k doğruluğu (R: havuzun 2000'lik sabit
alt örneklemi; analiz_hata_kirilim.py satır 104–107 tanımı). Seçim argmax_k (eşitlikte küçük k).
AG News: adaylar tam havuzdan; önbellek dışı örnekler anında gömülür.
Yalnız `havuz` kullanılır; val/test ve sonuclar/analiz_cache okunmaz.

H06 `vekil8min` (tur 2): aynı adaylar ve skorlar, seçim argmin_k (eşitlikte küçük k) — `_vekil_sec(yon="min")`.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import gomme  # noqa: E402

K = 8


def _cs(havuz, n, s):
    from setfit.data import create_samples
    return [int(i) for i in create_samples(havuz[["text", "label"]], n, s).index]


def _veri_adi(havuz):
    import pandas as pd
    for v in ("sst2", "cr", "trec", "agnews"):
        if len(pd.read_parquet(gomme.WS / "data" / v / "pool.parquet", columns=["label"])) == len(havuz):
            return v
    raise RuntimeError("havuz hangi veri setine ait çözülemedi")


def _vekil_sec(havuz, n, seed, yon="max"):
    """Ortak kod yolu (H06 uygulama notu). yon="max": H02 `vekil8` (bit-bit tur 1 davranışı);
    yon="min": H06 `vekil8min` — aynı 8 aday, aynı skorlar, argmin (eşitlikte küçük k). → (secim, tani)"""
    from sklearn.linear_model import LogisticRegression
    if yon not in ("max", "min"):
        raise ValueError(yon)
    t0 = time.time()
    veri = _veri_adi(havuz)
    z = gomme.yukle(veri)
    r = z["ref_idx"]
    RE = z["emb"][[z["konum"][int(i)] for i in r]]
    ry = havuz.label.values[r]
    ebeveyn = set(_cs(havuz, n, seed))
    adaylar, skorlar, kesisim, anlik = [], [], [], 0
    for k in range(K):
        A = _cs(havuz, n, 1000 + 100 * seed + k)
        E, na = gomme.gom(veri, havuz, A)
        anlik += na
        y = havuz.label.values[A]
        maske = ~np.isin(r, A)
        lr = LogisticRegression(max_iter=1000).fit(E, y)
        skorlar.append(float(np.mean(lr.predict(RE[maske]) == ry[maske])))
        adaylar.append(A)
        kesisim.append(len(ebeveyn & set(A)))
    gomme._model_birak()
    ks = int(np.argmax(skorlar)) if yon == "max" else int(np.argmin(skorlar))  # eşitlikte ilk (küçük k)
    tani = {"strateji": "vekil8" if yon == "max" else "vekil8min", "K": K,
                       "aday_seedleri": [1000 + 100 * seed + k for k in range(K)],
                       "skorlar": [round(x, 6) for x in skorlar], "secilen_k": ks,
                       "secilen_skor": skorlar[ks], "skor_ort": float(np.mean(skorlar)),
                       "skor_min": float(np.min(skorlar)), "skor_maks": float(np.max(skorlar)),
                       "ebeveyn_kesisim": kesisim, "anlik_gomulen": int(anlik),
                       "secim_sure_sn": round(time.time() - t0, 3)}
    return adaylar[ks], tani


def sec_vekil8(havuz, n, seed):
    sec, tani = _vekil_sec(havuz, n, seed, yon="max")
    sec_vekil8.TANI = tani
    return sec


def sec_vekil8min(havuz, n, seed):
    sec, tani = _vekil_sec(havuz, n, seed, yon="min")
    sec_vekil8min.TANI = tani
    return sec
