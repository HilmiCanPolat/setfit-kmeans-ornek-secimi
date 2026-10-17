# -*- coding: utf-8 -*-
"""H10 `tipik8` — k-means ablasyonu (b'): kümelemesiz saf tipiklik (hipotezler/H10.md).

Ebeveyn `kmeans` (H03b) ile AYNI kod yolu: `varyantlar/kmeans/secim.py::_kmeans_sec(uye="tipik")`.
Seed'li %50 alt örneklem (rng = default_rng(s), m_c = min(1000, ceil(0.5·|P_c|)), aynı tüketim sırası)
ebeveynle birebir aynıdır; değişen tek şey: KMeans yok → alt örneklemin L2-normalize sınıf ortalamasına
kosinüsçe en yakın 8 üye (kararlı sıralama). Kod kopyalanmaz. Yalnız `havuz`; val/test ve analiz_cache okunmaz.
"""
import importlib.util
from pathlib import Path

_sp = importlib.util.spec_from_file_location("varyant_secim_kmeans_ortak_t8",
                                             Path(__file__).resolve().parents[1] / "kmeans" / "secim.py")
_km = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_km)


def sec_tipik8(havuz, n, seed):
    sec, tani = _km._kmeans_sec(havuz, n, seed, uye="tipik")
    sec_tipik8.TANI = tani
    return sec
