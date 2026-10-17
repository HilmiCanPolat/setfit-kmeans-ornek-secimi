# -*- coding: utf-8 -*-
"""H17 `typiclust` — dış baseline 1: TypiClust sınıf içi uyarlaması (hipotezler/H17.md; hakem tur 1 §M7).

Ebeveyn `kmeans` (H03b) ile AYNI kod yolu: `varyantlar/kmeans/secim.py::_kmeans_sec(uye="typiclust")`.
Aynı %50 seed'li alt örneklem (aynı rng tüketimi), aynı dondurulmuş MPNet gömmesi, aynı KMeans (k = n, k-means++,
n_init = 1, max_iter = 300, random_state = s) → kümeler kmeans ile birebir. Değişen tek şey: her kümeden
"merkeze en yakın" yerine küme içi kNN tipikliği en yüksek üye — Typicality(x) = (1/K Σ_{K-NN} ‖x − x_i‖₂)⁻¹,
K = min(20, ⌊|küme|/2⌋), kendisi hariç (Hacohen ve ark. 2022 Denk. 4; resmî kod avihu111/TypiClust typiclust.py).
Kod kopyalanmaz. Yalnız `havuz`; val/test ve analiz_cache okunmaz.
"""
import importlib.util
from pathlib import Path

_sp = importlib.util.spec_from_file_location("varyant_secim_kmeans_ortak_tpc",
                                             Path(__file__).resolve().parents[1] / "kmeans" / "secim.py")
_km = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_km)


def sec_typiclust(havuz, n, seed):
    sec, tani = _km._kmeans_sec(havuz, n, seed, uye="typiclust")
    sec_typiclust.TANI = tani
    return sec
