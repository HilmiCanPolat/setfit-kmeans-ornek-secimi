# -*- coding: utf-8 -*-
"""H11 `kmeanstam` — alt örneklemsiz k-means (hipotezler/H11.md).

Ebeveyn `kmeans` (H03b) ile tek fark: sınıf başına kümelenen küme = sınıfın aday evreninin TAMAMI
(m_c = |P_c|; SST-2/CR/TREC tam havuz, AG News sabit 20k önbellek alt örneklemi). KMeans (k = n, k-means++,
n_init = 1, max_iter = 300, random_state = s), merkeze en yakın tekrarsız üye seçimi ve gömme aynıdır.
Kod kopyalanmaz: `kmeans/secim.py::_kmeans_sec(uye="merkez", tam=True)`.
Yalnız `havuz`; val/test ve analiz_cache okunmaz."""
import importlib.util
from pathlib import Path

_K = Path(__file__).resolve().parents[1]
_sp = importlib.util.spec_from_file_location("varyant_secim_kmeans_ortak_ktam", _K / "kmeans" / "secim.py")
_km = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_km)


def sec_kmeanstam(havuz, n, seed):
    sec, tani = _km._kmeans_sec(havuz, n, seed, uye="merkez", tam=True)
    sec_kmeanstam.TANI = tani
    return sec
