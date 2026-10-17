# -*- coding: utf-8 -*-
"""H04 `kmeansrast` — k-means ablasyonu: küme-içi seed'li rastgele üye (hipotezler/H04.md).

Ebeveyn `kmeans` (H03/H03b) ile AYNI kod yolu: `varyantlar/kmeans/secim.py::_kmeans_sec(uye="rastgele")`.
Alt örneklem (rng = default_rng(s), aynı tüketim sırası), KMeans(k=n, k-means++, n_init=1, random_state=s)
ve küme etiketleri ebeveynle birebir aynıdır; değişen tek şey küme j'den alınan üye: merkeze-en-yakın →
rng_uye = default_rng(20_000 + s + 1000·c) ile küme üyeleri arasından tekdüze rastgele.
Kod kopyalanmaz. Yalnız `havuz` kullanılır; val/test ve sonuclar/analiz_cache okunmaz.
"""
import importlib.util
from pathlib import Path

_sp = importlib.util.spec_from_file_location("varyant_secim_kmeans_ortak",
                                             Path(__file__).resolve().parents[1] / "kmeans" / "secim.py")
_km = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_km)


def sec_kmeansrast(havuz, n, seed):
    sec, tani = _km._kmeans_sec(havuz, n, seed, uye="rastgele")
    sec_kmeansrast.TANI = tani
    return sec
