# -*- coding: utf-8 -*-
"""H18 `kcenter` — dış baseline 2: sınıf içi k-center greedy / Core-set (hipotezler/H18.md; hakem tur 1 §M7).

Kod yolu: `varyantlar/kmeans/secim.py::_kmeans_sec(uye="kcenter")`. kmeans ile AYNI %50 seed'li alt örneklem
(aynı rng tüketimi) ve AYNI dondurulmuş MPNet gömmesi; KMeans çağrılmaz. İlk nokta = alt örneklemin L2-normalize
ortalamasına kosinüsçe en yakın üye; sonraki n − 1 nokta = seçilmişlere min L2 uzaklığı en büyük üye
(Gonzalez 1985; Sener & Savarese 2018 Alg. 1). Ebeveyn K0 (rastgele_taze; tipiklik yok, kapsama uç noktası).
Kod kopyalanmaz. Yalnız `havuz`; val/test ve analiz_cache okunmaz.
"""
import importlib.util
from pathlib import Path

_sp = importlib.util.spec_from_file_location("varyant_secim_kmeans_ortak_kc",
                                             Path(__file__).resolve().parents[1] / "kmeans" / "secim.py")
_km = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_km)


def sec_kcenter(havuz, n, seed):
    sec, tani = _km._kmeans_sec(havuz, n, seed, uye="kcenter")
    sec_kcenter.TANI = tani
    return sec
