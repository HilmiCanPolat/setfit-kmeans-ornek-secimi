# -*- coding: utf-8 -*-
"""H25 `havuztc` — sınıf-koşulsuz TypiClust (hipotezler/H25.md "Değişen tek şey", ikinci kol).

Kod yolu: `varyantlar/havuzkm/secim.py::_havuz_sec(uye="typiclust")`. Alt örneklem ve KMeans kümeleri `havuzkm` ile
AYNI (alt_hash, kume_hash eşit — kural 0b-iv); her kümeden kNN tipikliği en yüksek üye (H17/H20a tanımı birebir).
Ebeveyn `typiclust_<v>` (H20a). Kod kopyalanmaz.
"""
import importlib.util
from pathlib import Path

_sp = importlib.util.spec_from_file_location("varyant_secim_havuzkm_ortak_tc",
                                             Path(__file__).resolve().parents[1] / "havuzkm" / "secim.py")
_hk = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_hk)


def sec_havuztc(havuz, n, seed):
    h = _hk._etiketsiz(havuz)
    sec, tani = _hk._havuz_sec(h, n, _hk.sinif_sayisi_manifest(_hk.gomme.veri_adi(h)), seed, uye="typiclust")
    sec_havuztc.TANI = tani
    return sec
