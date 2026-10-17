# -*- coding: utf-8 -*-
"""H08 `kmeanstemiz` — BİRLEŞİM: kmeans → temiz10 marj filtresi (hipotezler/H08.md).

Ebeveyn `kmeans` (H03b) seçimi `kmeans/secim.py::_kmeans_sec(uye="merkez", don_ara=True)` ile aynen alınır
(alt örneklem, KMeans, küme etiketleri, S = üye×merkez kosinüsü). temiz10 işaret kuralı (`temiz10/secim.py::_marj`,
μ_c ve τ_c = R içi c-marjlarının 10. yüzdeliği; `gomme.sinif_merkezleri`, REF_N=2000, REF_SEED=1234) her seçilen
üyeye uygulanır. İşaretli üye (marj < τ_c) AYNI LİSTE KONUMUNDA, aynı küme j'nin (km.labels_ == j) üyeleri
arasında S[:, j] azalan (kararlı) sırada ilk "seçilmemiş ve işaretsiz" üyeyle değiştirilir. Uygun yedek yoksa
üye korunur (`yedeksiz`). Konumlar sınıf sırası, sonra j sırasıyla işlenir. RNG yok.
Kod kopyalanmaz. Yalnız `havuz`; val/test ve analiz_cache okunmaz.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

_K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_K / "_ortak"))
import gomme  # noqa: E402


def _yukle(ad, dosya):
    sp = importlib.util.spec_from_file_location(ad, _K / dosya / "secim.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


_km = _yukle("varyant_secim_kmeans_ortak_kt", "kmeans")
_t10 = _yukle("varyant_secim_temiz10_ortak_kt", "temiz10")


def sec_kmeanstemiz(havuz, n, seed):
    t0 = time.time()
    sel0, tani_km, ara = _km._kmeans_sec(havuz, n, seed, uye="merkez", don_ara=True)
    veri = _km._veri_adi(havuz)
    z = gomme.yukle(veri)
    M, siniflar, RE, ry = gomme.sinif_merkezleri(veri, havuz)
    rmarj = _t10._marj(RE, ry, M, siniflar)
    tau = {c: float(np.percentile(rmarj[ry == c], _t10.Q)) for c in siniflar}

    def marj(idx):
        idx = np.asarray(idx, dtype=np.int64)
        E = z["emb"][[z["konum"][int(i)] for i in idx]]  # seçilen/yedek hepsi alt örneklemde → önbellekte
        return _t10._marj(E, havuz.label.values[idx], M, siniflar)

    sel = list(sel0)
    secili = set(sel)
    m_sel = marj(sel)
    isaretli = [i for i in range(len(sel)) if m_sel[i] < tau[int(havuz.label.values[sel[i]])]]
    isaretli_k = set(isaretli)
    degisim, yedeksiz = [], []
    for c in siniflar:
        A = ara[c]
        alt, lab, S = A["alt"], A["labels"], A["S"]
        m_alt = marj(alt)
        alt_konum = {int(x): k for k, x in enumerate(alt)}
        for j, p in enumerate(A["konum"]):
            if p not in isaretli_k:
                continue
            uyeler = np.flatnonzero(lab == j)
            uyeler = uyeler[np.argsort(-S[uyeler, j], kind="stable")]
            yeni = None
            for t in uyeler:
                if int(alt[t]) not in secili and m_alt[t] >= tau[c]:
                    yeni = int(t)
                    break
            eski = sel[p]
            te = alt_konum[eski]
            if yeni is None:
                yedeksiz.append(int(p))
                continue
            secili.add(int(alt[yeni]))
            sel[p] = int(alt[yeni])
            degisim.append({"konum": int(p), "sinif": int(c), "kume": int(j), "eski_idx": int(eski),
                            "yeni_idx": int(alt[yeni]), "eski_marj": round(float(m_alt[te]), 6),
                            "yeni_marj": round(float(m_alt[yeni]), 6),
                            "eski_kume": int(lab[te]), "yeni_kume": int(lab[yeni]),
                            "eski_merkez_cos": round(float(S[te, j]), 5), "yeni_merkez_cos": round(float(S[yeni, j]), 5)})
    gomme._model_birak()
    tani = {"strateji": "kmeanstemiz", "q_yuzdelik": _t10.Q, "tau": {str(c): round(t, 6) for c, t in tau.items()},
            "ebeveyn_havuz_idx": [int(i) for i in sel0], "ebeveyn_marj": [round(float(x), 6) for x in m_sel],
            "kume_boylari": {k: v["kume_boylari"] for k, v in tani_km["sinif"].items()},
            "ebeveyn_merkez_cos": {k: v["merkez_cos"] for k, v in tani_km["sinif"].items()},
            "isaretli_konumlar": isaretli, "n_isaretli": len(isaretli),
            "isaret_orani": round(len(isaretli) / len(sel), 4),
            "degisen_konumlar": [d["konum"] for d in degisim], "n_degisen": len(degisim),
            "degisim": degisim, "yedeksiz": yedeksiz, "aday_evreni": tani_km["aday_evreni"],
            "secim_sure_sn": round(time.time() - t0, 3)}
    sec_kmeanstemiz.TANI = tani
    return sel
