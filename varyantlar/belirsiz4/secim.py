# -*- coding: utf-8 -*-
"""H09 `belirsiz4` — soğuk-başlangıç belirsizlik: 4 rastgele önyükleme + 4 breaking-ties / sınıf (hipotezler/H09.md).

sel = create_samples(havuz, n, s) (= K0 `rastgele_taze`; `temiz10/secim.py::_rastgele` paylaşılır).
Her sınıf c'de sel'de etiketi c olan ilk n/2 konum korunur (önyükleme B). B'nin dondurulmuş gövde gömmeleri
(önbellek; AG'de önbellek dışı olanlar anında gömülür) üzerinde LogisticRegression(max_iter=1000) (C=1.0;
vekil8 ile aynı baş). Aday evreni = önbellek ana_idx (SST-2/CR/TREC tam havuz; AG 20k) \\ B.
BT(x) = p_(1)(x) − p_(2)(x). c'nin son n/2 konumu, c-etiketli adaylar arasında BT artan (eşitlikte havuz
indeksi artan) ilk n/2 örnekle sırayla doldurulur. RNG yok; seed bağlılığı önyükleme kümesinden gelir.
Sorgu modeli yalnız B'nin etiketlerini görür; aday etiketleri yalnız sınıf-koşullu konumlandırmada kullanılır.
Yalnız `havuz`; val/test ve analiz_cache okunmaz. `lr_R_dogruluk` yalnız tanıdır (seçimde kullanılmaz).
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

_K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_K / "_ortak"))
import gomme  # noqa: E402

_sp = importlib.util.spec_from_file_location("varyant_secim_temiz10_ortak_b4", _K / "temiz10" / "secim.py")
_t10 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_t10)


def sec_belirsiz4(havuz, n, seed):
    from sklearn.linear_model import LogisticRegression
    if n % 2:
        raise ValueError("belirsiz4 yalnız çift n için tanımlı (n_B = n/2)")
    nb = n // 2
    t0 = time.time()
    veri = _t10._veri_adi(havuz)
    z = gomme.yukle(veri)
    y = havuz.label.values
    ebeveyn = _t10._rastgele(havuz, n, seed)
    siniflar = sorted(int(c) for c in np.unique(y))
    konum = {c: [p for p, i in enumerate(ebeveyn) if int(y[i]) == c] for c in siniflar}
    B = [ebeveyn[p] for c in siniflar for p in konum[c][:nb]]
    E_B, n_anlik = gomme.gom(veri, havuz, B)
    lr = LogisticRegression(max_iter=1000).fit(E_B, y[B])
    ana = z["ana_idx"]
    aday = ana[~np.isin(ana, B)]
    E_aday = z["emb"][[z["konum"][int(i)] for i in aday]]
    P = lr.predict_proba(E_aday)
    Ps = np.sort(P, axis=1)
    bt = Ps[:, -1] - Ps[:, -2]
    y_aday = y[aday]
    sel = list(ebeveyn)
    bt_sec, bt_yuzde = {}, {}
    for c in siniflar:
        mk = np.flatnonzero(y_aday == c)
        sira = mk[np.lexsort((aday[mk], bt[mk]))][:nb]  # birincil bt artan, eşitlikte havuz idx artan
        for p, t in zip(konum[c][nb:], sira):
            sel[p] = int(aday[t])
        bt_sec[str(c)] = [round(float(bt[t]), 6) for t in sira]
        bt_yuzde[str(c)] = [round(float(np.mean(bt <= bt[t])) * 100, 3) for t in sira]
    # tanı: önyükleme LogReg'inin R \ B doğruluğu (seçimde kullanılmaz)
    r = z["ref_idx"]
    r = r[~np.isin(r, B)]
    RE = z["emb"][[z["konum"][int(i)] for i in r]]
    lr_R = float(np.mean(lr.predict(RE) == y[r]))
    gomme._model_birak()
    tani = {"strateji": "belirsiz4", "n_onyukleme_sinif": nb, "ebeveyn_havuz_idx": [int(i) for i in ebeveyn],
            "onyukleme_idx": [int(i) for i in B],
            "onyukleme_konumlar": {str(c): konum[c][:nb] for c in siniflar},
            "bt_konumlar": {str(c): konum[c][nb:] for c in siniflar},
            "bt_secilen": bt_sec, "bt_aday_yuzdelik": bt_yuzde, "lr_R_dogruluk": round(lr_R, 6),
            "aday_evreni": int(len(aday)), "anlik_gomulen": int(n_anlik),
            "secim_sure_sn": round(time.time() - t0, 3)}
    sec_belirsiz4.TANI = tani
    return sel
