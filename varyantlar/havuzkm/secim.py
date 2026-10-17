# -*- coding: utf-8 -*-
"""H25 `havuzkm` — sınıf-koşulsuz (havuz düzeyi) k-means, merkeze en yakın üye (hipotezler/H25.md "Değişen tek şey").

Ortak kod yolu `_havuz_sec(havuz_etiketsiz, n, C, seed, uye)` (H25 uygulama notu); `havuztc` aynı yolu uye="typiclust" ile
kullanır (varyantlar/havuztc/secim.py). `varyantlar/kmeans/secim.py::_kmeans_sec` DEĞİŞTİRİLMEZ (v1/v2 seçimleri bit-bit aynı).

Tanım (kart, birebir):
  A = gomme.yukle(v)["ana_idx"] (kmeans ile aynı aday evreni); rng = np.random.default_rng(s);
  m = min(1000·C, ⌈0.5·|A|⌉) boyunda seed'li, sınıf katmansız tekdüze alt örneklem (kmeans ile aynı biçim:
  np.sort(rng.choice(A, m, replace=False)));
  L2-normalize dondurulmuş MPNet gömmesinde KMeans(n_clusters = C·N, k-means++, n_init = 1, max_iter = 300, random_state = s);
  uye="merkez": küme etiketi sırasıyla her merkeze kosinüsçe en yakın, henüz seçilmemiş alt örneklem üyesi
               (`_merkeze_en_yakin` ile aynı kural: np.argsort(-S[:, j], kind="stable"));
  uye="typiclust": her kümeden en yüksek kNN tipikliği, K = min(20, ⌊|küme|/2⌋), L2, kendisi hariç; |küme| < 2 → tek üye
               (H17/H20a tanımı birebir; resmî TypiClust'ın "en büyük kapsanmamış küme" adımı ve küçük küme filtresi yok:
               k = bütçe, her küme tam bir kez seçilir — beyan edilir).
  C = görev tanımı (data/data_manifest_v2.json `veri.<v>.havuz_sinif_sayisi`), havuz etiketlerinden OKUNMAZ.
  Seçim fonksiyonu `havuz.drop(columns="label")` kopyasını alır; etiketler yalnız seçimden SONRA
  (rakip_kos.py `havuz.loc[secilen, "label"]`) okunur.
Yalnız havuz metni + MPNet önbelleği; val/test okunmaz.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import gomme  # noqa: E402


def sinif_sayisi_manifest(veri):
    """C = görev tanımı (manifest), havuz etiketlerinden okunmaz."""
    d = json.loads((_WS / "data" / "data_manifest_v2.json").read_text(encoding="utf-8"))
    if veri not in d.get("veri", {}):
        raise RuntimeError(f"H25 havuz seçimi yalnız v2 manifest verilerinde tanımlı: {veri}")
    return int(d["veri"][veri]["havuz_sinif_sayisi"])


def _sha1(a):
    return hashlib.sha1(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()


def _etiketsiz(havuz):
    h = havuz.drop(columns="label").copy()
    h.attrs = dict(havuz.attrs)
    return h


def _havuz_sec(havuz_etiketsiz, n, C, seed, uye="merkez"):
    """→ (secim: list[int] havuz satır indeksi, küme sırasıyla; tani: dict). Etiket SÜTUNU YOKSA çalışır.
    Determinizm: bütün hesap tek iş parçacığında (threadpool_limits(1)). Teşhis 2026-10-14 (koşumdan önce): çok iş
    parçacıklı sklearn 1.9.1 KMeans (float32, k = 48, m = 6000) aynı random_state'le 12 tekrarın 1'inde farklı yakınsadı
    (26 ≠ 28 iterasyon, 31 etiket farkı) → kume_hash süreçler arası değişebiliyordu (kural 0b-iv). Tek iş parçacığında
    12/12 aynı. KMeans tanımı (k, init, n_init, max_iter, random_state) kartla birebir; yalnız paralellik kapatıldı."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _havuz_sec_ic(havuz_etiketsiz, n, C, seed, uye)


def _havuz_sec_ic(havuz_etiketsiz, n, C, seed, uye):
    from sklearn.cluster import KMeans
    if "label" in havuz_etiketsiz.columns:
        raise RuntimeError("H25: seçim fonksiyonuna etiketli havuz verildi (etiket seçimden SONRA okunur)")
    if uye not in ("merkez", "typiclust"):
        raise ValueError(uye)
    t0 = time.time()
    veri = gomme.veri_adi(havuz_etiketsiz)
    z = gomme.yukle(veri)
    A = z["ana_idx"]
    k = int(C) * int(n)
    rng = np.random.default_rng(seed)
    m = min(1000 * int(C), math.ceil(0.5 * len(A)))
    alt = np.sort(rng.choice(A, size=m, replace=False))
    E = z["emb"][[z["konum"][int(i)] for i in alt]]
    km = KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=300, random_state=seed).fit(E)
    mer = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    S = E @ mer.T  # (m, k)
    boy = np.bincount(km.labels_, minlength=k)
    alinan, sec, uzak, K_l, typ_l = set(), [], [], [], []
    tek = 0

    def _merkeze_en_yakin(j):
        for t in np.argsort(-S[:, j], kind="stable"):
            if int(t) not in alinan:
                return int(t)

    if uye == "merkez":
        for j in range(k):
            t = _merkeze_en_yakin(j)
            alinan.add(t)
            sec.append(int(alt[t]))
            uzak.append(float(S[t, j]))
        tek = int((boy == 1).sum())
        K_l = typ_l = None
    else:
        E64 = E.astype(np.float64)
        for j in range(k):
            uyeler = np.flatnonzero(km.labels_ == j)
            if len(uyeler) == 0:  # beklenmez (k-means++ boş küme üretmez)
                raise RuntimeError(f"havuztc: boş küme j={j}")
            if len(uyeler) < 2:
                t, K, ty = int(uyeler[0]), 0, None
                tek += 1
            else:
                K = min(20, len(uyeler) // 2)
                F = E64[uyeler]
                sq = (F * F).sum(1)
                D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (F @ F.T), 0.0)
                np.fill_diagonal(D2, np.inf)  # kendisi hariç
                kom2 = np.sort(D2, axis=1)[:, :K]
                typ = 1.0 / (np.sqrt(kom2).mean(1) + 1e-5)  # Hacohen 2022 Denk. 4 (L2) — H17 ile birebir
                a_ = int(np.argmax(typ))
                t, ty = int(uyeler[a_]), round(float(typ[a_]), 5)
            assert t not in alinan  # kümeler ayrık
            alinan.add(t)
            sec.append(int(alt[t]))
            uzak.append(float(S[t, j]))
            K_l.append(int(K))
            typ_l.append(ty)
    assert len(sec) == k and len(set(sec)) == k, "H25: toplam C·N tekrarsız değil"
    tani = {"strateji": "havuzkm" if uye == "merkez" else "havuztc",
            "uye": ("merkeze_en_yakin (kosinus, stable argsort)" if uye == "merkez" else
                    "kume_ici_max_knn_tipiklik (K=min(20,|kume|//2), L2, Hacohen 2022 Denk.4; buyuk-kapsanmamis-kume adimi yok)"),
            "sinif_kosulsuz": 1, "C": int(C), "C_kaynak": "data_manifest_v2.json havuz_sinif_sayisi", "n": int(n), "k": int(k),
            "m": int(m), "aday_evreni": int(len(A)), "alt_orneklem_orani": 0.5, "alt_orneklem_tavan": 1000 * int(C),
            "alt_hash": _sha1(alt), "kume_hash": _sha1(km.labels_), "kume_boylari": boy.tolist(),
            "merkez_cos": [round(x, 5) for x in uzak], "K_nn": K_l, "tipiklik": typ_l, "tek_uyeli_kume": int(tek),
            "kucuk_kume_lt5": int((boy < 5).sum()), "km_n_iter": int(km.n_iter_), "tek_is_parcacigi": 1,
            "secim_sure_sn": round(time.time() - t0, 3)}
    return sec, tani


def sec_havuzkm(havuz, n, seed):
    h = _etiketsiz(havuz)
    sec, tani = _havuz_sec(h, n, sinif_sayisi_manifest(gomme.veri_adi(h)), seed, uye="merkez")
    sec_havuzkm.TANI = tani
    return sec
