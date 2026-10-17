# -*- coding: utf-8 -*-
"""H03 `kmeans` — sınıf içi seed'li k-means, merkeze-en-yakın seçim (hipotezler/H03.md).

Her sınıf c için (sabit sıra: sıralı etiketler) P_c = önbellek aday evrenindeki c-örnekleri
(SST-2/CR/TREC tam havuz; AG News sabit 20k alt örneklem). rng = default_rng(s);
m_c = min(1000, ceil(0.5·|P_c|)) boyunda seed'li alt örneklem; dondurulmuş L2-normalize gömmelerde
KMeans(n_clusters=n, init="k-means++", n_init=1, max_iter=300, random_state=s). Her merkez için
(küme etiketi sırasıyla) kosinüsçe en yakın, henüz seçilmemiş alt örneklem üyesi alınır.
Çıktı: sınıf sırasıyla n×C havuz indeksi.
H04 `kmeansrast` (tur 2) aynı kod yolunu `_kmeans_sec(uye="rastgele")` ile kullanır (varyantlar/kmeansrast/).
Tur 3: H10 `tipik8` → `_kmeans_sec(uye="tipik")` (kümeleme yok; alt örneklem sınıf ortalamasına en yakın n);
H08 `kmeanstemiz` → `_kmeans_sec(uye="merkez", don_ara=True)` (ara ürünler: alt örneklem, küme etiketleri, S).
Tur 5: H11 `kmeanstam` → `_kmeans_sec(uye="merkez", tam=True)` (alt örneklem YOK: m_c = |P_c|, alt = P_c sıralı;
rng hiç tüketilmez; KMeans random_state = s aynı).
Tur 6 (dış baseline, hakem M7): H17 `typiclust` → `_kmeans_sec(uye="typiclust")` (AYNI alt örneklem + AYNI KMeans
kümeleri; küme içinden TypiClust kNN tipikliği en yüksek üye, K = min(20, ⌊|küme|/2⌋), Hacohen 2022 Denk. 4 + resmî kod);
H18 `kcenter` → `_kmeans_sec(uye="kcenter")` (AYNI alt örneklem, KMeans yok; alt örneklem merkezine en yakın noktadan
başlayan en uzak-nokta açgözlü k-center, Sener & Savarese 2018 Alg. 1).
Bu eklemeler merkez/rastgele seçimlerini DEĞİŞTİRMEZ (rng tüketimi ve KMeans çağrıları aynı; denetim_tur3.py).
Yalnız `havuz` kullanılır; val/test ve analiz_cache okunmaz.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import gomme  # noqa: E402


def _veri_adi(havuz):
    """v2 (2026-10-07): gomme.veri_adi'ye devredilir — havuz.attrs['veri'] (açık parametre) ya da v1+v2 adlarında
    havuz uzunluğu eşlemesi (v1 dört veride sonuç birebir aynı)."""
    return gomme.veri_adi(havuz)


def _kmeans_sec(havuz, n, seed, uye="merkez", don_ara=False, tam=False):
    """Ortak kod yolu (H04 uygulama notu). uye="merkez": H03 `kmeans` (bit-bit tur 1 davranışı);
    uye="rastgele": H04 `kmeansrast` — alt örneklem, KMeans ve küme etiketleri AYNI; küme j'nin üyeleri
    arasından sınıf başına ayrı akış rng_uye = default_rng(20_000 + s + 1000·c) ile tekdüze rastgele üye.
    uye="tipik": H10 `tipik8` — aynı alt örneklem (aynı rng tüketimi), KMeans ÇAĞRILMAZ; alt örneklemin
    L2-normalize ortalamasına kosinüsçe en yakın n üye (np.argsort(-s, kind="stable")[:n]).
    tam=True → H11 `kmeanstam`: alt örneklem atlanır (m = |P_c|, alt = P_c), yalnız uye="merkez" ile.
    don_ara=True → (secim, tani, ara); ara[c] = {alt, labels, S, konum} (H08 `kmeanstemiz` için; davranış aynı).
    → (secim, tani)"""
    import hashlib
    from sklearn.cluster import KMeans
    if uye not in ("merkez", "rastgele", "tipik", "typiclust", "kcenter"):
        raise ValueError(uye)
    if tam and uye != "merkez":
        raise ValueError("tam=True yalnız uye='merkez' ile (H11)")
    t0 = time.time()
    veri = _veri_adi(havuz)
    z = gomme.yukle(veri)
    ana = z["ana_idx"]
    y_ana = havuz.label.values[ana]
    rng = np.random.default_rng(seed)
    sec, tani_sinif, ara = [], {}, {}
    for c in sorted(int(x) for x in np.unique(havuz.label.values)):
        P = ana[y_ana == c]
        if tam:  # H11: tam aday evreni; rng tüketilmez
            m = int(len(P))
            alt = np.sort(P)
        else:
            m = min(1000, math.ceil(0.5 * len(P)))
            alt = np.sort(rng.choice(P, size=m, replace=False))
        E = z["emb"][[z["konum"][int(i)] for i in alt]]
        alt_hash = hashlib.sha1(np.asarray(alt, dtype=np.int64).tobytes()).hexdigest()
        if uye == "kcenter":  # H18: k-center greedy; KMeans yok, rng başka tüketilmez
            E64 = E.astype(np.float64)
            mu = E64.mean(0)
            mu = mu / np.linalg.norm(mu)
            mcos = E64 @ mu
            ilk = int(np.argsort(-mcos, kind="stable")[0])
            sira, yaricap = [ilk], [None]
            dmin = np.linalg.norm(E64 - E64[ilk], axis=1)
            for _ in range(n - 1):
                t = int(np.argmax(dmin))  # eşitlikte en küçük konum
                assert t not in sira and dmin[t] > 0, "k-center: tekrar/sıfır uzaklık"
                sira.append(t)
                yaricap.append(round(float(dmin[t]), 6))
                dmin = np.minimum(dmin, np.linalg.norm(E64 - E64[t], axis=1))
            sec += [int(alt[t]) for t in sira]
            tani_sinif[str(c)] = {"P": int(len(P)), "m": int(m), "alt_hash": alt_hash,
                                  "ilk_merkez_cos": round(float(mcos[ilk]), 5),
                                  "merkez_cos": [round(float(mcos[t]), 5) for t in sira], "yaricap": yaricap}
            continue
        if uye == "tipik":  # kümelemesiz saf tipiklik (H10); rng başka tüketilmez
            mu = E.mean(0)
            mu = mu / np.linalg.norm(mu)
            s_ = E @ mu
            sira = np.argsort(-s_, kind="stable")[:n]
            sec += [int(alt[t]) for t in sira]
            tani_sinif[str(c)] = {"P": int(len(P)), "m": int(m),
                                  "merkez_cos": [round(float(s_[t]), 5) for t in sira],
                                  "alt_hash": hashlib.sha1(np.asarray(alt, dtype=np.int64).tobytes()).hexdigest()}
            continue
        km = KMeans(n_clusters=n, init="k-means++", n_init=1, max_iter=300, random_state=seed).fit(E)
        mer = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        S = E @ mer.T  # (m, n)
        alinan = set()
        uzak = []

        def _merkeze_en_yakin(j):
            for t in np.argsort(-S[:, j], kind="stable"):
                if int(t) not in alinan:
                    return int(t)

        if don_ara:
            ara[c] = {"alt": alt, "labels": km.labels_.copy(), "S": S, "konum": list(range(len(sec), len(sec) + n))}
        if uye == "typiclust":  # H17: aynı kümeler; küme içi kNN tipikliği (TypiClust)
            kmeans_sec = []
            for j in range(n):  # yalnız tani: kmeans'in (merkez dalı) bu sınıftaki seçimi, aynı sıra
                t = _merkeze_en_yakin(j)
                alinan.add(t)
                kmeans_sec.append(t)
            alinan = set()
            E64 = E.astype(np.float64)
            K_l, typ_l, tek, kare_ayni = [], [], 0, 0
            for j in range(n):
                uyeler = np.flatnonzero(km.labels_ == j)
                if len(uyeler) == 0:  # beklenmez (k-means++ boş küme üretmez)
                    raise RuntimeError(f"typiclust: boş küme c={c} j={j}")
                if len(uyeler) < 2:
                    t, K, ty = int(uyeler[0]), 0, None
                    tek += 1
                    kare_ayni += 1
                else:
                    K = min(20, len(uyeler) // 2)
                    F = E64[uyeler]
                    sq = (F * F).sum(1)
                    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (F @ F.T), 0.0)
                    np.fill_diagonal(D2, np.inf)  # kendisi hariç (resmî kod: K+1 komşu, ilki atılır)
                    kom2 = np.sort(D2, axis=1)[:, :K]
                    typ = 1.0 / (np.sqrt(kom2).mean(1) + 1e-5)  # Hacohen 2022 Denk. 4 (L2)
                    typ_kare = 1.0 / (kom2.mean(1) + 1e-5)  # resmî kod (faiss IndexFlatL2 = kare uzaklık); yalnız tani
                    a_ = int(np.argmax(typ))
                    kare_ayni += int(a_ == int(np.argmax(typ_kare)))
                    t, ty = int(uyeler[a_]), round(float(typ[a_]), 5)
                assert t not in alinan  # kümeler ayrık
                alinan.add(t)
                sec.append(int(alt[t]))
                uzak.append(float(S[t, j]))
                K_l.append(int(K))
                typ_l.append(ty)
            tani_sinif[str(c)] = {"P": int(len(P)), "m": int(m), "alt_hash": alt_hash,
                                  "kume_hash": hashlib.sha1(np.asarray(km.labels_, dtype=np.int64).tobytes()).hexdigest(),
                                  "kume_boylari": np.bincount(km.labels_, minlength=n).tolist(),
                                  "merkez_cos": [round(x, 5) for x in uzak], "K_nn": K_l, "tipiklik": typ_l,
                                  "kmeans_ile_ayni": int(len(alinan & set(kmeans_sec))),
                                  "kare_uzaklik_ayni": int(kare_ayni), "tek_uyeli_kume": int(tek)}
        elif uye == "merkez":
            for j in range(n):
                t = _merkeze_en_yakin(j)
                alinan.add(t)
                sec.append(int(alt[t]))
                uzak.append(float(S[t, j]))
            tani_sinif[str(c)] = {"P": int(len(P)), "m": int(m), "merkez_cos": [round(x, 5) for x in uzak],
                                  "kume_boylari": np.bincount(km.labels_, minlength=n).tolist()}
        else:
            rng_uye_seed = 20_000 + seed + 1000 * c
            rng_uye = np.random.default_rng(rng_uye_seed)  # alt örneklem rng'sini tüketmez
            secilen_kume, bos = [], 0
            for j in range(n):
                uyeler = np.flatnonzero(km.labels_ == j)
                if len(uyeler) == 0:  # beklenmez → merkeze-en-yakın, sayılır
                    t = _merkeze_en_yakin(j)
                    bos += 1
                else:
                    t = int(rng_uye.choice(uyeler))
                assert t not in alinan  # kümeler ayrık
                alinan.add(t)
                sec.append(int(alt[t]))
                uzak.append(float(S[t, j]))
                secilen_kume.append(int(km.labels_[t]))
            tani_sinif[str(c)] = {"P": int(len(P)), "m": int(m), "merkez_cos": [round(x, 5) for x in uzak],
                                  "kume_boylari": np.bincount(km.labels_, minlength=n).tolist(),
                                  "secilen_kume": secilen_kume, "rng_uye_seed": int(rng_uye_seed), "bos_kume": int(bos)}
    tani = {"strateji": {"merkez": "kmeans", "rastgele": "kmeansrast", "tipik": "tipik8", "typiclust": "typiclust",
                         "kcenter": "kcenter"}[uye], "alt_orneklem_orani": 0.5,
            "alt_orneklem_tavan": 1000, "aday_evreni": int(len(ana)), "sinif": tani_sinif,
            "secim_sure_sn": round(time.time() - t0, 3)}
    if tam:
        tani.update({"strateji": "kmeanstam", "alt_orneklem_orani": 1.0, "alt_orneklem_tavan": None, "k": int(n)})
    if uye == "rastgele":
        tani["uye"] = "kume_ici_rastgele"
        tani["bos_kume"] = int(sum(v["bos_kume"] for v in tani_sinif.values()))
    if uye == "tipik":
        tani["uye"] = "alt_orneklem_merkezine_en_yakin_n (kumeleme yok)"
    if uye == "typiclust":
        tani["uye"] = "kume_ici_max_knn_tipiklik (K=min(20,|kume|//2), L2, Hacohen 2022 Denk.4)"
        tani["k"] = int(n)
    if uye == "kcenter":
        tani["uye"] = "k_center_greedy (ilk: alt orneklem merkezine en yakin; L2 en uzak-nokta)"
    if don_ara:
        return sec, tani, ara
    return sec, tani


def sec_kmeans(havuz, n, seed):
    sec, tani = _kmeans_sec(havuz, n, seed, uye="merkez")
    sec_kmeans.TANI = tani
    return sec
