# -*- coding: utf-8 -*-
"""Tur 6 seçim denetimi (H17 typiclust, H18 kcenter; dış baseline, hakem M7) — eğitimsiz, CPU
(CUDA_VISIBLE_DEVICES="" ile; model YÜKLENMEZ, yalnız varyantlar/_ortak/cache MPNet havuz önbelleği).
Val YALNIZ seçilen∩val metin kesişimi için okunur; test dosyalarına ve kilitli test çıktılarına DOKUNULMAZ.

(R) Regresyon (kod değişikliği: kmeans/secim.py typiclust/kcenter dalları, rakip_kos.py kayıt):
    rastgele (K0 = rastgele_taze), kmeans, kmeansrast, tipik8, kmeanstam s10–19 → koşum secim.json havuz_idx ile BİREBİR.
(T) typiclust s10–19 × 4 veri: 8/sınıf tekrarsız, etiket doğru; ∩val = ∅; alt örneklem ve KMeans etiketleri = kmeans kod yolu
    (alt_hash, kume_hash); bağımsız yeniden hesap (sklearn NearestNeighbors, küme içi, K = min(20, |küme|//2), L2) argmax'ı = seçilen;
    aynı seed kmeans ile ortak üye; seed bağlılığı (s10–19 kümeleri farklı, ort. Jaccard).
(K) kcenter s10–19 × 4 veri: 8/sınıf tekrarsız; ∩val = ∅; alt_hash = kmeans; ilk nokta = alt örneklem merkezine en yakın;
    açgözlü adım bağımsız döngüyle (her aday için seçilmişlere min uzaklık) yeniden hesaplanır; yarıçap tekdüze azalan; seed bağlılığı.
Kullanım: CUDA_VISIBLE_DEVICES= python denetim_tur6.py [veri ...] → denetim/secim_denetimi_tur6_<veri>.json; çıkış 0 GEÇTİ / 2 İHLAL"""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rakip_kos as R  # noqa: E402
import gomme  # noqa: E402

SEEDLER = list(range(10, 20))
REGR = {"rastgele": "rastgele_taze", "kmeans": "kmeans", "kmeansrast": "kmeansrast", "tipik8": "tipik8", "kmeanstam": "kmeanstam"}


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _kosum_secimi(varyant, seed):
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}"), reverse=True):
        c, dn = d / "config.json", d / ".done"
        if c.exists() and dn.exists() and _j(dn).get("rc") == 0 and int(_j(c).get("asama", 3)) == 3 \
                and _j(c).get("varyant") == varyant and (d / "secim.json").exists():
            sj = _j(d / "secim.json")
            if int(sj.get("secim_seed", seed)) == seed and int(sj.get("n_shot", 8)) == 8:
                return sj["havuz_idx"], d.name
    return None, None


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def denetle(veri, km_mod):
    havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
    val_txt = set(pd.read_parquet(WS / "data" / veri / "val.parquet").text)
    z = gomme.yukle(veri)
    y = havuz.label.values
    siniflar = sorted(int(c) for c in np.unique(y))
    C = len(siniflar)
    bul, rap = [], {"veri": veri, "regresyon": {}, "typiclust": {}, "kcenter": {}}

    def kaydet(ok, kim, msg):
        bul.append(("OK" if ok else "İHLAL", kim, msg))

    # (R) regresyon
    for secim, varyant_kok in REGR.items():
        n_ok = n_yok = 0
        for s in SEEDLER:
            ref, rid = _kosum_secimi(f"{varyant_kok}_{veri}", s)
            if ref is None:
                n_yok += 1
                continue
            yeni = R.SECIMLER[secim](havuz, 8, s)
            ok = [int(i) for i in yeni] == [int(i) for i in ref]
            n_ok += ok
            if not ok:
                kaydet(False, f"R {secim}/s{s}", f"havuz_idx ≠ {rid}")
        rap["regresyon"][secim] = {"birebir": n_ok, "kosum_yok": n_yok}
        if n_ok:
            kaydet(n_ok + n_yok == len(SEEDLER), f"R {secim}", f"{n_ok}/{len(SEEDLER) - n_yok} birebir (koşum yok: {n_yok})")

    from sklearn.neighbors import NearestNeighbors
    kumeler = {"typiclust": {}, "kcenter": {}}
    for s in SEEDLER:
        sec_km, tani_km, ara = km_mod._kmeans_sec(havuz, 8, s, uye="merkez", don_ara=True)
        for kol in ("typiclust", "kcenter"):
            sec = [int(i) for i in R.SECIMLER[kol](havuz, 8, s)]
            tani = R.SECIMLER[kol].TANI
            kumeler[kol][s] = sec
            kim = f"{kol}/s{s}"
            # temel
            ok = len(sec) == 8 * C and len(set(sec)) == len(sec) and \
                all(list(y[sec[8 * i:8 * i + 8]]) == [c] * 8 for i, c in enumerate(siniflar))
            if not ok:
                kaydet(False, kim, "8/sınıf tekrarsız/etiket sırası bozuk")
            kv = len(set(havuz.text.values[sec]) & val_txt)
            if kv:
                kaydet(False, kim, f"seçilen∩val = {kv}")
            for i, c in enumerate(siniflar):
                a = ara[c]
                alt, lab = a["alt"], a["labels"]
                ah = hashlib.sha1(np.asarray(alt, dtype=np.int64).tobytes()).hexdigest()
                tc = tani["sinif"][str(c)]
                if tc["alt_hash"] != ah:
                    kaydet(False, kim, f"c={c} alt örneklem ≠ kmeans")
                E = z["emb"][[z["konum"][int(t)] for t in alt]].astype(np.float64)
                pos = {int(v): k for k, v in enumerate(alt)}
                secc = [pos[int(t)] for t in sec[8 * i:8 * i + 8]]
                if kol == "typiclust":
                    kh = hashlib.sha1(np.asarray(lab, dtype=np.int64).tobytes()).hexdigest()
                    if tc["kume_hash"] != kh:
                        kaydet(False, kim, f"c={c} küme etiketleri ≠ kmeans")
                    for j in range(8):
                        uy = np.flatnonzero(lab == j)
                        if len(uy) < 2:
                            bek = int(uy[0])
                        else:
                            K = min(20, len(uy) // 2)
                            nn = NearestNeighbors(n_neighbors=K + 1).fit(E[uy])
                            dd, ii = nn.kneighbors(E[uy])
                            # kendisi hariç: her satırda kendi indeksini at, kalan ilk K
                            ort = np.array([dd[r][ii[r] != r][:K].mean() for r in range(len(uy))])
                            bek = int(uy[int(np.argmax(1.0 / (ort + 1e-5)))])
                        if secc[j] != bek:
                            kaydet(False, kim, f"c={c} küme {j}: seçilen {secc[j]} ≠ yeniden hesap {bek}")
                    km_c = set(sec_km[8 * i:8 * i + 8])
                    tc_ayni = len(km_c & set(sec[8 * i:8 * i + 8]))
                    if tc_ayni != tc["kmeans_ile_ayni"]:
                        kaydet(False, kim, f"c={c} tani.kmeans_ile_ayni {tc['kmeans_ile_ayni']} ≠ {tc_ayni}")
                else:
                    mu = E.mean(0)
                    mu /= np.linalg.norm(mu)
                    ilk = int(np.argmax(E @ mu))
                    if secc[0] != ilk:
                        kaydet(False, kim, f"c={c} ilk nokta {secc[0]} ≠ merkeze en yakın {ilk}")
                    S_ = [ilk]
                    yr = []
                    for _ in range(7):
                        en, eniyi = -1.0, None
                        D = np.stack([np.linalg.norm(E - E[q], axis=1) for q in S_])
                        md = D.min(0)
                        for t in range(len(E)):  # bağımsız döngü (ilk maks)
                            if md[t] > en:
                                en, eniyi = md[t], t
                        S_.append(eniyi)
                        yr.append(en)
                    if secc != S_:
                        kaydet(False, kim, f"c={c} açgözlü sıra ≠ yeniden hesap")
                    if any(yr[k] < yr[k + 1] - 1e-12 for k in range(len(yr) - 1)):
                        kaydet(False, kim, f"c={c} yarıçap tekdüze azalmıyor")
            ortak = len(set(sec) & set(sec_km))
            rap[kol].setdefault("kmeans_ortak", {})[str(s)] = ortak
            rap[kol].setdefault("kmeans_ile_birebir", 0)
            rap[kol]["kmeans_ile_birebir"] += int(sorted(sec) == sorted(sec_km))
    # seed bağlılığı
    for kol in ("typiclust", "kcenter"):
        L = kumeler[kol]
        cift = list(combinations(SEEDLER, 2))
        ayni = [(a, b) for a, b in cift if set(L[a]) == set(L[b])]
        jm = float(np.mean([_jac(L[a], L[b]) for a, b in cift]))
        rap[kol]["jaccard_ort"] = round(jm, 4)
        rap[kol]["birebir_ayni_cift"] = len(ayni)
        kaydet(not ayni, f"{kol} seed", f"s10–19 ort. Jaccard {jm:.3f}; birebir aynı çift {len(ayni)}/45; s10≠s11: {set(L[10]) != set(L[11])}")
        kaydet(True, f"{kol} T/K", f"{len(SEEDLER)} seed × 8/sınıf, ∩val, alt örneklem, yeniden hesap denetlendi")
    rap["bulgular"] = bul
    return rap, bul


def main():
    import importlib.util
    sp = importlib.util.spec_from_file_location("den6_kmeans", WS / "varyantlar" / "kmeans" / "secim.py")
    km = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(km)
    ihlal = 0
    for v in (sys.argv[1:] or ["sst2", "cr", "trec", "agnews"]):
        rap, bul = denetle(v, km)
        out = Path(__file__).resolve().parent / "denetim" / f"secim_denetimi_tur6_{v}.json"
        out.write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
        n_i = sum(1 for b in bul if b[0] == "İHLAL")
        ihlal += n_i
        print(f"== {v}: {'İHLAL ' + str(n_i) if n_i else 'GEÇTİ'} → {out.name}")
        for b in bul:
            if b[0] == "İHLAL" or b[1].startswith(("R ", "typiclust seed", "kcenter seed")):
                print("  ", *b)
        print("   typiclust kmeans ortak (16/48/32 üzerinden):", rap["typiclust"]["kmeans_ortak"],
              "birebir:", rap["typiclust"]["kmeans_ile_birebir"])
        print("   kcenter kmeans ortak:", rap["kcenter"]["kmeans_ortak"])
    return 2 if ihlal else 0


if __name__ == "__main__":
    sys.exit(main())
