# -*- coding: utf-8 -*-
"""Tur 2 seçim denetimi (eğitimsiz, GPU yalnız AG News anlık gömme için):
  (R) yeniden düzenleme bit-bit: sec_kmeans / sec_vekil8 s0–9 = tur 1 aşama-3 koşumlarının secim.json havuz_idx'i
  H03b kmeans s10–19 (4 veri) · H04 kmeansrast s10–19 (CR/TREC/AG) · H05 temizrast10 s0–9 (CR/AG) ·
  H06 vekil8min s0–9 (4 veri): seed bağlılığı, sınıf başına 8, tekrarsız, seçilen∩val=∅ ve ∩test=∅ (metin),
  ebeveynden gerçekten farklı; H04: küme boyları ve küme ataması aynı seed'li kmeans ile aynı, seçilen üye
  kendi kümesinin üyesi; H05: n_degisen = temiz10, değişen konumlar ∩ işaretli = ∅, işaretli=0 seed'ler
  rastgele ile birebir; H06: skorlar = vekil8, secilen_k = argmin.
Kullanım: python denetim_tur2.py → varyantlar/_ortak/denetim/secim_denetimi_tur2.json
Val/test YALNIZ kesişim denetimi için okunur (seçimde kullanılmaz)."""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import rakip_kos as R  # noqa: E402

N = 8
S_ESKI, S_TAZE = list(range(10)), list(range(10, 20))
VERI = ["sst2", "cr", "trec", "agnews"]


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def tur1_secimleri():
    """tur 1 aşama-3 koşumlarının secim.json'u: {(varyant, seed): havuz_idx}"""
    out = {}
    for d in (WS / "runs").glob("*/"):
        c, s = d / "config.json", d / "secim.json"
        if not (c.exists() and s.exists() and (d / ".done").exists()):
            continue
        cfg = json.loads(c.read_text(encoding="utf-8"))
        if int(cfg.get("asama", 3)) != 3 or json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") != 0:
            continue
        out[(cfg["varyant"], int(cfg["seed"]))] = json.loads(s.read_text(encoding="utf-8"))["havuz_idx"]
    return out


def temel(havuz, sel, C, val_txt, test_txt):
    sb = havuz.label.values[sel]
    assert len(sel) == len(set(sel)) == N * C, len(sel)
    assert all((sb == c).sum() == N for c in np.unique(havuz.label.values))
    t = set(havuz.text.values[sel])
    return len(t & val_txt), len(t & test_txt)


def main():
    T1 = tur1_secimleri()
    rap = {"_aciklama": __doc__}
    for veri in VERI:
        havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
        val_txt = set(pd.read_parquet(WS / "data" / veri / "val.parquet").text)
        test_txt = set(pd.read_parquet(WS / "data" / veri / "test.parquet").text)
        C = havuz.label.nunique()
        r = {"C": C}
        K, TANI = defaultdict(dict), defaultdict(dict)
        kes = defaultdict(list)

        def kos(strat, seeds):
            f = R.SECIMLER[strat]
            for s in seeds:
                K[strat][s] = f(havuz, N, s)
                TANI[strat][s] = getattr(f, "TANI", None)
                kes[strat].append(temel(havuz, K[strat][s], C, val_txt, test_txt))
            tekrar = f(havuz, N, seeds[0])
            return {"ayni_seed_ayni_kume": tekrar == K[strat][seeds[0]],
                    "farkli_seed_farkli_kume": all(set(K[strat][a]) != set(K[strat][b]) for a, b in combinations(seeds, 2)),
                    "sinif_basina_8_tekrarsiz": True,
                    "secilen_kesisim_val_toplam": int(sum(x[0] for x in kes[strat])),
                    "secilen_kesisim_test_toplam": int(sum(x[1] for x in kes[strat])),
                    "jaccard_ikili_ort": round(float(np.mean([jac(K[strat][a], K[strat][b]) for a, b in combinations(seeds, 2)])), 4)}

        # (R) yeniden düzenleme bit-bit + H03b
        r["kmeans_s0_9"] = kos("kmeans", S_ESKI)
        r["kmeans_s0_9"]["tur1_ile_birebir"] = all(K["kmeans"][s] == T1.get((f"kmeans_{veri}", s)) for s in S_ESKI)
        r["H03b_kmeans_s10_19"] = kos("kmeans", S_TAZE)
        r["H03b_kmeans_s10_19"]["capraz_jaccard_s0_9_x_s10_19_ort"] = round(float(np.mean(
            [jac(K["kmeans"][a], K["kmeans"][b]) for a in S_ESKI for b in S_TAZE])), 4)
        k0 = [T1.get((f"rastgele_taze_{veri}", s)) for s in S_TAZE]
        r["H03b_kmeans_s10_19"]["jaccard_vs_K0_ort"] = round(float(np.mean(
            [jac(K["kmeans"][s], x) for s, x in zip(S_TAZE, k0) if x])), 4) if all(k0) else None
        r["vekil8_s0_9"] = kos("vekil8", S_ESKI)
        r["vekil8_s0_9"]["tur1_ile_birebir"] = all(K["vekil8"][s] == T1.get((f"vekil8_{veri}", s)) for s in S_ESKI)

        # H06 vekil8min (4 veri)
        h6 = kos("vekil8min", S_ESKI)
        h6["skorlar_vekil8_ile_ayni"] = all(TANI["vekil8min"][s]["skorlar"] == TANI["vekil8"][s]["skorlar"] for s in S_ESKI)
        h6["secilen_k_argmin"] = all(TANI["vekil8min"][s]["secilen_k"] == int(np.argmin(TANI["vekil8min"][s]["skorlar"])) for s in S_ESKI)
        h6["secilen_k"] = [TANI["vekil8min"][s]["secilen_k"] for s in S_ESKI]
        h6["vekil8_secilen_k"] = [TANI["vekil8"][s]["secilen_k"] for s in S_ESKI]
        h6["vekil8den_farkli_kume"] = [set(K["vekil8min"][s]) != set(K["vekil8"][s]) for s in S_ESKI]
        h6["skor_araligi"] = [round(TANI["vekil8"][s]["skor_maks"] - TANI["vekil8"][s]["skor_min"], 4) for s in S_ESKI]
        h6["secim_sure_sn_maks"] = max(TANI["vekil8min"][s]["secim_sure_sn"] for s in S_ESKI)
        r["H06_vekil8min_s0_9"] = h6

        if veri != "sst2":  # H04 kmeansrast s10–19 (CR/TREC/AG)
            h4 = kos("kmeansrast", S_TAZE)
            ayni_boy, ayni_atama, uye_ok, fark, jv, mc_km, mc_kr, bos = True, True, True, [], [], [], [], 0
            for s in S_TAZE:
                tk, tr = TANI["kmeans"][s], TANI["kmeansrast"][s]
                for c in tk["sinif"]:
                    ayni_boy &= tk["sinif"][c]["kume_boylari"] == tr["sinif"][c]["kume_boylari"]
                    uye_ok &= tr["sinif"][c]["secilen_kume"] == list(range(N))
                    mc_km += tk["sinif"][c]["merkez_cos"]
                    mc_kr += tr["sinif"][c]["merkez_cos"]
                bos += tr["bos_kume"]
                fark.append(set(K["kmeansrast"][s]) != set(K["kmeans"][s]))
                jv.append(jac(K["kmeansrast"][s], K["kmeans"][s]))
            # küme ataması: aynı seed'de alt örneklem + KMeans etiketleri birebir (kod içi yeniden hesap)
            ayni_atama = atama_denetimi(havuz)
            h4.update({"kume_boylari_kmeans_ile_ayni": bool(ayni_boy), "kume_atamasi_kmeans_ile_ayni": ayni_atama,
                       "secilen_uye_kendi_kumesinde": bool(uye_ok), "bos_kume_toplam": int(bos),
                       "kmeansten_farkli_kume": fark, "jaccard_vs_kmeans_ort": round(float(np.mean(jv)), 4),
                       "merkez_cos_ort_kmeans": round(float(np.mean(mc_km)), 4),
                       "merkez_cos_ort_kmeansrast": round(float(np.mean(mc_kr)), 4)})
            r["H04_kmeansrast_s10_19"] = h4

        if veri in ("cr", "agnews"):  # H05 temizrast10 s0–9
            r["temiz10_s0_9"] = kos("temiz10", S_ESKI)
            r["temiz10_s0_9"]["tur1_ile_birebir"] = all(K["temiz10"][s] == T1.get((f"temiz10_{veri}", s)) for s in S_ESKI)
            h5 = kos("temizrast10", S_ESKI)
            rast = {s: T1.get((f"baseline_{veri}", s)) for s in S_ESKI}
            nd5 = [TANI["temizrast10"][s]["n_degisen"] for s in S_ESKI]
            nd1 = [TANI["temiz10"][s]["n_degisen"] for s in S_ESKI]
            h5.update({
                "n_degisen": nd5, "n_degisen_temiz10": nd1, "n_degisen_esit": nd5 == nd1,
                "degisen_isaretli_kesisim_bos": all(not (set(TANI["temizrast10"][s]["degisen_konumlar"])
                                                         & set(TANI["temizrast10"][s]["isaretli_konumlar"])) for s in S_ESKI),
                "isaretli0_seedler": [s for s in S_ESKI if TANI["temizrast10"][s]["n_isaretli"] == 0],
                "isaretli0_seedlerde_baseline_ile_birebir": all(K["temizrast10"][s] == rast[s] for s in S_ESKI
                                                               if TANI["temizrast10"][s]["n_isaretli"] == 0),
                "temiz10dan_farkli_kume": [set(K["temizrast10"][s]) != set(K["temiz10"][s]) for s in S_ESKI],
                "baseline_ile_konum_farki": [sum(1 for x, y in zip(K["temizrast10"][s], rast[s]) if x != y) for s in S_ESKI],
            })
            r["H05_temizrast10_s0_9"] = h5
        rap[veri] = r
        print(veri, json.dumps(r, ensure_ascii=False), flush=True)
    out = Path(__file__).resolve().parent / "denetim" / "secim_denetimi_tur2.json"
    out.write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", out)


def atama_denetimi(havuz):
    """kmeansrast'ın KMeans etiketlerinin aynı seed'li kmeans ile birebir olduğunu kod yolunu iki kez
    (uye=merkez / uye=rastgele) koşturmadan, sklearn.KMeans.fit'i sarıp etiketleri yakalayarak sınar."""
    import importlib.util
    from sklearn.cluster import KMeans
    sp = importlib.util.spec_from_file_location("km_denetim", WS / "varyantlar" / "kmeans" / "secim.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    asil = KMeans.fit
    yakala = []

    def sar(self, X, *a, **k):
        o = asil(self, X, *a, **k)
        yakala.append(self.labels_.copy())
        return o

    KMeans.fit = sar
    try:
        ok = True
        for s in S_TAZE:
            yakala.clear(); m._kmeans_sec(havuz, N, s, uye="merkez"); a_ = [x.copy() for x in yakala]
            yakala.clear(); m._kmeans_sec(havuz, N, s, uye="rastgele"); b_ = [x.copy() for x in yakala]
            ok &= len(a_) == len(b_) and all(np.array_equal(x, y) for x, y in zip(a_, b_))
    finally:
        KMeans.fit = asil
    return bool(ok)


if __name__ == "__main__":
    main()
