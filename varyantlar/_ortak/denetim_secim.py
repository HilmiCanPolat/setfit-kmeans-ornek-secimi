# -*- coding: utf-8 -*-
"""Tur 1 seçim denetimi (eğitimsiz): seed bağlılığı, sınıf başına 8, H01 değişim sayısı, H02 adaylar, H03 Jaccard.
Kullanım: python denetim_secim.py [veri ...]  → varyantlar/_ortak/denetim/secim_denetimi_<veri>.json
Yalnız havuz; val/test okunmaz."""
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import rakip_kos as R  # noqa: E402

SEEDS = list(range(10))
N = 8


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def main(veriler):
    out_dir = Path(__file__).resolve().parent / "denetim"
    out_dir.mkdir(exist_ok=True)
    for veri in veriler:
        havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
        C = havuz.label.nunique()
        rap = {"veri": veri, "C": C}
        kume = {}
        for strat in ["rastgele", "temiz10", "temizrast10", "vekil8", "kmeans"]:
            f = R.SECIMLER[strat]
            kume[strat], tani, sure = {}, {}, []
            for s in SEEDS:
                t0 = time.time()
                sel = f(havuz, N, s)
                sure.append(time.time() - t0)
                kume[strat][s] = sel
                tani[s] = getattr(f, "TANI", None)
                sb = havuz.label.values[sel]
                assert len(sel) == len(set(sel)) == N * C, (strat, s, len(sel))
                assert all((sb == c).sum() == N for c in np.unique(havuz.label.values)), (strat, s)
            tekrar = f(havuz, N, 0)
            r = {"ayni_seed_ayni_kume": tekrar == kume[strat][0],
                 "farkli_seed_farkli_kume": all(set(kume[strat][a]) != set(kume[strat][b]) for a, b in combinations(SEEDS, 2)),
                 "sinif_basina_8": True,
                 "jaccard_ikili_ort": float(np.mean([jac(kume[strat][a], kume[strat][b]) for a, b in combinations(SEEDS, 2)])),
                 "jaccard_ikili_maks": float(np.max([jac(kume[strat][a], kume[strat][b]) for a, b in combinations(SEEDS, 2)])),
                 "jaccard_s0_s1": jac(kume[strat][0], kume[strat][1]),
                 "jaccard_vs_ebeveyn_ort": float(np.mean([jac(kume[strat][s], kume["rastgele"][s]) for s in SEEDS])),
                 "secim_sure_sn_ort": round(float(np.mean(sure)), 2), "secim_sure_sn_maks": round(float(np.max(sure)), 2)}
            if strat in ("temiz10", "temizrast10"):
                nd = [tani[s]["n_degisen"] for s in SEEDS]
                ni = [tani[s]["n_isaretli"] for s in SEEDS]
                # değişmeyen konumlar ebeveynle aynı; değişen sayısı = ebeveynden farklı konum sayısı
                fark = [sum(1 for x, y in zip(kume[strat][s], kume["rastgele"][s]) if x != y) for s in SEEDS]
                assert fark == nd, (strat, fark, nd)
                for s in SEEDS:
                    for d in tani[s]["degisim"]:
                        assert int(havuz.label.values[d["yeni_idx"]]) == d["sinif"]
                        assert d["yeni_marj"] >= tani[s]["tau"][str(d["sinif"])]
                r.update({"n_isaretli": ni, "n_degisen": nd, "n_degisen_ort": float(np.mean(nd)),
                          "hic_degismeyen_seed": [s for s in SEEDS if nd[s] == 0], "tau": tani[0]["tau"],
                          "anlik_gomulen": [tani[s]["anlik_gomulen"] for s in SEEDS]})
            if strat == "vekil8":
                r.update({"secilen_k": [tani[s]["secilen_k"] for s in SEEDS],
                          "aday_seedleri_s0": tani[0]["aday_seedleri"],
                          "ebeveyn_kesisim_toplam": int(sum(sum(tani[s]["ebeveyn_kesisim"]) for s in SEEDS)),
                          "secilen_skor": [round(tani[s]["secilen_skor"], 4) for s in SEEDS],
                          "skor_ort": [round(tani[s]["skor_ort"], 4) for s in SEEDS]})
                tum = set()
                for s in SEEDS:
                    tum |= set(tani[s]["aday_seedleri"])
                r["aday_seed_cakisma_yok"] = len(tum) == 8 * len(SEEDS) and not (tum & set(range(20)))
            rap[strat] = r
        rap["kollar_ayni_kume_s0"] = {f"{a}~{b}": set(kume[a][0]) == set(kume[b][0])
                                       for a, b in combinations(kume, 2)}
        (out_dir / f"secim_denetimi_{veri}.json").write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(rap, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["sst2", "cr", "trec", "agnews"])
