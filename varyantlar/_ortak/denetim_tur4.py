# -*- coding: utf-8 -*-
"""Tur 4–5 seçim denetimi + H12 aşama 0 (eğitimsiz; CPU: CUDA_VISIBLE_DEVICES="" ile koşulur; model YÜKLENMEZ —
yalnız varyantlar/_ortak/cache MPNet havuz önbelleği). Val/test YALNIZ seçilen∩val/test kesişimi için okunur.

(R) Regresyon (kod değişikliği: kmeans/secim.py `tam=` dalı, rakip_kos.py kayıt/bayraklar):
    rastgele s0–19 (baseline s0–9, K0 s10–19), kmeans s0–19, kmeansrast s10–19 (CR/TREC/AG), vekil8 s0–9 (SST-2/CR/TREC;
    AG önbellek dışı anlık gömme ister → ERTELENDİ, vekil8 kodu değişmedi), tipik8 / kmeanstemiz s10–19 (koşum varsa)
    → koşumların secim.json havuz_idx'i ile BİREBİR.
H12 kmeansvret (aşama 0, s0–19 × 4 veri): τ_v = esik.json; k_v (s10–19 ve s0–9); takaslar; (0c) tek değişken: küme boyları
    ve ebeveyn = kmeans koşumu, takas yalnız tetiklenen seed'de, yeni üye aynı küme, takas ≤ C, takasın dışındaki konumlar
    kmeans ile aynı, tetiklenmeyen seed kmeans ile birebir; skor eşdeğerliği (vekil8 s0–9 aday skorlarının vekil_skor ile
    yeniden hesabı = tani.skorlar; SST-2/CR/TREC); kmeans kümelerinin vekil skorunun rastgele dağılımdaki yüzdeliği.
H11 kmeanstam s10–19 (CR/TREC/AG): 8/sınıf, ∩val=∩test=∅, tani m = |P_c|, k = 8, Jaccard, R5, aynı seed kmeans kesişimi.
H14 N∈{4,16} rastgele/kmeans s10–19 (CR/TREC/AG): N/sınıf tekrarsız, ∩val/test, kmeans alt örneklemi = N=8 kmeans
    (alt_hash), tani k = N, rastgele_16 ⊇ rastgele_8 ve rastgele_4 ⊆ rastgele_8 (rapor), Jaccard, R5.
Kullanım: CUDA_VISIBLE_DEVICES= python denetim_tur4.py [veri ...] → denetim/secim_denetimi_tur4_<veri>.json"""
import hashlib
import importlib.util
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
from denetim_tur2 import tur1_secimleri, jac  # noqa: E402

S_ESKI, S_TAZE, S_TUM = list(range(10)), list(range(10, 20)), list(range(20))


def _mod(dosya, ad=None):
    sp = importlib.util.spec_from_file_location(ad or f"den4_{dosya}", WS / "varyantlar" / dosya / "secim.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _secim_json(varyant, seed):
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}")):
        c, dn = d / "config.json", d / ".done"
        if c.exists() and dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0 \
                and int(json.loads(c.read_text(encoding="utf-8")).get("asama", 3)) == 3:
            return json.loads((d / "secim.json").read_text(encoding="utf-8"))
    return None


def _ahash(a):
    return hashlib.sha1(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()


def main(veriler):
    T = tur1_secimleri()
    km_mod, kvr = _mod("kmeans"), _mod("kmeansvret")
    ozet = {}
    for veri in veriler:
        havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
        val_txt = set(pd.read_parquet(WS / "data" / veri / "val.parquet").text)
        test_txt = set(pd.read_parquet(WS / "data" / veri / "test.parquet").text)
        y = havuz.label.values
        siniflar = sorted(int(c) for c in np.unique(y))
        C = len(siniflar)

        def temel(sel, n):
            sb = y[sel]
            ok = len(sel) == len(set(sel)) == n * C and all((sb == c).sum() == n for c in siniflar)
            t = set(havuz.text.values[sel])
            return ok, len(t & val_txt), len(t & test_txt)

        K, TANI = {}, {}

        def kos(strat, seeds, n=8, anahtar=None):
            f = R.SECIMLER[strat]
            ak = anahtar or strat
            K[ak], TANI[ak] = {}, {}
            tem = []
            for s in seeds:
                K[ak][s] = f(havuz, n, s)
                TANI[ak][s] = getattr(f, "TANI", None)
                tem.append(temel(K[ak][s], n))
            return {"sinif_basina_n_tekrarsiz": all(x[0] for x in tem),
                    "secilen_kesisim_val_toplam": int(sum(x[1] for x in tem)),
                    "secilen_kesisim_test_toplam": int(sum(x[2] for x in tem)),
                    "R5_birebir_ayni_seed_cifti": [(a, b) for a, b in combinations(seeds, 2) if set(K[ak][a]) == set(K[ak][b])],
                    "jaccard_ikili_ort": round(float(np.mean([jac(K[ak][a], K[ak][b]) for a, b in combinations(seeds, 2)])), 4),
                    "secim_sure_sn_maks": max((TANI[ak][s] or {}).get("secim_sure_sn", 0) for s in seeds)}

        def birebir(ak, ad, seeds):
            eks = [s for s in seeds if (ad, s) not in T]
            return {"birebir": all(K[ak][s] == T[(ad, s)] for s in seeds if (ad, s) in T),
                    "karsilastirilan": len(seeds) - len(eks), "kosum_kaydi_eksik_seed": eks}

        r = {}
        # ── (R) regresyon
        kos("rastgele", S_TUM)
        r["R_rastgele"] = {"s0_9_vs_baseline": birebir("rastgele", f"baseline_{veri}", S_ESKI),
                           "s10_19_vs_K0": birebir("rastgele", f"rastgele_taze_{veri}", S_TAZE)}
        kos("kmeans", S_TUM)
        r["R_kmeans_s0_19"] = birebir("kmeans", f"kmeans_{veri}", S_TUM)
        if veri != "sst2":
            kos("kmeansrast", S_TAZE)
            r["R_kmeansrast_s10_19"] = birebir("kmeansrast", f"kmeansrast_{veri}", S_TAZE)
            kos("tipik8", S_TAZE)
            r["R_tipik8_s10_19_kosum_varsa"] = birebir("tipik8", f"tipik8_{veri}", S_TAZE)
        kos("kmeanstemiz", S_TAZE)
        r["R_kmeanstemiz_s10_19_kosum_varsa"] = birebir("kmeanstemiz", f"kmeanstemiz_{veri}", S_TAZE)
        if veri != "agnews":
            kos("vekil8", S_ESKI)
            r["R_vekil8_s0_9"] = birebir("vekil8", f"vekil8_{veri}", S_ESKI)
        else:
            r["R_vekil8_s0_9"] = "ERTELENDİ (AG adayları önbellek dışı → anlık MPNet gömmesi; GPU kısıtı; vekil8 kodu değişmedi)"

        # ── H12 kmeansvret aşama 0
        tau = kvr.tau_al(veri)
        h12 = kos("kmeansvret", S_TUM)
        tv = TANI["kmeansvret"]
        tek_ok, plasebo_ok, boy_ok = True, True, True
        for s in S_TUM:
            km_sel = T.get((f"kmeans_{veri}", s))
            km_tani = (_secim_json(f"kmeans_{veri}", s) or {}).get("tani") or {}
            boy_ok &= tv[s]["kume_boylari"] == {k: v["kume_boylari"] for k, v in km_tani.get("sinif", {}).items()}
            boy_ok &= tv[s]["ebeveyn_havuz_idx"] == km_sel
            sel = K["kmeansvret"][s]
            tk = {d["konum"] for d in tv[s]["takaslar"]}
            tek_ok &= abs(tv[s]["tau"] - round(tau, 6)) < 1e-9
            tek_ok &= tv[s]["n_takas"] <= C and len(tk) == tv[s]["n_takas"]
            tek_ok &= all(d["yeni_kume"] == d["kume"] and d["d"] > 0 for d in tv[s]["takaslar"])
            tek_ok &= all(sel[p] == km_sel[p] for p in range(len(sel)) if p not in tk)
            tek_ok &= (tv[s]["n_takas"] == 0) or tv[s]["tetiklendi"]
            if not tv[s]["tetiklendi"]:
                plasebo_ok &= sel == km_sel
        # skor eşdeğerliği (vekil8 s0–9 adayları)
        esd = None
        if veri != "agnews":
            fark = []
            for s in S_ESKI:
                sj = _secim_json(f"vekil8_{veri}", s)
                for k, A in enumerate(range(8)):
                    Ak = R.SECIMLER["rastgele"](havuz, 8, 1000 + 100 * s + k)
                    fark.append(abs(kvr.vekil_skor(veri, havuz, Ak) - sj["tani"]["skorlar"][k]))
            esd = {"n_aday": len(fark), "maks_mutlak_fark": float(max(fark))}
        else:
            esd = "ERTELENDİ (AG vekil8 adayları önbellek dışı; kmeans kümeleri ve R önbellekte → kmeansvret skoru gömme gerektirmez)"
        dag = json.loads(kvr.ESIK.read_text(encoding="utf-8"))["esik"][veri]
        rast = []
        for d in dag["kaynak_kosumlar"]:
            rast += json.loads((WS / "runs" / d / "secim.json").read_text(encoding="utf-8"))["tani"]["skorlar"]
        rast = np.asarray(rast)
        yuzde = {s: round(float((rast < tv[s]["skor_once"]).mean() * 100), 2) for s in S_TUM}
        h12.update({
            "tau": round(tau, 6),
            "tetiklenen_s10_19": [s for s in S_TAZE if tv[s]["tetiklendi"]],
            "tetiklenen_s0_9": [s for s in S_ESKI if tv[s]["tetiklendi"]],
            "k_v_s10_19": sum(tv[s]["tetiklendi"] for s in S_TAZE),
            "degisen_s10_19": [s for s in S_TAZE if K["kmeansvret"][s] != T.get((f"kmeans_{veri}", s))],
            "n_takas": {s: tv[s]["n_takas"] for s in S_TUM if tv[s]["tetiklendi"]},
            "skor_once": {s: tv[s]["skor_once"] for s in S_TUM},
            "skor_sonra_tetiklenen": {s: tv[s]["skor_sonra"] for s in S_TUM if tv[s]["tetiklendi"]},
            "esik_alti_kalan_tetiklenen": [s for s in S_TUM if tv[s]["tetiklendi"] and tv[s]["skor_sonra"] < tau],
            "kmeans_skor_rastgele_yuzdelik": yuzde,
            "kmeans_skor_yuzdelik_medyan": float(np.median(list(yuzde.values()))),
            "kmeans_alt_1_8_orani_s0_19": round(float(np.mean([tv[s]["tetiklendi"] for s in S_TUM])), 4),
            "0c_tek_degisken": bool(tek_ok), "kume_boylari_ve_ebeveyn_kmeans_ile_ayni": bool(boy_ok),
            "tetiklenmeyen_seedler_kmeans_ile_birebir": bool(plasebo_ok),
            "skor_esdegerligi_vekil8": esd,
            "takaslar": {s: tv[s]["takaslar"] for s in S_TUM if tv[s]["takaslar"]}})
        r["H12_kmeansvret_s0_19"] = h12

        # ── H11 kmeanstam (SST-2 yok)
        if veri != "sst2":
            h11 = kos("kmeanstam", S_TAZE)
            tt = TANI["kmeanstam"]
            P = {c: int((y[gomme.yukle(veri)["ana_idx"]] == c).sum()) for c in siniflar}
            h11.update({"m_eq_P": all(tt[s]["sinif"][str(c)]["m"] == P[c] == tt[s]["sinif"][str(c)]["P"]
                                      for s in S_TAZE for c in siniflar),
                        "k_eq_8": all(tt[s]["k"] == 8 for s in S_TAZE), "P": P,
                        "kmeans_ayni_seed_kesisim": [len(set(K["kmeanstam"][s]) & set(K["kmeans"][s])) for s in S_TAZE]})
            r["H11_kmeanstam_s10_19"] = h11

            # ── H14 N ∈ {4, 16}
            for n in (4, 16):
                hr = kos("rastgele", S_TAZE, n=n, anahtar=f"rastgele_n{n}")
                hk = kos("kmeans", S_TAZE, n=n, anahtar=f"kmeans_n{n}")
                alt_ok, k_ok = True, True
                for s in S_TAZE:
                    _, t8, a8 = km_mod._kmeans_sec(havuz, 8, s, uye="merkez", don_ara=True)
                    _, tn, an = km_mod._kmeans_sec(havuz, n, s, uye="merkez", don_ara=True)
                    alt_ok &= all(_ahash(a8[c]["alt"]) == _ahash(an[c]["alt"]) for c in siniflar)
                    alt_ok &= an_eq(K[f"kmeans_n{n}"][s], an)
                    k_ok &= all(len(tn["sinif"][str(c)]["kume_boylari"]) == n for c in siniflar)
                ic = [set(K[f"rastgele_n{n}"][s]) >= set(T[(f"rastgele_taze_{veri}", s)]) if n == 16 else
                      set(K[f"rastgele_n{n}"][s]) <= set(T[(f"rastgele_taze_{veri}", s)]) for s in S_TAZE]
                hk.update({"alt_orneklem_N8_kmeans_ile_ayni": bool(alt_ok), "tani_k_eq_N": bool(k_ok)})
                hr.update({"icicelik_vs_N8_K0": f"{sum(ic)}/{len(ic)}" + (" (⊇)" if n == 16 else " (⊆)")})
                r[f"H14_rastgele_n{n}_s10_19"] = hr
                r[f"H14_kmeans_n{n}_s10_19"] = hk

        out = WS / "varyantlar" / "_ortak" / "denetim" / f"secim_denetimi_tur4_{veri}.json"
        out.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()),
                       encoding="utf-8")
        ozet[veri] = r
        print(f"[denetim_tur4] {veri} → {out.name}", flush=True)
    return ozet


def an_eq(sel, ara):
    """seçimin her konumu ara[c]['alt'] içinde (alt örneklemden seçildi)"""
    tum = set()
    for c in ara:
        tum |= {int(x) for x in ara[c]["alt"]}
    return all(int(i) in tum for i in sel)


if __name__ == "__main__":
    main(sys.argv[1:] or ["sst2", "cr", "trec", "agnews"])
