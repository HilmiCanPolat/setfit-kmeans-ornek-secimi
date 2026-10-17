# -*- coding: utf-8 -*-
"""Tur 3 seçim denetimi (eğitimsiz; GPU gerekmez — CUDA_VISIBLE_DEVICES="" ile CPU'da koşulur,
AG News'te yalnız birkaç önbellek dışı örnek CPU'da anında gömülür).

(R) Regresyon (kod değişikliği kmeans/secim.py'de): kmeans s0–19, kmeansrast s10–19 (CR/TREC/AG), temiz10 s0–9,
    vekil8 s0–9, rastgele s0–19 → koşumların secim.json havuz_idx'i ile BİREBİR.
H07 temiz10 s10–19 (4 veri): 8/sınıf, tekrarsız, ∩val=∩test=∅, seed'ler farklı küme, ebeveyn_havuz_idx = K0 aynı seed,
    değişen konumlar = işaretli konumlar.
H09 belirsiz4 s10–19 (4 veri): + her sınıfta ilk 4 konum = K0 aynı seed; BT seçimleri ∉ B; BT seçimleri bağımsız
    yeniden hesapta sınıfın en küçük 4 BT'si; işaretli oranı (temiz10 τ_c; mekanizma tanısı).
H08 kmeanstemiz s10–19 (4 veri): + (0c) küme boyları = kmeans koşumu tani, işaretsiz konumlar kmeans ile aynı,
    değişen = işaretli (− yedeksiz), yeni üye aynı kümede ve işaretsiz; işaret=0 seed'lerde kmeans ile birebir;
    ön-tanı: işaret oranı, değişen seed'ler.
H10 tipik8 s10–19 (CR/TREC/AG): + alt örneklem = aynı seed kmeans alt örneklemi (alt_hash), seçilen = alt örneklem
    merkezine en yakın 8; ikili Jaccard, kmeans ile aynı seed kesişimi; iki seed birebir aynı küme yok (R5).
Kullanım: CUDA_VISIBLE_DEVICES= python denetim_tur3.py [veri ...] → denetim/secim_denetimi_tur3_<veri>.json
Val/test YALNIZ kesişim denetimi için okunur (seçimde kullanılmaz)."""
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
from denetim_tur2 import tur1_secimleri, jac  # noqa: E402  (tüm aşama-3 rc=0 koşumlarının secim.json'u)

N = 8
S_ESKI, S_TAZE, S_TUM = list(range(10)), list(range(10, 20)), list(range(20))


def _mod(dosya):
    sp = importlib.util.spec_from_file_location(f"den3_{dosya}", WS / "varyantlar" / dosya / "secim.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def temel(havuz, sel, val_txt, test_txt):
    sb = havuz.label.values[sel]
    ok = len(sel) == len(set(sel)) == N * havuz.label.nunique() and all(
        (sb == c).sum() == N for c in np.unique(havuz.label.values))
    t = set(havuz.text.values[sel])
    return ok, len(t & val_txt), len(t & test_txt)


def main(veriler):
    T = tur1_secimleri()
    km_mod, t10 = _mod("kmeans"), _mod("temiz10")
    for veri in veriler:
        havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
        val_txt = set(pd.read_parquet(WS / "data" / veri / "val.parquet").text)
        test_txt = set(pd.read_parquet(WS / "data" / veri / "test.parquet").text)
        y = havuz.label.values
        K, TANI = {}, {}

        def kos(strat, seeds):
            f = R.SECIMLER[strat]
            K[strat], TANI[strat] = {}, {}
            tem = []
            for s in seeds:
                K[strat][s] = f(havuz, N, s)
                TANI[strat][s] = getattr(f, "TANI", None)
                tem.append(temel(havuz, K[strat][s], val_txt, test_txt))
            return {"sinif_basina_8_tekrarsiz": all(x[0] for x in tem),
                    "secilen_kesisim_val_toplam": int(sum(x[1] for x in tem)),
                    "secilen_kesisim_test_toplam": int(sum(x[2] for x in tem)),
                    "farkli_seed_farkli_kume": all(set(K[strat][a]) != set(K[strat][b]) for a, b in combinations(seeds, 2)),
                    "jaccard_ikili_ort": round(float(np.mean([jac(K[strat][a], K[strat][b]) for a, b in combinations(seeds, 2)])), 4),
                    "secim_sure_sn_maks": max((TANI[strat][s] or {}).get("secim_sure_sn", 0) for s in seeds)}

        def birebir(strat, ad, seeds):
            eks = [s for s in seeds if T.get((ad, s)) is None]
            return {"birebir": all(K[strat][s] == T[(ad, s)] for s in seeds if (ad, s) in T),
                    "karsilastirilan": len(seeds) - len(eks), "koşum_kaydi_eksik_seed": eks}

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
        kos("vekil8", S_ESKI)
        r["R_vekil8_s0_9"] = birebir("vekil8", f"vekil8_{veri}", S_ESKI)

        # ── H07 temiz10 s0–19 (s0–9 regresyon + s10–19 yeni)
        kos("temiz10", S_ESKI)
        r["R_temiz10_s0_9"] = birebir("temiz10", f"temiz10_{veri}", S_ESKI)
        h7 = kos("temiz10", S_TAZE)
        tn = TANI["temiz10"]
        h7.update({
            "ebeveyn_K0_ile_ayni": all(tn[s]["ebeveyn_havuz_idx"] == T.get((f"rastgele_taze_{veri}", s)) for s in S_TAZE),
            "degisen_eq_isaretli": all(tn[s]["degisen_konumlar"] == tn[s]["isaretli_konumlar"] for s in S_TAZE),
            "n_isaretli": [tn[s]["n_isaretli"] for s in S_TAZE],
            "isaretli0_seedler_K0_ile_birebir": all(K["temiz10"][s] == T.get((f"rastgele_taze_{veri}", s))
                                                    for s in S_TAZE if tn[s]["n_isaretli"] == 0),
            "anlik_gomulen_toplam": int(sum(tn[s]["anlik_gomulen"] for s in S_TAZE))})
        r["H07_temiz10_s10_19"] = h7

        # τ_c (mekanizma tanısı için; temiz10 tanımı)
        z = gomme.yukle(veri)
        M, siniflar, RE, ry = gomme.sinif_merkezleri(veri, havuz)
        rmarj = t10._marj(RE, ry, M, siniflar)
        tau = {c: float(np.percentile(rmarj[ry == c], t10.Q)) for c in siniflar}

        # ── H09 belirsiz4
        from sklearn.linear_model import LogisticRegression
        h9 = kos("belirsiz4", S_TAZE)
        tb = TANI["belirsiz4"]
        on_ok, bt_ok, bt_disi_B, isr, lrR, jk0 = True, True, True, [], [], []
        for s in S_TAZE:
            k0 = T.get((f"rastgele_taze_{veri}", s))
            sel = K["belirsiz4"][s]
            ok_s = tb[s]["ebeveyn_havuz_idx"] == k0
            for c in siniflar:
                for p in tb[s]["onyukleme_konumlar"][str(c)]:
                    ok_s &= sel[p] == k0[p]
            on_ok &= ok_s
            B = tb[s]["onyukleme_idx"]
            bt_secim = [sel[p] for c in siniflar for p in tb[s]["bt_konumlar"][str(c)]]
            bt_disi_B &= not (set(bt_secim) & set(B))
            # bağımsız yeniden hesap (aynı tanım)
            E_B, _ = gomme.gom(veri, havuz, B)
            lr = LogisticRegression(max_iter=1000).fit(E_B, y[B])
            ana = z["ana_idx"]
            ad = ana[~np.isin(ana, B)]
            P = np.sort(lr.predict_proba(z["emb"][[z["konum"][int(i)] for i in ad]]), axis=1)
            bt = P[:, -1] - P[:, -2]
            for c in siniflar:
                mk = np.flatnonzero(y[ad] == c)
                beklenen = set(int(ad[t]) for t in mk[np.lexsort((ad[mk], bt[mk]))][:N // 2])
                bt_ok &= beklenen == set(sel[p] for p in tb[s]["bt_konumlar"][str(c)])
            E_bt, _ = gomme.gom(veri, havuz, bt_secim)
            mb = t10._marj(E_bt, y[bt_secim], M, siniflar)
            isr.append(float(np.mean([mb[i] < tau[int(y[bt_secim[i]])] for i in range(len(bt_secim))])))
            lrR.append(tb[s]["lr_R_dogruluk"])
            jk0.append(jac(sel, k0))
        h9.update({"onyukleme_K0_ile_ayni": bool(on_ok), "bt_secimleri_B_disinda": bool(bt_disi_B),
                   "bt_en_kucuk4_bagimsiz_hesapla_ayni": bool(bt_ok),
                   "bt_isaretli_orani_ort": round(float(np.mean(isr)), 4), "bt_isaretli_orani": [round(x, 3) for x in isr],
                   "lr_R_dogruluk": lrR, "jaccard_vs_K0_ort": round(float(np.mean(jk0)), 4),
                   "anlik_gomulen_toplam": int(sum(tb[s]["anlik_gomulen"] for s in S_TAZE))})
        r["H09_belirsiz4_s10_19"] = h9

        # ── H08 kmeanstemiz
        h8 = kos("kmeanstemiz", S_TAZE)
        tk = TANI["kmeanstemiz"]
        boy_ok, isaretsiz_ok, deg_ok, kume_ok, plasebo_ok = True, True, True, True, True
        for s in S_TAZE:
            km_sel = T.get((f"kmeans_{veri}", s))
            km_run_tani = json.loads(_secim_json(f"kmeans_{veri}", s).read_text(encoding="utf-8"))["tani"]
            boy_ok &= tk[s]["kume_boylari"] == {k: v["kume_boylari"] for k, v in km_run_tani["sinif"].items()}
            boy_ok &= tk[s]["ebeveyn_havuz_idx"] == km_sel
            sel = K["kmeanstemiz"][s]
            isr_s = set(tk[s]["isaretli_konumlar"])
            isaretsiz_ok &= all(sel[p] == km_sel[p] for p in range(len(sel)) if p not in isr_s)
            deg_ok &= set(tk[s]["degisen_konumlar"]) == isr_s - set(tk[s]["yedeksiz"])
            kume_ok &= all(d["yeni_kume"] == d["kume"] and d["yeni_marj"] >= tk[s]["tau"][str(d["sinif"])]
                           for d in tk[s]["degisim"])
            if tk[s]["n_isaretli"] == 0:
                plasebo_ok &= sel == km_sel
        h8.update({"kume_boylari_ve_ebeveyn_kmeans_ile_ayni": bool(boy_ok), "isaretsiz_konumlar_kmeans_ile_ayni": bool(isaretsiz_ok),
                   "degisen_eq_isaretli_eksi_yedeksiz": bool(deg_ok), "yeni_uye_ayni_kumede_isaretsiz": bool(kume_ok),
                   "isaretli0_seedler_kmeans_ile_birebir": bool(plasebo_ok),
                   "n_isaretli": [tk[s]["n_isaretli"] for s in S_TAZE], "n_degisen": [tk[s]["n_degisen"] for s in S_TAZE],
                   "yedeksiz_toplam": int(sum(len(tk[s]["yedeksiz"]) for s in S_TAZE)),
                   "isaret_orani_ort": round(float(np.mean([tk[s]["isaret_orani"] for s in S_TAZE])), 4),
                   "degisen_seedler": [s for s in S_TAZE if tk[s]["n_degisen"] > 0],
                   "kmeansten_farkli_kume": [set(K["kmeanstemiz"][s]) != set(T.get((f"kmeans_{veri}", s))) for s in S_TAZE]})
        r["H08_kmeanstemiz_s10_19"] = h8

        # ── H10 tipik8 (SST-2 yok)
        if veri != "sst2":
            h10 = kos("tipik8", S_TAZE)
            tt = TANI["tipik8"]
            alt_ok, top_ok, kes = True, True, []
            for s in S_TAZE:
                _, _, ara = km_mod._kmeans_sec(havuz, N, s, uye="merkez", don_ara=True)
                sel = K["tipik8"][s]
                for i, c in enumerate(siniflar):
                    alt = ara[c]["alt"]
                    alt_ok &= hashlib.sha1(np.asarray(alt, dtype=np.int64).tobytes()).hexdigest() == tt[s]["sinif"][str(c)]["alt_hash"]
                    E = z["emb"][[z["konum"][int(x)] for x in alt]]
                    mu = E.mean(0); mu /= np.linalg.norm(mu)
                    top_ok &= sel[i * N:(i + 1) * N] == [int(alt[t]) for t in np.argsort(-(E @ mu), kind="stable")[:N]]
                kes.append(len(set(sel) & set(T.get((f"kmeans_{veri}", s)))))
            h10.update({"alt_orneklem_kmeans_ile_ayni": bool(alt_ok), "secilen_alt_merkezine_en_yakin8": bool(top_ok),
                        "kmeans_ayni_seed_kesisim": kes,
                        "R5_birebir_ayni_seed_cifti": [(a, b) for a, b in combinations(S_TAZE, 2)
                                                       if set(K["tipik8"][a]) == set(K["tipik8"][b])]})
            r["H10_tipik8_s10_19"] = h10

        out = Path(__file__).resolve().parent / "denetim" / f"secim_denetimi_tur3_{veri}.json"
        out.write_text(json.dumps({"_aciklama": __doc__, veri: r}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(veri, json.dumps(r, ensure_ascii=False, default=str), flush=True)
        gomme._model_birak()


def _secim_json(varyant, seed):
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}")):
        c = d / "config.json"
        if c.exists() and (d / ".done").exists() and (d / "secim.json").exists():
            cfg = json.loads(c.read_text(encoding="utf-8"))
            if cfg["varyant"] == varyant and int(cfg["seed"]) == seed and int(cfg.get("asama", 3)) == 3:
                return d / "secim.json"
    raise FileNotFoundError(f"{varyant} s{seed}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["sst2", "cr", "trec", "agnews"])
