"""K3.5 hata analizi — secilen kume ozellikleri x val dogrulugu, sinif kirilimi, kalibrasyon, hiz/bellek.

Girdi : runs/*_<varyant>_<veri>_s<k>/{metrics.json, secim.json, preds_val.csv}, data/<veri>/{pool,val}.parquet,
        sonuclar/analiz_cache/gomme_<veri>.npz (analiz_gomme.py; egitim-oncesi govde gommeleri).
Cikti : sonuclar/hata-kirilim.csv (veya --csv), stdout (tum sayilar buradan).
TEST'E DOKUNMAZ (test_kilitli.* okunmaz).
Kullanim: python analiz_hata_kirilim.py [--varyant baseline] [--csv yol] [--detay]
K5'te kazanan varyant icin ayni betik --varyant <ad> ile kosar (once/sonra). Not: varyantin sectigi
ornekler gomme onbelleginde yoksa analiz_gomme.py'nin o varyanti da kapsayacak sekilde genisletilmesi gerekir.
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix

WS = Path(__file__).resolve().parents[1]
VERILER = ["sst2", "cr", "trec", "agnews"]
SINIF_AD = {
    "sst2": ["negative", "positive"], "cr": ["negative", "positive"],
    "trec": ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"],
    "agnews": ["World", "Sports", "Business", "Sci/Tech"],
}
K_KNN = 10
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 95)


def kosumlar(varyant, veri):
    out = {}
    for d in sorted((WS / "runs").glob(f"*_{varyant}_{veri}_s*")):
        m = re.search(r"_s(\d+)$", d.name)
        if m and (d / "metrics.json").exists() and (d / "secim.json").exists():
            out[int(m.group(1))] = d
    return out


def ece(conf, dogru, nb=15):
    kenar = np.linspace(0, 1, nb + 1); e = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return e


def ornek_ozellik(veri, pool, G):
    """Secilen her havuz ornegi icin: uzunluk, tipiklik, marj, kNN yogunlugu, kNN etiket uyumu."""
    ref_idx, ref_emb = G["ref_idx"], G["ref_emb"]
    ref_y = pool.label.values[ref_idx]
    C = len(SINIF_AD[veri])
    mer = np.stack([ref_emb[ref_y == c].mean(0) for c in range(C)])
    mer /= np.linalg.norm(mer, axis=1, keepdims=True)
    sel_idx, sel_emb = G["sel_idx"], G["sel_emb"]
    S = sel_emb @ ref_emb.T  # (n_sel, n_ref)
    ayni = sel_idx[:, None] == ref_idx[None, :]
    S = np.where(ayni, -np.inf, S)  # kendini dislama
    top = np.argsort(-S, axis=1)[:, :K_KNN]
    rows = []
    for i, pi in enumerate(sel_idx):
        y = int(pool.label.values[pi])
        cm = sel_emb[i] @ mer.T
        komsu_y = ref_y[top[i]]
        rows.append(dict(havuz_idx=int(pi), label=y, uzunluk=len(str(pool.text.values[pi]).split()),
                         tipiklik=float(cm[y]), marj=float(cm[y] - np.max(np.delete(cm, y))),
                         yogunluk=float(np.mean(S[i, top[i]])),
                         knn_ayni_oran=float(np.mean(komsu_y == y)),
                         metin=str(pool.text.values[pi])))
    return pd.DataFrame(rows).set_index("havuz_idx"), mer


def kume_ozellik(veri, sec, ety, OZ, G, mer, pool, val_y):
    C = len(SINIF_AD[veri])
    pos = {int(p): i for i, p in enumerate(G["sel_idx"])}
    E = np.stack([G["sel_emb"][pos[p]] for p in sec]); y = np.array(ety)
    oz = OZ.loc[sec]
    ref_emb, ref_idx = G["ref_emb"], G["ref_idx"]; ref_y = pool.label.values[ref_idx]
    maske = ~np.isin(ref_idx, sec)  # proxy'lerde secilenler disarida
    f = {}
    f["uzunluk_ort"] = oz.uzunluk.mean(); f["uzunluk_std"] = oz.uzunluk.std()
    f["uzunluk_z"] = (oz.uzunluk.mean() - pool.text.str.split().str.len().mean()) / pool.text.str.split().str.len().std()
    f["tipiklik_ort"] = oz.tipiklik.mean(); f["tipiklik_min"] = oz.tipiklik.min()
    f["marj_ort"] = oz.marj.mean(); f["n_marj_negatif"] = int((oz.marj < 0).sum())
    f["yogunluk_ort"] = oz.yogunluk.mean(); f["yogunluk_min"] = oz.yogunluk.min()
    f["n_knn_uyumsuz"] = int((oz.knn_ayni_oran < 0.5).sum())
    # sinif ici cesitlilik ve kapsama
    ces, kap = [], []
    smer = []
    for c in range(C):
        Ec = E[y == c]
        Sc = Ec @ Ec.T; iu = np.triu_indices(len(Ec), 1)
        ces.append(float(np.mean(1 - Sc[iu])))
        Rc = ref_emb[(ref_y == c) & maske]
        kap.append(float(np.mean(np.max(Rc @ Ec.T, axis=1))))
        m = Ec.mean(0); smer.append(m / np.linalg.norm(m))
    smer = np.stack(smer)
    f["cesitlilik_ic"] = np.mean(ces); f["kapsama"] = np.mean(kap); f["kapsama_min_sinif"] = np.min(kap)
    MM = smer @ smer.T; iu = np.triu_indices(C, 1)
    f["merkez_ayrim"] = float(np.mean(1 - MM[iu])); f["merkez_ayrim_min"] = float(np.min(1 - MM[iu]))
    f["merkez_hiza"] = float(np.mean(np.sum(smer * mer, axis=1)))  # secilen sinif merkezi ~ havuz merkezi
    SS = E @ E.T; np.fill_diagonal(SS, -1)
    f["max_ikili_benzerlik"] = float(SS.max())
    # egitim-oncesi vekil dogruluklar (yalniz havuz: secim stratejisine acik bilgi)
    Rm, ym = ref_emb[maske], ref_y[maske]
    f["vekil_ncm_havuz"] = float(np.mean(np.argmax(Rm @ smer.T, axis=1) == ym))
    lr = LogisticRegression(max_iter=1000).fit(E, y)
    f["vekil_lr_havuz"] = float(np.mean(lr.predict(Rm) == ym))
    # tani amacli (val gorur — strateji girdisi OLAMAZ)
    f["tani_lr_val"] = float(np.mean(lr.predict(G["val_emb"]) == val_y))
    return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--varyant", default="baseline")
    ap.add_argument("--csv", default=str(WS / "sonuclar" / "hata-kirilim.csv")); ap.add_argument("--detay", action="store_true")
    a = ap.parse_args()
    satirlar, kar = [], {}
    for veri in VERILER:
        pool = pd.read_parquet(WS / "data" / veri / "pool.parquet"); val = pd.read_parquet(WS / "data" / veri / "val.parquet")
        G = dict(np.load(WS / "sonuclar" / "analiz_cache" / f"gomme_{veri}.npz"))
        OZ, mer = ornek_ozellik(veri, pool, G)
        C = len(SINIF_AD[veri]); cmt = np.zeros((C, C), int)
        for s, d in sorted(kosumlar(a.varyant, veri).items()):
            M = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            S = json.loads((d / "secim.json").read_text(encoding="utf-8"))
            P = pd.read_csv(d / "preds_val.csv")
            sec = [int(i) for i in S["havuz_idx"]]
            assert all(int(pool.label.values[i]) == e for i, e in zip(sec, S["etiketler"])), "etiket uyusmazligi"
            r = dict(veri=veri, seed=s, run=d.name, val_acc=M["val_accuracy"], val_macro_f1=M["val_macro_f1"],
                     sinif_basina=json.dumps(S.get("sinif_basina")),
                     dengeli=int(len(set(S["sinif_basina"].values())) == 1 and list(S["sinif_basina"].values())[0] == S["n_shot"]),
                     egitim_sn=M.get("egitim_sure_sn"), toplam_sn=M.get("toplam_sure_sn"),
                     vram_egitim_mb=M.get("max_vram_egitim_mb"), vram_ayrilan_mb=M.get("max_vram_ayrilan_mb"))
            pr = P[[f"proba_{c}" for c in range(C)]].values; yv = P.label.values; pv = P.pred.values
            assert np.array_equal(yv, val.label.values)
            r["acc_kontrol"] = float(np.mean(pv == yv))
            conf = pr.max(1); r["ece"] = ece(conf, (pv == yv).astype(float)); r["guven_ort"] = conf.mean()
            r["guven_dogru"] = conf[pv == yv].mean(); r["guven_yanlis"] = conf[pv != yv].mean() if (pv != yv).any() else np.nan
            r["auc"] = roc_auc_score(yv, pr[:, 1]) if C == 2 else roc_auc_score(yv, pr, multi_class="ovr", average="macro")
            if C == 2:  # tani: val'de en iyi esik (oracle) -> hata esik/yanlilik mi temsil mi?
                th = np.unique(pr[:, 1]); accs = [np.mean((pr[:, 1] >= t).astype(int) == yv) for t in th]
                r["tani_oracle_esik_acc"] = float(np.max(accs)); r["pozitif_tahmin_orani"] = float(np.mean(pv == 1))
            for c in range(C):
                r[f"acc_s{c}_{SINIF_AD[veri][c]}"] = M["alt_grup"].get(f"sinif_{c}")
            r.update(kume_ozellik(veri, sec, S["etiketler"], OZ, G, mer, pool, val.label.values))
            cmt += confusion_matrix(yv, pv, labels=list(range(C)))
            satirlar.append(r)
        kar[veri] = (cmt, OZ)
    df = pd.DataFrame(satirlar)
    df.to_csv(a.csv, index=False, float_format="%.4f")
    print(f"[yazildi] {a.csv} ({len(df)} satir)")

    print("\n=== 0. Denge kontrolu (secim.json sinif_basina) ===")
    print(df.groupby("veri")[["dengeli"]].agg(["sum", "count"]).to_string())
    print("acc_kontrol == val_acc:", bool(np.allclose(df.acc_kontrol, df.val_acc)))

    print("\n=== 1. Seed varyansi ===")
    g = df.groupby("veri").val_acc
    print(pd.DataFrame(dict(ort=g.mean(), std=g.std(), min=g.min(), max=g.max(), aralik=g.max() - g.min(),
                            medyan=g.median())).round(4).to_string())
    for veri in VERILER:
        d = df[df.veri == veri].sort_values("val_acc")
        mu, sd = d.val_acc.mean(), d.val_acc.std()
        print(f"{veri}: siralama (seed:acc) ", ", ".join(f"s{int(x.seed)}:{x.val_acc:.4f}" for x in d.itertuples()))
        lo = d.iloc[0]; diger = d.iloc[1:]
        print(f"  en kotu s{int(lo.seed)} z={(lo.val_acc - mu) / sd:.2f}; digerlerinin ort={diger.val_acc.mean():.4f} std={diger.val_acc.std():.4f}")

    oz_kol = ["uzunluk_ort", "uzunluk_std", "uzunluk_z", "tipiklik_ort", "tipiklik_min", "marj_ort", "n_marj_negatif",
              "yogunluk_ort", "yogunluk_min", "n_knn_uyumsuz", "cesitlilik_ic", "kapsama", "kapsama_min_sinif",
              "merkez_ayrim", "merkez_ayrim_min", "merkez_hiza", "max_ikili_benzerlik", "vekil_ncm_havuz", "vekil_lr_havuz", "tani_lr_val"]
    print("\n=== 2. Kume ozellikleri vs val_acc: veri ici Spearman rho (p) n=10 ===")
    tab = {}
    for veri in VERILER:
        d = df[df.veri == veri]
        tab[veri] = {k: spearmanr(d[k], d.val_acc) for k in oz_kol}
    out = pd.DataFrame({v: {k: f"{tab[v][k][0]:+.2f} ({tab[v][k][1]:.2f})" for k in oz_kol} for v in VERILER})
    # havuzlanmis: veri ici z-skor (rank) sonra Spearman n=40
    dz = df.copy()
    for k in oz_kol + ["val_acc"]:
        dz[k] = dz.groupby("veri")[k].transform(lambda x: (x - x.mean()) / (x.std() if x.std() > 0 else 1))
    out["havuz_n40"] = [f"{spearmanr(dz[k], dz.val_acc)[0]:+.2f} ({spearmanr(dz[k], dz.val_acc)[1]:.3f})" for k in oz_kol]
    out["ort_rho"] = [f"{np.nanmean([tab[v][k][0] for v in VERILER]):+.2f}" for k in oz_kol]
    out["isaret+"] = [sum(tab[v][k][0] > 0 for v in VERILER) for k in oz_kol]
    print(out.to_string())

    print("\n=== 2b. Ozellik ort (veri bazinda) ===")
    print(df.groupby("veri")[oz_kol].mean().T.round(4).to_string())

    print("\n=== 3. Sinif bazinda kirilim ===")
    for veri in VERILER:
        d = df[df.veri == veri]; ks = [c for c in df.columns if c.startswith("acc_s") and d[c].notna().all()]
        print(f"-- {veri} sinif dogrulugu (seed'ler arasi) --")
        print(pd.DataFrame(dict(ort=d[ks].mean(), std=d[ks].std(), min=d[ks].min(), max=d[ks].max())).round(4).to_string())
        cmt, _ = kar[veri]
        cmn = cmt / cmt.sum(1, keepdims=True)
        print(f"   karisiklik (10 seed toplam, satir=gercek, satir-normalize):")
        print(pd.DataFrame(cmn, index=SINIF_AD[veri], columns=SINIF_AD[veri]).round(3).to_string())
        off = [(cmt[i, j], SINIF_AD[veri][i], SINIF_AD[veri][j]) for i in range(len(cmt)) for j in range(len(cmt)) if i != j]
        tot = cmt.sum() - np.trace(cmt)
        print("   en buyuk karisikliklar (gercek->tahmin, hata kutlesi payi):",
              "; ".join(f"{a}->{b}: {n} ({n / tot:.1%})" for n, a, b in sorted(off, reverse=True)[:4]))

    print("\n=== 4. Kalibrasyon ===")
    kc = ["ece", "guven_ort", "guven_dogru", "guven_yanlis", "auc", "val_acc"]
    print(df.groupby("veri")[kc].agg(["mean", "std"]).round(4).to_string())
    for veri in VERILER:
        d = df[df.veri == veri]
        print(f"  {veri}: spearman(ece, val_acc)={spearmanr(d.ece, d.val_acc)[0]:+.2f}  spearman(auc, val_acc)={spearmanr(d.auc, d.val_acc)[0]:+.2f}")
    b = df[df.veri.isin(["sst2", "cr"])][["veri", "seed", "val_acc", "auc", "tani_oracle_esik_acc", "pozitif_tahmin_orani"]]
    print("  ikili: oracle-esik acc ve pozitif tahmin orani (val pozitif orani: sst2 444/872=0.509, cr 215/338=0.636)")
    print(b.round(4).to_string(index=False))

    print("\n=== 5. Hiz / bellek ===")
    print(df.groupby("veri")[["egitim_sn", "toplam_sn", "vram_egitim_mb", "vram_ayrilan_mb"]].agg(["mean", "min", "max"]).round(1).to_string())

    print("\n=== 6. En kotu 2 vs en iyi 2 seed (veri basina) ===")
    sk = ["seed", "val_acc", "uzunluk_ort", "tipiklik_ort", "marj_ort", "n_marj_negatif", "yogunluk_ort", "n_knn_uyumsuz",
          "cesitlilik_ic", "kapsama", "merkez_ayrim", "merkez_hiza", "vekil_lr_havuz", "tani_lr_val"]
    for veri in VERILER:
        d = df[df.veri == veri].sort_values("val_acc")
        print(f"-- {veri} --"); print(pd.concat([d.head(2), d.tail(2)])[sk].round(4).to_string(index=False))
        print("   10-seed ort:", d[sk[1:]].mean().round(4).to_dict())

    if a.detay:
        print("\n=== 7. Ornek duzeyi: CR s8 ve karsilastirma seed'leri ===")
        _, OZ = kar["cr"]
        for veri in VERILER:
            d = df[df.veri == veri].sort_values("val_acc")
            _, OZ = kar[veri]
            secim = [d.iloc[0], d.iloc[-1]]
            for row in secim:
                S = json.loads((WS / "runs" / row.run / "secim.json").read_text(encoding="utf-8"))
                t = OZ.loc[[int(i) for i in S["havuz_idx"]]].copy(); t["metin"] = t.metin.str.slice(0, 90)
                print(f"-- {veri} s{int(row.seed)} val_acc={row.val_acc:.4f} --")
                print(t[["label", "uzunluk", "tipiklik", "marj", "yogunluk", "knn_ayni_oran", "metin"]].round(3).to_string())
        # havuz geneli dagilim referansi (secilen tum orneklerde)
        for veri in VERILER:
            _, OZ = kar[veri]
            q = OZ[["tipiklik", "marj", "yogunluk", "knn_ayni_oran", "uzunluk"]].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            print(f"-- {veri}: secilen tum ornekler (birlesim n={len(OZ)}) yuzdelikler; marj<0 orani={np.mean(OZ.marj < 0):.3f}, knn_ayni<0.5 orani={np.mean(OZ.knn_ayni_oran < 0.5):.3f}")
            print(q.round(3).to_string())


if __name__ == "__main__":
    main()
