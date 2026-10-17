# -*- coding: utf-8 -*-
"""K2 veri hazirlama v3 -- H26 (ikili veri dogrulayicisi; hipotezler/H26.md sha256 2c9d98f4...).

v1 (`veri_hazirla.py`) ve v2 (`veri_hazirla_v2.py`) DEGISTIRILMEZ. Bu betik yalniz yeni klasorlere
(data/{enron,amzcf,imdb}) ve data/data_manifest_v3.{md,json} dosyalarina yazar. Kurallar v2 ile birebir ayni
(norm, strat_take, sha yardimcilari dogrudan `veri_hazirla_v2`'den import edilir):
  1. Sabit commit (data/h26_indirme.json). AG YOK: ham dosyalar HF onbelleginden (hf17) `hf_hub_download(...,
     revision=<sha>)` ile HF_HUB_OFFLINE=1 altinda cozulur. Onbellekte blob dizini bos (Windows, symlink yok) ve
     Hub agaci cevrimdisi okunamadigindan resmi LFS sha256 / git blob sha1 ile ESLESTIRME YAPILAMAZ; olculen
     sha256 + git blob sha1 kaydedilir (manifestte beyan).
  2. Resmi val yok (uc veride de) -> train'den sinif-katmanli, seed=1234, n_val = min(1000, floor(0.1*n_aday)),
     aday = bos-olmayan, normalize-tekil, TAM testle cakismayan train satirlari.
  3. Test > 5000 ise seed=1234 sinif-katmanli 5000 alt orneklem (yalniz IMDB; etiket yalniz katmanlama icin
     kullanilir, test sinif dagilimi HESAPLANMAZ/RAPORLANMAZ -- H26 test kilidi).
  4. Sizinti: normalize metin (lowercase + \\s+ -> ' ' + strip); havuzdaki test-cakisanlar TAM teste gore
     cikarilir; train ici yinelenenler (ilki kalir) ve bos metinler havuz/val'den cikarilir. Test satirlari
     degistirilmez; test yalniz metin (kesisim) + satir sayisi icin okunur.
  5. Havuz > 20000 ise aday evreni notu (gomme.py: RandomState(1234) 20k alt orneklem, sirali; idx sha256).

Calistirma (proje kokunden):
  HF_HOME=~\\hf17 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 NO_COLOR=1 \\
    env\\.venv\\Scripts\\python.exe scripts\\veri_hazirla_v3.py
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import veri_hazirla_v2 as v2  # noqa: E402  (HF_HOME denetimi orada)

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
from collections import Counter, OrderedDict  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WS = v2.WS
DATA = WS / "data"
SEED, VAL_CAP, VAL_FRAC, TEST_CAP, POOL_NOTE = v2.SEED, v2.VAL_CAP, v2.VAL_FRAC, v2.TEST_CAP, v2.POOL_NOTE
norm, norm_loose, strat_take, overlap = v2.norm, v2.norm_loose, v2.strat_take, v2.overlap
KART = WS / "hipotezler" / "H26.md"
KART_SHA = "2c9d98f463183ccfc88d3b18dc144e792157854c0410c64994850c9e1180f9d3"
INDIRME = DATA / "h26_indirme.json"

DATASETS = OrderedDict([
    ("enron", dict(
        repo="SetFit/enron_spam", fmt="jsonl", files={"train": "train.jsonl", "test": "test.jsonl"},
        text_col="text", label_col="label", label_text_col="label_text", id_col="message_id",
        aile="H26 Aile 7 (karar)", birincil_metrik="accuracy",
        metin_kurali="`text` alani (SetFit kopyasi: konu + govde; kart: 'Metin alani: enron `text`'). Ham metin degistirilmez.",
        lit=dict(kaynak="SetFit/enron_spam (Tunstall vd. 2022 T2/T6; Metsis vd. 2006)", train=31716, test=2000, n_class=2),
        lisans_not=("HF kartinda lisans beyani yok (h26_indirme.json kart_lisans=null). Kullanici karari 2026-10-15: yalniz "
                    "arastirma amacli; veri pakete konmaz, beyan edilir. Kaynak: Enron-Spam (Metsis vd. 2006). "
                    "E-postalarda kisi adi/e-posta adresi gecebilir; ek anonimlestirme yapilmadi."),
    )),
    ("amzcf", dict(
        repo="SetFit/amazon_counterfactual_en", fmt="jsonl", files={"train": "train.jsonl", "test": "test.jsonl"},
        text_col="text", label_col="label", label_text_col="label_text",
        aile="H26 Aile 7 (karar)", birincil_metrik="MCC (kullanici karari 2026-10-15; dogruluk ikincil)",
        metin_kurali="`text` alani (urun yorumu cumlesi).",
        lit=dict(kaynak="SetFit/amazon_counterfactual_en (O'Neill vd. 2021; Tunstall vd. 2022 T2)", train=5000, test=5000, n_class=2),
        lisans_not=("HF kartinda lisans beyani yok (h26_indirme.json kart_lisans=null); kaynak depo (amazon-science/"
                    "amazon-multilingual-counterfactual-dataset) CC BY-SA 4.0 -- kullanici karari 2026-10-15 ile kabul "
                    "(cevrimdisi; depo lisansi bu betikte yeniden teyit edilmedi). Atif: O'Neill vd. 2021."),
    )),
    ("imdb", dict(
        repo="stanfordnlp/imdb", fmt="parquet",
        files={"train": "plain_text/train-00000-of-00001.parquet", "test": "plain_text/test-00000-of-00001.parquet"},
        text_col="text", label_col="label",
        aile="S-D ek veri, KAPISIZ (cipasiz; replikasyon kapisi yok)", birincil_metrik="accuracy",
        metin_kurali="`text` alani; HTML '<br />' etiketleri dahil ham metin degistirilmez (SetFit/HF gelenegi).",
        lit=dict(kaynak="Maas vd. 2011 (ACL), Large Movie Review Dataset", train=25000, test=25000, n_class=2),
        lisans_not=("HF karti 'other' (h26_indirme.json). Kullanici karari 2026-10-15: yalniz arastirma amacli; veri pakete "
                    "konmaz, beyan edilir. Atif: Maas vd. 2011."),
    )),
])


def log(*a):
    print(*a, flush=True)


def load(cfg, local):
    frames, names = {}, None
    for split, p in local.items():
        if cfg["fmt"] == "parquet":
            import datasets
            ds = datasets.load_dataset("parquet", data_files={split: p}, split=split)
            feat = ds.features[cfg["label_col"]]
            if hasattr(feat, "names"):
                nm = {i: n for i, n in enumerate(feat.names)}
                assert names is None or names == nm
                names = nm
            d = ds.to_pandas()
        else:
            d = pd.read_json(p, lines=True, dtype=False)
        f = pd.DataFrame({"text": d[cfg["text_col"]].astype(str), "label": d[cfg["label_col"]].astype("int64")})
        if cfg.get("label_text_col"):
            f["label_text"] = d[cfg["label_text_col"]].astype(str)
        if cfg.get("id_col"):
            f["kid"] = d[cfg["id_col"]]
        f["orig_idx"] = np.arange(len(f))
        frames[split] = f
    if names is None:
        # etiket id <-> ad eslemesi YALNIZ train'den (test etiketlerine bakilmaz)
        tr = frames["train"]
        pairs = {}
        for y, t in zip(tr["label"], tr["label_text"]):
            pairs.setdefault(int(y), set()).add(t)
        assert all(len(v) == 1 for v in pairs.values()), pairs
        names = {k: next(iter(v)) for k, v in sorted(pairs.items())}
    return frames, names


def main():
    import datasets
    import huggingface_hub
    import pyarrow
    import sklearn
    from huggingface_hub import hf_hub_download

    assert os.environ.get("HF_HUB_OFFLINE") == "1", "H26 hazirligi cevrimdisi kosar"
    kart_sha = v2.sha256_file(KART)
    assert kart_sha == KART_SHA, f"H26 karti degismis: {kart_sha}"
    ind = json.loads(INDIRME.read_text(encoding="utf-8"))
    out = OrderedDict(
        tarih=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"), makine=platform.node(),
        os=platform.platform(), python=platform.python_version(),
        surumler=dict(datasets=datasets.__version__, huggingface_hub=huggingface_hub.__version__, pandas=pd.__version__,
                      pyarrow=pyarrow.__version__, sklearn=sklearn.__version__, numpy=np.__version__),
        HF_HOME=os.environ["HF_HOME"], HF_HUB_OFFLINE=os.environ["HF_HUB_OFFLINE"], kart="hipotezler/H26.md",
        kart_sha256=kart_sha, indirme_kaydi="data/h26_indirme.json", indirme_kaydi_sha256=v2.sha256_file(INDIRME),
        betik="scripts/veri_hazirla_v3.py", betik_sha256=v2.sha256_file(__file__),
        seed=SEED, val_kurali=f"resmi val yok -> train'den sinif-katmanli seed={SEED}, n_val=min({VAL_CAP}, floor({VAL_FRAC}*n_aday))",
        test_kurali=f"resmi test; > {TEST_CAP} ise seed={SEED} sinif-katmanli {TEST_CAP} (etiket yalniz katmanlama icin)",
        normalizasyon="lowercase + \\s+ -> ' ' + strip",
        test_kilidi=("test yalniz metin (normalize kesisim) + satir sayisi + dosya hash icin okundu; test etiket dagilimi, "
                     "test uzunluk istatistigi, train/test etiket karsilastirmasi HESAPLANMADI"),
        veri=OrderedDict(),
    )

    for ad, cfg in DATASETS.items():
        rev = ind[cfg["repo"]]["revision"]
        log(f"== {ad}: {cfg['repo']}@{rev[:10]}")
        rec = OrderedDict(hf_id=cfg["repo"], revision=rev, aile=cfg["aile"], birincil_metrik=cfg["birincil_metrik"],
                          metin_kurali=cfg["metin_kurali"], hub_kart_lisans=ind[cfg["repo"]].get("kart_lisans"),
                          lisans_not=cfg["lisans_not"])
        integ, local = OrderedDict(), OrderedDict()
        for split, fn in cfg["files"].items():
            p = hf_hub_download(cfg["repo"], fn, repo_type="dataset", revision=rev)
            integ[fn] = dict(boyut_bayt=os.path.getsize(p), sha256=v2.sha256_file(p), git_blob_sha1=v2.git_blob_sha1(p),
                             resmi_ref="cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI", eslesme=None)
            log(f"  {fn}: {integ[fn]['boyut_bayt']} B sha256 {integ[fn]['sha256'][:16]}")
            local[split] = p
        rec["ham_dosyalar"] = integ

        frames, names = load(cfg, local)
        train, test_full = frames["train"], frames["test"]
        rec["ham_satir"] = {s: int(len(f)) for s, f in frames.items()}
        rec["etiket_adlari"] = names
        rec["ham_sinif_sayisi_train"] = int(train["label"].nunique())
        rec["ham_train_dagilim"] = {int(k): int(v) for k, v in sorted(Counter(train["label"]).items())}
        for f in frames.values():
            f["n"] = f["text"].map(norm)
            f["nl"] = f["text"].map(norm_loose)

        # --- ham sizinti (yalniz metin; test etiketi kullanilmaz)
        raw = OrderedDict()
        r, u = overlap(train["n"], test_full["n"]); raw["train_kesisim_test"] = dict(satir=r, benzersiz=u)
        r, u = overlap(train["nl"], test_full["nl"]); raw["train_kesisim_test_gevsek"] = dict(satir=r, benzersiz=u)
        g = train.groupby("n")["label"].nunique()
        raw["train_ic_yinelenen_satir"] = int(train["n"].duplicated().sum())
        raw["train_ic_yinelenen_grup"] = int((train["n"].value_counts() > 1).sum())
        raw["train_ic_etiket_catismali_metin"] = int((g > 1).sum())
        raw["test_ic_yinelenen_satir_dokunulmadi"] = int(test_full["n"].duplicated().sum())
        raw["bos_metin_train"] = int((train["n"] == "").sum())
        raw["bos_metin_test_dokunulmadi"] = int((test_full["n"] == "").sum())
        if "kid" in train:
            r, u = overlap(train["kid"].astype(str), test_full["kid"].astype(str))
            raw["train_kesisim_test_message_id_bilgi"] = dict(satir=r, benzersiz=u)
        rec["sizinti_ham"] = raw

        # --- test alt orneklemi (yalniz etiketle katmanlama; dagilim hesaplanmaz)
        if len(test_full) > TEST_CAP:
            t_take, _ = strat_take(test_full["label"].values, TEST_CAP, SEED)
            test = test_full.iloc[t_take]
            rec["test_alt_orneklem"] = dict(uygulandi=True, tam=int(len(test_full)), alt=int(len(test)), seed=SEED,
                                            yontem="sklearn train_test_split(stratify=label, random_state=1234) -- etiket yalniz katmanlama")
        else:
            test = test_full
            rec["test_alt_orneklem"] = dict(uygulandi=False, tam=int(len(test_full)), alt=int(len(test_full)))

        # --- temizlik (yalniz train)
        removed = OrderedDict()
        bos = train["n"] == ""
        removed["bos_metin"] = train.loc[bos, "orig_idx"].astype(int).tolist()
        cand = train.loc[~bos]
        dmask = cand["n"].duplicated(keep="first")
        removed["train_ici_yinelenen"] = cand.loc[dmask, "orig_idx"].astype(int).tolist()
        cand = cand.loc[~dmask]
        tmask = cand["n"].isin(set(test_full["n"]))  # muhafazakar: TAM teste gore
        removed["test_ile_cakisan"] = cand.loc[tmask, "orig_idx"].astype(int).tolist()
        cand = cand.loc[~tmask]
        n_aday = int(len(cand))
        n_val = int(min(VAL_CAP, math.floor(VAL_FRAC * n_aday)))
        v_take, p_take = strat_take(cand["label"].values, n_val, SEED)
        val, pool = cand.iloc[v_take], cand.iloc[p_take]
        pmask = pool["n"].isin(set(val["n"]))
        removed["val_ile_cakisan"] = pool.loc[pmask, "orig_idx"].astype(int).tolist()
        pool = pool.loc[~pmask]
        val_src = (f"train'den sinif-katmanli ayrildi: seed={SEED}, n_val=min({VAL_CAP}, floor({VAL_FRAC}*{n_aday}))={n_val} "
                   "(aday = bos-olmayan, normalize-tekil, TAM testle cakismayan train)")

        final = OrderedDict()
        final["havuz_kesisim_test"] = overlap(pool["n"], test["n"])[0]
        final["havuz_kesisim_test_tam"] = overlap(pool["n"], test_full["n"])[0]
        final["havuz_kesisim_val"] = overlap(pool["n"], val["n"])[0]
        final["val_kesisim_test"] = overlap(val["n"], test["n"])[0]
        final["val_kesisim_test_tam"] = overlap(val["n"], test_full["n"])[0]
        final["havuz_ic_yinelenen"] = int(pool["n"].duplicated().sum())
        final["val_ic_yinelenen"] = int(val["n"].duplicated().sum())
        final["gevsek_havuz_kesisim_test_bilgi"] = overlap(pool["nl"], test["nl"])[0]
        final["gevsek_val_kesisim_test_bilgi"] = overlap(val["nl"], test["nl"])[0]
        if "kid" in pool:
            final["message_id_havuz_kesisim_test_bilgi"] = overlap(pool["kid"].astype(str), test["kid"].astype(str))[0]
        assert final["havuz_kesisim_test_tam"] == 0 and final["havuz_kesisim_val"] == 0 and final["val_kesisim_test_tam"] == 0
        assert final["havuz_ic_yinelenen"] == 0 and final["val_ic_yinelenen"] == 0
        rec["sizinti_son"] = final
        rec["cikarilan_sayilar"] = {k: len(v) for k, v in removed.items()}
        rec["n_aday"] = n_aday

        od = DATA / ad
        od.mkdir(parents=True, exist_ok=True)
        files, dist_all = OrderedDict(), OrderedDict()
        for sname, f in (("pool", pool), ("val", val), ("test", test)):
            o = f[["text", "label"]].reset_index(drop=True)
            p = od / f"{sname}.parquet"
            o.to_parquet(p, index=False, engine="pyarrow")
            files[sname] = dict(dosya=str(p.relative_to(WS)).replace("\\", "/"), satir=int(len(o)), sha256=v2.sha256_file(p),
                                icerik_sha256=v2.content_hash(o), boyut_bayt=os.path.getsize(p))
            if sname != "test":  # TEST KILIDI: test dagilimi/uzunlugu hesaplanmaz
                d, imb = v2.class_dist(o["label"], names)
                dist_all[sname] = dict(sinif=d, dengesizlik_orani_max_min=imb, uzunluk=v2.len_summary(o["text"]))
            log(f"  {sname}: {len(o)} satir")
        rec["dosyalar"], rec["dagilim"], rec["val_kaynagi"] = files, dist_all, val_src
        rec["havuz_sinif_sayisi"] = int(pool["label"].nunique())
        rec["val_sinif_min"] = int(val["label"].value_counts().min())

        if len(pool) > POOL_NOTE:
            rng = np.random.RandomState(SEED)
            ana = np.sort(rng.choice(len(pool), size=POOL_NOTE, replace=False))
            cd = Counter(int(x) for x in pool["label"].values[ana])
            rec["aday_evreni_notu"] = dict(
                havuz=int(len(pool)), aday_evreni=POOL_NOTE,
                kural="np.random.RandomState(1234).choice(len(havuz), 20000, replace=False), sirali (gomme.py ana_idx; n_havuz > 20000 dali)",
                aday_sinif={int(k): int(v) for k, v in sorted(cd.items())},
                aday_idx_sha256=hashlib.sha256(ana.astype(np.int64).tobytes()).hexdigest())

        splits = OrderedDict(
            veri=ad, hf_id=cfg["repo"], revision=rev, seed=SEED, val_kaynagi=val_src, n_val_hedef=n_val,
            normalizasyon=out["normalizasyon"],
            aciklama=("Indeksler HF bolunmesindeki 0-tabanli satir sirasidir. pool/val/test parquet satir sirasi bu listelerle "
                      "ayni. 'val_idx' train indeksidir (resmi val yok). H26 (hipotezler/H26.md) v3 hazirligi."),
            etiket_adlari={int(k): v for k, v in names.items()},
            pool_train_idx=pool["orig_idx"].astype(int).tolist(),
            val_idx=val["orig_idx"].astype(int).tolist(), val_idx_kaynak_bolunme="train",
            test_idx=test["orig_idx"].astype(int).tolist(), test_alt_orneklem=rec["test_alt_orneklem"],
            cikarilan=removed,
        )
        (od / "splits.json").write_text(json.dumps(splits, ensure_ascii=False), encoding="utf-8")
        rec["splits_json_sha256"] = v2.sha256_file(od / "splits.json")

        lit = cfg["lit"]
        rec["literatur_uyum"] = OrderedDict(
            kaynak=lit["kaynak"],
            train=dict(literatur=lit["train"], hf_ham=rec["ham_satir"]["train"], fark=rec["ham_satir"]["train"] - lit["train"]),
            test=dict(literatur=lit["test"], hf_ham=rec["ham_satir"]["test"], fark=rec["ham_satir"]["test"] - lit["test"]),
            sinif_sayisi=dict(literatur=lit["n_class"], olculen_train=rec["ham_sinif_sayisi_train"]))
        out["veri"][ad] = rec

    # havuz boyu benzersizligi (gomme.veri_adi geri uyumlu eslemesi)
    onceki = {}
    for v in v2.V1_POOL_SIZES.keys() | {"banking77", "clinc150", "dbpedia14", "emotion", "ng20", "ttc4900"}:
        yol = DATA / v / "pool.parquet"
        if yol.exists():
            onceki[v] = int(len(pd.read_parquet(yol, columns=["label"])))
    yeni = {ad: r["dosyalar"]["pool"]["satir"] for ad, r in out["veri"].items()}
    tum = list(onceki.values()) + list(yeni.values())
    out["havuz_boylari_onceki"] = dict(sorted(onceki.items()))
    out["havuz_boyu_benzersiz"] = len(set(tum)) == len(tum)
    out["gomme_onbellek"] = dict(
        durum="KURULMADI (GPU yasak; kart sirasi: kuyruk h26-g0)",
        komut="python varyantlar/_ortak/gomme.py enron amzcf imdb  (ya da scripts/gomme_kur_v2.py --veri enron,amzcf,imdb)",
        beklenen_dosyalar=[f"varyantlar/_ortak/cache/gomme_havuz_{ad}.npz" for ad in DATASETS],
        anahtar={ad: r["dosyalar"]["pool"]["sha256"] for ad, r in out["veri"].items()})
    n, s = v2.dir_stats(os.environ["HF_HOME"])
    out["hf_onbellek"] = dict(yol=os.environ["HF_HOME"], dosya=n, bayt=s)
    (DATA / "data_manifest_v3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(out)
    log("havuz_boyu_benzersiz", out["havuz_boyu_benzersiz"], yeni)
    log("Bitti ->", DATA / "data_manifest_v3.md")


def write_md(o):
    L = []
    A = L.append
    A("# Veri Manifesti v3 — Enron Spam / Amazon Counterfactual-EN / IMDB (H26)")
    A("")
    A("`scripts/veri_hazirla_v3.py` tarafindan uretildi; her sayi betigin ciktisidir (elle duzenlemeyin). v1/v2 verileri etkilenmez.")
    A("")
    A("```")
    A("HF_HOME=~\\hf17 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 NO_COLOR=1 env\\.venv\\Scripts\\python.exe scripts\\veri_hazirla_v3.py")
    A("```")
    A(f"Tarih: {o['tarih']} · makine {o['makine']} ({o['os']}) · Python {o['python']} · "
      + " · ".join(f"{k} {v}" for k, v in o["surumler"].items()))
    A(f"Kart `{o['kart']}` sha256 `{o['kart_sha256']}` · indirme kaydi `{o['indirme_kaydi']}` sha256 `{o['indirme_kaydi_sha256']}` · "
      f"betik sha256 `{o['betik_sha256']}`")
    A(f"seed={o['seed']} · val: {o['val_kurali']} · test: {o['test_kurali']} · normalizasyon: {o['normalizasyon']}")
    A(f"**Test kilidi:** {o['test_kilidi']}.")
    A("")
    A("## Kaynak ve butunluk")
    A("| ad | HF id | revision | aile | ham dosya | boyut (B) | sha256 (olculen) | git blob sha1 (olculen) | resmi ref |")
    A("|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        for fn, i in r["ham_dosyalar"].items():
            A(f"| {ad} | `{r['hf_id']}` | `{r['revision']}` | {r['aile']} | {fn} | {i['boyut_bayt']} | `{i['sha256']}` | `{i['git_blob_sha1']}` | {i['resmi_ref']} |")
    A("")
    A("| ad | dosya | satir | sha256 (dosya) | icerik_sha256 | boyut |")
    A("|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        for s, f in r["dosyalar"].items():
            A(f"| {ad} | `{f['dosya']}` | {f['satir']} | `{f['sha256']}` | `{f['icerik_sha256']}` | {f['boyut_bayt']} |")
        A(f"| {ad} | `data/{ad}/splits.json` | — | `{r['splits_json_sha256']}` | — | — |")
    A("")
    A("## Split")
    A("| ad | ham train | ham test | aday (temiz train) | havuz | val | test (kullanilan / tam) | val kaynagi |")
    A("|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        f, t = r["dosyalar"], r["test_alt_orneklem"]
        A(f"| {ad} | {r['ham_satir']['train']} | {r['ham_satir']['test']} | {r['n_aday']} | {f['pool']['satir']} | {f['val']['satir']} | "
          f"{f['test']['satir']} / {t['tam']} | {r['val_kaynagi']} |")
    A("")
    for ad, r in o["veri"].items():
        if r["test_alt_orneklem"]["uygulandi"]:
            A(f"- {ad}: test {r['test_alt_orneklem']['tam']} > {TEST_CAP} → {r['test_alt_orneklem']['yontem']}; havuz temizligi TAM teste gore.")
        if r.get("aday_evreni_notu"):
            n = r["aday_evreni_notu"]
            A(f"- {ad}: havuz {n['havuz']} > {POOL_NOTE} → aday evreni {n['aday_evreni']} ({n['kural']}); aday sinif sayimlari "
              f"{n['aday_sinif']}; idx sha256 `{n['aday_idx_sha256']}`.")
    A(f"- Havuz boylari v1+v2 ve birbirinden farkli: {o['havuz_boyu_benzersiz']} (onceki: {o['havuz_boylari_onceki']}).")
    A("")
    A("## Dagilim (yalniz havuz ve val; test dagilimi kilit geregi hesaplanmadi)")
    for ad, r in o["veri"].items():
        nm = r["etiket_adlari"]
        A(f"### {ad} — etiketler {nm}; ham train {r['ham_train_dagilim']}")
        A("| bolunme | " + " | ".join(f"{k}:{v}" for k, v in nm.items()) + " | azinlik payi | max/min | kelime ort / medyan / p95 / max |")
        A("|---|" + "---|" * len(nm) + "---|---|---|")
        for s, d in r["dagilim"].items():
            cells = [d["sinif"].get(int(k), {}).get("n", 0) for k in nm]
            u = d["uzunluk"]
            A(f"| {s} | " + " | ".join(str(c) for c in cells) + f" | {min(cells) / sum(cells):.4f} | {d['dengesizlik_orani_max_min']} | "
              f"{u['kelime_ort']} / {u['kelime_medyan']} / {u['kelime_p95']} / {u['kelime_max']} |")
        A("")
    A("## Sizinti denetimi (normalize tam esleme; yalniz metin)")
    A("| ad | ham train∩test (satir / benz.) | gevsek train∩test (bilgi) | train ici yinelenen satir (grup) | train ici etiket catismali metin | bos (train) | test ici yinelenen / bos (dokunulmadi) | message_id train∩test (bilgi) |")
    A("|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        s = r["sizinti_ham"]
        mid = s.get("train_kesisim_test_message_id_bilgi")
        A(f"| {ad} | {s['train_kesisim_test']['satir']} / {s['train_kesisim_test']['benzersiz']} | {s['train_kesisim_test_gevsek']['satir']} | "
          f"{s['train_ic_yinelenen_satir']} ({s['train_ic_yinelenen_grup']}) | {s['train_ic_etiket_catismali_metin']} | {s['bos_metin_train']} | "
          f"{s['test_ic_yinelenen_satir_dokunulmadi']} / {s['bos_metin_test_dokunulmadi']} | {mid['satir'] if mid else '—'} |")
    A("")
    A("| ad | cikarilan: bos | train ici yinelenen | test ile cakisan | val ile cakisan | son: havuz∩test (kull./tam) | havuz∩val | val∩test (kull./tam) | gevsek havuz∩test / val∩test (bilgi) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        c, f = r["cikarilan_sayilar"], r["sizinti_son"]
        A(f"| {ad} | {c['bos_metin']} | {c['train_ici_yinelenen']} | {c['test_ile_cakisan']} | {c['val_ile_cakisan']} | "
          f"{f['havuz_kesisim_test']}/{f['havuz_kesisim_test_tam']} | {f['havuz_kesisim_val']} | {f['val_kesisim_test']}/{f['val_kesisim_test_tam']} | "
          f"{f['gevsek_havuz_kesisim_test_bilgi']} / {f['gevsek_val_kesisim_test_bilgi']} |")
    A("")
    A("Bolme turu: resmi train/test (HF); e-posta/cumle/yorum duzeyi. Indeksler `data/<ad>/splits.json` → `cikarilan`. "
      "Gevsek esleme (yalniz [0-9a-z]) bilgi amaclidir; ondan satir cikarilmadi.")
    A("")
    A("## Lisans ve etik")
    for ad, r in o["veri"].items():
        A(f"- **{ad}** (`{r['hf_id']}`, kart lisansi {r['hub_kart_lisans']}): {r['lisans_not']}")
    A("")
    A("## Literaturle uyum")
    A("| ad | kaynak | train lit / HF | test lit / HF | sinif lit / train |")
    A("|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        u = r["literatur_uyum"]
        A(f"| {ad} | {u['kaynak']} | {u['train']['literatur']} / {u['train']['hf_ham']} | {u['test']['literatur']} / {u['test']['hf_ham']} | "
          f"{u['sinif_sayisi']['literatur']} / {u['sinif_sayisi']['olculen_train']} |")
    A("")
    A("## Gomme onbellegi")
    g = o["gomme_onbellek"]
    A(f"{g['durum']}. Komut: `{g['komut']}`. Beklenen: " + ", ".join(f"`{x}`" for x in g["beklenen_dosyalar"])
      + ". Anahtar = pool.parquet sha256 (yukarida) + model rev 6cc9279.")
    A("")
    A("## Belirsizlikler")
    A("- Ham dosya hash'leri cevrimdisi resmi degerle eslestirilemedi (onbellek blob dizini bos; Hub agaci okunmadi). Olculen sha256 kayitlidir; "
      "gerekirse tek seferlik cevrimici `HfApi.list_repo_tree(revision=<sha>)` ile teyit edilir.")
    A("- Metin uzunlugu: enron ve imdb uzun metinlerdir; koşumda 256 token kesme uygulanir (kart).")
    A("- `.parquet` sha256'si pyarrow surumune baglidir; tekrar uretilebilirlik icin `icerik_sha256` esastir.")
    (DATA / "data_manifest_v3.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
