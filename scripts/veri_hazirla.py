# -*- coding: utf-8 -*-
"""K2 veri hazirlama -- konu 1.7 (SetFit ornek secimi).

Calistirma (PowerShell, proje kokunden):
  $env:HF_HOME='~\\hf17'; $env:PYTHONIOENCODING='utf-8'; $env:NO_COLOR='1'
  & "deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\env\\.venv\\Scripts\\python.exe" `
    "deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\scripts\\veri_hazirla.py"

Ne yapar:
  1. SetFit/{sst2,CR,TREC-QC,ag_news} depolarini SABIT commit'te (revision) indirir (V1).
  2. Ham jsonl dosyalarinin sha256'sini Hub'daki LFS sha256 (yoksa git blob sha1) ile karsilastirir (V2).
  3. pool / val / test bolunmelerini kurar (V3, V4). Resmi val yoksa: train'den sinif-katmanli,
     seed=1234, n_val = min(1000, floor(0.1 * n_aday)). Indeksler WS/data/<ad>/splits.json.
  4. Sizinti denetimi (V5): normalize metin (lowercase + bosluk sikistirma + strip) ile
     pool/val/test kesisimleri; havuz ici yinelenenler; cakisanlar havuzdan (gerekirse val'den) cikar.
  5. Sinif dagilimi, metin uzunlugu ozeti, lisans (V6), HF onbellek boyutu.
  6. WS/data/data_manifest.md + data_manifest.json yazar. Manifestteki her sayi bu betigin ciktisidir.
Test kumesi yalniz sayim/istatistik/kesisim icin okunur; hicbir test satiri degistirilmez.
"""
import os
import sys

HF17 = os.path.join(os.path.expanduser("~"), "hf17")
if os.environ.get("HF_HOME") is None:
    os.environ["HF_HOME"] = HF17
elif os.path.normcase(os.path.abspath(os.environ["HF_HOME"])) != os.path.normcase(HF17):
    sys.exit(f"HF_HOME={os.environ['HF_HOME']} -- KURULUM.md sapma notu geregi {HF17} olmali.")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import hashlib
import json
import math
import platform
import re
import time
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
DATA = WS / "data"
SEED = 1234
VAL_CAP = 1000
VAL_FRAC = 0.10

# SetFit org depolari; commit'ler 2026-10-03'te Hub API'den okundu (huggingface.co/api/datasets/<id>).
DATASETS = OrderedDict([
    ("sst2", dict(
        repo="SetFit/sst2", revision="00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0",
        files={"train": "train.jsonl", "validation": "dev.jsonl", "test": "test.jsonl"},
        label_col="label", label_text_col="label_text",
        origin_repo="stanfordnlp/sst2",
        lit=dict(kaynak="Socher vd. 2013 (SST, cumle duzeyi ikili; SentEval/SetFit surumu)",
                 train=6920, validation=872, test=1821, n_class=2),
        lisans_not=("SetFit/sst2 kartinda lisans beyani yok; kaynak stanfordnlp/sst2 HF karti "
                    "'unknown'. Atif: Socher vd. 2013 (EMNLP). Ticari kullanim icin acik izin yok."),
    )),
    ("cr", dict(
        repo="SetFit/CR", revision="01e427e689e9d3a9097f85eab7a91ce937cf5f98",
        files={"train": "train.jsonl", "test": "test.jsonl"},
        label_col="label", label_text_col="label_text",
        origin_repo=None,
        lit=dict(kaynak="Hu & Liu 2004 (KDD); SentEval CR toplam 3775 cumle, resmi bolunme yok",
                 total=3775, n_class=2),
        lisans_not=("SetFit/CR kartinda lisans beyani yok; orijinal veri Hu & Liu 2004 (KDD) -- "
                    "acik lisans bulunamadi. Atif zorunlu kabul edilir. Ticari kullanim icin acik izin yok."),
    )),
    ("trec", dict(
        repo="SetFit/TREC-QC", revision="0a34640b3cac3affef6f0abdfb81e3d0ecffcf92",
        files={"train": "train.jsonl", "test": "test.jsonl"},
        label_col="label_coarse", label_text_col="label_coarse_text",
        origin_repo="CogComp/trec",
        lit=dict(kaynak="Li & Roth 2002 (COLING), TREC-6 kaba etiket",
                 train=5452, test=500, n_class=6),
        lisans_not=("SetFit/TREC-QC kartinda lisans beyani yok; CogComp/trec HF karti 'unknown'. "
                    "Atif: Li & Roth 2002. Ticari kullanim icin acik izin yok."),
    )),
    ("agnews", dict(
        repo="SetFit/ag_news", revision="ca5ba619eb034211db5f70932b6702efd21e7c73",
        files={"train": "train.jsonl", "test": "test.jsonl"},
        label_col="label", label_text_col="label_text",
        origin_repo="fancyzhx/ag_news",
        lit=dict(kaynak="Zhang vd. 2015 (NeurIPS), AG News",
                 train=120000, test=7600, n_class=4),
        lisans_not=("SetFit/ag_news kartinda lisans beyani yok; fancyzhx/ag_news karti 'unknown' ve "
                    "ozet: 'provided by the academic comunity for research purposes ... and any other "
                    "non-commercial activity' -> yalniz arastirma/ticari olmayan kullanim. "
                    "Atif: Zhang vd. 2015; AG corpus (Gulli)."),
    )),
])


def log(*a):
    print(*a, flush=True)


def retry(fn, *args, tries=6, base=5, **kw):
    last = None
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as e:  # ag hatasi vb.
            last = e
            wait = base * (2 ** i)
            log(f"  [yeniden dene {i + 1}/{tries}] {type(e).__name__}: {e} -> {wait} sn")
            time.sleep(wait)
    raise last


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(p):
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()


_ws = re.compile(r"\s+")


def norm(t):
    return _ws.sub(" ", str(t).lower()).strip()


_nonalnum = re.compile(r"[^0-9a-z]+")


def norm_loose(t):  # yalniz bilgi amacli (cikarma yapilmaz)
    return _nonalnum.sub("", str(t).lower())


def content_hash(df):
    h = hashlib.sha256()
    for t, y in zip(df["text"], df["label"]):
        h.update(f"{int(y)}\t{t}\n".encode("utf-8"))
    return h.hexdigest()


def len_summary(texts):
    w = np.array([len(str(t).split()) for t in texts])
    c = np.array([len(str(t)) for t in texts])
    if len(w) == 0:
        return {}
    return dict(
        kelime_ort=round(float(w.mean()), 2), kelime_medyan=float(np.median(w)),
        kelime_p95=float(np.percentile(w, 95)), kelime_min=int(w.min()), kelime_max=int(w.max()),
        karakter_ort=round(float(c.mean()), 2), karakter_max=int(c.max()),
    )


def class_dist(labels, names):
    cnt = Counter(int(x) for x in labels)
    d = OrderedDict((int(k), dict(ad=names.get(int(k), str(k)), n=int(v))) for k, v in sorted(cnt.items()))
    vals = [v["n"] for v in d.values()]
    imb = round(max(vals) / min(vals), 3) if vals and min(vals) > 0 else None
    return d, imb


def overlap(a_norm, b_norm):
    sb = set(b_norm)
    rows = sum(1 for x in a_norm if x in sb)
    uniq = len(set(a_norm) & sb)
    return rows, uniq


def dir_stats(root):
    n, s = 0, 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            try:
                s += os.lstat(os.path.join(dp, fn)).st_size
                n += 1
            except OSError:
                pass
    return n, s


def hub_info(api, repo, revision):
    info = retry(api.dataset_info, repo, revision=revision)
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    lic = None
    if card is not None:
        try:
            lic = card.get("license")
        except Exception:
            lic = getattr(card, "license", None)
    tree = {}
    for f in retry(lambda: list(api.list_repo_tree(repo, repo_type="dataset", revision=revision))):
        lfs = getattr(f, "lfs", None)
        lfs_sha = None
        if lfs is not None:
            lfs_sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if hasattr(lfs, "get") else None)
        tree[f.path] = dict(size=getattr(f, "size", None), blob_id=getattr(f, "blob_id", None), lfs_sha256=lfs_sha)
    return dict(sha=info.sha, last_modified=str(getattr(info, "last_modified", "")), license=lic, tree=tree)


def main():
    import datasets
    import huggingface_hub
    import pyarrow
    import sklearn
    from huggingface_hub import HfApi, hf_hub_download
    from sklearn.model_selection import train_test_split

    api = HfApi()
    DATA.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    out = OrderedDict(
        tarih=started, makine=platform.node(), os=platform.platform(), python=platform.python_version(),
        surumler=dict(datasets=datasets.__version__, huggingface_hub=huggingface_hub.__version__,
                      pandas=pd.__version__, pyarrow=pyarrow.__version__, sklearn=sklearn.__version__,
                      numpy=np.__version__),
        HF_HOME=os.environ["HF_HOME"], seed=SEED, val_kurali=f"min({VAL_CAP}, floor({VAL_FRAC}*n_aday))",
        normalizasyon="lowercase + \\s+ -> ' ' + strip", veri=OrderedDict(),
    )

    for ad, cfg in DATASETS.items():
        log(f"== {ad}: {cfg['repo']}@{cfg['revision'][:10]}")
        rec = OrderedDict(hf_id=cfg["repo"], revision=cfg["revision"])
        hi = hub_info(api, cfg["repo"], cfg["revision"])
        assert hi["sha"] == cfg["revision"], f"revision uyusmazligi: {hi['sha']}"
        rec["hub_last_modified"] = hi["last_modified"]
        rec["hub_kart_lisans"] = hi["license"]
        if cfg["origin_repo"]:
            try:
                oi = retry(api.dataset_info, cfg["origin_repo"])
                oc = getattr(oi, "card_data", None)
                rec["kaynak_repo"] = cfg["origin_repo"]
                rec["kaynak_repo_sha"] = oi.sha
                rec["kaynak_kart_lisans"] = oc.get("license") if oc is not None else None
            except Exception as e:
                rec["kaynak_kart_lisans"] = f"okunamadi: {e}"
        rec["lisans_not"] = cfg["lisans_not"]

        # --- V2: ham dosya butunlugu
        integ = OrderedDict()
        for split, fn in cfg["files"].items():
            p = retry(hf_hub_download, cfg["repo"], fn, repo_type="dataset", revision=cfg["revision"])
            t = hi["tree"].get(fn, {})
            meas_sha = sha256_file(p)
            meas_blob = git_blob_sha1(p)
            size = os.path.getsize(p)
            if t.get("lfs_sha256"):
                ok = meas_sha == t["lfs_sha256"]; ref = "LFS sha256"
            else:
                ok = meas_blob == t.get("blob_id"); ref = "git blob sha1"
            integ[fn] = dict(boyut_bayt=size, hub_boyut=t.get("size"), sha256=meas_sha, git_blob_sha1=meas_blob,
                             resmi_ref=ref, resmi_deger=t.get("lfs_sha256") or t.get("blob_id"), eslesme=bool(ok))
            log(f"  {fn}: {size} B, {ref} eslesme={ok}")
            if not ok:
                raise SystemExit(f"HASH UYUSMAZLIGI: {cfg['repo']}/{fn}")
        rec["ham_dosyalar"] = integ

        # --- V1: programatik yukleme (sabit revision + acik data_files)
        ds = retry(datasets.load_dataset, cfg["repo"], revision=cfg["revision"], data_files=cfg["files"])
        frames = {}
        for split in cfg["files"]:
            d = ds[split].to_pandas()
            lc, ltc = cfg["label_col"], cfg["label_text_col"]
            f = pd.DataFrame({"text": d["text"].astype(str), "label": d[lc].astype("int64"),
                              "label_text": d[ltc].astype(str)})
            f["orig_idx"] = np.arange(len(f))
            frames[split] = f
        allf = pd.concat(frames.values())
        pairs = {}
        for y, t in zip(allf["label"], allf["label_text"]):
            pairs.setdefault(int(y), set()).add(t)
        pairs = {k: sorted(v) for k, v in sorted(pairs.items())}
        names = {int(k): v[0] for k, v in pairs.items()}
        rec["etiket_tutarsizligi"] = {int(k): v for k, v in pairs.items() if len(v) > 1}
        rec["etiket_adlari"] = names
        rec["ham_satir"] = {s: int(len(f)) for s, f in frames.items()}
        rec["bos_metin"] = {s: int((f["text"].str.strip() == "").sum()) for s, f in frames.items()}

        train, test = frames["train"], frames["test"]
        for f in frames.values():
            f["n"] = f["text"].map(norm)
            f["nl"] = f["text"].map(norm_loose)
        has_val = "validation" in frames

        # --- ham sizinti (temizlik oncesi)
        raw = OrderedDict()
        r, u = overlap(train["n"], test["n"]); raw["train_kesisim_test"] = dict(satir=r, benzersiz=u)
        r, u = overlap(train["nl"], test["nl"]); raw["train_kesisim_test_gevsek"] = dict(satir=r, benzersiz=u)
        if has_val:
            v = frames["validation"]
            r, u = overlap(train["n"], v["n"]); raw["train_kesisim_val"] = dict(satir=r, benzersiz=u)
            r, u = overlap(v["n"], test["n"]); raw["val_kesisim_test"] = dict(satir=r, benzersiz=u)
        # train/test icinde yinelenenler + etiket catismasi
        for s, f in frames.items():
            g = f.groupby("n")["label"].agg(["size", "nunique"])
            raw[f"{s}_ic_yinelenen_satir"] = int((f["n"].duplicated()).sum())
            raw[f"{s}_ic_etiket_catismali_metin"] = int((g["nunique"] > 1).sum())
        tl = dict(zip(test["n"], test["label"]))
        raw["train_test_ayni_metin_farkli_etiket"] = int(sum(1 for t, y in zip(train["n"], train["label"])
                                                             if t in tl and tl[t] != y))
        rec["sizinti_ham"] = raw

        # --- temizlik: (1) train ici yinelenenleri at (ilki kalir), (2) test ile cakisanlari at
        removed = OrderedDict()
        dup_mask = train["n"].duplicated(keep="first")
        removed["train_ici_yinelenen"] = train.loc[dup_mask, "orig_idx"].astype(int).tolist()
        cand = train.loc[~dup_mask]
        test_set = set(test["n"])
        tmask = cand["n"].isin(test_set)
        removed["test_ile_cakisan"] = cand.loc[tmask, "orig_idx"].astype(int).tolist()
        cand = cand.loc[~tmask]

        if has_val:
            val = frames["validation"]
            vmask = val["n"].isin(test_set)
            removed["val_test_ile_cakisan_val_idx"] = val.loc[vmask, "orig_idx"].astype(int).tolist()
            val = val.loc[~vmask]
            vset = set(val["n"])
            pmask = cand["n"].isin(vset)
            removed["val_ile_cakisan"] = cand.loc[pmask, "orig_idx"].astype(int).tolist()
            pool = cand.loc[~pmask]
            val_src = "resmi (dev.jsonl); test ile cakisan val satirlari cikarildi"
            n_val_target = None
        else:
            n_val_target = int(min(VAL_CAP, math.floor(VAL_FRAC * len(cand))))
            idx = np.arange(len(cand))
            pool_i, val_i = train_test_split(idx, test_size=n_val_target, stratify=cand["label"].values,
                                             random_state=SEED, shuffle=True)
            val = cand.iloc[np.sort(val_i)]
            pool = cand.iloc[np.sort(pool_i)]
            vset = set(val["n"])
            pmask = pool["n"].isin(vset)  # train ici tekillestirme sonrasi 0 beklenir
            removed["val_ile_cakisan"] = pool.loc[pmask, "orig_idx"].astype(int).tolist()
            pool = pool.loc[~pmask]
            val_src = (f"train'den sinif-katmanli ayrildi: seed={SEED}, n_val=min({VAL_CAP}, "
                       f"floor({VAL_FRAC}*{len(cand)}))={n_val_target} (aday = tekil + testle cakismayan train)")

        # --- son denetim (0 olmali)
        final = OrderedDict()
        final["havuz_kesisim_test"] = overlap(pool["n"], test["n"])[0]
        final["havuz_kesisim_val"] = overlap(pool["n"], val["n"])[0]
        final["val_kesisim_test"] = overlap(val["n"], test["n"])[0]
        final["havuz_ic_yinelenen"] = int(pool["n"].duplicated().sum())
        final["val_ic_yinelenen"] = int(val["n"].duplicated().sum())
        final["test_ic_yinelenen_dokunulmadi"] = int(test["n"].duplicated().sum())
        final["gevsek_havuz_kesisim_test_bilgi"] = overlap(pool["nl"], test["nl"])[0]
        assert final["havuz_kesisim_test"] == 0 and final["havuz_kesisim_val"] == 0 and final["val_kesisim_test"] == 0
        rec["sizinti_son"] = final
        rec["cikarilan_sayilar"] = {k: len(v) for k, v in removed.items()}

        # --- kaydet
        od = DATA / ad
        od.mkdir(parents=True, exist_ok=True)
        files = OrderedDict()
        split_rows = OrderedDict()
        for sname, f in (("pool", pool), ("val", val), ("test", test)):
            outdf = f[["text", "label"]].reset_index(drop=True)
            p = od / f"{sname}.parquet"
            outdf.to_parquet(p, index=False, engine="pyarrow")
            dist, imb = class_dist(outdf["label"], names)
            files[sname] = dict(dosya=str(p.relative_to(WS)).replace("\\", "/"), satir=int(len(outdf)),
                                sha256=sha256_file(p), icerik_sha256=content_hash(outdf),
                                boyut_bayt=os.path.getsize(p))
            split_rows[sname] = dict(sinif=dist, dengesizlik_orani_max_min=imb, uzunluk=len_summary(outdf["text"]))
            log(f"  {sname}: {len(outdf)} satir, dengesizlik={imb}")
        rec["dosyalar"] = files
        rec["dagilim"] = split_rows
        rec["val_kaynagi"] = val_src
        splits = OrderedDict(
            veri=ad, hf_id=cfg["repo"], revision=cfg["revision"], seed=SEED,
            val_kaynagi=val_src, n_val_hedef=n_val_target, normalizasyon=out["normalizasyon"],
            aciklama=("Indeksler HF bolunmesindeki 0-tabanli satir sirasidir; pool/val/test parquet satir "
                      "sirasi bu listelerle ayni. 'val_idx' resmi val varsa validation, yoksa train indeksidir."),
            pool_train_idx=pool["orig_idx"].astype(int).tolist(),
            val_idx=val["orig_idx"].astype(int).tolist(),
            val_idx_kaynak_bolunme="validation" if has_val else "train",
            test_idx=test["orig_idx"].astype(int).tolist(),
            cikarilan=removed,
        )
        (od / "splits.json").write_text(json.dumps(splits, ensure_ascii=False), encoding="utf-8")
        rec["splits_json_sha256"] = sha256_file(od / "splits.json")

        # --- literaturle uyum (yalniz karsilastirma; lit sayilari literaturdendir, olculmez)
        lit = cfg["lit"]
        uy = OrderedDict(kaynak=lit["kaynak"])
        for k in ("train", "validation", "test"):
            if k in lit:
                uy[k] = dict(literatur=lit[k], hf_ham=rec["ham_satir"].get(k), fark=(rec["ham_satir"].get(k) or 0) - lit[k])
        if "total" in lit:
            tot = sum(rec["ham_satir"].values())
            uy["toplam"] = dict(literatur=lit["total"], hf_ham=tot, fark=tot - lit["total"])
        uy["sinif_sayisi"] = dict(literatur=lit["n_class"], olculen=len(names))
        rec["literatur_uyum"] = uy
        out["veri"][ad] = rec

    n, s = dir_stats(os.environ["HF_HOME"])
    sub = {}
    for d in ("hub", "datasets", "modules", "xet"):
        pth = os.path.join(os.environ["HF_HOME"], d)
        if os.path.isdir(pth):
            sub[d] = dict(zip(("dosya", "bayt"), dir_stats(pth)))
    out["hf_onbellek"] = dict(yol=os.environ["HF_HOME"], dosya=n, bayt=s, alt=sub)
    (DATA / "data_manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n2, s2 = dir_stats(DATA)
    out["ws_data"] = dict(dosya=n2, bayt=s2)
    (DATA / "data_manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(out)
    log("Bitti ->", DATA / "data_manifest.md")


def mb(b):
    return f"{b / 1048576:.2f} MB"


def write_md(o):
    L = []
    A = L.append
    A("# Veri Manifesti — SST-2 / CR / TREC / AG News (1.7 / nlp-7)")
    A("")
    A("Bu dosya `scripts/veri_hazirla.py` tarafindan uretildi; her sayi betigin ciktisidir (elle duzenlemeyin).")
    A("")
    A("Indirme komutu (PowerShell, proje kokunden):")
    A("```powershell")
    A("$env:HF_HOME='~\\hf17'; $env:PYTHONIOENCODING='utf-8'; $env:NO_COLOR='1'")
    A("& \"deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\env\\.venv\\Scripts\\python.exe\" "
      "\"deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\scripts\\veri_hazirla.py\"")
    A("```")
    A("Icerde: `datasets.load_dataset(<hf_id>, revision=<sha>, data_files=...)` + `hf_hub_download` (hash denetimi).")
    A("")
    A(f"Tarih: {o['tarih']} · Hedef makine: {o['makine']} (yerel, {o['os']}) · Ortam: `env/.venv` Python {o['python']} · "
      + " · ".join(f"{k} {v}" for k, v in o["surumler"].items()))
    A(f"HF_HOME: `{o['HF_HOME']}` (KURULUM.md sapma notu: MAX_PATH) · seed={o['seed']} · val kurali: {o['val_kurali']} · "
      f"normalizasyon: {o['normalizasyon']}")
    A("")
    A("## Secilen HF kimlikleri ve gerekce")
    A("Dort veri seti de SetFit ekibinin Hub org'u `SetFit/*` altindaki surumlerden alindi (SetFit kutuphanesi ornekleri "
      "ve Tunstall vd. 2022 deneyleri bu org'daki hazirlanmis kopyalari kullanir; hangi setin makalenin test/gelistirme "
      "grubunda oldugu `literatur` asamasinda dogrulanmali). Hepsinde test etiketlidir. SST-2 icin `SetFit/sst2` "
      "(cumle duzeyi, etiketli test) secildi — `stanfordnlp/sst2` (GLUE) testi etiketsizdir. TREC icin `SetFit/TREC-QC` "
      "secildi ve `label_coarse` (6 kaba sinif) kullanildi; ayni org'dan almak on isleme tutarliligi saglar.")
    A("")
    A("| ad | HF id | revision (commit) | Hub son degisiklik | kart lisansi | kaynak kart lisansi |")
    A("|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        A(f"| {ad} | `{r['hf_id']}` | `{r['revision']}` | {r['hub_last_modified']} | {r['hub_kart_lisans']} | "
          f"{r.get('kaynak_repo', '—')}: {r.get('kaynak_kart_lisans', '—')} |")
    A("")
    A("## Butunluk")
    A("| ad | ham dosya | boyut (B) | olculen sha256 | resmi ref | eslesme |")
    A("|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        for fn, i in r["ham_dosyalar"].items():
            A(f"| {ad} | {fn} | {i['boyut_bayt']} | `{i['sha256']}` | {i['resmi_ref']} `{i['resmi_deger']}` | {i['eslesme']} |")
    A("")
    A("Uretilen dosyalar (`icerik_sha256` = sha256(`label\\ttext\\n` satirlari), pyarrow surumunden bagimsiz):")
    A("")
    A("| ad | dosya | satir | sha256 (dosya) | icerik_sha256 | boyut |")
    A("|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        for s, f in r["dosyalar"].items():
            A(f"| {ad} | `{f['dosya']}` | {f['satir']} | `{f['sha256']}` | `{f['icerik_sha256']}` | {f['boyut_bayt']} B |")
        A(f"| {ad} | `data/{ad}/splits.json` | — | `{r['splits_json_sha256']}` | — | — |")
    A("")
    A(f"WS/data toplam: {o['ws_data']['dosya']} dosya, {mb(o['ws_data']['bayt'])}. "
      f"HF onbellegi `{o['hf_onbellek']['yol']}`: {o['hf_onbellek']['dosya']} dosya, {mb(o['hf_onbellek']['bayt'])} "
      f"(alt: " + ", ".join(f"{k} {v['dosya']} dosya/{mb(v['bayt'])}" for k, v in o["hf_onbellek"]["alt"].items())
      + "; `hub` env duman testindeki modeli de icerir).")
    A("")
    A("## Split")
    A("| ad | ham train | ham val | ham test | havuz (pool) | val | test | val kaynagi |")
    A("|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        h = r["ham_satir"]; f = r["dosyalar"]
        A(f"| {ad} | {h.get('train')} | {h.get('validation', '—')} | {h.get('test')} | {f['pool']['satir']} | "
          f"{f['val']['satir']} | {f['test']['satir']} | {r['val_kaynagi']} |")
    A("")
    A("Karar (V4, alan-protokolleri NLP): GLUE SST-2'de test etiketsiz oldugu icin literatur dev raporlar; burada "
      "`SetFit/sst2`'nin etiketli testi var, dolayisiyla resmi dev = val (secim), resmi test = kilitli test. "
      "Bu, deney-sozlesmesi V4'teki 'train'den %5 val' orneginden farklidir; gerekce: test etiketli resmi bolunme mevcut. "
      "Diger uc veri setinde resmi val yok; val train'den ayrildi (kural yukarida). Tum secim/arama val'de; test kilitli, tam test kullanilir.")
    A("")
    A("## Dagilim")
    for ad, r in o["veri"].items():
        A(f"### {ad} (sinif sayisi {len(r['etiket_adlari'])})")
        A("| bolunme | " + " | ".join(f"{k}:{v}" for k, v in r["etiket_adlari"].items()) + " | max/min | kelime ort / medyan / p95 / max |")
        A("|---|" + "---|" * len(r["etiket_adlari"]) + "---|---|")
        for s, d in r["dagilim"].items():
            cells = [str(d["sinif"].get(int(k), {}).get("n", 0)) for k in r["etiket_adlari"]]
            u = d["uzunluk"]
            A(f"| {s} | " + " | ".join(cells) + f" | {d['dengesizlik_orani_max_min']} | "
              f"{u.get('kelime_ort')} / {u.get('kelime_medyan')} / {u.get('kelime_p95')} / {u.get('kelime_max')} |")
        if r["etiket_tutarsizligi"]:
            A(f"Etiket id↔ad tutarsizligi: {r['etiket_tutarsizligi']}")
        A("")
    A("## Sizinti denetimi")
    A("Ham (temizlik oncesi), normalize tam esleme; 'satir' = A'daki eslesen satir, 'benz.' = benzersiz metin:")
    A("")
    A("| ad | train∩test | train∩val | val∩test | ayni metin farkli etiket (train/test) | train ici yineleme | train ici etiket catismasi | test ici yineleme | gevsek train∩test (bilgi) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        s = r["sizinti_ham"]
        def fm(k):
            return f"{s[k]['satir']} ({s[k]['benzersiz']} benz.)" if k in s else "—"
        A(f"| {ad} | {fm('train_kesisim_test')} | {fm('train_kesisim_val')} | {fm('val_kesisim_test')} | "
          f"{s['train_test_ayni_metin_farkli_etiket']} | {s['train_ic_yinelenen_satir']} | {s['train_ic_etiket_catismali_metin']} | "
          f"{s['test_ic_yinelenen_satir']} | {fm('train_kesisim_test_gevsek')} |")
    A("")
    A("Cikarilan satirlar (indeksler `data/<ad>/splits.json` → `cikarilan`) ve temizlik sonrasi denetim:")
    A("")
    A("| ad | train ici yinelenen (havuzdan) | test ile cakisan (havuzdan) | val ile cakisan (havuzdan) | test ile cakisan (val'den) | son: havuz∩test | havuz∩val | val∩test | havuz ici yineleme | test ici yineleme (dokunulmadi) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        c = r["cikarilan_sayilar"]; f = r["sizinti_son"]
        A(f"| {ad} | {c.get('train_ici_yinelenen', 0)} | {c.get('test_ile_cakisan', 0)} | {c.get('val_ile_cakisan', 0)} | "
          f"{c.get('val_test_ile_cakisan_val_idx', '—')} | {f['havuz_kesisim_test']} | {f['havuz_kesisim_val']} | "
          f"{f['val_kesisim_test']} | {f['havuz_ic_yinelenen']} | {f['test_ic_yinelenen_dokunulmadi']} |")
    A("")
    A("Bolme turu: tum veri setlerinde resmi train/test (cumle/haber duzeyi; belge/kullanici kimligi yok). "
      "Gevsek esleme (yalniz [0-9a-z]) bilgi amaclidir; ondan satir cikarilmadi.")
    A("")
    A("## Lisans ve etik")
    for ad, r in o["veri"].items():
        A(f"- **{ad}** (`{r['hf_id']}`): {r['lisans_not']}")
    A("- Hicbiri acik ticari lisans tasimiyor; calisma akademik/arastirma amaclidir. Kisisel veri: musteri yorumlari ve "
      "haber metinleri kamuya acik derlemlerdir; ek anonimlestirme yapilmadi. Tibbi veri yok.")
    A("")
    A("## Literaturle uyum")
    A("| ad | kaynak | bolunme | literatur | HF ham (olculen) | fark |")
    A("|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        u = r["literatur_uyum"]
        for k in ("train", "validation", "test", "toplam"):
            if k in u:
                A(f"| {ad} | {u['kaynak']} | {k} | {u[k]['literatur']} | {u[k]['hf_ham']} | {u[k]['fark']} |")
        A(f"| {ad} | {u['kaynak']} | sinif sayisi | {u['sinif_sayisi']['literatur']} | {u['sinif_sayisi']['olculen']} | — |")
    A("")
    A("Fark != 0 ise nedeni asagida 'Belirsizlikler'e elle eklenmelidir (betik yalniz olcer).")
    A("")
    A("## Belirsizlikler")
    A("- CR'nin resmi bir train/test bolunmesi yoktur; `SetFit/CR` bolunmesi kaynagi belirsiz yerel JSON'lardan "
      "(`create_dataset.py`) uretilmistir; `create_dataset.py` dosyaya 'a' (ekle) kipinde yazar — yinelenme sayisi yukarida olculdu.")
    A("- Lisanslar Hub kartlarinda 'unknown'/beyansiz; ticari kullanim icin izin varsayilmamalidir.")
    A("- `.parquet` dosya sha256'si pyarrow surumune baglidir; tekrar uretilebilirlik icin `icerik_sha256` esas alinmalidir.")
    (DATA / "data_manifest.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
