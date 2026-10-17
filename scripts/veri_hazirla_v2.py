# -*- coding: utf-8 -*-
"""K2 veri hazirlama v2 -- konu 1.7 (SetFit ornek secimi), genisletilmis veri paketi.

v1 (`veri_hazirla.py`, data/{sst2,cr,trec,agnews}) DEGISTIRILMEZ; bu betik yalniz yeni klasorlere
(data/{banking77,clinc150,dbpedia14,emotion,ng20,ttc4900}) ve data/data_manifest_v2.{md,json} dosyalarina yazar.

Calistirma (PowerShell, proje kokunden; indirme icin HF_HUB_OFFLINE=0, sonra 1):
  $env:HF_HOME='~\\hf17'; $env:HF_HUB_OFFLINE='0'; $env:PYTHONIOENCODING='utf-8'; $env:NO_COLOR='1'
  & "deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\env\\.venv\\Scripts\\python.exe" `
    "deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\scripts\\veri_hazirla_v2.py"

Kurallar (v1 ile ayni, ek maddeler isaretli):
  1. Sabit commit (revision) + ham dosya hash denetimi (LFS sha256, yoksa git blob sha1).
  2. Resmi bolunmesi olmayan veri (TTC4900): tek bolunmeden seed=0 sinif-katmanli %80/%20 train/test [v2].
  3. val: resmi val varsa o kullanilir; resmi val > 1000 ise seed=1234 sinif-katmanli 1000'lik alt orneklem [v2]
     (kalan resmi val satirlari hicbir yere girmez). Resmi val yoksa train'den sinif-katmanli,
     seed=1234, n_val = min(1000, floor(0.1*n_aday)).
  4. Test > 5000 ise seed=1234 sinif-katmanli 5000'lik alt orneklem; KOSUMDAN ONCE sabitlenir [v2].
     Yalniz etiket sayimi (katmanlama) kullanilir; test icerigi analiz edilmez.
  5. Sizinti: normalize metin (lowercase + bosluk sikistirma + strip) pool/val/test kesisimleri;
     havuzdaki cakisanlar TAM (alt orneklenmemis) teste gore cikarilir (muhafazakar). Bos metinler havuz/val'den
     cikarilir [v2; 20NG'de basliksiz/alintisiz bos gonderiler]. Test satirlari degistirilmez.
  6. Havuz > 20000 ise aday evreni notu (varyantlar/_ortak/gomme.py: RandomState(1234) 20k alt orneklem) --
     havuz kuculmez, yalniz raporlanir [v2].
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
TEST_CAP = 5000
POOL_NOTE = 20000          # gomme.py AG_ALT_N
SPLIT_SEED_NO_OFFICIAL = 0  # TTC4900 train/test ayrimi
V1_POOL_SIZES = {"sst2": 6909, "cr": 3051, "trec": 4833, "agnews": 118839}

# Commit'ler 2026-10-07'de Hub API'den okundu (huggingface.co/api/datasets/<id>).
DATASETS = OrderedDict([
    ("banking77", dict(
        repo="legacy-datasets/banking77", revision="f54121560de48f2852f90be299010d1d6dc612ec", fmt="parquet",
        files={"train": "data/train-00000-of-00001.parquet", "test": "data/test-00000-of-00001.parquet"},
        text_cols=["text"], label_col="label",
        origin_repo="PolyAI/banking77",
        secim_gerekce=("`PolyAI/banking77` yalniz yukleme betigi (banking77.py) iceriyor; datasets 5.x betikli veri "
                       "yuklemiyor ve depoda refs/convert/parquet yok. `legacy-datasets/banking77`, HF'nin eski kanonik "
                       "`banking77` kopyasinin parquet donusumudur (ayni ClassLabel listesi, cc-by-4.0). Icerik, PolyAI "
                       "GitHub ham CSV'leriyle karsilastirildi (asagida 'kaynak capraz denetim'). SetFit org'unda banking77 yok."),
        github_csv={"train": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
                    "test": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"},
        lit=dict(kaynak="Casanueva vd. 2020 (NLP4ConvAI), BANKING77", train=10003, test=3080, n_class=77),
        lisans_not=("CC BY 4.0 (Hub karti + PolyAI deposu). Atif: Casanueva vd. 2020. Ticari kullanim atifla serbest. "
                    "Musteri hizmeti sorgulari sentetik/derlenmis; kisisel veri beyani yok."),
    )),
    ("clinc150", dict(
        repo="clinc/clinc_oos", revision="155b9c710419136e17307b80d0a13e68cd46b4ec", fmt="parquet",
        files={"train": "plus/train-00000-of-00001.parquet", "validation": "plus/validation-00000-of-00001.parquet",
               "test": "plus/test-00000-of-00001.parquet"},
        text_cols=["text"], label_col="intent", drop_label_name="oos",
        origin_repo=None,
        secim_gerekce=("`clinc_oos` kimligi `clinc/clinc_oos`'a yonleniyor; 'plus' yapilandirmasi (resmi; oos egitim "
                       "orneklerinin arttirildigi surum). Out-of-scope ('oos') sinifi TUM bolunmelerden CIKARILDI -> "
                       "150 in-scope niyet; gorev kapali kume siniflandirma."),
        lit=dict(kaynak="Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos)",
                 train=15250, validation=3100, test=5500, n_class=151,
                 inscope=dict(train=15000, validation=3000, test=4500, n_class=150)),
        lisans_not=("Hub kartinda 'cc-by-3.0' (Lisans bolumu 'More Information Needed'); kaynak depo "
                    "clinc/oos-eval CC BY 3.0. Atif: Larson vd. 2019. Kitle kaynakli (crowdsourced) sorgular; kisisel veri beyani yok."),
    )),
    ("dbpedia14", dict(
        repo="fancyzhx/dbpedia_14", revision="9abd46cf7fc8b4c64290f26993c540b92aa145ac", fmt="parquet",
        files={"train": "dbpedia_14/train-00000-of-00001.parquet", "test": "dbpedia_14/test-00000-of-00001.parquet"},
        text_cols=["title", "content"], label_col="label",
        origin_repo=None,
        secim_gerekce=("Kanonik `fancyzhx/dbpedia_14` (eski `dbpedia_14`). Metin = title + ' ' + content (Zhang vd. 2015 "
                       "ve v1 SetFit/ag_news ile ayni birlestirme kurali: baslik + govde)."),
        lit=dict(kaynak="Zhang vd. 2015 (NeurIPS), DBpedia-14", train=560000, test=70000, n_class=14),
        lisans_not=("CC BY-SA 3.0 + GNU FDL (Hub karti ve Lisans bolumu). Atif: Zhang vd. 2015; Lehmann vd. 2015 (DBpedia). "
                    "Wikipedia ozetleri; ShareAlike yukumlulugu turev veri dagitiminda gecerlidir."),
    )),
    ("emotion", dict(
        repo="dair-ai/emotion", revision="cab853a1dbdf4c42c2b3ef2173804746df8825fe", fmt="parquet",
        files={"train": "split/train-00000-of-00001.parquet", "validation": "split/validation-00000-of-00001.parquet",
               "test": "split/test-00000-of-00001.parquet"},
        text_cols=["text"], label_col="label",
        origin_repo=None,
        secim_gerekce=("Kanonik `dair-ai/emotion`, 'split' yapilandirmasi (16k/2k/2k resmi bolunme). `SetFit/emotion` "
                       "ayni bolunmenin jsonl kopyasidir; kart lisans bilgisi tasidigi icin kanonik surum secildi."),
        lit=dict(kaynak="Saravia vd. 2018 (EMNLP), CARER / emotion", train=16000, validation=2000, test=2000, n_class=6),
        lisans_not=("Hub karti 'other'; Lisans bolumu: 'The dataset should be used for educational and research purposes "
                    "only' -> yalniz egitim/arastirma. Atif: Saravia vd. 2018. Twitter iletileri (kullanici adi "
                    "icermeyen islenmis metin); ek anonimlestirme yapilmadi."),
    )),
    ("ng20", dict(
        repo="SetFit/20_newsgroups", revision="f1b91292074e7cfb69be58b642d583ec262f30ed", fmt="jsonl",
        files={"train": "train.jsonl", "test": "test.jsonl"},
        text_cols=["text"], label_col="label", label_text_col="label_text",
        origin_repo=None,
        secim_gerekce=("`SetFit/20_newsgroups` secildi: depodaki `create_dataset.py` dogrudan "
                       "`sklearn.datasets.fetch_20newsgroups(subset=split, remove=('headers','footers','quotes'))` "
                       "cagirir -> istenen sklearn esdegeri, bylate train/test bolunmesi; baslik/imza/alinti sizintisi "
                       "onlenmis. Sabit commit + hash ile sklearn'in calisma aninda indirmesinden daha tekrar uretilebilir."),
        lit=dict(kaynak="Lang 1995; sklearn 20newsgroups-bydate", train=11314, test=7532, n_class=20),
        lisans_not=("SetFit kartinda lisans beyani yok; orijinal derlem (Lang 1995, qwone.com/~jason/20Newsgroups) icin "
                    "acik lisans yok, arastirmada yaygin kullanim. Usenet iletileri: basliklar (e-posta adresleri) "
                    "cikarildi, govdede ad/e-posta kalabilir. Ticari kullanim icin acik izin yok."),
    )),
    ("ttc4900", dict(
        repo="savasy/ttc4900", revision="236e17b0c497ceb5437c175cb1ffaae201bfb287", fmt="parquet",
        files={"tek": "ttc4900/train-00000-of-00001.parquet"},
        text_cols=["text"], label_col="category",
        origin_repo=None, no_official_split=True,
        secim_gerekce=("`savasy/ttc4900` (TTC4900 yazarinin Hub kopyasi; 'ttc4900' kimligi buraya yonleniyor). "
                       "Resmi bolunme YOK (tek 'train' bolunmesi, 4900 haber) -> seed=0 sinif-katmanli %80/%20 "
                       "train/test ayrildi; val bu train'den ayrildi."),
        lit=dict(kaynak="Yildirim & Yildiz 2018 (SDU FBED); kemik grubu, TTC4900", total=4900, n_class=7),
        lisans_not=("Hub karti 'unknown'; kart: 'Kaggle sayfasina dipnot + makalelerden birine atif'. Kaynak: Yildiz "
                    "Teknik Universitesi kemik grubu haberleri. Ticari kullanim icin acik izin yok; arastirma amacli."),
    )),
])


def log(*a):
    print(*a, flush=True)


def retry(fn, *args, tries=6, base=5, **kw):
    last = None
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as e:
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


def norm_loose(t):  # yalniz bilgi amacli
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
        kelime_p95=round(float(np.percentile(w, 95)), 1), kelime_min=int(w.min()), kelime_max=int(w.max()),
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
    card = getattr(info, "card_data", None)
    lic = None
    if card is not None:
        try:
            lic = card.get("license")
        except Exception:
            lic = getattr(card, "license", None)
    tree = {}
    for f in retry(lambda: list(api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True))):
        lfs = getattr(f, "lfs", None)
        lfs_sha = None
        if lfs is not None:
            lfs_sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if hasattr(lfs, "get") else None)
        tree[f.path] = dict(size=getattr(f, "size", None), blob_id=getattr(f, "blob_id", None), lfs_sha256=lfs_sha)
    return dict(sha=info.sha, last_modified=str(getattr(info, "last_modified", "")), license=lic, tree=tree)


def strat_take(labels, n_take, seed):
    """labels icinden sinif-katmanli n_take indeks (sirali) + kalan (sirali)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    rest, take = train_test_split(idx, test_size=n_take, stratify=labels, random_state=seed, shuffle=True)
    return np.sort(take), np.sort(rest)


def load_frames(cfg, local_paths):
    """-> (frames{split: DataFrame[text,label,label_text,orig_idx]}, names{id: ad})"""
    import datasets
    names = None
    frames = {}
    for split, p in local_paths.items():
        if cfg["fmt"] == "parquet":
            ds = datasets.load_dataset("parquet", data_files={split: p}, split=split)
            feat = ds.features[cfg["label_col"]]
            if hasattr(feat, "names"):
                nm = {i: n for i, n in enumerate(feat.names)}
                assert names is None or names == nm, "bolunmeler arasi ClassLabel farki"
                names = nm
            d = ds.to_pandas()
        else:
            d = pd.read_json(p, lines=True, dtype=False)
        if len(cfg["text_cols"]) == 1:
            text = d[cfg["text_cols"][0]].astype(str)
        else:
            text = d[cfg["text_cols"][0]].astype(str).str.strip()
            for c in cfg["text_cols"][1:]:
                text = text + " " + d[c].astype(str).str.strip()
        f = pd.DataFrame({"text": text, "label": d[cfg["label_col"]].astype("int64")})
        if cfg.get("label_text_col"):
            f["label_text"] = d[cfg["label_text_col"]].astype(str)
        f["orig_idx"] = np.arange(len(f))
        frames[split] = f
    if names is None:  # jsonl: label_text'ten
        allf = pd.concat(frames.values())
        pairs = {}
        for y, t in zip(allf["label"], allf["label_text"]):
            pairs.setdefault(int(y), set()).add(t)
        bad = {k: sorted(v) for k, v in pairs.items() if len(v) > 1}
        assert not bad, f"etiket id<->ad tutarsiz: {bad}"
        names = {k: sorted(v)[0] for k, v in sorted(pairs.items())}
    for f in frames.values():
        f["label_text"] = f["label"].map(names)
    return frames, names


def github_crosscheck(cfg, frames):
    """Banking77: PolyAI GitHub ham CSV ile (metin, etiket adi) coklu kume karsilastirmasi (bilgi)."""
    import io
    import httpx
    out = OrderedDict()
    for split, url in cfg["github_csv"].items():
        try:
            r = retry(httpx.get, url, timeout=60, follow_redirects=True, tries=3)
            r.raise_for_status()
            g = pd.read_csv(io.StringIO(r.text))
            a = Counter(zip(g["text"].astype(str), g["category"].astype(str)))
            f = frames[split]
            b = Counter(zip(f["text"], f["label_text"]))
            out[split] = dict(github_satir=int(len(g)), hub_satir=int(len(f)), github_sha256=hashlib.sha256(r.content).hexdigest(),
                              coklu_kume_esit=bool(a == b), yalniz_github=int(sum((a - b).values())), yalniz_hub=int(sum((b - a).values())))
        except Exception as e:
            out[split] = f"okunamadi: {type(e).__name__}: {e}"
    return out


def main():
    import datasets
    import huggingface_hub
    import pyarrow
    import sklearn
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    out = OrderedDict(
        tarih=started, makine=platform.node(), os=platform.platform(), python=platform.python_version(),
        surumler=dict(datasets=datasets.__version__, huggingface_hub=huggingface_hub.__version__,
                      pandas=pd.__version__, pyarrow=pyarrow.__version__, sklearn=sklearn.__version__,
                      numpy=np.__version__),
        HF_HOME=os.environ["HF_HOME"], seed=SEED, val_kurali=f"resmi val (>{VAL_CAP} ise katmanli {VAL_CAP} alt orneklem) "
        f"yoksa min({VAL_CAP}, floor({VAL_FRAC}*n_aday))", test_kurali=f"test > {TEST_CAP} ise seed={SEED} katmanli {TEST_CAP}",
        normalizasyon="lowercase + \\s+ -> ' ' + strip", veri=OrderedDict(),
    )

    for ad, cfg in DATASETS.items():
        log(f"== {ad}: {cfg['repo']}@{cfg['revision'][:10]}")
        rec = OrderedDict(hf_id=cfg["repo"], revision=cfg["revision"], secim_gerekce=cfg["secim_gerekce"])
        hi = hub_info(api, cfg["repo"], cfg["revision"])
        assert hi["sha"] == cfg["revision"], f"revision uyusmazligi: {hi['sha']}"
        rec["hub_last_modified"] = hi["last_modified"]
        rec["hub_kart_lisans"] = hi["license"]
        if cfg["origin_repo"]:
            try:
                oi = retry(api.dataset_info, cfg["origin_repo"], tries=3)
                oc = getattr(oi, "card_data", None)
                rec["kaynak_repo"] = cfg["origin_repo"]
                rec["kaynak_repo_sha"] = oi.sha
                rec["kaynak_kart_lisans"] = oc.get("license") if oc is not None else None
            except Exception as e:
                rec["kaynak_kart_lisans"] = f"okunamadi: {e}"
        rec["lisans_not"] = cfg["lisans_not"]

        # --- V2: ham dosya butunlugu
        integ = OrderedDict()
        local = OrderedDict()
        for split, fn in cfg["files"].items():
            p = retry(hf_hub_download, cfg["repo"], fn, repo_type="dataset", revision=cfg["revision"])
            t = hi["tree"].get(fn, {})
            meas_sha, meas_blob, size = sha256_file(p), git_blob_sha1(p), os.path.getsize(p)
            if t.get("lfs_sha256"):
                ok = meas_sha == t["lfs_sha256"]; ref = "LFS sha256"
            else:
                ok = meas_blob == t.get("blob_id"); ref = "git blob sha1"
            integ[fn] = dict(boyut_bayt=size, hub_boyut=t.get("size"), sha256=meas_sha, git_blob_sha1=meas_blob,
                             resmi_ref=ref, resmi_deger=t.get("lfs_sha256") or t.get("blob_id"), eslesme=bool(ok))
            log(f"  {fn}: {size} B, {ref} eslesme={ok}")
            if not ok:
                raise SystemExit(f"HASH UYUSMAZLIGI: {cfg['repo']}/{fn}")
            local[split] = p
        rec["ham_dosyalar"] = integ

        # --- V1: yukleme
        frames, names = load_frames(cfg, local)
        rec["ham_satir"] = {s: int(len(f)) for s, f in frames.items()}
        rec["ham_sinif_sayisi"] = len(names)
        if cfg.get("github_csv"):
            rec["kaynak_capraz_denetim"] = github_crosscheck(cfg, frames)
            log(f"  github capraz: {rec['kaynak_capraz_denetim']}")

        # --- sinif cikarma (CLINC oos)
        if cfg.get("drop_label_name"):
            inv = {v: k for k, v in names.items()}
            oid = inv[cfg["drop_label_name"]]
            rec["cikarilan_sinif"] = dict(ad=cfg["drop_label_name"], id=int(oid),
                                          satir={s: int((f["label"] == oid).sum()) for s, f in frames.items()})
            keep = sorted(k for k in names if k != oid)
            remap = {old: new for new, old in enumerate(keep)}
            for s in frames:
                f = frames[s]
                f = f.loc[f["label"] != oid].copy()
                f["label"] = f["label"].map(remap).astype("int64")
                frames[s] = f
            names = {remap[k]: names[k] for k in keep}
            rec["etiket_yeniden_numara"] = f"orijinal id -> yeni id: sirali in-scope ({len(keep)} sinif), '{cfg['drop_label_name']}' (id {oid}) cikarildi"
            rec["sinif_cikarma_sonrasi_satir"] = {s: int(len(f)) for s, f in frames.items()}

        # --- resmi bolunmesi olmayan veri: seed=0 katmanli %80/%20
        if cfg.get("no_official_split"):
            a = frames.pop("tek")
            # Test henuz yok: once normalize-tekillestir (ilki kalir) -> train/test arasi yapisal sizinti 0.
            an = a["text"].map(norm)
            g = pd.DataFrame({"n": an, "y": a["label"]}).groupby("n")["y"].nunique()
            dmask = an.duplicated(keep="first")
            bosm = an == ""
            tek_on = OrderedDict(ham=int(len(a)), yinelenen_cikarilan=int(dmask.sum()),
                                 etiket_catismali_metin=int((g > 1).sum()), bos_cikarilan=int((bosm & ~dmask).sum()),
                                 yinelenen_idx=a.loc[dmask, "orig_idx"].astype(int).tolist())
            a = a.loc[~dmask & ~bosm]
            n_test = int(round(0.2 * len(a)))
            te_i, tr_i = strat_take(a["label"].values, n_test, SPLIT_SEED_NO_OFFICIAL)
            frames["train"] = a.iloc[tr_i].copy()
            frames["test"] = a.iloc[te_i].copy()
            rec["bolunme_uretildi"] = dict(seed=SPLIT_SEED_NO_OFFICIAL, oran="80/20 sinif-katmanli",
                                           on_tekillestirme={k: v for k, v in tek_on.items() if k != "yinelenen_idx"},
                                           train=int(len(tr_i)), test=int(len(te_i)),
                                           aciklama="orig_idx = HF 'train' bolunmesindeki (tek bolunme) satir sirasi; "
                                                    "bolmeden once normalize-tekillestirme (ilki kalir)")
            rec["_tek_on_idx"] = tek_on["yinelenen_idx"]
        rec["etiket_adlari"] = names

        for f in frames.values():
            f["n"] = f["text"].map(norm)
            f["nl"] = f["text"].map(norm_loose)
        train, test_full = frames["train"], frames["test"]
        has_val = "validation" in frames
        rec["bos_metin"] = {s: int((f["n"] == "").sum()) for s, f in frames.items()}

        # --- ham sizinti
        raw = OrderedDict()
        r, u = overlap(train["n"], test_full["n"]); raw["train_kesisim_test"] = dict(satir=r, benzersiz=u)
        r, u = overlap(train["nl"], test_full["nl"]); raw["train_kesisim_test_gevsek"] = dict(satir=r, benzersiz=u)
        if has_val:
            v = frames["validation"]
            r, u = overlap(train["n"], v["n"]); raw["train_kesisim_val"] = dict(satir=r, benzersiz=u)
            r, u = overlap(v["n"], test_full["n"]); raw["val_kesisim_test"] = dict(satir=r, benzersiz=u)
        for s, f in frames.items():
            g = f.groupby("n")["label"].agg(["size", "nunique"])
            raw[f"{s}_ic_yinelenen_satir"] = int(f["n"].duplicated().sum())
            raw[f"{s}_ic_etiket_catismali_metin"] = int((g["nunique"] > 1).sum())
        tl = dict(zip(test_full["n"], test_full["label"]))
        raw["train_test_ayni_metin_farkli_etiket"] = int(sum(1 for t, y in zip(train["n"], train["label"])
                                                             if t in tl and tl[t] != y))
        rec["sizinti_ham"] = raw

        # --- test alt orneklemi (yalniz etiket sayimi ile katmanlama)
        if len(test_full) > TEST_CAP:
            t_take, _ = strat_take(test_full["label"].values, TEST_CAP, SEED)
            test = test_full.iloc[t_take]
            rec["test_alt_orneklem"] = dict(uygulandi=True, tam=int(len(test_full)), alt=int(len(test)), seed=SEED,
                                            yontem="sklearn train_test_split(stratify=label) -- yalniz etiket sayimi")
        else:
            test = test_full
            rec["test_alt_orneklem"] = dict(uygulandi=False, tam=int(len(test_full)), alt=int(len(test_full)))

        # --- temizlik
        removed = OrderedDict()
        bos = train["n"] == ""
        removed["bos_metin"] = train.loc[bos, "orig_idx"].astype(int).tolist()
        cand = train.loc[~bos]
        dup_mask = cand["n"].duplicated(keep="first")
        removed["train_ici_yinelenen"] = cand.loc[dup_mask, "orig_idx"].astype(int).tolist()
        cand = cand.loc[~dup_mask]
        test_set = set(test_full["n"])  # muhafazakar: TAM teste gore
        tmask = cand["n"].isin(test_set)
        removed["test_ile_cakisan"] = cand.loc[tmask, "orig_idx"].astype(int).tolist()
        cand = cand.loc[~tmask]

        if has_val:
            val = frames["validation"]
            vb = val["n"] == ""
            removed["val_bos_metin_val_idx"] = val.loc[vb, "orig_idx"].astype(int).tolist()
            val = val.loc[~vb]
            vmask = val["n"].isin(test_set)
            removed["val_test_ile_cakisan_val_idx"] = val.loc[vmask, "orig_idx"].astype(int).tolist()
            val = val.loc[~vmask]
            n_val_off = int(len(val))
            if len(val) > VAL_CAP:
                v_take, _ = strat_take(val["label"].values, VAL_CAP, SEED)
                val = val.iloc[v_take]
                val_src = (f"resmi validation; bos/test-cakisan cikarildi ({n_val_off} kaldi) -> seed={SEED} sinif-katmanli "
                           f"{VAL_CAP} alt orneklem (kalan {n_val_off - VAL_CAP} resmi val satiri kullanilmaz)")
            else:
                val_src = "resmi validation; bos/test-cakisan val satirlari cikarildi"
            vset = set(val["n"])
            pmask = cand["n"].isin(vset)
            removed["val_ile_cakisan"] = cand.loc[pmask, "orig_idx"].astype(int).tolist()
            pool = cand.loc[~pmask]
            n_val_target = None
        else:
            n_val_target = int(min(VAL_CAP, math.floor(VAL_FRAC * len(cand))))
            v_take, p_take = strat_take(cand["label"].values, n_val_target, SEED)
            val = cand.iloc[v_take]
            pool = cand.iloc[p_take]
            vset = set(val["n"])
            pmask = pool["n"].isin(vset)
            removed["val_ile_cakisan"] = pool.loc[pmask, "orig_idx"].astype(int).tolist()
            pool = pool.loc[~pmask]
            val_src = (f"train'den sinif-katmanli ayrildi: seed={SEED}, n_val=min({VAL_CAP}, "
                       f"floor({VAL_FRAC}*{len(cand)}))={n_val_target} (aday = bos-olmayan tekil + testle cakismayan train)")

        final = OrderedDict()
        final["havuz_kesisim_test"] = overlap(pool["n"], test["n"])[0]
        final["havuz_kesisim_test_tam"] = overlap(pool["n"], test_full["n"])[0]
        final["havuz_kesisim_val"] = overlap(pool["n"], val["n"])[0]
        final["val_kesisim_test"] = overlap(val["n"], test["n"])[0]
        final["havuz_ic_yinelenen"] = int(pool["n"].duplicated().sum())
        final["val_ic_yinelenen"] = int(val["n"].duplicated().sum())
        final["test_ic_yinelenen_dokunulmadi"] = int(test["n"].duplicated().sum())
        final["test_bos_metin_dokunulmadi"] = int((test["n"] == "").sum())
        final["gevsek_havuz_kesisim_test_bilgi"] = overlap(pool["nl"], test["nl"])[0]
        assert final["havuz_kesisim_test_tam"] == 0 and final["havuz_kesisim_val"] == 0 and final["val_kesisim_test"] == 0
        rec["sizinti_son"] = final
        rec["cikarilan_sayilar"] = {k: len(v) for k, v in removed.items()}
        # sinif basina min val
        rec["val_sinif_min"] = int(val["label"].value_counts().min())
        rec["val_sinif_sayisi"] = int(val["label"].nunique())
        rec["havuz_sinif_sayisi"] = int(pool["label"].nunique())
        rec["test_sinif_sayisi"] = int(test["label"].nunique())

        # --- kaydet
        od = DATA / ad
        od.mkdir(parents=True, exist_ok=True)
        files = OrderedDict()
        dist_all = OrderedDict()
        for sname, f in (("pool", pool), ("val", val), ("test", test)):
            outdf = f[["text", "label"]].reset_index(drop=True)
            p = od / f"{sname}.parquet"
            outdf.to_parquet(p, index=False, engine="pyarrow")
            dist, imb = class_dist(outdf["label"], names)
            files[sname] = dict(dosya=str(p.relative_to(WS)).replace("\\", "/"), satir=int(len(outdf)),
                                sha256=sha256_file(p), icerik_sha256=content_hash(outdf), boyut_bayt=os.path.getsize(p))
            dist_all[sname] = dict(sinif=dist, dengesizlik_orani_max_min=imb, uzunluk=len_summary(outdf["text"]))
            log(f"  {sname}: {len(outdf)} satir, sinif={len(dist)}, dengesizlik={imb}")
        rec["dosyalar"] = files
        rec["dagilim"] = dist_all
        rec["val_kaynagi"] = val_src

        # --- aday evreni notu (havuz > 20000; havuz kuculmez)
        if len(pool) > POOL_NOTE:
            rng = np.random.RandomState(SEED)
            ana = np.sort(rng.choice(len(pool), size=POOL_NOTE, replace=False))
            cd = Counter(int(x) for x in pool["label"].values[ana])
            rec["aday_evreni_notu"] = dict(
                havuz=int(len(pool)), aday_evreni=POOL_NOTE, kural="np.random.RandomState(1234).choice(len(havuz), 20000, replace=False), sirali "
                "(varyantlar/_ortak/gomme.py ana_idx; su an yalniz 'agnews' icin kodlu -- v2 veri adlari eklenmeli)",
                aday_sinif_min=int(min(cd.values())), aday_sinif_max=int(max(cd.values())),
                aday_idx_sha256=hashlib.sha256(ana.astype(np.int64).tobytes()).hexdigest())

        # --- splits.json
        splits = OrderedDict(
            veri=ad, hf_id=cfg["repo"], revision=cfg["revision"], seed=SEED,
            val_kaynagi=val_src, n_val_hedef=n_val_target, normalizasyon=out["normalizasyon"],
            aciklama=("Indeksler HF bolunmesindeki 0-tabanli satir sirasidir (TTC4900: tek 'train' bolunmesi; CLINC: oos "
                      "cikarilmadan onceki sira). pool/val/test parquet satir sirasi bu listelerle ayni. "
                      "'val_idx' resmi val varsa validation, yoksa train indeksidir. Etiketler yeniden numaralandiysa "
                      "'etiket_adlari' yeni id -> ad eslemesidir."),
            etiket_adlari={int(k): v for k, v in names.items()},
            pool_train_idx=pool["orig_idx"].astype(int).tolist(),
            val_idx=val["orig_idx"].astype(int).tolist(),
            val_idx_kaynak_bolunme="validation" if has_val else "train",
            test_idx=test["orig_idx"].astype(int).tolist(),
            test_alt_orneklem=rec["test_alt_orneklem"],
            bolunme_uretildi=rec.get("bolunme_uretildi"),
            ttc_train_idx=(frames["train"]["orig_idx"].astype(int).tolist() if cfg.get("no_official_split") else None),
            ttc_bolme_oncesi_yinelenen_idx=rec.pop("_tek_on_idx", None),
            cikarilan=removed,
        )
        (od / "splits.json").write_text(json.dumps(splits, ensure_ascii=False), encoding="utf-8")
        rec["splits_json_sha256"] = sha256_file(od / "splits.json")

        # --- literaturle uyum
        lit = cfg["lit"]
        uy = OrderedDict(kaynak=lit["kaynak"])
        for k in ("train", "validation", "test"):
            if k in lit:
                uy[k] = dict(literatur=lit[k], hf_ham=rec["ham_satir"].get(k), fark=(rec["ham_satir"].get(k) or 0) - lit[k])
        if "total" in lit:
            tot = sum(rec["ham_satir"].values())
            uy["toplam"] = dict(literatur=lit["total"], hf_ham=tot, fark=tot - lit["total"])
        uy["sinif_sayisi"] = dict(literatur=lit["n_class"], olculen=rec["ham_sinif_sayisi"])
        if "inscope" in lit:
            ins = lit["inscope"]
            for k in ("train", "validation", "test"):
                m = rec["sinif_cikarma_sonrasi_satir"][k]
                uy[f"inscope_{k}"] = dict(literatur=ins[k], hf_ham=m, fark=m - ins[k])
            uy["inscope_sinif_sayisi"] = dict(literatur=ins["n_class"], olculen=len(names))
        rec["literatur_uyum"] = uy
        rec["v1_havuz_boyu_cakismasi"] = [k for k, v in V1_POOL_SIZES.items() if v == len(pool)]
        out["veri"][ad] = rec

    # v2 havuz boylari birbirinden farkli mi (kmeans/secim.py _veri_adi havuz uzunluguyla esler)
    sizes = Counter(r["dosyalar"]["pool"]["satir"] for r in out["veri"].values())
    out["havuz_boyu_benzersiz"] = all(c == 1 for c in sizes.values()) and not any(
        r["v1_havuz_boyu_cakismasi"] for r in out["veri"].values())

    n, s = dir_stats(os.environ["HF_HOME"])
    out["hf_onbellek"] = dict(yol=os.environ["HF_HOME"], dosya=n, bayt=s)
    tot_n, tot_b = 0, 0
    for ad in DATASETS:
        a, b = dir_stats(DATA / ad); tot_n += a; tot_b += b
    out["v2_data"] = dict(dosya=tot_n, bayt=tot_b)
    (DATA / "data_manifest_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(out)
    log("Bitti ->", DATA / "data_manifest_v2.md")


def mb(b):
    return f"{b / 1048576:.2f} MB"


def write_md(o):
    L = []
    A = L.append
    A("# Veri Manifesti v2 — Banking77 / CLINC150 / DBpedia-14 / Emotion / 20 Newsgroups / TTC4900 (1.7 / nlp-7)")
    A("")
    A("Bu dosya `scripts/veri_hazirla_v2.py` tarafindan uretildi; her sayi betigin ciktisidir (elle duzenlemeyin). "
      "v1 verileri (`data/{sst2,cr,trec,agnews}`, `data_manifest.md`) bu betikten etkilenmez.")
    A("")
    A("Indirme komutu (PowerShell, proje kokunden):")
    A("```powershell")
    A("$env:HF_HOME='~\\hf17'; $env:HF_HUB_OFFLINE='0'; $env:PYTHONIOENCODING='utf-8'; $env:NO_COLOR='1'")
    A("& \"deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\env\\.venv\\Scripts\\python.exe\" "
      "\"deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for\\scripts\\veri_hazirla_v2.py\"")
    A("```")
    A("Icerde: `hf_hub_download(<hf_id>, <dosya>, revision=<sha>)` (hash denetimi) + `datasets.load_dataset('parquet', data_files=...)` "
      "veya jsonl okuma. Koşumlarda `HF_HUB_OFFLINE=1`.")
    A("")
    A(f"Tarih: {o['tarih']} · Hedef makine: {o['makine']} (yerel, {o['os']}) · Ortam: `env/.venv` Python {o['python']} · "
      + " · ".join(f"{k} {v}" for k, v in o["surumler"].items()))
    A(f"HF_HOME: `{o['HF_HOME']}` · seed={o['seed']} · val kurali: {o['val_kurali']} · test kurali: {o['test_kurali']} · "
      f"normalizasyon: {o['normalizasyon']}")
    A("")
    A("## Secilen HF kimlikleri ve gerekce")
    for ad, r in o["veri"].items():
        A(f"- **{ad}** (`{r['hf_id']}`): {r['secim_gerekce']}")
    A("")
    A("| ad | HF id | revision (commit) | Hub son degisiklik | kart lisansi | kaynak kart |")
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
    for ad, r in o["veri"].items():
        if r.get("kaynak_capraz_denetim"):
            A(f"Kaynak capraz denetim ({ad}, PolyAI GitHub ham CSV ↔ Hub parquet, (metin, etiket adi) coklu kume):")
            A("")
            for s, c in r["kaynak_capraz_denetim"].items():
                if isinstance(c, dict):
                    A(f"- {s}: GitHub {c['github_satir']} / Hub {c['hub_satir']} satir · esit={c['coklu_kume_esit']} · "
                      f"yalniz GitHub {c['yalniz_github']} · yalniz Hub {c['yalniz_hub']} · GitHub sha256 `{c['github_sha256']}`")
                else:
                    A(f"- {s}: {c}")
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
    A(f"v2 veri klasorleri toplam: {o['v2_data']['dosya']} dosya, {mb(o['v2_data']['bayt'])}. "
      f"HF onbellegi `{o['hf_onbellek']['yol']}` (v1 + v2 + modeller): {o['hf_onbellek']['dosya']} dosya, {mb(o['hf_onbellek']['bayt'])}.")
    A("")
    A("## Split")
    A("| ad | ham train | ham val | ham test | sinif (ham→kullanilan) | havuz (pool) | val | test (kullanilan / tam) | val kaynagi |")
    A("|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        h = r.get("sinif_cikarma_sonrasi_satir") or r["ham_satir"]
        if r.get("bolunme_uretildi"):
            h = dict(train=r["bolunme_uretildi"]["train"], test=r["bolunme_uretildi"]["test"])
        f = r["dosyalar"]; ta = r["test_alt_orneklem"]
        A(f"| {ad} | {h.get('train')} | {h.get('validation', '—')} | {h.get('test')} | {r['ham_sinif_sayisi']}→{len(r['etiket_adlari'])} | "
          f"{f['pool']['satir']} | {f['val']['satir']} | {f['test']['satir']} / {ta['tam']} | {r['val_kaynagi']} |")
    A("")
    A("Notlar:")
    for ad, r in o["veri"].items():
        if r.get("cikarilan_sinif"):
            c = r["cikarilan_sinif"]
            A(f"- **{ad}**: '{c['ad']}' (out-of-scope, id {c['id']}) sinifi cikarildi — satir: "
              + ", ".join(f"{k} {v}" for k, v in c["satir"].items()) + f". {r['etiket_yeniden_numara']}. "
              "Gorev 150 in-scope niyetle kapali kume siniflandirmadir; OOS tespiti degerlendirilmez.")
        if r.get("bolunme_uretildi"):
            b = r["bolunme_uretildi"]
            o_ = b["on_tekillestirme"]
            A(f"- **{ad}**: bolmeden once normalize-tekillestirme: ham {o_['ham']} → {o_['yinelenen_cikarilan']} yinelenen "
              f"(etiket catismali metin {o_['etiket_catismali_metin']}, ilki kalir) ve {o_['bos_cikarilan']} bos cikarildi "
              "(test henuz olusmadigi icin; train↔test yapisal sizintisi onlenir; idx `splits.json` → `ttc_bolme_oncesi_yinelenen_idx`).")
            A(f"- **{ad}**: resmi bolunme yok → seed={b['seed']} {b['oran']} (train {b['train']} / test {b['test']}); "
              "indeksler `splits.json` → `ttc_train_idx` / `test_idx`.")
        ta = r["test_alt_orneklem"]
        if ta["uygulandi"]:
            A(f"- **{ad}**: test {ta['tam']} > {TEST_CAP} → seed={ta['seed']} sinif-katmanli {ta['alt']} alt orneklem "
              f"({ta['yontem']}); koşumdan once sabitlendi (`splits.json` → `test_idx`). Havuz temizligi TAM teste gore yapildi.")
        if r.get("aday_evreni_notu"):
            n = r["aday_evreni_notu"]
            A(f"- **{ad}**: havuz {n['havuz']} > {POOL_NOTE} → aday evreni notu: secim stratejileri v1 AG News gibi sabit "
              f"{n['aday_evreni']}'lik alt orneklemde calisir ({n['kural']}); bu alt orneklemde sinif basina min/max "
              f"{n['aday_sinif_min']}/{n['aday_sinif_max']}; idx sha256 `{n['aday_idx_sha256'][:16]}…`. Havuz kucultulmedi.")
    A(f"- Val sinif kapsami (sinif basina min): " + " · ".join(
        f"{ad} {r['val_sinif_sayisi']}/{len(r['etiket_adlari'])} sinif, min {r['val_sinif_min']}" for ad, r in o["veri"].items()))
    A(f"- Havuz boylari v1 ve birbirinden farkli (kmeans/secim.py `_veri_adi` havuz uzunluguyla eslestirir): {o['havuz_boyu_benzersiz']}")
    A("")
    A("## Dagilim")
    for ad, r in o["veri"].items():
        nm = r["etiket_adlari"]
        A(f"### {ad} (sinif sayisi {len(nm)})")
        if len(nm) <= 20:
            A("| bolunme | " + " | ".join(f"{k}:{v}" for k, v in nm.items()) + " | max/min | kelime ort / medyan / p95 / max |")
            A("|---|" + "---|" * len(nm) + "---|---|")
            for s, d in r["dagilim"].items():
                cells = [str(d["sinif"].get(int(k), {}).get("n", 0)) for k in nm]
                u = d["uzunluk"]
                A(f"| {s} | " + " | ".join(cells) + f" | {d['dengesizlik_orani_max_min']} | "
                  f"{u.get('kelime_ort')} / {u.get('kelime_medyan')} / {u.get('kelime_p95')} / {u.get('kelime_max')} |")
        else:
            A("| bolunme | satir | sinif | sinif basina min / medyan / max | max/min | kelime ort / medyan / p95 / max |")
            A("|---|---|---|---|---|---|")
            for s, d in r["dagilim"].items():
                v = np.array([x["n"] for x in d["sinif"].values()])
                u = d["uzunluk"]
                A(f"| {s} | {int(v.sum())} | {len(v)} | {int(v.min())} / {float(np.median(v))} / {int(v.max())} | "
                  f"{d['dengesizlik_orani_max_min']} | {u.get('kelime_ort')} / {u.get('kelime_medyan')} / {u.get('kelime_p95')} / {u.get('kelime_max')} |")
            A("")
            A("Sinif basina tam sayimlar `data_manifest_v2.json` → `veri.<ad>.dagilim`.")
        A("")
    A("## Sizinti denetimi")
    A("Ham (temizlik oncesi; test = TAM test), normalize tam esleme; 'satir' = A'daki eslesen satir, 'benz.' = benzersiz metin:")
    A("")
    A("| ad | train∩test | train∩val | val∩test | ayni metin farkli etiket (train/test) | train ici yineleme | train ici etiket catismasi | test ici yineleme | bos metin (train/val/test) | gevsek train∩test (bilgi) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        s = r["sizinti_ham"]; b = r["bos_metin"]

        def fm(k):
            return f"{s[k]['satir']} ({s[k]['benzersiz']} benz.)" if k in s else "—"
        A(f"| {ad} | {fm('train_kesisim_test')} | {fm('train_kesisim_val')} | {fm('val_kesisim_test')} | "
          f"{s['train_test_ayni_metin_farkli_etiket']} | {s['train_ic_yinelenen_satir']} | {s['train_ic_etiket_catismali_metin']} | "
          f"{s['test_ic_yinelenen_satir']} | {b.get('train')}/{b.get('validation', '—')}/{b.get('test')} | {fm('train_kesisim_test_gevsek')} |")
    A("")
    A("Cikarilan satirlar (indeksler `data/<ad>/splits.json` → `cikarilan`) ve temizlik sonrasi denetim (kullanilan test):")
    A("")
    A("| ad | bos (havuzdan) | train ici yinelenen | test ile cakisan (havuzdan) | val ile cakisan (havuzdan) | val'den bos / test-cakisan | son: havuz∩test (kull./tam) | havuz∩val | val∩test | havuz ici yin. | test ici yin. / bos (dokunulmadi) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        c = r["cikarilan_sayilar"]; f = r["sizinti_son"]
        A(f"| {ad} | {c.get('bos_metin', 0)} | {c.get('train_ici_yinelenen', 0)} | {c.get('test_ile_cakisan', 0)} | "
          f"{c.get('val_ile_cakisan', 0)} | {c.get('val_bos_metin_val_idx', '—')} / {c.get('val_test_ile_cakisan_val_idx', '—')} | "
          f"{f['havuz_kesisim_test']}/{f['havuz_kesisim_test_tam']} | {f['havuz_kesisim_val']} | {f['val_kesisim_test']} | "
          f"{f['havuz_ic_yinelenen']} | {f['test_ic_yinelenen_dokunulmadi']} / {f['test_bos_metin_dokunulmadi']} |")
    A("")
    A("Bolme turu: resmi train/test (TTC4900: seed=0 katmanli uretilmis); cumle/haber/ileti duzeyi, belge/kullanici kimligi yok. "
      "Gevsek esleme (yalniz [0-9a-z]; Turkce harfler icin bilgi degeri dusuk) bilgi amaclidir; ondan satir cikarilmadi. "
      "Test satirlari hicbir asamada degistirilmedi; test icerigi yalniz hash/sayim/kesisim icin okundu.")
    A("")
    A("## Lisans ve etik")
    for ad, r in o["veri"].items():
        A(f"- **{ad}** (`{r['hf_id']}`): {r['lisans_not']}")
    A("- Calisma akademik/arastirma amaclidir; Emotion (yalniz egitim/arastirma), 20NG ve TTC4900 (lisans belirsiz) icin "
      "ticari kullanim varsayilmaz. DBpedia CC BY-SA: turev veri paylasilirsa ayni lisans. Tibbi veri yok.")
    A("")
    A("## Literaturle uyum")
    A("| ad | kaynak | bolunme | literatur | HF ham (olculen) | fark |")
    A("|---|---|---|---|---|---|")
    for ad, r in o["veri"].items():
        u = r["literatur_uyum"]
        for k, val in u.items():
            if k == "kaynak":
                continue
            if "olculen" in val:
                A(f"| {ad} | {u['kaynak']} | {k} | {val['literatur']} | {val['olculen']} | — |")
            else:
                A(f"| {ad} | {u['kaynak']} | {k} | {val['literatur']} | {val['hf_ham']} | {val['fark']} |")
    A("")
    A("Fark != 0 ise nedeni 'Belirsizlikler'e elle eklenmelidir (betik yalniz olcer).")
    A("")
    A("## Belirsizlikler")
    A("- Banking77: kanonik PolyAI deposu betikli oldugu icin `legacy-datasets/banking77` parquet kopyasi kullanildi; "
      "esdegerlik GitHub ham CSV capraz denetimiyle olculdu (yukarida).")
    A("- Resmi val'i 1000'den buyuk olan setlerde (CLINC150, Emotion) val 1000'e katmanli alt orneklendi (v1 tavaniyla tutarli "
      "secim maliyeti); kalan resmi val satirlari havuza EKLENMEDI (havuz = resmi train).")
    A("- Test alt orneklemi (DBpedia-14, 20NG) literaturdeki tam-test sayilariyla dogrudan karsilastirmayi sinirlar; "
      "makalede 'katmanli 5000 alt test' olarak beyan edilmelidir.")
    A("- Havuz > 20000 (DBpedia-14) icin aday evreni kurali `varyantlar/_ortak/gomme.py` icinde su an yalniz 'agnews'e kodlu; "
      "v2 koşumundan once genisletilmeli (bu betik kodu degistirmez).")
    for ad, r in o["veri"].items():
        if r["val_sinif_min"] < 5:
            A(f"- {ad}: val'de sinif basina min {r['val_sinif_min']} (< 5) — katmanli %10 kurali en kucuk siniflarda "
              "(train'de az ornekli niyetler) 5'in altina dusuyor; v1 kurali korunarak beyan edildi.")
        f = r["sizinti_son"]
        if f["test_bos_metin_dokunulmadi"] or f["test_ic_yinelenen_dokunulmadi"]:
            A(f"- {ad}: kullanilan testte {f['test_bos_metin_dokunulmadi']} bos metin ve {f['test_ic_yinelenen_dokunulmadi']} "
              "test-ici yinelenen satir var (test degistirilmez kurali; yalniz sayim). Bos test metinleri siniflandirilamaz "
              "gurultudur; dislanmalari gerekirse KOSUMDAN ONCE ve tum kollar icin ayni kararla verilmelidir.")
    A("- `.parquet` dosya sha256'si pyarrow surumune baglidir; tekrar uretilebilirlik icin `icerik_sha256` esas alinmalidir.")
    (DATA / "data_manifest_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
