# -*- coding: utf-8 -*-
"""Ortak dondurulmuş gömme önbelleği (H01/H02/H03, tur 1) — YALNIZ HAVUZ (pool.parquet).

Gövde: sentence-transformers/paraphrase-mpnet-base-v2 @6cc9279 (ince ayar ÖNCESİ), max_seq_length=256,
L2-normalize (analiz_gomme.py ile aynı kodlama). val.parquet / test.parquet / sonuclar/analiz_cache OKUNMAZ.

Önbellek: varyantlar/_ortak/cache/gomme_havuz_<veri>.npz
  ana_idx : seçim aday evreni (SST-2/CR/TREC: tam havuz; AG News: sabit 20k alt örneklem, RandomState(1234));
            v2 genelleme (2026-10-07): havuzu > 20000 olan HER veri (v2'de dbpedia14) aynı kuralla 20k alt örneklem
            (v1 verilerinde davranış birebir: yalnız agnews > 20000)
  ref_idx : referans R = RandomState(1234).choice(len(havuz), 2000, replace=False), sıralı (analiz_gomme.py REF_N/REF_SEED)
  idx/emb : ana_idx ∪ ref_idx için gömmeler (havuz satır sırası)
  anahtar : pool.parquet sha256 + model revizyonu (uyuşmazsa önbellek reddedilir)
Önbellek dışı havuz örnekleri (yalnız AG News) `gom(veri, havuz, idx)` ile anında gömülür.

Kurulum: python gomme.py [veri ...]
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parent / "cache"
MODEL = "sentence-transformers/paraphrase-mpnet-base-v2"
MODEL_REV = "6cc9279c672dc57f94445ef259b28a1b736fec8f"
REF_N, REF_SEED = 2000, 1234
AG_ALT_N, AG_ALT_SEED = 20000, 1234
BS = 64

_model = None
_bellek = {}


def pool_sha(veri):
    return hashlib.sha256((WS / "data" / veri / "pool.parquet").read_bytes()).hexdigest()


def ref_idx(n_havuz):
    rng = np.random.RandomState(REF_SEED)
    return np.sort(rng.choice(n_havuz, size=min(REF_N, n_havuz), replace=False))


VERILER_V1 = ("sst2", "cr", "trec", "agnews")
VERILER_V2 = ("banking77", "clinc150", "dbpedia14", "emotion", "ng20", "ttc4900")
VERILER = VERILER_V1 + VERILER_V2


def veri_adi(havuz):
    """Havuzun veri adı: önce açık parametre (havuz.attrs['veri'], rakip_kos.py koyar), yoksa geriye uyumlu
    havuz uzunluğu eşlemesi (v1 + v2 adları; manifest v2: bütün havuz boyları farklı)."""
    v = getattr(havuz, "attrs", {}).get("veri")
    if v:
        return v
    import pandas as pd
    for v in VERILER:
        yol = WS / "data" / v / "pool.parquet"
        if yol.exists() and len(pd.read_parquet(yol, columns=["label"])) == len(havuz):
            return v
    raise RuntimeError("havuz hangi veri setine ait çözülemedi")


def ana_idx(veri, n_havuz):
    if veri == "agnews" or n_havuz > AG_ALT_N:
        rng = np.random.RandomState(AG_ALT_SEED)
        return np.sort(rng.choice(n_havuz, size=AG_ALT_N, replace=False))
    return np.arange(n_havuz)


def _model_al():
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL, revision=MODEL_REV, device="cuda" if torch.cuda.is_available() else "cpu")
        _model.max_seq_length = 256
    return _model


def _model_birak():
    """Seçim bittikten sonra GPU belleğini SetFit eğitimine bırak."""
    global _model
    if _model is not None:
        _model = None
        try:
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _kodla(metinler):
    m = _model_al()
    return m.encode(list(metinler), batch_size=BS, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True).astype(np.float32)


def kur(veri):
    import pandas as pd
    havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
    a, r = ana_idx(veri, len(havuz)), ref_idx(len(havuz))
    idx = np.union1d(a, r)
    emb = _kodla(havuz.text.values[idx])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"gomme_havuz_{veri}.npz", idx=idx, emb=emb, ana_idx=a, ref_idx=r,
             pool_sha=np.array(pool_sha(veri)), model_rev=np.array(MODEL_REV))
    print(f"[gomme] {veri}: havuz {len(havuz)} · önbellek {len(idx)} (ana {len(a)}, ref {len(r)})", flush=True)


def yukle(veri):
    """→ dict(idx, emb, ana_idx, ref_idx, konum{havuz_idx: satır})."""
    if veri in _bellek:
        return _bellek[veri]
    yol = CACHE / f"gomme_havuz_{veri}.npz"
    if not yol.exists():
        raise FileNotFoundError(f"gömme önbelleği yok: {yol} — önce: python varyantlar/_ortak/gomme.py {veri}")
    z = dict(np.load(yol))
    if str(z["pool_sha"]) != pool_sha(veri) or str(z["model_rev"]) != MODEL_REV:
        raise RuntimeError(f"gömme önbelleği anahtarı uyuşmuyor ({veri}): pool.parquet ya da model değişmiş")
    z["konum"] = {int(i): k for k, i in enumerate(z["idx"])}
    _bellek[veri] = z
    return z


def gom(veri, havuz, idx):
    """Havuz satırları için gömme; önbellekte olmayanlar (yalnız havuzu > 20k olan verilerde olur) anında gömülür."""
    z = yukle(veri)
    idx = [int(i) for i in idx]
    out = np.zeros((len(idx), z["emb"].shape[1]), dtype=np.float32)
    eksik = []
    for j, i in enumerate(idx):
        k = z["konum"].get(i)
        if k is None:
            eksik.append(j)
        else:
            out[j] = z["emb"][k]
    if eksik:
        out[eksik] = _kodla(havuz.text.values[[idx[j] for j in eksik]])
    return out, len(eksik)


def sinif_merkezleri(veri, havuz):
    """R içindeki sınıf ortalamaları (L2-normalize), sıralı etiket düzeni."""
    z = yukle(veri)
    r = z["ref_idx"]
    E = z["emb"][[z["konum"][int(i)] for i in r]]
    y = havuz.label.values[r]
    siniflar = sorted(int(c) for c in np.unique(havuz.label.values))
    M = np.stack([E[y == c].mean(0) for c in siniflar])
    return M / np.linalg.norm(M, axis=1, keepdims=True), siniflar, E, y


if __name__ == "__main__":
    for v in (sys.argv[1:] or ["sst2", "cr", "trec", "agnews"]):
        kur(v)
