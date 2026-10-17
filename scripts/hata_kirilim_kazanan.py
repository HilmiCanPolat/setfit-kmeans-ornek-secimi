"""K5 hata kirilimi — kazanan (kmeans) icin K3.5 betiginin (analiz_hata_kirilim.py) AYNEN yeniden kosumu.

analiz_hata_kirilim.py degistirilmez; bu sarmalayici iki seyi duzeltir:
 (1) Kosum secimi: orijinal glob `*_kmeans_<veri>_s*` minilm_/varayr_/duman_/onucus_/regr_ onekli
     kosumlari da yakalar (sonra gelen ust yazar). Burada tam ad eslesmesi `^<ts>_kmeans_<veri>_s<k>$`,
     .done rc=0 ve metrics.json zorunlu; seed kumesi --seedler ile.
 (2) Gomme onbellegi: gomme_<veri>.npz yalniz baseline secimlerini icerir. kmeans secimleri ayni model
     (paraphrase-mpnet-base-v2 @6cc9279, L2-normalize, max_seq_length 256) ile CPU'da gomulur ve
     analiz_cache/gomme_kmeans_<veri>.npz'e yazilir; bellekte baseline onbellegiyle birlestirilir
     (ref/val gommeleri baseline onbelleginden; referans kume ayni -> ozellikler K3.5 ile kiyaslanabilir).
TEST'E DOKUNMAZ (yalniz metrics.json, secim.json, preds_val.csv).
Kullanim: CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python hata_kirilim_kazanan.py --seedler 10-19 --csv sonuclar/hata-kirilim-kmeans-s10-19.csv
"""
import argparse, json, re, sys, types
from pathlib import Path
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analiz_hata_kirilim as H  # noqa: E402
import analiz_gomme as AG  # noqa: E402  (MODEL, MODEL_REV)

ap = argparse.ArgumentParser(); ap.add_argument("--varyant", default="kmeans")
ap.add_argument("--seedler", default="0-19"); ap.add_argument("--csv", required=True)
a = ap.parse_args()
lo, hi = map(int, a.seedler.split("-")); SEED = set(range(lo, hi + 1))


def kosumlar(varyant, veri):
    out = {}
    rx = re.compile(rf"^\d{{8}}-\d{{6}}_{re.escape(varyant)}_{veri}_s(\d+)$")
    for d in sorted((WS / "runs").iterdir()):
        m = rx.match(d.name)
        if not m or int(m.group(1)) not in SEED:
            continue
        if not ((d / "metrics.json").exists() and (d / "secim.json").exists() and (d / ".done").exists()):
            continue
        if json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") != 0:
            continue
        out[int(m.group(1))] = d
    return out


# --- gomme onbellegini kmeans secimleriyle genislet (CPU) ---
model = None
EK = {}
for veri in H.VERILER:
    import pandas as pd
    base = dict(np.load(WS / "sonuclar" / "analiz_cache" / f"gomme_{veri}.npz"))
    sel = set()
    for d in kosumlar(a.varyant, veri).values():
        sel.update(int(i) for i in json.loads((d / "secim.json").read_text(encoding="utf-8"))["havuz_idx"])
    ek_yol = WS / "sonuclar" / "analiz_cache" / f"gomme_{a.varyant}_{veri}.npz"
    var = dict(np.load(ek_yol)) if ek_yol.exists() else {"sel_idx": np.array([], int), "sel_emb": np.zeros((0, base["sel_emb"].shape[1]), np.float32)}
    bilinen = set(base["sel_idx"].tolist()) | set(var["sel_idx"].tolist())
    eksik = np.array(sorted(sel - bilinen), dtype=int)
    if len(eksik):
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(AG.MODEL, revision=AG.MODEL_REV, device="cpu"); model.max_seq_length = 256
        pool = pd.read_parquet(WS / "data" / veri / "pool.parquet")
        emb = model.encode(list(pool.text.values[eksik]), batch_size=16, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        var = {"sel_idx": np.concatenate([var["sel_idx"], eksik]), "sel_emb": np.concatenate([var["sel_emb"], emb])}
        np.savez_compressed(ek_yol, **var)
        print(f"[gomme-ek] {veri}: {len(eksik)} yeni secim gomuldu -> {ek_yol.name}", flush=True)
    si = np.concatenate([base["sel_idx"], var["sel_idx"]]); se = np.concatenate([base["sel_emb"], var["sel_emb"]])
    o = np.argsort(si, kind="stable"); si, se = si[o], se[o]
    _, u = np.unique(si, return_index=True)
    EK[f"gomme_{veri}.npz"] = dict(base, sel_idx=si[u], sel_emb=se[u])

_np_load = np.load


class _NP(types.ModuleType):
    def __getattr__(self, k):
        return getattr(np, k)


shim = _NP("np_shim")
shim.load = lambda p, *x, **k: EK[Path(p).name] if Path(p).name in EK else _np_load(p, *x, **k)
H.np = shim
H.kosumlar = kosumlar
sys.argv = [sys.argv[0], "--varyant", a.varyant, "--csv", str(WS / a.csv) if not Path(a.csv).is_absolute() else a.csv]
H.main()
