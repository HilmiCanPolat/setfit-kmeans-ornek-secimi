"""H10 kural (1) std tetiği teşhisi (AG std(tipik8)/std(R20) < 0.30): sızıntı (seçilen ∩ val metin; val yalnız metin),
std oranının bootstrap GA'sı, uç küme hariç R20 oranı. Test OKUNMAZ. Çıktı: stdout + analiz_cache/tahlil_tur4_h10_std.json."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, glob, re
from pathlib import Path
import numpy as np, pandas as pd
WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    return Path(sorted(x for x in d if (Path(x) / "metrics.json").exists())[-1])
acc = lambda var, ss: np.array([json.load(open(run(var, s) / "metrics.json", encoding="utf-8"))["val_accuracy"] for s in ss])
norm = lambda t: re.sub(r"[^a-z0-9]", "", str(t).lower())
out = {}
for v in ["cr", "trec", "agnews"]:
    havuz = pd.read_parquet(WS / "data" / v / "pool.parquet").reset_index(drop=True)
    vt = set(pd.read_parquet(WS / "data" / v / "val.parquet")["text"].map(norm))
    n = tot = 0
    for s in range(10, 20):
        idx = json.load(open(run(f"tipik8_{v}", s) / "secim.json", encoding="utf-8"))["havuz_idx"]
        n += int(havuz.loc[idx, "text"].map(norm).isin(vt).sum()); tot += len(idx)
    t8 = acc(f"tipik8_{v}", range(10, 20)); km = acc(f"kmeans_{v}", range(10, 20))
    r20 = np.concatenate([acc(f"baseline_{v}", range(10)), acc(f"rastgele_taze_{v}", range(10, 20))])
    rng = np.random.default_rng(0)
    b = [t8[rng.integers(0, 10, 10)].std(ddof=1) / r20[rng.integers(0, 20, 20)].std(ddof=1) for _ in range(10000)]
    r20x = np.sort(r20)[1:]  # en kötü tek küme hariç
    out[v] = dict(sizinti=f"{n}/{tot}", oran=t8.std(ddof=1) / r20.std(ddof=1), oran_ga=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                  oran_r20_ucsuz=t8.std(ddof=1) / r20x.std(ddof=1), r20_min=float(r20.min()), oran_kmeans_r20=km.std(ddof=1) / r20.std(ddof=1),
                  t8_ort=t8.mean(), km_ort=km.mean())
(WS / "sonuclar" / "analiz_cache" / "tahlil_tur4_h10_std.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
print(json.dumps(out, indent=1, default=float))
