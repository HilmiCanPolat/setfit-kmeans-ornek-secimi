"""Tur 4 kapanış ekleri: (1) GPU bütçesi (kuyruk başına .done sure_sn ve metrics toplam_sure_sn),
(2) H10 std/R20 tetiği ve TREC sınıf-içi çeşitlilik + şablon yığılması (önbellek gömmeleri, CPU).
Test dosyaları OKUNMAZ. Çıktı: sonuclar/analiz_cache/tahlil_tur4_butce.json + stdout."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, glob
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
OUT = {}
# ---- (1) bütçe ----
ku = defaultdict(lambda: dict(n=0, done_sn=0.0, toplam_sn=0.0, rc0=0, ilk=None, son=None))
for d in sorted(R.iterdir()):
    if not d.is_dir() or not (d / ".done").exists() or not (d / "config.json").exists():
        continue
    c = json.load(open(d / "config.json", encoding="utf-8")); dn = json.load(open(d / ".done", encoding="utf-8"))
    k = c.get("kuyruk") or "kuyruksuz"; e = ku[k]
    e["n"] += 1; e["done_sn"] += float(dn.get("sure_sn") or 0); e["rc0"] += int(dn.get("rc") == 0)
    m = dn.get("metrics") or {}
    e["toplam_sn"] += float(m.get("toplam_sure_sn") or 0)
    e["ilk"] = min(filter(None, [e["ilk"], d.name[:15]])); e["son"] = max(filter(None, [e["son"], d.name[:15]]))
tab = {k: dict(v, done_sa=v["done_sn"] / 3600, toplam_sa=v["toplam_sn"] / 3600) for k, v in sorted(ku.items())}
OUT["kuyruk"] = tab
OUT["toplam_done_sa"] = sum(v["done_sa"] for v in tab.values())
OUT["toplam_metrics_sa"] = sum(v["toplam_sa"] for v in tab.values())

# ---- (2) H10 std/R20 tetiği ----
def run(var, s):
    d = [x for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    d = [x for x in d if (Path(x) / "metrics.json").exists()]
    return Path(sorted(d)[-1])
acc = lambda var, ss: np.array([json.load(open(run(var, s) / "metrics.json", encoding="utf-8"))["val_accuracy"] for s in ss])
std = {}
for v in ["cr", "trec", "agnews"]:
    r20 = np.concatenate([acc(f"baseline_{v}", range(10)), acc(f"rastgele_taze_{v}", range(10, 20))])
    t8 = acc(f"tipik8_{v}", range(10, 20))
    std[v] = dict(R20_ort=r20.mean(), R20_std=r20.std(ddof=1), t8_std=t8.std(ddof=1), oran=t8.std(ddof=1) / r20.std(ddof=1))
OUT["H10_std_R20"] = std

# ---- (3) TREC: sınıf başına çeşitlilik + örnek metinler (seed 10) ----
SIN = ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"]
havuz = pd.read_parquet(WS / "data" / "trec" / "pool.parquet").reset_index(drop=True)
z = np.load(WS / "varyantlar" / "_ortak" / "cache" / "gomme_havuz_trec.npz"); konum = {int(i): k for k, i in enumerate(z["idx"])}
cs = {}
for kol in ["tipik8", "kmeans"]:
    per = defaultdict(list); bas = defaultdict(list)
    for s in range(10, 20):
        idx = np.array(json.load(open(run(f"{kol}_trec", s) / "secim.json", encoding="utf-8"))["havuz_idx"])
        y = havuz.label.values[idx]
        for c in range(6):
            ii = idx[y == c]; E = z["emb"][[konum[int(i)] for i in ii]]; G = E @ E.T
            per[SIN[c]].append(1 - G[np.triu_indices(len(ii), 1)].mean())
            bas[SIN[c]] += [" ".join(t.split()[:2]).lower() for t in havuz.text.values[ii]]
    cs[kol] = {c: dict(cesitlilik=float(np.mean(per[c])),
                       en_sik_2kelime=pd.Series(bas[c]).value_counts().head(2).to_dict(),
                       en_sik_pay=float(pd.Series(bas[c]).value_counts().iloc[0] / len(bas[c]))) for c in SIN}
OUT["trec_sinif_cesitlilik"] = cs
ornek = {}
for kol in ["tipik8", "kmeans"]:
    idx = np.array(json.load(open(run(f"{kol}_trec", 10) / "secim.json", encoding="utf-8"))["havuz_idx"]); y = havuz.label.values[idx]
    ornek[kol] = {SIN[c]: [t[:70] for t in havuz.text.values[idx[y == c]][:4]] for c in (1, 4, 5)}
OUT["trec_ornek_s10"] = ornek
(WS / "sonuclar" / "analiz_cache" / "tahlil_tur4_butce.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
