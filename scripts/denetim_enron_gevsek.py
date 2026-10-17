import json, re, sys, glob, pathlib
import pandas as pd
WS = pathlib.Path(sys.argv[1])
g = lambda t: re.sub(r"[^0-9a-z]", "", str(t).casefold())
pool = pd.read_parquet(WS/"data/enron/pool.parquet", columns=["text"]).reset_index(drop=True)
test = set(g(t) for t in pd.read_parquet(WS/"data/enron/test.parquet", columns=["text"])["text"])
hit = [i for i, t in enumerate(pool["text"]) if g(t) in test and g(t)]
print("gevsek havuz idx:", hit)
sec = {}
for f in glob.glob(str(WS/"runs/*enron*/secim.json")):
    d = pathlib.Path(f).parent.name
    idx = set(int(i) for i in json.load(open(f, encoding="utf-8"))["havuz_idx"])
    sec[d] = sorted(idx & set(hit))
n = len(sec); bad = {k: v for k, v in sec.items() if v}
print("enron secim.json:", n, "kesisen:", len(bad))
for k, v in bad.items(): print(" ", k, v)
