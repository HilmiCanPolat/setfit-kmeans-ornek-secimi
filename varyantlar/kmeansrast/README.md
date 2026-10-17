# kmeansrast (H04)
Ebeveynden (`kmeans`) fark: alt örneklem ve k-means kümeleri aynı; her kümeden merkeze-en-yakın üye yerine `default_rng(20000+s+1000·c)` ile küme içinden rastgele üye alınır (ortak kod: `kmeans/secim.py::_kmeans_sec(uye="rastgele")`).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <s> --n 8 --secim kmeansrast --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur2b`, seed 10–19, CR/TREC/AG). Seçim denetimi: `_ortak/denetim_tur2.py`.
