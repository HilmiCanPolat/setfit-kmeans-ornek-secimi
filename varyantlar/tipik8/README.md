# tipik8 (H10)
Ebeveynden (`kmeans` s10–19) fark: aynı seed'li %50 alt örneklemde KMeans yok; sınıf ortalamasına kosinüsçe en yakın 8 üye seçilir (`secim.py` → `kmeans/secim.py::_kmeans_sec(uye="tipik")`).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <cr|trec|agnews> --seed <10..19> --n 8 --secim tipik8 --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur3d`, koşullu). Seçim denetimi: `varyantlar/_ortak/denetim_tur3.py`.
