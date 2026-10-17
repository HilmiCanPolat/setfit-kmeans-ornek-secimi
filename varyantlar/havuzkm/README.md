# havuzkm (H25 — sınıf-koşulsuz havuz k-means, VAL Aile 6)
Ebeveynden (`kmeans_<v>`, H19, v2-k-yerel s0–9) fark: sınıf içi k = N k-means yerine bütün aday evreninde (A = `gomme.yukle(v)["ana_idx"]`) etiket okunmadan tek k-means, k = C·N (C manifestten), m = min(1000·C, ⌈0.5·|A|⌉) seed'li tekdüze alt örneklem, her merkeze kosinüsçe en yakın üye (`secim.py::_havuz_sec(uye="merkez")`). Etiketler yalnız seçimden sonra okunur; onarım yok.
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <emotion|ttc4900|ng20|dbpedia14> --seed <0..9> --n 8 --secim havuzkm --grad-ckpt --out {RUN_DIR}/metrics.json` (kuyruk `h25-yerel`, YALNIZ VAL).
CPU denetimi: `varyantlar/_ortak/denetim_h25.py` → `sonuclar/h25-cpu-denetim.md`, `sonuclar/h25-kapsam.md`.
