# kmeans (H03)
Ebeveynden fark: her sınıfta seed'li %50 alt örneklem (≤1000) üzerinde k=8 k-means++ (random_state=s), her merkeze kosinüsçe en yakın üye seçilir (`secim.py`).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <s> --n 8 --secim kmeans --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur1`). Önbellek: `varyantlar/_ortak/gomme.py`.
