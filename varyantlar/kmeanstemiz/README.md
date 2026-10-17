# kmeanstemiz (H08)
Ebeveynden (`kmeans` s10–19) fark: kmeans'in seçtiği üyelerden temiz10 marj kuralına göre işaretli olanlar (marj < τ_c), aynı kümenin merkeze en yakın sıradaki seçilmemiş ve işaretsiz üyesiyle aynı liste konumunda değiştirilir (`secim.py`).
Ön-tanı (CPU, eğitimsiz, aşama 0): `varyantlar/_ortak/denetim_tur3.py` (işaret oranı, değişen seed'ler, (0c) tek-değişken denetimi).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <10..19> --n 8 --secim kmeanstemiz --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur3c`).
