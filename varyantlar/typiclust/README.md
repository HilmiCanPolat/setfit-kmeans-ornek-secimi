# typiclust (H17 — dış baseline, hakem M7)
Ebeveynden (`kmeans` s10–19) fark: aynı alt örneklem + aynı k-means kümeleri; her kümeden merkeze en yakın yerine küme içi kNN tipikliği (K = min(20, ⌊|küme|/2⌋), L2; Hacohen 2022 Denk. 4) en yüksek üye (`secim.py` → `kmeans/secim.py::_kmeans_sec(uye="typiclust")`).
Seçim denetimi (CPU, eğitimsiz): `varyantlar/_ortak/denetim_tur6.py` (8/sınıf, ∩val=∩test=∅, alt örneklem ve küme etiketleri = kmeans, tipiklik yeniden hesabı, seed bağlılığı, regresyon).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <sst2|cr|trec|agnews> --seed <10..19> --n 8 --secim typiclust --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur6`, YALNIZ VAL).
