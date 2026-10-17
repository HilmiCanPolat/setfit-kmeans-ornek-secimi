# kmeanstam (H11)
Ebeveynden (`kmeans` s10–19) fark: sınıf içi %50 alt örneklem yok; k-means sınıfın tüm aday evreninde (m_c = |P_c|; AG'de 20k önbelleğin o sınıfa düşen tümü) koşar (`secim.py` → `kmeans/secim.py::_kmeans_sec(tam=True)`).
Seçim denetimi (CPU, eğitimsiz): `varyantlar/_ortak/denetim_tur4.py` (8/sınıf, ∩val=∩test=∅, Jaccard, R5, tani.m = |P_c|).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <cr|trec|agnews> --seed <10..19> --n 8 --secim kmeanstam --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur5c`).
