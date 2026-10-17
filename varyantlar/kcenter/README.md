# kcenter (H18 — dış baseline, hakem M7)
Ebeveynden (K0 = `rastgele_taze` s10–19) fark: sınıf başına rastgele örnek yerine kmeans ile aynı %50 alt örneklem ve MPNet gömmesinde k-center greedy (ilk: alt örneklem merkezine en yakın; sonra en uzak-nokta, L2; Sener & Savarese 2018) (`secim.py` → `kmeans/secim.py::_kmeans_sec(uye="kcenter")`).
Seçim denetimi (CPU, eğitimsiz): `varyantlar/_ortak/denetim_tur6.py` (8/sınıf, ∩val=∩test=∅, alt örneklem = kmeans, ilk nokta + açgözlü yeniden hesabı, seed bağlılığı).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <sst2|cr|trec|agnews> --seed <10..19> --n 8 --secim kcenter --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur6`, YALNIZ VAL).
