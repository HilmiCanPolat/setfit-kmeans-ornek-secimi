# kmeansvret (H12)
Ebeveynden (`kmeans` s10–19) fark: kmeans kümesinin H02 vekil skoru veri başına τ_v'nin (vekil8 s0–9 aday skorlarının alt 1/8 kuantili, `esik.json`, sabit) altındaysa, en çok C konum açgözlü biçimde aynı k-means kümesinin merkeze sıradaki üyesiyle takas edilir (`secim.py`); eşiğin üstündeki kümeler değişmez.
Aşama 0 (CPU, val'siz): `python varyantlar/kmeansvret/secim.py esik` (bir kez) → `varyantlar/_ortak/denetim_tur4.py` (k_v, takaslar, (0c) tek-değişken, skor eşdeğerliği) → `varyantlar/_ortak/denetim/secim_denetimi_tur4.json`.
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <s> --n 8 --secim kmeansvret --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur4a`; yalnız tetiklenen seed'ler + veri başına 1 plasebo).
