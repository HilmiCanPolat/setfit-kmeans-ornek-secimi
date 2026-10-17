# vekil8 (H02) · vekil8min (H06)
vekil8 — ebeveynden fark: seed s için 8 taze rastgele aday küme (seed 1000+100s+k) arasından dondurulmuş-gömme LogReg'in havuz referansı R'deki doğruluğu en yüksek olan eğitilir (`secim.py`).
vekil8min (H06) — vekil8'den fark: aynı 8 aday, aynı skorlar; argmax yerine argmin (eşitlikte küçük k). Ortak kod: `_vekil_sec(yon="max"|"min")`.
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <s> --n 8 --secim vekil8|vekil8min --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur1` / `tur2c`). Önbellek: `varyantlar/_ortak/gomme.py`.
