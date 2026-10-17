# belirsiz4 (H09)
Ebeveynden (`rastgele_taze` = K0 s10–19) fark: her sınıfta K0 kümesinin ilk 4 konumu korunur (önyükleme B); son 4 konum, B üzerinde eğitilen dondurulmuş-gövde LogReg'inin breaking-ties farkı (p1 − p2) en küçük 4 sınıf-c adayıyla doldurulur (`secim.py`).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <10..19> --n 8 --secim belirsiz4 --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur3b`). Seçim denetimi: `varyantlar/_ortak/denetim_tur3.py`.
