# temiz10 (H01) · temizrast10 (H05)
temiz10 — ebeveynden fark: ebeveyn kümesinde sınıf içi marjı alt %10'da kalan örnekler, aynı sınıfın işaretsiz havuz örnekleriyle aynı liste konumunda değiştirilir (`secim.py`).
temizrast10 (H05) — temiz10'dan fark: her sınıfta işaretli SAYISI kadar konum, işaretsiz konumlar arasından `default_rng(10000+s)` ile rastgele seçilip aynı yedek kuralıyla değiştirilir (`sec_temizrast10`, tur 1'de yazıldı; tur 2'de değişmedi).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <s> --n 8 --secim temiz10|temizrast10 --out {RUN_DIR}/metrics.json --grad-ckpt` (kuyruk `tur1` / `tur2b`). Önbellek: `varyantlar/_ortak/gomme.py`.
