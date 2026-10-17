# havuztc (H25 — sınıf-koşulsuz TypiClust, VAL Aile 6b)
Ebeveynden (`typiclust_<v>`, H20a, v2-t1-yerel s0–9) fark: `havuzkm` ile aynı alt örneklem ve aynı k = C·N kümeleri (alt_hash/kume_hash eşit); her kümeden kNN tipikliği en yüksek üye (K = min(20, ⌊|küme|/2⌋), L2, kendisi hariç; H17 tanımı birebir). Resmî TypiClust'ın "en büyük kapsanmamış küme" adımı ve küçük küme filtresi yok (k = bütçe).
Koşum: `env/.venv/Scripts/python.exe scripts/rakip_kos.py --veri <v> --seed <0..9> --n 8 --secim havuztc --grad-ckpt --out {RUN_DIR}/metrics.json` (kuyruk `h25-yerel`).
