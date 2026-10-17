# Beklenti Kapısı — kuyruk `tur1-v2+tur1-v3` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-04 11:44* · metrik `val_accuracy` (max) · beklenti: `tur1-v3.beklenti.json` · 161 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| temiz10_sst2 | 10 | 0.8875 | 0.867, 0.875, 0.8922, 0.8784, 0.8991, 0.8819, 0.8876, 0.8933, 0.9048, 0.8956 | 58.6 |
| temiz10_cr | 10 | 0.8932 | 0.9112, 0.9053, 0.8817, 0.9024, 0.8757, 0.9142, 0.9083, 0.858, 0.8846, 0.8905 | 49.7 |
| temiz10_trec | 10 | 0.7886 | 0.7612, 0.7705, 0.7295, 0.8004, 0.8302, 0.8153, 0.7873, 0.791, 0.7854, 0.8153 | 73.9 |
| temiz10_agnews | 10 | 0.8455 | 0.865, 0.851, 0.841, 0.844, 0.854, 0.836, 0.846, 0.844, 0.817, 0.857 | 213.8 |
| vekil8_sst2 | 10 | 0.8875 | 0.8956, 0.8945, 0.8865, 0.8842, 0.8796, 0.9002, 0.8784, 0.8956, 0.8589, 0.9014 | 56.0 |
| vekil8_cr | 10 | 0.9065 | 0.9142, 0.8757, 0.9142, 0.9083, 0.8905, 0.9201, 0.9201, 0.9053, 0.8905, 0.926 | 51.3 |
| vekil8_trec | 10 | 0.7925 | 0.7948, 0.7668, 0.7854, 0.7873, 0.7966, 0.8004, 0.791, 0.834, 0.8097, 0.7593 | 71.3 |
| vekil8_agnews | 10 | 0.8445 | 0.831, 0.831, 0.855, 0.842, 0.855, 0.803, 0.865, 0.843, 0.871, 0.849 | 204.4 |
| kmeans_sst2 | 10 | 0.8876 | 0.9002, 0.8761, 0.8911, 0.9002, 0.9014, 0.8739, 0.9002, 0.8784, 0.8601, 0.8945 | 53.0 |
| kmeans_cr | 10 | 0.9095 | 0.9024, 0.9053, 0.9112, 0.9053, 0.9083, 0.932, 0.9053, 0.9172, 0.9112, 0.8964 | 44.7 |
| kmeans_trec | 10 | 0.8112 | 0.7948, 0.8078, 0.819, 0.8116, 0.8004, 0.8022, 0.8116, 0.8433, 0.791, 0.8302 | 70.4 |
| kmeans_agnews | 10 | 0.858 | 0.869, 0.848, 0.854, 0.837, 0.873, 0.86, 0.862, 0.867, 0.845, 0.865 | 251.3 |
| rastgele_taze_sst2 | 10 | 0.8891 | 0.9002, 0.8956, 0.8922, 0.8968, 0.8865, 0.8933, 0.8739, 0.9048, 0.8968, 0.8509 | 56.1 |
| rastgele_taze_cr | 10 | 0.897 | 0.929, 0.9083, 0.8994, 0.8994, 0.8994, 0.9083, 0.8994, 0.8669, 0.8698, 0.8905 | 51.5 |
| rastgele_taze_trec | 10 | 0.781 | 0.806, 0.8097, 0.75, 0.8153, 0.7071, 0.7705, 0.75, 0.7761, 0.7668, 0.8582 | 72.1 |
| rastgele_taze_agnews | 10 | 0.8217 | 0.848, 0.797, 0.857, 0.838, 0.755, 0.823, 0.819, 0.816, 0.851, 0.813 | 212.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🔴 İHLAL | mekanik | 1 koşum rc≠0: 20261004-004936_kmeans_agnews_s2(rc=96) |
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | temiz10_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | temiz10_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | temiz10_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | temiz10_agnews: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | vekil8_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | vekil8_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | vekil8_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | vekil8_agnews: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | kmeans_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | kmeans_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | kmeans_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | kmeans_agnews: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | rastgele_taze_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | rastgele_taze_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | rastgele_taze_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | rastgele_taze_agnews: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 160 başarılı koşum (en az 160) |
| 🟢 OK | aralik | temiz10_sst2: ort 0.8875 ∈ [0.609, 0.9125] (alt şans (0.509+0.10); ust ebeveyn ort 0.8825 + 3.0 puan (H01 görülmemiş eşiği)) |
| 🟢 OK | aralik | temiz10_cr: ort 0.8932 ∈ [0.736, 0.904] (alt şans (0.636+0.10); ust min(ebeveyn ort 0.8831+3.0, CR ≥ 0.904 = SetFit N=64, Tunstall 2022 Tablo 2) — H01 görülmemiş eşiği) |
| 🟢 OK | aralik | temiz10_trec: ort 0.7886 ∈ [0.331, 0.8166] (alt şans (0.231+0.10); ust ebeveyn ort 0.7866 + 3.0 (H01)) |
| 🟢 OK | aralik | temiz10_agnews: ort 0.8455 ∈ [0.35, 0.8662] (alt şans (0.25+0.10); ust min(ebeveyn ort 0.8362+3.0, AG ≥ 0.880 SetFit N=64) — H01) |
| 🟢 OK | aralik | vekil8_sst2: ort 0.8875 ∈ [0.609, 0.9125] (alt şans; ust ebeveyn ort 0.8825 + 3.0 (H02 görülmemiş eşiği)) |
| 🔴 İHLAL | aralik | vekil8_cr: ort 0.9065 ∉ [0.736, 0.904] (alt şans; ust min(0.8831+3.0, CR 0.904 SetFit N=64, Tunstall 2022 Tablo 2) — H02) |
| 🟢 OK | aralik | vekil8_trec: ort 0.7925 ∈ [0.331, 0.8166] (alt şans; ust ebeveyn ort 0.7866 + 3.0 (H02)) |
| 🟢 OK | aralik | vekil8_agnews: ort 0.8445 ∈ [0.35, 0.8662] (alt şans; ust min(0.8362+3.0, AG 0.880 SetFit N=64) — H02) |
| 🟢 OK | aralik | kmeans_sst2: ort 0.8876 ∈ [0.609, 0.9225] (alt şans; ust ebeveyn ort 0.8825 + 4.0 (H03 SST-2 görülmemiş eşiği Δ_v>+4.0)) |
| 🔴 İHLAL | aralik | kmeans_cr: ort 0.9095 ∉ [0.736, 0.904] (alt şans; ust CR ort ≥ 0.904 (H03; SetFit N=64, Tunstall 2022 Tablo 2)) |
| 🟢 OK | aralik | kmeans_trec: ort 0.8112 ∈ [0.331, 0.8266] (alt şans; ust ebeveyn ort 0.7866 + 4.0 (H03 TREC görülmemiş eşiği)) |
| 🟢 OK | aralik | kmeans_agnews: ort 0.858 ∈ [0.35, 0.88] (alt şans; ust AG ort ≥ 0.880 (H03; SetFit N=64, Tunstall 2022 Tablo 2)) |
| 🟢 OK | aralik | rastgele_taze_sst2: ort 0.8891 ∈ [0.609, 1.0] (K0 = baseline kodu; k3-baseline-v3 aşama 3 baseline_sst2 aralığı) |
| 🟢 OK | aralik | rastgele_taze_cr: ort 0.897 ∈ [0.736, 0.924] (K0; k3-baseline-v3 aşama 3 baseline_cr aralığı (tam-veri RoBERTa-large FT CR 92.4)) |
| 🟢 OK | aralik | rastgele_taze_trec: ort 0.781 ∈ [0.331, 1.0] (K0; k3-baseline-v3 aşama 3 baseline_trec aralığı) |
| 🟢 OK | aralik | rastgele_taze_agnews: ort 0.8217 ∈ [0.35, 0.938] (K0; k3-baseline-v3 aşama 3 baseline_agnews aralığı (tam-veri RoBERTa-large FT AG 93.8)) |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s0 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s0 max_vram_mb=2141 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s0 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s1 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s1 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s1 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s1 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s2 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s2 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s2 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s2 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s3 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s3 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s3 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s3 max_vram_mb=2142 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s4 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s4 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s4 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s4 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s5 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s5 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s5 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s5 max_vram_mb=2139 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s6 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s6 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s6 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s6 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s7 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s7 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s7 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s7 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s8 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s8 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s8 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s8 max_vram_mb=2142 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s9 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s9 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s9 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s9 max_vram_mb=2123 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s0 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s0 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s1 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s1 max_vram_mb=2134 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s1 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s1 max_vram_mb=2135 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s2 max_vram_mb=2113 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s2 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s2 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s2 max_vram_mb=2135 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s3 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s3 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s3 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s3 max_vram_mb=2140 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s4 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s4 max_vram_mb=2115 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s4 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s4 max_vram_mb=2137 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s5 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s5 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s5 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s5 max_vram_mb=2130 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s6 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s6 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s6 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s6 max_vram_mb=2139 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s7 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s7 max_vram_mb=2110 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s7 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s7 max_vram_mb=2143 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s8 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s8 max_vram_mb=2117 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s8 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s8 max_vram_mb=2137 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s9 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s9 max_vram_mb=2142 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s9 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s9 max_vram_mb=2133 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s0 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s0 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s0 max_vram_mb=2156 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s1 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s1 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s1 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s1 max_vram_mb=2157 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s2 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s2 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s2 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s2 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s3 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s3 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s3 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s3 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s4 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s4 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s4 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s4 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s5 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s5 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s5 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s5 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s6 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s6 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s6 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s6 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s7 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s7 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s7 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s7 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s8 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s8 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s8 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s8 max_vram_mb=2130 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s9 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s9 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s9 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s9 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s10 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s10 max_vram_mb=2135 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s11 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s11 max_vram_mb=2110 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s11 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s11 max_vram_mb=2134 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s12 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s12 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s12 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s12 max_vram_mb=2145 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s13 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s13 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s13 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s13 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s14 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s14 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s14 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s14 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s15 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s15 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s15 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s15 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s16 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s16 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s16 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s16 max_vram_mb=2139 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s17 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s17 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s17 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s17 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s18 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s18 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s18 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s18 max_vram_mb=2310 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s19 max_vram_mb=2114 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s19 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s19 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s19 max_vram_mb=2142 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_sst2/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_cr/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_trec/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temiz10_agnews/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_sst2/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_cr/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_trec/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | vekil8_agnews/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews/s19 hizli=0 ∈ [0,0] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).

yazıldı: <WS>\sonuclar\beklenti-tur1-v2+tur1-v3-asama3.md
