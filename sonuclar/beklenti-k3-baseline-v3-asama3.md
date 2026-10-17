# Beklenti Kapısı — kuyruk `k3-baseline-v3` aşama 3 → **GEÇTİ**
*2026-10-03 20:30* · metrik `val_accuracy` (max) · beklenti: `k3-baseline-v3.beklenti.json` · 40 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_sst2 | 10 | 0.8825 | 0.8911, 0.8635, 0.8956, 0.8532, 0.8853, 0.867, 0.9002, 0.8933, 0.8796, 0.8956 | 58.4 |
| baseline_cr | 10 | 0.8831 | 0.9112, 0.8964, 0.8817, 0.9024, 0.8964, 0.9142, 0.8846, 0.9053, 0.7781, 0.8609 | 49.5 |
| baseline_trec | 10 | 0.7866 | 0.7724, 0.7593, 0.7649, 0.7854, 0.7966, 0.819, 0.7817, 0.7892, 0.7854, 0.8116 | 73.5 |
| baseline_agnews | 10 | 0.8362 | 0.847, 0.85, 0.803, 0.843, 0.832, 0.836, 0.837, 0.834, 0.821, 0.859 | 213.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | baseline_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_agnews: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 40 başarılı koşum (en az 10) |
| 🟢 OK | aralik | baseline_sst2: ort 0.8825 ∈ [0.609, 1.0] (val çoğunluk oranı 0.509 + ε 0.10 (data_manifest.md)) |
| 🟢 OK | aralik | baseline_trec: ort 0.7866 ∈ [0.331, 1.0] (val çoğunluk oranı 0.231 + ε 0.10 (data_manifest.md)) |
| 🟢 OK | aralik | baseline_cr: ort 0.8831 ∈ [0.736, 0.924] (alt = val çoğunluk 0.636 + ε 0.10; üst = tam veri RoBERTa-large FT CR 92.4 (Tunstall 2022 Tablo 2) — aşılırsa neredeyse kesin sızıntı) |
| 🟢 OK | aralik | baseline_agnews: ort 0.8362 ∈ [0.35, 0.938] (alt = val çoğunluk 0.25 + ε 0.10; üst = tam veri RoBERTa-large FT AG News 93.8 (Tunstall 2022 Tablo 2)) |
| 🟢 OK | ikincil_aralik | baseline_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_sst2/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_cr/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_trec/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_agnews/s9 hizli=0 ∈ [0,0] |
