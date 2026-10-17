# Beklenti Kapısı — kuyruk `k3-baseline-v3` aşama 2 → **GEÇTİ**
*2026-10-03 19:21* · metrik `val_accuracy` (max) · beklenti: `k3-baseline-v3.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_sst2 | 2 | 0.8773 | 0.8911, 0.8635 | 58.2 |
| onucus_cr | 2 | 0.9038 | 0.9112, 0.8964 | 49.5 |
| onucus_trec | 2 | 0.7659 | 0.7724, 0.7593 | 70.2 |
| onucus_agnews | 2 | 0.8485 | 0.847, 0.85 | 207.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | onucus_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_agnews: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | onucus_cr: ort 0.9038 ∈ [0.845, 0.904] (Tunstall ve ark. 2022 arXiv:2209.11055 Tablo 2 CR N=8 88.5±1.9 / Pauli ve ark. 2023 EMNLP Tablo 2 89.6±1.5; h=1.5×2×1.9/√2; üst = SetFit N=64 CR 90.4 (aynı tablo); test değeri, kapı val üzerinde) |
| 🟢 OK | aralik | onucus_agnews: ort 0.8485 ∈ [0.769, 0.88] (Tunstall ve ark. 2022 arXiv:2209.11055 Tablo 2 AG News N=8 82.9±2.8 / Pauli ve ark. 2023 EMNLP Tablo 2 82.8±2.4; h=1.5×2×2.8/√2; üst = SetFit N=64 AG News 88.0 (aynı tablo); test değeri, kapı val üzerinde) |
| 🟢 OK | aralik | onucus_sst2: ort 0.8773 ∈ [0.609, 1.0] (çok-seed literatür değeri yok (literatur-cipa.md §2); alt = val çoğunluk oranı 0.509 (data_manifest.md) + ε 0.10) |
| 🟢 OK | aralik | onucus_trec: ort 0.7659 ∈ [0.331, 1.0] (TREC-6 literatür değeri yok (literatur-cipa.md §2); alt = val çoğunluk oranı 0.231 (data_manifest.md) + ε 0.10) |
| 🟢 OK | ikincil_aralik | onucus_sst2/s0 egitim_sure_sn=32.09 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_cr/s0 egitim_sure_sn=37.41 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_trec/s0 egitim_sure_sn=52.01 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s0 egitim_sure_sn=102.8 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s1 egitim_sure_sn=29.98 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_cr/s1 egitim_sure_sn=26.39 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_trec/s1 egitim_sure_sn=53.34 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s1 egitim_sure_sn=127.9 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s0 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_cr/s0 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_trec/s0 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s0 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s1 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_cr/s1 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_trec/s1 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s1 max_vram_mb=2132 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_trec/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_sst2/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_cr/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_trec/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_agnews/s1 grad_ckpt=1 ∈ [1,1] |
