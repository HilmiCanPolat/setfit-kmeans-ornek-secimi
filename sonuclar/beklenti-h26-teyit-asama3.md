# Beklenti Kapısı — kuyruk `h26-teyit` aşama 3 → **GEÇTİ**
*2026-10-16 10:50* · metrik `val_accuracy` (max) · beklenti: `h26-teyit.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_enron-test | 1 | 0.862 | 0.862 | 293.1 |
| kmeans_amzcf-test | 1 | 0.9058 | 0.9058 | 70.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | baseline_enron-test: ort 0.862 ∈ [0.469, 0.99] (mekanik: asıl baseline_enron '_tek_kosum' sınırı (h26-r.beklenti.json); bit-bit eşitlik hash-teyit + denetim (g)'de) |
| 🟢 OK | aralik | kmeans_amzcf-test: ort 0.9058 ∈ [0.0, 0.995] (mekanik: asıl kmeans_amzcf '_tek_kosum' sınırı (h26-k.beklenti.json); bit-bit eşitlik hash-teyit + denetim (g)'de) |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 govde_adim=40 ∈ [40,40] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 govde_adim=40 ∈ [40,40] |
| 🟢 OK | ikincil_aralik | baseline_enron-test/s10 secim_sure_sn=0.039 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeans_amzcf-test/s10 secim_sure_sn=0.319 ∈ [0,120] |
