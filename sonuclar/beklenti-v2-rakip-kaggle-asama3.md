# Beklenti Kapısı — kuyruk `v2-rakip-kaggle` aşama 3 → **GEÇTİ**
*2026-10-08 08:03* · metrik `val_accuracy` (max) · beklenti: `v2-rakip-kaggle.beklenti.json` · 40 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_banking77 | 20 | 0.7738 | 0.7548, 0.7818, 0.7678, 0.7878, 0.7598, 0.7628, 0.7748, 0.7778, 0.7648, 0.7758, 0.7638, 0.7778, 0.7858, 0.7688, 0.7878, 0.7628, 0.7928, 0.7758, 0.7928, 0.7608 | 589.2 |
| baseline_clinc150 | 20 | 0.8962 | 0.892, 0.897, 0.891, 0.907, 0.897, 0.886, 0.901, 0.892, 0.909, 0.911, 0.898, 0.898, 0.876, 0.896, 0.909, 0.892, 0.904, 0.887, 0.903, 0.877 | 635.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | baseline_banking77: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_clinc150: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 40 başarılı koşum (en az 40) |
| 🟢 OK | aralik | baseline_banking77: ort 0.7738 ∈ [0.119, 0.9366] (alt = val çoğunluk 19/999 + ε 0.10; üst = bert-tuned Full 93.66 (Casanueva 2020 Tablo 3)) |
| 🟢 OK | aralik | baseline_clinc150: ort 0.8962 ∈ [0.107, 0.9716] (alt = val çoğunluk 7/1000 + ε 0.10; üst = USE+ConveRT Full 97.16 (Casanueva 2020 Tablo 3)) |
| 🟢 OK | ikincil_aralik | baseline_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s2 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s3 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s4 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s5 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s6 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s7 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s8 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s9 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s0 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s0 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s1 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s1 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s2 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s2 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s3 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s3 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s4 max_vram_mb=2129 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s4 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s5 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s5 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s6 max_vram_mb=2132 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s6 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s7 max_vram_mb=2129 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s7 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s8 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s8 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s9 max_vram_mb=2137 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s9 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s10 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s11 max_vram_mb=2133 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s10 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s12 max_vram_mb=2140 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s11 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s13 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s12 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s14 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s13 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s15 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s14 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s16 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s15 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s17 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s16 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s18 max_vram_mb=2132 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s17 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s19 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s18 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s19 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s2 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s3 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s4 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s5 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s6 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s7 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s8 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s9 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s1 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s1 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s2 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s2 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s3 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s3 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s4 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s4 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s5 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s5 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s6 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s6 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s7 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s7 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s8 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s8 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s9 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s9 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s10 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s11 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s10 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s12 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s11 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s13 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s12 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s14 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s13 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s15 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s14 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s16 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s15 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s17 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s16 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s18 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s17 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_banking77/s19 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s18 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | baseline_clinc150/s19 max_seq_length=256 ∈ [256,256] |

yazıldı: <WS>\sonuclar\beklenti-v2-rakip-kaggle-asama3.md
