# Ablasyon — kazanan `kmeans` zinciri (validation; test kilitli)

*2026-10-05 · deney-tahlilci · üretim: `scripts/ablasyon_val.py` → `sonuclar/ablasyon.csv` (koşum id'leri sütunlarda), `analiz_cache/ablasyon_val.json`, `analiz_cache/ablasyon_val_cikti.txt`. Yalnız `metrics.json:val_accuracy` okundu; hiçbir `*test_kilitli*` / `test.parquet` açılmadı. CPU, GPU kullanılmadı.*

**Kazanan:** `kmeans` = sınıf içi k-means (k = N = 8) bölümleri + her kümede **merkeze en yakın** örnek (havuz alt örneklemi 2000, varsayılan).
**Okuma:** Δ = kmeans − geri-alma kolu (puan). Pozitif Δ = bileşen kazanç getiriyor (geri almak zarar). Seed-eşli; eşli t, Wilcoxon (sıfır farklar atılır), %95 bootstrap GA (B = 10000, `default_rng(0)`; `tahlil_tur2.py` ile aynı tanım). Holm her bileşen içinde veri ailesine. Taze yarı s10–19 (kazananın laneti yok); R20 satırı n = 20.

## 1. Tek-değişken geri almalar

| Bileşen (geri alma) | Kart | Veri | n | kmeans | kol | **Δ puan** [%95 GA] | k > kol | eşli t p (Holm) | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| **Merkezlik** (kmeans → `kmeansrast`, kümeden rastgele) | H04 | CR | 10 | 0.8976 | 0.8820 | +1.57 [0.00, +3.25] | 7/10 | 0.105 (0.105) | 0.137 |
| | | TREC | 10 | 0.8129 | 0.7858 | **+2.71** [+0.86, +4.59] | 7/10 | 0.026 (0.052) | 0.027 |
| | | AG | 10 | 0.8614 | 0.8408 | **+2.06** [+0.83, +3.32] | 8/10 | 0.013 (**0.039**) | 0.0098 |
| | | 3 veri | 30 | | | Δ̄ **+2.11** | 22/30 | — | havuz 0.0007 |
| **Kapsama** (kmeans → `tipik8`, kümelemesiz merkeze-en-yakın 8) | H10 | CR | 10 | 0.8976 | 0.8947 | +0.30 [−1.27, +1.83] | 5/10 | 0.73 (0.73) | 0.70 |
| | | TREC | 10 | 0.8129 | 0.7090 | **+10.39** [+9.14, +11.68] | 10/10 | 1.0e−7 (**3.1e−7**) | 0.0020 |
| | | AG | 10 | 0.8614 | 0.8454 | **+1.60** [+0.95, +2.29] | 9/10 | 0.0016 (**0.0033**) | 0.0039 |
| | | 3 veri | 30 | | | Δ̄ **+4.10** | 24/30 | — | havuz 0.0003 |
| **Seçim** (kmeans → K0 `rastgele_taze`) | H03b | SST-2 | 10 | 0.8856 | 0.8891 | −0.36 [−1.40, +0.73] | 3/10 | 0.55 (1) | 0.51 |
| | | CR | 10 | 0.8976 | 0.8970 | +0.06 [−0.95, +1.07] | 5/10 | 0.92 (1) | 1.0 |
| | | TREC | 10 | 0.8129 | 0.7810 | +3.19 [+0.54, +5.82] | 8/10 | 0.051 (0.15) | 0.061 |
| | | AG | 10 | 0.8614 | 0.8217 | **+3.97** [+2.30, +6.04] | 10/10 | 0.0041 (**0.016**) | 0.0020 |
| | | 4 veri | 40 | | | Δ̄ **+1.72** | 26/40 | — | havuz 0.0085 |
| **Seçim, n = 20** (kmeans → R20 = baseline s0–9 + K0 s10–19) | H03/H03b | SST-2 | 20 | 0.8866 | 0.8858 | +0.08 [−0.69, +0.89] | 8/20 | 0.85 (0.85) | 0.94 |
| | | CR | 20 | 0.9036 | 0.8901 | +1.35 [+0.16, +2.93] | 14/20 | 0.080 (0.16) | 0.044 |
| | | TREC | 20 | 0.8120 | 0.7838 | **+2.83** [+1.35, +4.31] | 17/20 | 0.0018 (**0.0055**) | 0.0028 |
| | | AG | 20 | 0.8597 | 0.8290 | **+3.08** [+2.03, +4.35] | 18/20 | 7.6e−5 (**0.0003**) | 0.00015 |
| | | 4 veri | 80 | | | Δ̄ **+1.83** | 57/80 | — | havuz 1.2e−6 |
| **Alt örneklem** (kmeans → `kmeanstam`, alt örneklemsiz; tur5c) | H11 BEDELSİZ | CR | 10 | 0.8976 | 0.8979 | −0.03 [−0.98, +0.74] | 7/10 | 0.95 (1) | 0.56 |
| | | TREC | 10 | 0.8129 | 0.8131 | −0.02 [−1.55, +1.51] | 5/10 | 0.98 (1) | 1.0 |
| | | AG | 10 | 0.8614 | 0.8563 | +0.51 [−0.31, +1.31] | 6/10 | 0.28 (0.83) | 0.26 |
| | | 3 veri | 30 | | | Δ̄ +0.15 (H̄ = −0.15) | 18/30 | — | havuz 0.49 |

## 2. Ekleme yönü (zincire eklenip reddedilen adım)

| Ekleme | Kart | Veri | n | kmeans | kmeanstemiz | Δ = kmeans − kol [GA] | k > kol | eşli t p (Holm) |
|---|---|---|---|---|---|---|---|---|
| **Marj filtresi** (kmeans + alt %10 marj eleme) | H08 ÖLDÜR | SST-2 | 10 | 0.8856 | 0.8861 | −0.06 [−0.38, +0.24] | 1/10 | 0.72 (1) |
| | | CR | 10 | 0.8976 | 0.8991 | −0.15 [−0.44, 0.00] | 0/10 | 0.34 (1) |
| | | TREC | 10 | 0.8129 | 0.8134 | −0.06 [−1.18, +1.12] | 7/10 | 0.93 (1) |
| | | AG | 10 | 0.8614 | 0.8651 | −0.37 [−0.81, −0.07] | 0/10 | 0.10 (0.41) |
| | | 4 veri | 40 | | | Δ̄ −0.16 (filtre etkisi C̄ = +0.16) | 8/40 | havuz Wilcoxon 0.23 |

## 3. Etkileşim (2×2, s10–19): I = (kmeans − tipik8) − (kmeansrast − K0)

| Veri | I puan [%95 GA] | eşli t p |
|---|---|---|
| CR | +1.80 [−0.89, +4.73] | 0.26 |
| TREC | **+9.91** [+7.11, +12.72] | 1.1e−4 |
| AG | −0.31 [−2.01, +1.30] | 0.74 (≈ toplamsal) |

## 4. Okuma
- **Zincirdeki her bileşen kazanç taşıyor, ama veri türüne bağlı.** Çok-modlu verilerde (TREC, AG) merkezliği de kapsamayı da geri almak anlamlı kayıp: TREC'te kapsamayı kaldırmak −10.4 puan (Holm 3e−7), AG'de −1.6 (Holm 0.003). Merkezliği kaldırmak AG'de −2.1 (Holm 0.04), TREC'te −2.7 (Holm 0.052, sınırda).
- **CR ve SST-2'de ablasyon düz:** hiçbir geri alma anlamlı değil. Bu, seçim etkisinin olmadığı doygun duygu verileriyle tutarlı (H15 varyans ayrıştırması, tahlil-tur4).
- **Merkezlik × kapsama:** TREC'te kazancın tamamı etkileşimden geliyor (I +9.9). Yalnız merkezlik (tipik8) TREC'te rastgeleden 7.2 puan kötü (şablon yığılması).
- **Marj filtresi:** eklemek getiri sağlamıyor (C̄ +0.16 < +0.25 → ÖLDÜR, H08); zincire girmez. Başarısız denemeler tablosuna gider.
- **Alt örneklem (H11, 2026-10-05 eklendi):** %50 alt örneklemi kaldırmak ortalamayı değiştirmiyor (Δ̄ +0.15, hiçbir veride anlamlı değil; H11 BEDELSİZ). Tam havuzda seçimler seed'ler arasında benzeşiyor (Jaccard 0.02–0.07 → 0.30–0.31). Yani alt örneklem, seçim çeşitliliğini ortalamaya bedel ödemeden sağlıyor. Zincirin tüm satırları doldu; "ablasyon tutarlı" koşulu val'de karşılandı (merkezlik ve kapsama TREC/AG'de gerekli, alt örneklem nötr, marj filtresi gereksiz).

## 5. Tutarlılık denetimi (bu tablo ↔ kartlar / tahliller)
| Kaynak | Değer | Bu tablo | Sonuç |
|---|---|---|---|
| tahlil-tur2 §3 (H04 A_v = kmeansrast − kmeans) | CR −1.57 [−3.25, 0.00], TREC −2.71 [−4.59, −0.86], AG −2.06 [−3.32, −0.83]; Holm t 0.105/0.052/0.040; toplu z-W 0.0005 | işaret ters (tanım), büyüklük/GA/Holm aynı; havuz ham-fark Wilcoxon 0.0007 | ✓ (toplu p ölçek tanımı farklı) |
| tahlil-tur2 (H03b, s10–19 vs K0) | SST-2 −0.36, CR +0.06, TREC +3.19, AG +3.97; Δ̄ +1.72 | aynı | ✓ |
| k5-hazirlik §1.1 (R20, n = 20) | +0.08 / +1.35 / +2.83 / +3.08; Holm4 0.848 / 0.160 / 0.0055 / 0.0003; Δ̄ +1.83 | aynı | ✓ ("80-çift z-W p 4.1e−6" z-ölçekli; ham-fark havuz 1.2e−6) |
| k5-hazirlik §1.1 "yansız yarı" SST-2 | −0.35 | −0.3555 → **−0.36** | ⚠ yuvarlama tutarsızlığı (tahlil-tur2 −0.36 doğru) |
| k5-hazirlik §1.3 (2×2 ham ortalamalar) | kmeansrast 0.8820/0.7858/0.8408; tipik8 0.8947/0.7090/0.8454; kmeanstemiz 0.8991/0.8134/0.8651 | aynı | ✓ |
| tahlil-tur4 (H10) | tipik8 kmeans'ten 4.1 geride (TREC −10.4, AG −1.6, CR ≈ 0); I CR +1.80, TREC +9.91 (p 1e−4), AG −0.31 | aynı | ✓ |
| tahlil-tur3 §4 (H08) | C̄ = +0.16, ölçeksiz toplu p 0.23 | aynı | ✓ |
| tahlil-tur5 §1.1 (G_v(8)) | AG +3.97 [+2.30, +6.04], TREC +3.19 [+0.54, +5.82] | aynı | ✓ |
| tahlil-tur5 §2 (H11 H_v = kmeanstam − kmeans) | CR +0.03, TREC +0.02, AG −0.51; H̄ −0.15; toplu z-W 0.40 | işaret ters (tanım), büyüklük ve Holm aynı; havuz ham-fark Wilcoxon 0.49 | ✓ (toplu p ölçek tanımı farklı) |
| k5-hazirlik §1.1 "yansız yarı" SST-2 | −0.35 → −0.36 düzeltildi (2026-10-05) | −0.36 | ✓ |
