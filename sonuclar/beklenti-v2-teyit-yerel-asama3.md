# Beklenti Kapısı — kuyruk `v2-teyit-yerel` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-12 23:32* · metrik `val_accuracy` (max) · beklenti: `v2-teyit-yerel.beklenti.json` · 5 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| kmeans_emotion-test | 1 | 0.505 | 0.505 | 87.2 |
| baseline_dbpedia14-test | 1 | 0.966 | 0.966 | 637.1 |
| typiclust_ttc4900-test | 1 | 0.6006 | 0.6006 | 722.1 |
| kcenter_ttc4900-test | 1 | 0.4986 | 0.4986 | 723.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🔴 İHLAL | mekanik | 1 koşum rc≠0: 20261012-225326_baseline_emotion-test_s10(rc=95) |
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟡 UYARI | min_kosum | 4 başarılı koşum (en az 5) |
| 🟢 OK | aralik | kmeans_emotion-test: ort 0.505 ∈ [0.505, 0.505] (asıl 20261008-193043_kmeans_emotion_s10 val_accuracy (bit-bit eşitlik; JSON float round-trip kayıpsız)) |
| 🟢 OK | aralik | baseline_dbpedia14-test: ort 0.966 ∈ [0.966, 0.966] (asıl 20261008-091658_baseline_dbpedia14_s10 val_accuracy (bit-bit eşitlik; JSON float round-trip kayıpsız)) |
| 🟢 OK | aralik | typiclust_ttc4900-test: ort 0.6006 ∈ [0.6005509641873278, 0.6005509641873278] (asıl 20261009-211115_typiclust_ttc4900_s10 val_accuracy (bit-bit eşitlik; JSON float round-trip kayıpsız)) |
| 🟢 OK | aralik | kcenter_ttc4900-test: ort 0.4986 ∈ [0.4986225895316804, 0.4986225895316804] (asıl 20261010-164803_kcenter_ttc4900_s10 val_accuracy (bit-bit eşitlik; JSON float round-trip kayıpsız)) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
