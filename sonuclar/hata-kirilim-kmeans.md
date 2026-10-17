# Hata kırılımı — kazanan `kmeans` (K3.5 betiğinin yeniden koşumu; önce/sonra)

*2026-10-05 · deney-tahlilci · yalnız val (`metrics.json`, `secim.json`, `preds_val.csv`); test kilidi açılmadı; CPU (CUDA_VISIBLE_DEVICES="").*

**Tekrar üretim:** rol dosyasındaki `hata_kirilim.py`'nin karşılığı `scripts/analiz_hata_kirilim.py` (K3.5) **değiştirilmeden**, `scripts/hata_kirilim_kazanan.py` sarmalayıcısıyla koşturuldu:
- `--seedler 10-19` → `sonuclar/hata-kirilim-kmeans-s10-19.csv` (40 satır) + `analiz_cache/hata_kirilim_kmeans_s10-19_cikti.txt`
- `--seedler 0-19` → `sonuclar/hata-kirilim-kmeans-s0-19.csv` (80 satır) + `analiz_cache/hata_kirilim_kmeans_s0-19_cikti.txt`
- Sarmalayıcının iki düzeltmesi: (1) orijinal glob `*_kmeans_<v>_s*` `minilm_/varayr_/duman_/onucus_` önekli koşumları da yakalıyordu (sonra gelen üstüne yazar). Burada tam ad eşleşmesi + `.done rc=0` kullanıldı. AG s2 = `20261004-094142` (yetim `004936` rc=96 dışlandı). (2) Gömme önbelleği yalnız baseline seçimlerini içeriyordu. kmeans seçimleri aynı modelle (`paraphrase-mpnet-base-v2` @6cc9279, L2) CPU'da gömüldü → `analiz_cache/gomme_kmeans_<v>.npz`. Referans küme ve val gömmeleri K3.5 ile aynı, özellikler kıyaslanabilir.
- `hata-kirilim.csv` (K3.5 baseline, 40 satır) **dokunulmadı**.
- Denetimler: 80/80 koşumda `acc_kontrol == val_acc` ✓, seçimler sınıf-dengeli (8/sınıf) ✓.

## 1. Sınıf doğruluğu: önce (rastgele) → sonra (kmeans)
Eşli yarılar: s0–9 baseline ↔ kmeans; s10–19 K0 (`rastgele_taze`) ↔ kmeans. Değerler sınıf doğruluğu (10 seed ort.), Δ puan.

| Veri | Sınıf | baseline s0–9 | kmeans s0–9 | Δ | K0 s10–19 | kmeans s10–19 | Δ |
|---|---|---|---|---|---|---|---|
| SST-2 | negative | 0.875 | 0.906 | +3.1 | 0.878 | 0.888 | +1.0 |
| | positive | 0.889 | 0.870 | −1.9 | 0.900 | 0.883 | −1.6 |
| CR | negative | 0.851 | 0.910 | +5.9 | 0.873 | 0.885 | +1.2 |
| | positive | 0.901 | 0.909 | +0.8 | 0.911 | 0.905 | −0.6 |
| TREC | DESC | 0.594 | 0.679 | **+8.5** | 0.642 | 0.696 | **+5.4** |
| | ENTY | 0.742 | 0.781 | +4.0 | 0.652 | 0.754 | **+10.2** |
| | ABBR | 0.875 | 0.925 | +5.0 | 0.887 | 0.938 | +5.0 |
| | HUM | 0.834 | 0.798 | **−3.6** | 0.855 | 0.824 | **−3.1** |
| | NUM | 0.924 | 0.956 | +3.1 | 0.930 | 0.950 | +2.0 |
| | LOC | 0.901 | 0.898 | −0.4 | 0.895 | 0.894 | −0.1 |
| AG | World | 0.886 | 0.897 | +1.1 | 0.865 | 0.901 | +3.6 |
| | Sports | 0.967 | 0.944 | −2.3 | 0.960 | 0.946 | −1.4 |
| | Business | 0.797 | 0.808 | +1.1 | 0.756 | 0.812 | +5.6 |
| | Sci/Tech | 0.696 | 0.784 | **+8.8** | 0.706 | 0.787 | **+8.1** |

- **Kazanç K3.5'in bulduğu hata kütlesine gidiyor.** Baseline'ın en zayıf sınıfları TREC DESC ve AG Sci/Tech'ti. Bu sınıflarda kazanç iki yarıda da tekrarlanıyor (+8.5/+5.4, +8.8/+8.1).
- **Bedel (I-grubu, gizlenmez):** TREC HUM −3.6/−3.1 iki yarıda da var. AG Sports −2.3/−1.4 ve SST-2 positive −1.9/−1.6 tavana yakın sınıflarda küçük kayıplar.
- **Kalan hata kütlesi (kmeans s10–19, 10 seed toplam):** TREC'te ENTY→DESC %15.0, DESC→ABBR %14.5, HUM→ENTY %13.0. AG'de Sci/Tech↔Business %48.4 (356 + 315). CR'de positive→negative %59.2.

## 2. Genel metrikler ve küme özellikleri (veri ort.)
| Veri | metrik | baseline s0–9 | kmeans s0–9 | kmeans s10–19 |
|---|---|---|---|---|
| SST-2 | acc / macro-F1 | 0.8824 / 0.8822 | 0.8876 / 0.8873 | 0.8855 / 0.8854 |
| | ECE / AUC | 0.033 / 0.947 | 0.030 / 0.952 | 0.028 / 0.948 |
| CR | acc / macro-F1 | 0.8831 / 0.8748 | 0.9095 / 0.9036 | 0.8976 / 0.8906 |
| | ECE / AUC | 0.038 / 0.946 | 0.042 / 0.966 | 0.047 / 0.962 |
| TREC | acc / macro-F1 | 0.7865 / 0.7412 | 0.8112 / 0.7643 | 0.8129 / 0.7634 |
| | ECE / AUC | 0.072 / 0.957 | 0.065 / 0.968 | 0.061 / 0.968 |
| AG | acc / macro-F1 | 0.8362 / 0.8338 | 0.8580 / 0.8574 | 0.8614 / 0.8608 |
| | ECE / AUC | 0.040 / 0.958 | 0.033 / 0.964 | 0.030 / 0.965 |

- **Seed std (val acc):** baseline → kmeans (s0–19). SST-2 0.0161 → 0.0128, CR **0.0401 → 0.0143**, TREC 0.0189 → 0.0165, AG 0.0157 → 0.0113. CR'de K3.5'in "tek kötü küme" kuyruğu (s8 0.778) kayboldu: kmeans min 0.870.
- **Seçilen küme özellikleri (önce → sonra):** tipiklik ↑ (AG 0.32 → 0.43, SST-2 0.51 → 0.69). Kapsama ↑ (AG 0.25 → 0.32). `n_knn_uyumsuz` ↓ (TREC 18.5 → 10.4, AG 3.9 → 0.8). `n_marj_negatif` ↓ (AG 4.6 → 0.7). Uzunluk: SST-2'de kısalıyor (20.0 → 14.0 kelime), AG'de uzuyor (37.5 → 42.2).
- **Kalibrasyon:** ECE CR dışında düşüyor. CR'de hafif yükseliyor (0.038 → 0.047, s10–19). AUC her veride ↑.
- **Maliyet:** AG eğitim süresi 120 → 155 s (+%29; daha uzun merkez örnekleri), diğerlerinde ≈ aynı ya da düşük. VRAM aynı (≈ 2.1 GB).

## 3. Tutarlılık (kartlar / tahliller)
- tahlil-tur1 / günlük H03 satırı: "AG Sci/Tech +8.8, TREC DESC +8.5, HUM −3.6, AG eğitim +%29" → bu kırılımla **aynı** ✓.
- tahlil-tur5 §1.1: "HUM bedeli (N = 8'de −3.1)" → s10–19 HUM −3.1 ✓.
- Uyumsuzluk yok. Yalnız bir not: K3.5 betiğinin kendi glob'u kmeans için kullanılsaydı MiniLM / varayr koşumları seçilecekti. Sarmalayıcı bunu engelliyor. K5 sonrası başka bir varyant için de bu sarmalayıcı kullanılmalı.
