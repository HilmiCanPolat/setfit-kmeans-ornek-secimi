# H25 tahlili: sınıf-koşulsuz havuz seçimi (Aile 6 havuzkm, Aile 6b havuztc), ön-kayıtlı, YALNIZ VAL

*2026-10-16 · deney-tahlilci (mod 2, ön-kayıtlı karar kuralının mekanik uygulaması) · betik `scripts/tahlil_h25.py` · sayılar `sonuclar/h25-tahlil.json` · kart `hipotezler/H25.md` (değiştirilmedi, eşik gevşetilmedi) · test dosyası okunmadı (çıktıda test_* anahtarı = 0) · GPU kullanılmadı.*

## 0. Karar özeti

| aile | kapsam | k | P_U (Holm2) | HL_U | Ū | P_V (Holm2) | HL_V | V̄ | Π̂ [%95 GA] | **etiket** | ek |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **6 (havuzkm)** | **S-D (birincil)** | 4 | 0.0161 | −0.762 | −1.29 | 0.0003 | +1.059 | +4.20 | 0.765 [0.550, 0.965] | **KISMEN KAYNAK** | ölçeğe duyarlı (S2 → GEREKSİZ) |
| 6 (havuzkm) | S-A yan tablo | 3 | 0.0230 | −0.798 | −1.67 | 0.0003 | +1.328 | +5.54 | 0.768 [0.552, 0.965] | **KISMEN KAYNAK** | ölçeğe duyarlı (S1, S2 → GEREKSİZ) |
| **6b (havuztc)** | **S-D (birincil)** | 4 | 0.0554 | −0.650 | −1.77 | 0.0002 | +1.053 | +3.13 | 0.639 [0.341, 0.841] | **BELİRSİZ** + İNCELE (b) beyanı (havuztc_dbpedia14) | S2 → KISMEN |
| 6b (havuztc) | S-A yan tablo | 2 | 0.135 | −0.772 | −2.55 | 0.135 | +0.717 | +4.39 | 0.632 [0.097, 0.903] | **BELİRSİZ** | S1, S2 aynı |

- **Aile 6, S-D:** kural (3) KISMEN KAYNAK. Gerekçe: P_U = 0.016 < 0.05, HL_U < 0, Ū = −1.29 ≤ −1.0, P_V = 0.0003 < 0.05, HL_V > 0. S-A yan tablosu aynı etiketi veriyor. Ön-kayıtla birebir kıyasta karar değişmiyor.
- **Aile 6b, S-D:** kural (6) BELİRSİZ. P_U = 0.055 ≥ 0.05 olduğu için (2), (3) ve (5) dışarıda kalıyor. Π̂ = 0.64 < 0.7 olduğu için (4) de dışarıda kalıyor. S-A'da da sonuç BELİRSİZ, çünkü iki p de 0.135. Etiket Aile 6'dan farklı olduğu için **"TypiClust için de aynı" cümlesi YAZILMAZ.**
- **Kırılganlık beyanı.** Aile 6'nın üç koşulu sınıra yakın: Ū = −1.29 (eşik −1.0), P_U = 0.016 ve d̄^U = −0.77 ≈ toplu MDE (≈ 0.78σ). Π̂ = 0.77 nokta tahmini (4)'ün 0.7 eşiğinin üstünde. Etiketi (4) yerine (3) yapan tek koşul P_U < 0.05. Duyarlılık sınamalarında S2 (ham puanla Wilcoxon) S-D'de P_U = 0.067 veriyor ve etiket **KOŞULLULUK GEREKSİZ** oluyor. S-A'da S1 ve S2 ikisi de GEREKSİZ veriyor. Kartın kuralı gereği **"ölçeğe duyarlı"** beyan edilir. Birincil karar değişmez.

## 1. Bütçe ve kapsam genellemesi (S-D, kullanıcı kararı)

- 80 koşum = 4 veri × {havuzkm, havuztc} × s0–9. Hepsinde rc = 0, her hücrede n = 10, (0) sağlandı. Yetim `havuztc_ttc4900` s4'ün ölü kopyası (`20261014-120035_…`; metrics.json ve .done yok) dışlandı. Yerine `20261015-075739_havuztc_ttc4900_s4` (h25-yerel-v2, aynı seed) kullanıldı.
- **k-kuralıyla genelleme.** k = 4 (S-D). Aile 6 ve 6b'nin her biri için veri başına Holm(2k) = **Holm(8)** uygulandı. Toplu sınama 10k = **40 değerle** yapıldı. Ū, V̄ ve D̄ **4 verinin** ağırlıksız ortalaması. Kartın S-A kısmında Aile 6 için 3 veri (Holm 6, 30 değer), Aile 6b için 2 veri (Holm 4, 20 değer) vardı. Bunlar yan tablo olarak aynı betikle hesaplandı (§0, §3).
- **dbpedia14'ün dahil olması ve etkisi.** Kart dbpedia14'ü S-A dışında tutmuştu ("açıklanacak kazanç yok; D ≈ +0.3, tavan ≈ 97"). Bu S-D'de doğrulandı: D_dbpedia = +0.32 (6), +0.15 (6b). Etkiler şunlar: (i) D̄ 7.21'den 5.49'a, V̄ 5.54'ten 4.20'ye, Ū −1.67'den −1.29'a çekildi. Böylece Ū −1.0 eşiğine yaklaştı. (ii) Holm 6'dan 8'e çıktı. ng20 U_v'nin Holm p'si S-A'da 0.035 (anlamlı), S-D'de 0.052 (anlamsız). (iii) Toplu Glass d'de σ^K_dbpedia = 0.21 puan küçük olduğundan dbpedia14'ün d değerleri ham puanına göre büyük ağırlık alıyor (d̄^U_dbp = −0.72, d̄^V_dbp = +0.40). (iv) Π̂ değişmedi (0.765 / 0.768). (v) Aile 6b'de dbpedia14 havuztc > typiclust (U^T = +0.24) toplu P_U'yu 0.055'e taşıdı. 6b'nin S-A etiketi de BELİRSİZ olduğu için etiket değişmedi.
- Kartta 6b için Π tanımı yok. Rule (4) için mekanik genelleme yapıldı: Π^T = V̄^T / D̄^T, D^T = typiclust − baseline.

## 2. Ön denetimler (0)/(0b)/(0c)/(1)

| denetim | sonuç |
|---|---|
| (0) n = 10, rc = 0, her v × kol × ebeveyn | 200/200 hücre-seed, eksik yok |
| (0b-i) etiket permütasyonu değişmezliği (CPU, `secim_denetimi_h25.json`) | 80/80 |
| koşum `havuz_idx` = CPU denetimindeki seçim | 80/80 birebir |
| (0b-ii) eğitim argümanları = ebeveyn (komut `--secim`/`--out` dışında aynı; metrics alanları) | 80/80. *Beyan:* `havuzlama`/`normalize`/`onek` H21 sonrası eklenen, yalnız kayıt amaçlı alanlar. Ebeveyn metrics'inde bu alanlar yok (80/80). Havuz kolunda değerler MPNet varsayılanı (mean, 0, None). Gövde kimliği `govde_model` + `govde_rev` ile eşit. |
| (0b-iii) n_egitim = C·N, tekrarsız | 80/80 |
| (0b-iv) havuzkm ↔ havuztc aynı seed `alt_hash`, `kume_hash` | 40/40 |
| (0c) ebeveyn koşumları kart mtime'ından önce (yeni ebeveyn koşumu yok) | 120/120 |
| kapsam yeniden hesabı = CPU önizlemesi (`h25-kapsam.md`) | 80/80 |
| (1a) U_v veya U^T_v > +3.0 | yok (en büyük: emotion U = +1.85) |
| (1b) mutlak tavan | yalnız **havuztc_dbpedia14 0.9735 > 0.973**. Bu eşik kartta yok; şefin 2026-10-14 tarihli kararıyla, kartın kuralı mekanik genişletilerek konmuş. Teşhis: `beklenti-ihlali-h25-dbpedia14.md`. Sızıntı yok, 0b geçti, ebeveynler de aynı tavanda (kmeans 0.9728). **ARIZA YOK, veri kalır, İNCELE (b) beyan.** KIRMIZI yok. |
| (1c) std(havuz)/std(ebeveyn) < 0.30 | yok (en küçük: havuztc_dbpedia14 0.43) |
| alt sınır: havuz ort ≥ baseline ort − 10 | 8/8 sağlandı |

## 3. Veri başına (puan; eşli t, Holm(2k); GA = 10 000 bootstrap, rng 0)

### Aile 6: havuzkm (a) vs kmeans (k) ve baseline (r)

| veri | a ± std | k | r | U [GA] | p_t | Holm8 (S-D) | Holm6 (S-A) | V [GA] | p_t | Holm8 | Holm6 | D | std(a)/std(k) | U kazanır | Wilcoxon p U / V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | 59.65 ± 3.04 | 57.80 | 48.86 | **+1.85** [−0.18, +3.91] | 0.126 | 0.505 | 0.253 | **+10.79** [+7.16, +14.85] | 0.0006 | **0.0049** | **0.0037** | +8.94 | 0.87 | 7/10 | 0.131 / 0.005 |
| ttc4900 | 55.07 ± 5.22 | 59.67 | 52.81 | **−4.60** [−8.02, −0.88] | 0.041 | 0.203 | 0.122 | +2.26 [−3.11, +8.07] | 0.473 | 1 | 0.473 | +6.86 | 1.28 | 2/10 | 0.047 / 0.610 |
| ng20 | 61.60 ± 1.54 | 63.87 | 58.03 | **−2.27** [−3.36, −0.83] | 0.0087 | 0.052 | **0.035** | **+3.57** [+1.99, +5.22] | 0.0026 | **0.018** | **0.013** | +5.84 | 1.18 | 2/10 | 0.022 / 0.007 |
| dbpedia14 | 97.13 ± 0.46 | 97.28 | 96.96 | −0.15 [−0.43, +0.12] | 0.354 | 1 | — | +0.17 [−0.15, +0.53] | 0.379 | 1 | — | +0.32 | 2.19 | 4/10 | 0.339 / 0.475 |

Kalın p = "anlamlı" (Holm p < 0.05 ve |Δ| ≥ 0.5). S-D'de **hiçbir U_v tek başına anlamlı değil**. S-A'da yalnız ng20 U anlamlı. V_v anlamlı olanlar: emotion ve ng20.

### Aile 6b: havuztc (t) vs typiclust (τ) ve baseline (r)

| veri | t ± std | τ | U^T [GA] | p_t | Holm8 | Holm4 (S-A) | V^T [GA] | p_t | Holm8 | Holm4 | D^T | std(t)/std(τ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | 55.62 ± 4.01 | 55.02 | +0.60 [−2.14, +3.24] | 0.69 | 0.90 | 0.90 | +6.76 [+1.96, +11.53] | 0.028 | 0.113 | 0.085 | +6.16 | 1.65 |
| ttc4900 | 54.82 ± 5.14 | 60.52 | −5.70 [−9.26, −2.31] | 0.014 | 0.101 | 0.058 | +2.01 [−2.59, +6.75] | 0.451 | 0.90 | 0.90 | +7.71 | 1.83 |
| ng20 | 61.39 ± 1.78 | 63.61 | −2.22 [−3.85, −0.93] | 0.021 | 0.104 | — | **+3.36** [+1.48, +4.84] | 0.0047 | **0.038** | — | +5.58 | 1.50 |
| dbpedia14 | 97.35 ± 0.21 | 97.11 | +0.24 [−0.06, +0.54] | 0.181 | 0.543 | — | +0.39 [+0.14, +0.63] | 0.015 | 0.101 | — | +0.15 | 0.43 |

### Toplu sınama (Glass d, Wilcoxon iki yönlü; bağ olduğu için normal yaklaşım; Holm2) ve duyarlılık

| aile/kapsam | n | P_U ham → Holm | P_V ham → Holm | d̄^U | d̄^V | S1 (σ = sd fark) | S2 (ham puan) | S3 permütasyon p_U / p_V | S4 makro-F1 etiketi |
|---|---|---|---|---|---|---|---|---|---|
| 6 S-D | 40 | 0.0161 → 0.0161 | 0.0002 → 0.0003 | −0.77 | +1.08 | KISMEN (P_U 0.032) | **GEREKSİZ** (P_U 0.067) | 0.011 / 0.00007 | TAM KAYNAK |
| 6 S-A | 30 | 0.023 → 0.023 | 0.0002 → 0.0003 | −0.78 | +1.30 | **GEREKSİZ** (P_U 0.054) | **GEREKSİZ** (P_U 0.090) | 0.016 / 0.00005 | TAM KAYNAK |
| 6b S-D | 40 | 0.055 → 0.055 | 0.0001 → 0.0002 | −0.79 | +1.01 | BELİRSİZ | KISMEN (P_U 0.050) | 0.025 / 0.00005 | KISMEN |
| 6b S-A | 20 | 0.108 → 0.135 | 0.067 → 0.135 | −0.89 | +0.70 | BELİRSİZ | BELİRSİZ | 0.097 / 0.030 | TAM KAYNAK |

**Π (Aile 6, S-D):** V̄ / D̄ = 4.20 / 5.49 = 0.765. GA [0.550, 0.965] (seed'ler veriler arasında birlikte yeniden örneklendi; D̄ ≤ 0.5 olduğu için atılan örnek: 0). GA 0.7'yi içeriyor. Π yalnız kural (4)'te kullanılır. (4) P_U ≥ 0.05 koşulunda düştüğü için burada yalnız raporlanır.

**MDE (gözlenen sd(fark), n = 10, güç 0.8, eşli t; çift yönlü α 0.05 / Holm8'in en sıkı eşiği):** U: emotion 3.5/5.0, ttc4900 6.1/8.7, ng20 2.1/3.1, dbpedia14 0.48/0.70 puan. Karttaki tahminler 6.1 / 6.4 / 2.4 idi. Bu güçle ttc4900'ün −4.6'lık U'su veri başına saptanamaz (kartta beyan edildiği gibi). Toplu MDE: kart 30 değer için ≈ 0.9σ vermişti; 40 değer için yaklaşık 0.78σ [YAKLAŞIK, √(30/40) ölçeklemesi]. Gözlenen |d̄^U| = 0.77 bu sınırın üzerinde. Bu da toplu U kararının sınırda olduğunu gösteriyor.

## 4. Kapsam ve boş sınıf (`secim.json` `sinif_basina`; JS = havuz önseline göre, doğal log)

| veri | kol | boş sınıflı seed | min / max (ort) | max/min_dolu | H_norm | JS | \|küme\|<5 | seçim çöküşü |
|---|---|---|---|---|---|---|---|---|
| emotion | havuzkm | **3/10** (surprise) | 0.9 / 17.6 | 12.5 | 0.838 | 0.012 | 0 | 0 |
| emotion | havuztc | **3/10** | 1.1 / 17.0 | 11.2 | 0.847 | 0.014 | 0 | 0 |
| ttc4900 | havuzkm / havuztc | 0 / 0 | 4.9 / 12.3 · 4.6 / 12.4 | 2.70 · 2.86 | 0.977 · 0.975 | 0.011 · 0.011 | 3.9 · 3.9 | 0 |
| ng20 | havuzkm / havuztc | 0 / 0 | 3.5 / 12.8 · 3.8 / 12.2 | 3.92 · 3.44 | 0.986 · 0.986 | 0.010 · 0.009 | 0.3 · 0.3 | 0 |
| dbpedia14 | havuzkm / havuztc | 0 / 0 | 5.0 / 10.9 · 5.0 / 11.1 | 2.22 · 2.34 | 0.992 · 0.991 | 0.006 · 0.006 | 0 · 0 | 0 |

Kart beklentisiyle karşılaştırma şöyle. Emotion'da boş sınıf olasılığı 0.30, beklenti aralığı 0.10–0.40, uyumlu. ttc4900 ve ng20'de boş sınıf yok, beklenti < 0.01, uyumlu. Kartın max/min aralıkları emotion için 8–20, ttc için 2–5, ng20 için 3–10 idi; gözlenen 12.5 / 2.7 / 3.9, hepsi içinde. Kmeans ve typiclust her seed'de sınıf başına tam 8 seçiyor. Onarım yapılmadı (kural 1). < 2 sınıflı seçim yok (kural 3).

## 5. Makro-F1 (ön-kayıtlı ikincil = S4; karar vermez)

| veri | U^F1 (6) [GA] | Holm8 | V^F1 (6) | U^{T,F1} (6b) | V^{T,F1} |
|---|---|---|---|---|---|
| emotion | **−12.40** [−14.58, −10.30] | 1.5e-5 | −2.57 | **−12.22** | −4.91 |
| ttc4900 | −5.21 [−8.86, −1.38] | 0.148 | +1.95 | −5.73 | +2.19 |
| ng20 | −2.86 [−4.07, −1.47] | 0.019 | +3.20 | −2.34 | +3.55 |
| dbpedia14 | −0.16 | 1 | +0.17 | +0.23 | +0.39 |
| **toplu (S-D)** | Ū^F1 −5.16; P_U 1.3e-6, HL −2.25 | | V̄^F1 +0.69; P_V 0.115 | Ū −5.01; P_U 9.9e-6 | V̄ +0.31; P_V 0.022 |

Makro-F1'de Aile 6'nın etiketi **KOŞULLULUK TAM KAYNAK** (S-D ve S-A). Doğruluktaki KISMEN KAYNAK etiketinden ayrışıyor. Bu ayrışma "ölçeğe/metriğe duyarlı" olarak beyan edilir. Toplu P_U^F1 < 0.05 ve HL_U^F1 < 0 olduğu için kartın şu cümlesi yazılabilir: **"Etiketsiz seçimin dengesizlik bedeli makro-F1'de."** Emotion U^F1 = −12.4, kartın öngördüğü −8 (−18…0) aralığının içinde ve doğruluktaki U'dan (+1.85) çok daha negatif. Bu, kartın karşı kanıt (a) maddesindeki öngörünün aynısı.

## 6. Mekanizma (betimsel; etiket seçimden sonra okundu)

- **Emotion: doğruluk kazancı çoğunluk sınıflarından, bedeli azınlıklardan.** havuzkm'in sınıf doğrulukları kmeans'e göre şöyle: sadness 0.756 (0.563), joy 0.734 (0.555), love **0.127** (0.542), surprise **0.008** (0.622). Tahmin payında joy 0.385 (0.264), surprise 0.002 (0.068). Val kümesi havuzla aynı oranda dengesiz olduğu için önsele yakın eğitim dağılımı doğruluğu artırıyor (U = +1.85, kartın öngördüğü −5.5'in tersi yönünde ama aralığın (−12…+2) içinde). Makro-F1 ise çöküyor. **Bu, kartın karşı kanıt (a) senaryosunun gerçekleşmesi.** Emotion U'su bu nedenle "koşulsuz daha iyi" diye okunmamalı.
- **Örtüşme (havuzkm ∩ kmeans, aynı seed):** emotion 1.5/48, ttc4900 5.6/56, ng20 14.8/160, dbpedia14 16.8/112. Koşulsuz seçim büyük ölçüde başka örnekleri seçiyor.
- **Prototip yakınlığı** (kendi sınıf ortalamasına kosinüs; sınıf ortalaması aday evreni üzerinden, alt örneklem yerine yaklaşık): havuzkm / kmeans değerleri emotion 0.604 / 0.640, ttc4900 0.799 / 0.812, ng20 0.592 / 0.600, dbpedia14 0.574 / 0.576. Rastgele seçim emotion'da 0.490, ng20'de 0.508. Koşulsuz seçim prototipliğin çoğunu koruyor, küçük bir kısmını kaybediyor.
- ng20'de < 20 kelimelik seçilen metin payı: havuzkm 3.6%, kmeans 2.0%, baseline 7.9%. Kartın (c) maddesindeki "imza/boş ileti" kaygısı küçük kaldı.
- **[KEŞİF]** Seed düzeyinde U ile boş sınıf / JS / prototip yakınlığı arasındaki Spearman ρ hiçbir veride anlamlı değil (|ρ| ≤ 0.48, p ≥ 0.16). Doğrulayıcı bir iddia kurulmaz.

## 7. Std oranı ve süre

std(havuzkm)/std(kmeans): emotion 0.87, ttc4900 1.28, ng20 1.18, dbpedia14 2.19. Kartın beklentisi 0.8–2.0 idi. dbpedia14 için kartta bir beklenti yok; ölçekler çok küçük (0.46 / 0.21 puan). std(havuztc)/std(typiclust): 1.65 / 1.83 / 1.50 / 0.43. Seçim süresi ≤ 7.5 s. Eğitim süresi ebeveynle ±%3 içinde. Toplam ≈ 19.7 GPU-sa (S-D tahmini 19.5). VRAM ≤ 2.33 GB.

## 8. Beklentiyle kıyas (S-A, ön-kayıt)

| büyüklük | beklenen (aralık) | gözlenen | |
|---|---|---|---|
| Ū | −3.7 (−8…+1) | −1.67 | içinde |
| V̄ | +3.5 (−1…+8) | +5.54 | içinde |
| Π | 0.5 (0…0.9) | 0.77 | içinde |
| emotion U / V | −5.5 (−12…+2) / +3.4 (−3…+11) | +1.85 / +10.79 | içinde (ikisi de üst uca yakın) |
| ttc4900 U / V | −3.5 / +3.4 | −4.60 / +2.26 | içinde |
| ng20 U / V | −2.0 / +3.8 | −2.27 / +3.57 | içinde |
| kol merkezleri havuzkm | 0.523 / 0.562 / 0.619 | 0.597 / 0.551 / 0.616 | içinde |
| havuztc emotion / ttc | 0.50 / 0.565 | 0.556 / 0.548 | içinde |
| d̄^U / d̄^V | −1.3 / +1.0 | −0.78 / +1.30 | |
| etiket olasılığı | P(KISMEN) ≈ 0.45 (en olası) | KISMEN KAYNAK | |

## 9. İNCELE beyanları ve kırmızı bayraklar

1. **havuztc_dbpedia14 İNCELE (b):** ortalama 0.9735, eşik 0.973 (aşım 0.05 puan). Eşik şef kararıyla eklenmiş, kartta yok. ARIZA YOK teşhisi şefin dosyasında. Aile 6b'nin S-D etiketi bu beyanla birlikte verilir. S-A yan tablosu bu bayraktan etkilenmiyor.
2. **Ölçeğe ve metriğe duyarlılık:** Aile 6'nın birincil etiketi KISMEN KAYNAK. S2 ham puanla KOŞULLULUK GEREKSİZ veriyor, S-A'da S1 de aynı. S4 (makro-F1) KOŞULLULUK TAM KAYNAK veriyor. Birincil karar değişmez, makalede beyan edilir.
3. **Beklentinin tersi yön (emotion U > 0):** mekanizma açıklanabiliyor (§6, kartın karşı kanıt (a) maddesi). Bu nedenle arıza alarmı değil.
4. Bit-bit ebeveyn eşitliği, sızıntı ya da seçim çöküşü yok.

## 10. Makale cümlesi (kartın ön-kayıtlı metni, sayılar dolduruldu)

> **Aile 6 (KISMEN KAYNAK):** "Kazancın bir kısmı (Π = 0.77 [0.55, 0.97]) etiketsiz seçimde de korunuyor; kalanı sınıf-koşulluluğa bağlı." Bunun yanına beyan: ön-kayıtlı, yalnız val, açılış-1 sonrası. S-D: 4 veri, 80 koşum. Karar ham puan ölçeğinde KOŞULLULUK GEREKSİZ'e kayıyor (ölçeğe duyarlı). Makro-F1'de etiketsiz seçimin dengesizlik bedeli açık (Ū^F1 = −5.2, emotion −12.4; P_U^F1 = 1.3·10⁻⁶).
> **Aile 6b (BELİRSİZ):** "Bu bütçeyle ayırt edilemedi (MDE ≈ 0.9σ)." Bu ailede TypiClust için "aynı" cümlesi yazılmaz.

## Öğrenilen

Sınıf-koşulsuz merkezlik, SetFit'in rastgele seçimini doğrulukta toplu olarak geçiyor (V̄ = +4.2). Bu, kazancın büyük bölümünün (≈ %77) merkezlikten geldiğini gösteriyor. Sınıf-koşulluluğun doğruluk katkısı küçük ve sınırda (Ū = −1.3). Asıl katkısı sınıf dengesinde: emotion'da azınlık sınıfları koşulsuz seçimde boş kalıyor ya da çöküyor, makro-F1'de bedel −12 puan. Bu sonuç kartın (A) ve (B) açıklamalarının bir karışımı: doğrulukta B'ye, makro-F1'de A'ya yakın. Kartın ablasyon planındaki "dengesizlik bedeli / prototip kaybı" ayrıştırması (ayrı kart, kullanıcı onayı) bu karar için doğal bir sonraki adım. Ek seed ya da veri önerilmez (M9).

## Girdi run_id'leri

`sonuclar/h25-tahlil.json` → `run_ids` (8 havuz hücresi × 10 seed + kmeans, baseline ve typiclust × 4 veri × s0–9). Tamamı `scripts/tahlil_h25.py` ile yeniden üretilir.
