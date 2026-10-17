# Tur 6 tahlili (K4 ek turu): dış baseline'lar, hakem M7 — 1.7 · Hangi 8 Örnek?

*deney-tahlilci · 2026-10-06*

**Kaynaklar**
- Kapılar: `beklenti-tur6-asama{1,2,3}.md` (aşama 3 GEÇTİ), `tek-kosum-tur6-asama3.md` (İHLAL 1 → teşhis `beklenti-tur6-teshis.md`)
- Seçim denetimi: `varyantlar/_ortak/denetim/secim_denetimi_tur6_<v>.json`
- Betikler: `scripts/tahlil_tur6.py` → `analiz_cache/tahlil_tur6.json`, `…_cikti.txt`; `scripts/ablasyon_val.py` (tur 6 satırları eklendi)

**Kapsam ve okuma kuralları**
- **YALNIZ VAL.** Test kilidi tekrar açılmadı. `*test_kilitli*` ve `test.parquet` dosyalarının hiçbiri okunmadı. Makalede "yalnız val" diye beyan edilir.
- Tüm kollar s10–19, eğitim seed'iyle eşli, n = 10. Fark birimi puan.
- Holm4: veri ailesi içinde, eşli t ve Wilcoxon için ayrı ayrı uygulandı.

**Ham ortalamalar (s10–19, doğrulandı; şefin değerleriyle birebir)**

| | SST-2 | CR | TREC | AG |
|---|---|---|---|---|
| typiclust | 0.8847 | 0.9050 | 0.8032 | 0.8504 |
| kcenter | 0.8425 | 0.8459 | 0.6948 | 0.7481 |
| kmeans | 0.8856 | 0.8976 | 0.8129 | 0.8614 |
| K0 rastgele_taze | 0.8891 | 0.8970 | 0.7810 | 0.8217 |

## 0. Geçerlilik
- **Kuyruk:** tur6, 86/86 rc = 0 (duman 2 + ön-uçuş 4 + tam 80). Aşama 3 kapısı GEÇTİ (8 kol × aralık, grad_ckpt = 1).
- **Seçim denetimi:** 4 veride İHLAL 0.
  - Regresyon: rastgele, kmeans, kmeansrast, tipik8 ve kmeanstam seçimleri s10–19'da koşum `secim.json`'larıyla 10/10 birebir.
  - typiclust: `alt_hash` ve `kume_hash` kmeans kod yoluyla aynı. Küme içi kNN tipikliği bağımsız yeniden hesapla tutuyor.
  - kcenter: `alt_hash` aynı. İlk nokta alt örneklem merkezine en yakın üye. Açgözlü adım bağımsız döngüyle tutuyor, yarıçap tekdüze azalıyor.
  - Seçilen ∩ val = ∅.
  - Tahlil betiği ayrıca kontrol etti: typiclust ve kcenter `alt_hash`'leri aynı seed'de eşit, typiclust `kume_boylari` = kmeans, 40/40.
- **Tek-koşum İHLAL:** `kcenter_cr` s11 val 0.6361 < 0.7169 → **GERÇEK ETKİ** (teşhis §2). Koşum geçerli, n = 10 korunur.
- **Eşit değerler:** typiclust_cr s15 = kmeans s15 (Y = 0.00); kcenter_cr s15/s19 = K0; kcenter_sst2 s17 = K0. Seçim örtüşmesi düşük (typiclust ∩ kmeans s15: 6/16), dolayısıyla bunlar kesikli doğruluğun tesadüfi eşitliği. R5 bayrağı yok.

## 1. H17 — TypiClust sınıf içi uyarlaması (`typiclust` ↔ kmeans, ikincil ↔ K0)

### 1.1 Ölçüm
| v | typiclust ort ± std (min) | **Y_v = typ − kmeans** [%95 GA] | typ > km | p_t (Holm4) | p_W (Holm4) | D_v = typ − K0 [GA] | p_t (Holm4) |
|---|---|---|---|---|---|---|---|
| SST-2 | 0.8847 ± 0.0227 (0.834) | −0.08 [−1.12, +0.78] | 7/10 | 0.88 (0.88) | 0.82 (0.82) | −0.44 [−2.25, +1.15] | 0.64 (0.64) |
| CR | 0.9050 ± 0.0136 (0.882) | +0.74 [−0.15, +1.72] | 7/10 (1 eşit) | 0.17 (0.52) | 0.20 (0.59) | +0.80 [−0.18, +1.83] | 0.18 (0.36) |
| TREC | 0.8032 ± 0.0225 (0.761) | −0.97 [−2.41, +0.45] | 3/10 | 0.24 (0.52) | 0.23 (0.59) | +2.22 [+0.22, +4.05] | 0.060 (0.18) |
| AG | 0.8504 ± 0.0142 (0.830) | **−1.10** [−1.73, −0.41] | 2/10 | 0.0125 (**0.0499**) | 0.018 (0.070) | +2.87 [+0.86, +5.14] | 0.035 (0.14) |
| **4 veri** | | **Ȳ = −0.35**; z̄ −0.28 | | toplu 40 çift z-Wilcoxon **p = 0.21** | | D̄ = +1.36; toplu z-W p = 0.016 | |

**İkincil metrikler**
- macro-F1 farkı Y ile aynı yönde: AG 0.849 ↔ 0.861, CR 0.899 ↔ 0.891.
- ECE ≈ eşit ya da daha iyi: CR 0.033 ↔ 0.047, AG 0.028 ↔ 0.030.
- Süre: seçim < 1 s. Eğitim kmeans'ten %2–10 kısa (seçilenler daha kısa). VRAM ≤ 2144 MB.

**Seçim örtüşmesi**
- Aynı seed'de kmeans ile ortak üye: SST-2 6.6/16, CR 5.3/16, TREC 23.5/48, AG 7.6/32 (%24, kartın %30–70 aralığının altında).
- Seed'ler arası Jaccard 0.022–0.111 (≤ 0.25). Birebir aynı seçim yok.

### 1.2 Kırmızı bayraklar
- Görülmemiş eşiği yok. Maks Y +0.74. CR 0.9050 tavana (0.909) yakın ama altında.
- Bit-bit ebeveyn yok: CR s15'teki tek eşitlik tesadüfi.
- Beklenti ihlali yok: Ȳ −0.35, beklenen −0.8…+0.5 aralığında; Y_v'lerin hepsi kart aralıklarında. Yalnız AG örtüşmesi beklenenin altında (bilgi).
- **Ödünleşim (I-grubu, saklanmaz):** AG Business −5.5 puan (Wilcoxon p 0.006).

### 1.3 Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla)
| kural | koşul | ölçülen | durum |
|---|---|---|---|
| (0) | n < 10 | 10/10 × 4 | ✓ |
| (0b) | `alt_hash` / `kume_hash` ≠ kmeans | denetim 40/40 eşit; `kume_boylari` 40/40 | ✓ |
| (0c) | birebir aynı küme çifti; Jaccard > 0.25 | 0/45 × 4; maks 0.111 | ✓ |
| (1) | görülmemiş eşiği | yok | ✓ |
| (2) TYPICLUST ÜSTÜN | Ȳ ≥ +0.5 ∧ toplu p < 0.05 ∧ ∀v Y_v > −1.0 | Ȳ −0.35; p 0.21; AG −1.10 | ✗ |
| (3) DENK | \|Ȳ\| < 0.5 ∧ hiçbir v'de Holm4 p < 0.05 | \|Ȳ\| 0.35 ✓; **AG Holm4-t 0.0499 < 0.05** ✗ (Holm4-Wilcoxon 0.070 ✓) | ✗ (sınırda) |
| (4) KMEANS ÜSTÜN | Ȳ ≤ −0.5 ∧ toplu p < 0.05 (typ < km) | Ȳ −0.35; p 0.21 | ✗ |
| **(5) KARMA** | kalan | — | **✓ → KARMA** |

**Karar taslağı: KARMA.** Kural (3) DENK yalnız AG'deki eşli t Holm4 = 0.0499 yüzünden, eşiğin 0.0001 altında kaçtı. Kart "eşli t + Wilcoxon, Holm4" diyor ve hangi testin bağlayıcı olduğunu ayırmıyor. Bu yüzden katı okuma uygulandı: iki testten biri p < 0.05 verirse DENK düşer. Wilcoxon-Holm okumasında karar DENK olurdu. Bunu kullanıcı seçer; eşik gevşetilmesi önerilmiyor.

**Makale cümlesi taslağı (iki okumada da doğru):** "Aynı kümelerde TypiClust temsilcisi kmeans'le ortalamada denk (Ȳ = −0.35 puan, toplu p = 0.21). AG News'te kmeans'in gerisinde (−1.10 puan, 2/10). K0'a karşı kazancı kmeans'inkinin ≈ %79'u (D̄ +1.36 ↔ Ḡ +1.72)."

### 1.4 Sınıf kırılımı (typ − kmeans, puan; Wilcoxon p)
- **TREC:** DESC −2.7 (0.77), ENTY +0.2, ABBR −3.8 (0.25; val'de yalnız 8 örnek), HUM −0.1, NUM −1.3 (0.094), LOC −1.1.
  - Şablon payı ("how many / what is …") typiclust 0.385 ↔ kmeans 0.383. Kartın öngördüğü TREC şablon riski gerçekleşmedi: küme kısıtı, tipik8'deki şablon yığılmasını (tipik8 TREC 0.709) tamamen engelliyor (typ − tipik8 +9.42, 10/10).
- **AG:** World −0.4, Sports +0.2, **Business −5.5 (0.006)**, Sci/Tech +1.4 (0.32). AG'deki −1.10'un tamamı Business'tan geliyor.
- SST-2 / CR: neg +2.3 / +2.4, poz −2.4 / −0.2. Yoğunluk tepesi seçimi negatif sınıfı biraz güçlendiriyor.

### 1.5 Yorum: "merkeze en yakın" ↔ "en yoğun" (aynı kümeler)
- Kümeler birebir aynı olduğundan fark yalnız küme içi temsilci kuralından gelir.
- **Yoğunluk tepesi merkezden uzaklaşıyor.** typiclust'ın seçtiği üyenin merkez kosinüsü kmeans'ten düşük: SST-2 0.761 ↔ 0.779, CR 0.768 ↔ 0.795, TREC 0.718 ↔ 0.736, AG **0.609 ↔ 0.660**.
- Duygu verilerinde yoğunluk tepesi daha kısa metinler seçiyor: SST-2 12.3 ↔ 14.0 kelime, CR 13.6 ↔ 17.7. TREC/AG'de uzunluk aynı.
- **Farkın kaynağı:** kNN tipikliği küme içindeki yerel yoğunluk modunu bulur. Çok modlu ve geniş kümelerde (AG, merkez kosinüsü en düşük veri) mod, küme ortalamasının temsil ettiği "ortalama haber"den sapıyor; Business sınıfında bunun bedeli −5.5.
- Tek modlu, sıkı kümelerde iki kural komşu noktaları seçiyor ve fark gürültü içinde kalıyor (SST-2 / CR / TREC).
- Bu, Hacohen ve ark. (2022)'nin "tipiklik + kümeleme" reçetesiyle çelişmiyor. Bizim kmeans'imiz zaten bu reçetenin merkez-tabanlı bir örneği; fark yalnız temsilcinin kestiricisinde.
- **Sonuç:** kmeans'in kazancı kümeleme + temsilcilikten geliyor; temsilcinin merkez mi mod mu olduğu ikincil (AG hariç).

## 2. H18 — Sınıf içi k-center greedy (`kcenter` ↔ K0, ikincil ↔ kmeans)

### 2.1 Ölçüm
| v | kcenter ort ± std (min) | **K_v = kc − K0** [%95 GA] | kc > K0 | p_t (Holm4) | p_W (Holm4) | M_v = kmeans − kc [GA] | p_t (Holm4) | p_W (Holm4) |
|---|---|---|---|---|---|---|---|---|
| SST-2 | 0.8425 ± 0.0553 (0.724) | −4.66 [−8.33, −1.57] | 2/10 (1 eşit) | 0.032 (0.064) | 0.020 (**0.039**) | +4.30 [+1.30, +7.69] | 0.036 (0.072) | 0.023 (0.047) |
| CR | 0.8459 ± 0.0870 (0.636) | −5.12 [−11.04, −0.68] | 2/10 (2 eşit) | 0.10 (0.10) | 0.078 (0.078) | +5.18 [+0.65, +11.12] | 0.10 (0.10) | 0.17 (0.17) |
| TREC | 0.6948 ± 0.0272 (0.633) | **−8.62** [−11.23, −6.27] | 0/10 | 1.2e−4 (**4.8e−4**) | 0.002 (**0.0078**) | **+11.81** [+10.24, +13.19] | 1.2e−7 (**4.8e−7**) | 0.002 (0.0078) |
| AG | 0.7481 ± 0.0494 (0.674) | **−7.36** [−10.42, −4.38] | 0/10 | 0.0015 (**0.0046**) | 0.002 (**0.0078**) | **+11.33** [+8.61, +13.99] | 2.9e−5 (**8.6e−5**) | 0.002 (0.0078) |
| **4 veri** | | **K̄ = −6.44**; z̄ −2.55 | | toplu 40 çift z-Wilcoxon **p = 1.1e−6** | | **M̄ = +8.15**; toplu p = 5.9e−7 | | |

**İkincil metrikler**
- macro-F1 her veride düşüyor: TREC 0.645 ↔ K0 0.736, AG 0.746 ↔ 0.820.
- **ECE 2–4 kat kötü:** SST-2 0.092 ↔ 0.034, CR 0.078 ↔ 0.045, TREC 0.132 ↔ 0.079, AG 0.147 ↔ 0.036.
- **Seed std 2–5 kat büyük:** CR 8.70 ↔ K0 1.71; SST-2 5.53 ↔ 1.58; AG 4.94 ↔ 3.03.
- Seçilenlerin merkez kosinüsü (ilk nokta dahil): 0.19–0.31 (kmeans 0.66–0.79).
- Maliyet: AG eğitimi kmeans'ten kısa (121 ↔ 150 s; seçilen metinler 36 ↔ 42 kelime). VRAM ≤ 2294 MB.

### 2.2 Kırmızı bayraklar
- Görülmemiş eşiği yok: maks K_v −4.66, beklenen işaretin tersine bir kazanç yok.
- **Beklentiden büyük, aynı yönde:** K̄ −6.44 beklenen alt ucun (−6.0) hemen ötesinde; TREC −8.62 alt uç olan −8'in ötesinde; M_TREC / M_AG +11.8 / +11.3 beklenen +2…+9'un üstünde.
  - Yön aynı ve mekanizma ölçülmüş durumda (uç nokta seçimi: merkez kosinüsü, marj; teşhis §2). Bu yüzden arıza alarmı değil, büyüklük notu.
  - Aşama 3 ortalama alt sınırları (K0 − 12) her veride geçildi.
- **Tek-koşum çöküşü:** CR s11 0.636 (çoğunluk tabanı düzeyi; teşhis: GERÇEK ETKİ), SST-2 s11 0.724. k-center seed-varyansının kuyruğu makalede std ile birlikte raporlanır.
- **Ödünleşim/alt grup:** k-center nadir alt tipleri kapsıyor: TREC ABBR +7.5, HUM +5.3 (K0'a karşı). Kartın "karşı argüman"ı sınıf düzeyinde kısmen doğru, ama yoğun sınıflarda bedel çok daha büyük (DESC −21.5, LOC −21.7).

### 2.3 Ön-kayıtlı karar
| kural | koşul | ölçülen | durum |
|---|---|---|---|
| (0) | n < 10 | 10/10 × 4 | ✓ |
| (0b) | `alt_hash` ≠ kmeans; ilk nokta ≠ merkeze en yakın; açgözlü yeniden hesap tutmuyor | denetim 40/40 OK | ✓ |
| (0c) | birebir aynı küme çifti | 0/45 × 4 (Jaccard 0.022–0.122) | ✓ |
| (1) | görülmemiş eşiği | yok | ✓ |
| **(2) DOĞRULANDI** | K̄ ≤ −1.0 ∧ toplu p < 0.05 (kc < K0) ∧ ≥ 2 veride Holm4 p < 0.05 (negatif) | K̄ −6.44 ✓; p 1.1e−6 ✓; Holm4-t 2 veri (TREC, AG), Holm4-Wilcoxon 3 veri (SST-2, TREC, AG) ✓ | **✓ → DOĞRULANDI** |
| (3)–(5) | — | — | uygulanmaz |

**Karar taslağı: DOĞRULANDI. Düşük bütçede saf kapsama zararlı.** İki test okumasında da sağlanıyor.

Ek koşul olan "kmeans k-center'ı geçer" iddiası da sağlanıyor (M̄ +8.15 > 0, toplu p 5.9e−7), yani makaleye yazılabilir. Veri başına Holm4 anlamlılığı TREC, AG ve SST-2 (Wilcoxon) için var; CR'de yok (p 0.10).

### 2.4 Sınıf kırılımı (kc − K0, puan; Wilcoxon p)
- **TREC:** **DESC −21.5 (0.004)**, ENTY −9.0 (0.10), ABBR +7.5 (0.28), HUM +5.3 (0.055), NUM +0.5, **LOC −21.7 (0.006)**.
  - kmeans'e karşı: DESC −26.9, LOC −21.6, ENTY −19.2.
  - Şablon payı 0.304 (kmeans 0.383): k-center kalıp sorulardan kaçıyor; bu nadir sınıflara (ABBR, HUM) yarıyor, prototipik DESC/LOC sorularına zarar veriyor.
- **AG:** World −9.0 (0.043), Sports −3.4 (0.098), Business −9.3 (0.13), Sci/Tech −7.8 (0.16). Bütün sınıflar düşüyor; kmeans'e karşı −2.0…−15.8.
- **CR:** neg −14.1 (0.002), poz +0.0. Kayıp negatif sınıfta; uç negatifler kısa ya da karışık duygulu (teşhis §2).

### 2.5 Yorum: kapsama tek başına (2×2 ablasyon bağlamı)
Val ortalamaları, s10–19. SST-2'de kmeansrast ve tipik8 koşulmadı.

| Kapsama \ temsilci | rastgele üye | merkez | yoğunluk tepesi | uç nokta (maks kapsama) |
|---|---|---|---|---|
| **yok** (sınıf geneli) | K0: CR .897 · TREC .781 · AG .822 | tipik8: .895 · **.709** · .845 | — | — |
| **k-means kümeleri** | kmeansrast: .882 · .786 · .841 | **kmeans: .898 · .813 · .861** | typiclust: **.905** · .803 · .850 | — |
| **k-center (minimaks örtme)** | — | (yalnız ilk nokta) | — | kcenter: .846 · **.695** · **.748** |

Kmeans ve tipik8 değerleri val düzeyinde, H04/H10 ile aynı koşumlar. Bu tablodan çıkanlar:

- **Temsilci ekseni (kümeler sabit):** rastgele üye < yoğunluk tepesi ≤ merkez (TREC .786 / .803 / .813; AG .841 / .850 / .861). CR'de yoğunluk tepesi en iyi, ama merkezle farkı anlamsız. typiclust − kmeansrast: CR +2.31 (p 0.025), TREC +1.74 (p 0.055), AG +0.96 (p 0.27). Temsilci ekseninde kazancın çoğunu "herhangi bir tipik temsilci" sağlıyor.
- **Kapsama ekseninin iki ucu da zararlı:**
  - Kapsamasız tipiklik (tipik8) TREC'te şablona yığılıyor: −10.4 puan kmeans'e karşı.
  - Tipikliksiz maks kapsama (kcenter) her veride K0'ın da altında. kmeansrast'a karşı CR −3.61 (p 0.20), TREC −9.10 (p 2e−5), AG −9.27 (p 1.5e−4).
  - kmeansrast (kapsama var, merkezlik yok) K0 düzeyinde: CR −1.51, TREC +0.49, AG +1.91. Kapsama tek başına yararlı değil; k-center gibi tipik bölgeden aktif kaçınca açıkça zararlı.
- **Sonuç:** Düşük bütçede kazanç "ılımlı kapsama (sınıf içi k-means bölümleri) + her bölümde tipik temsilci" bileşiminden geliyor. Bu, H04/H10 2×2'sinin dış uçlarla tamamlanmış hâli.
- **Literatür:** Hacohen ve ark. (2022) Coreset'i düşük bütçede "rastgeleyle denk ya da kötü" buluyor; Yehuda ve ark. (2022) ProbCover "uzak, çoğu zaman anormal noktalar" diyor. Bizim SetFit/metin ölçümümüz bu yönle uyumlu, ama büyüklüğü belirgin biçimde "kötü" tarafında (K̄ −6.4 puan). Metin/SetFit ölçeğinde karşılaştırılabilir bir literatür değeri yok (kart H18 Kaynak).

## 3. Ablasyon ve leaderboard
- **`sonuclar/ablasyon.csv`:** 10 satır eklendi (`scripts/ablasyon_val.py` ABL listesine iki "dış baseline (değiştirme)" bileşeni).
  - Δ = kmeans − kol: typiclust SST-2 +0.08 / CR −0.74 / TREC +0.97 / AG +1.10 (Holm-t 0.0499), toplu Δ̄ +0.35 (havuz Wilcoxon 0.25).
  - kcenter +4.30 / +5.18 / +11.81 / +11.33, toplu Δ̄ +8.15 (havuz Wilcoxon 6.3e−7).
  - Önceki 30 satır bit-bit değişmedi (diff: yalnız eklemeler).
  - `ablasyon.md` metni güncellenmedi; tablo yazımı K6/makale aşamasında bu satırlardan yapılır.
- **Leaderboard:** SK `leaderboard.py` (veri başına, `--baseline baseline_<v>`) ve `scripts/leaderboard_val_final.py` yeniden koşuldu → `sonuclar/leaderboard.csv` (1070 koşum), `leaderboard-val-final-<v>.md`, `leaderboard.md`.
  - typiclust sıraları: SST-2 6., CR 3., TREC 8., AG 8. kcenter her veride N = 8 MPNet kolları arasında **en sonda**: SST-2 10/13 ve CR 20/23'ün altında yalnız MiniLM kolları var; TREC 20/21'in altında rastgele_n4; AG'de 22/22.
  - leaderboard.csv'de test sütunu yok (metrics.json yalnız val).

## 4. Bütçe
- **Tur 6 gerçekleşen: 2.36 GPU-sa.** `.done sure_sn` toplamı: kuyruk tur6 86 koşum 2.337 + kuyruksuz 2 duman 0.021. `metrics.toplam_sure_sn` ile 2.33. Plan 2.5 beklenen / 2.8 üst (×0.94).
- **Kullanılan ≈ 26.87 + 2.36 = 29.23 / 30.5 GPU-sa. Kalan ≈ 1.27.**
- Yeni koşum önerilmiyor. İki kartın kararı n = 10 ile kesin. Ek seed yok (M9).

## 5. Sonraki adım / makale
1. **Kullanıcı kararları:**
   - H17 KARMA (katı okuma) mı, DENK (Wilcoxon okuması) mı? İki okumada da makale cümlesi aynı: "denk, AG'de kmeans önde".
   - H18 DOĞRULANDI.
2. **Makale (Bulgular, dış baseline tablosu, yalnız val):** 4 veri × {K0, kmeans, typiclust, kcenter} ort ± std, Y/K/M Holm4, ECE. kcenter'ın seed varyansı ve CR s11 çöküşü (çoğunluk tabanı) dipnotla verilir. "Test bir kez açıldı; dış baseline'lar yalnız val'de" beyanı eklenir.
3. **Hakem M7 yanıtı:** "TypiClust uyarlaması kmeans'i geçmiyor (Ȳ −0.35); k-center düşük bütçede rastgeleden de kötü (K̄ −6.44, p 1e−6). Kazanç kümeleme + tipik temsilci bileşiminden."
4. **Sınırlılık:** İki baseline da sınıf içi (etiket bilinen) uyarlamadır. Havuz düzeyinde, sınıf-agnostik TypiClust/Coreset/ProbCover koşulmadı (kart ablasyon planı yalnız (2)/(4) çıkarsa açıyordu; çıkmadı).
