# Tur 2 Tahlili — 1.7 · Hangi 8 Örnek? (K4c, deney-tahlilci mod 2)

*2026-10-04 · girdi: H03b/H04/H05 kartları (+ ebeveyn H01/H03), `tur2-plan.md`, `tahlil-tur1.md`,
kapı raporları `beklenti-tur2a-asama3.md` (GEÇTİ), `beklenti-tur2b-asama2.md` + `-teshis.md` (yanlış alarm), `beklenti-tur2b-v2-asama3.md` (GEÇTİ),
`runs/*/{metrics.json,secim.json,.done,preds_val.csv}`, `data/<v>/{pool,val}.parquet`.*
**Test kilidi korundu:** `test.parquet`, `preds_test_kilitli.csv` ve `test_kilitli.json` okunmadı. 358 koşum dizininin hiçbirinin `metrics.json`'unda `test_*` anahtarı yok.
**GPU kullanılmadı.** Analiz CPU'da yapıldı ve gömme hesabı içermiyor.

**Tekrar üretim:** `env/.venv/Scripts/python.exe scripts/tahlil_tur2.py` → `sonuclar/analiz_cache/tahlil_tur2_cikti.txt` (+ `tahlil_tur2.json`).
Bu dosyadaki her sayı bu çıktıdan alındı. Puan = doğruluk × 100. Yalnız rc=0 olan ve `metrics.json`'u bulunan koşumlar sayıldı. Ön-uçuş ve duman koşumları (`onucus_*`, `duman_*`) varyant adı tam eşleşmesiyle dışlandı.
`kmeans_<v>` adı tur 1 ile ortak olduğu için seed aralığına göre süzüldü: s0–9 tur1-v2/v3'ten, s10–19 yalnız `tur2a`'dan geliyor.
Her kol × veri için tam 10 geçerli seed var ve seed başına tek koşum bulunuyor.
**§5 (H06) eki:** `env/.venv/Scripts/python.exe scripts/tahlil_tur2_h06.py` → `sonuclar/analiz_cache/tahlil_tur2_h06_cikti.txt` (+ `.json`). Ek girdiler: `beklenti-tur2c-asama2.md` + `-teshis.md` (TREC alt-sınır İHLAL'i; şef teşhisi: kod hatası değil, ölçülen etkinin kendisi), `beklenti-tur2c-v2-asama3.md` (GEÇTİ). Bu çalıştırmada 409 koşum dizini vardı; `test_*` anahtarı yine 0.
**M1:** Kartların mtime'ı 12:20–12:23. İlk tur 2 koşumu (duman) 12:35'te başladı, `tur2a.beklenti.json` 12:49:58'de yazıldı ve ilk tam koşum 12:50'de başladı. Sıra doğru.
`tur2b-v2.beklenti.json` 14:27:29'da yazıldı (tur2b'nin aynen kopyası), ilk v2 koşumu 14:27:40'ta başladı.

---

## 1. Ölçüm tablosu (val_accuracy, n=10)

| Kol | SST-2 | CR | TREC-6 | AG News |
|---|---|---|---|---|
| R20 (baseline s0–9 ∪ K0 s10–19, n=20; dondurulmuş) | 0.8858 ± 0.0159 | 0.8901 ± 0.0312 | 0.7838 ± 0.0322 | 0.8290 ± 0.0246 |
| K0 `rastgele_taze` s10–19 | 0.8891 ± 0.0158 | 0.8970 ± 0.0182 | 0.7810 ± 0.0426 | 0.8217 ± 0.0303 |
| **H03b** `kmeans` s10–19 | 0.8856 ± 0.0115 (min 0.870) | 0.8976 ± 0.0160 (0.870) | **0.8129** ± 0.0177 (0.787) | **0.8614** ± 0.0112 (0.843) |
| `kmeans` s0–9 (tur 1, karşılaştırma için) | 0.8876 ± 0.0145 | 0.9095 ± 0.0097 | 0.8112 ± 0.0161 | 0.8580 ± 0.0117 |
| **H04** `kmeansrast` s10–19 | — | 0.8820 ± 0.0188 (0.852) | 0.7858 ± 0.0296 (0.746) | 0.8408 ± 0.0180 (0.804) |
| temiz10 s0–9 (H01, tur 1) | — | 0.8932 ± 0.0182 (0.858) | — | 0.8455 ± 0.0131 (0.817) |
| **H05** `temizrast10` s0–9 | — | 0.8846 ± 0.0387 (**0.784**, s8) | — | 0.8298 ± 0.0176 (0.797) |
| baseline s0–9 | 0.8825 ± 0.0161 | 0.8831 ± 0.0401 (0.778) | 0.7866 ± 0.0189 | 0.8362 ± 0.0157 |

**kmeans tutarlılığı (s0–9 ↔ s10–19, Welch):** SST-2 p=0.73, TREC p=0.83, AG p=0.52. Tek fark CR'de: 0.9095 → 0.8976 (−1.19 puan, p=0.064).
TREC ve AG'deki etki seviye olarak birebir tekrarlandı. CR'deki fark, tur 1'de öngörülen ortalamaya dönüş.

---

## 2. H03b — kmeans taze-seed doğrulaması (H03 İNCELE kapanışı)

### Ölçüm (s10–19, K0 ile eğitim-seed eşli)

| Veri | D̄_v (vs K0) [boot %95 GA] | eşli t p (Holm4) | Wilcoxon p (Holm4) | K/E/K | Δ^R_v | std/R20 | std/K0 [GA] | p_std / p_min (R20 alt-küme) | min − R20 min |
|---|---|---|---|---|---|---|---|---|---|
| SST-2 | **−0.36** [−1.40, +0.73] | 0.551 (1) | 0.510 (1) | 3/0/7 | −0.02 | 0.73 | 0.73 [0.38, 2.75] | 0.110 / 0.043 | +1.95 |
| CR | **+0.06** [−0.95, +1.07] | 0.916 (1) | 1.000 (1) | 5/1/4 | +0.75 | 0.51 | 0.88 [0.45, 2.00] | 0.177 / 0.105 | +9.17 |
| TREC | **+3.19** [+0.54, +5.82] | 0.051 (0.152) | 0.061 (0.182) | 8/0/2 | +2.91 | 0.55 | 0.42 [0.23, 0.83] | **0.014 / <0.001** | +8.02 |
| AG | **+3.97** [+2.30, +6.04] | **0.0041 (0.016)** | **0.0020 (0.008)** | 10/0/0 | +3.24 | 0.46 | 0.37 [0.22, 0.72] | **0.003 / <0.001** | +8.80 |
| **4 veri** | **Δ̄_taze = +1.72** | toplu 40-çift z-Wilcoxon **p = 0.0225** | | 26/40 | **Δ̄^R = +1.72** | | | B yolu: TREC, AG | |

**Şef ön hesabıyla karşılaştırma:**
- Δ̄_taze, Δ̄^R ve veri başına değerlerin dördü birebir doğrulandı.
- Toplu p'de şef 0.027 buldu, ben **0.0225** buldum. Kartın tanımında z ölçeği belirtilmemiş. Tur 1'de olduğu gibi ebeveyn std'si (K0) ile ölçekledim.
- Diğer makul ölçeklerle sonuç: fark std'si 0.021, birleşik std 0.013, R20 std'si 0.012, ölçeksiz 0.0085. Sıfır işlemi (wilcox/pratt/zsplit) sonucu değiştirmiyor.
- 0.027'yi tam olarak üretemedim, ama bütün varyantlar < 0.05 olduğu için karar değişmiyor.

**Seed bağlılığı (0b):**
- s10–19 içinde ortalama ikili Jaccard: SST-2 0.041, CR 0.074, TREC 0.072, AG 0.023 (en büyük 0.143).
- s0–9 × s10–19 çapraz ortalama: 0.025–0.087. Hepsi ≤ 0.25, yani yarı-deterministik değil; std/kuyruk kıyası geçerli.

**Sızıntı:**
- Seçilen ∩ val = 0 (normalize ve alfanümerik eşleşme, 4 veri).
- Seçilen etiketler 40/40 koşumda `pool.parquet` ile aynı.
- Kod yolu tur 1'deki ile aynı (`varyantlar/kmeans/secim.py`, değişiklik yok).

### Ön-kayıtlı kural (birebir)

| Adım | Koşul | Bulgu | Sonuç |
|---|---|---|---|
| (0) | n<10 → YETERSİZ | n=10 × 4 | ✓ |
| (0b) | Jaccard > 0.25 | ≤ 0.074 | ✓ (std/kuyruk geçerli) |
| (1) tavan | CR ≥ 0.909 / AG ≥ 0.880 / SST-2–TREC Δ^R > +4.0 / std/R20 < 0.30 | CR 0.8976 · AG 0.8614 · SST-2 −0.02 · TREC +2.91 · en küçük oran 0.46 | **tetiklenmedi**. CR, kullanıcı reddetseydi geçerli olacak eski 0.904'ün de altında; tavan kararı bu kartta belirleyici değil |
| (2) A | Δ̄_taze ≥ +0.5 ∧ Δ̄^R ≥ +0.5 ∧ ∀v D̄_v > −1.0 ∧ toplu p < 0.05 | +1.72 ∧ +1.72 ∧ en kötü SST-2 −0.36 ∧ 0.0225 | **SAĞLANDI** |
| (2') B | Δ̄_taze ≥ 0 ∧ ∀v D̄_v > −1.0 ∧ CR/TREC/AG'den ≥2'sinde p_std ≤ 0.10 ∧ p_min ≤ 0.10 ∧ (0b) | TREC (0.014/<0.001), AG (0.003/<0.001); CR (0.177/0.105) sağlamıyor | **SAĞLANDI** |
| (3) ÖLDÜR | Δ̄_taze < +0.25 ∨ Δ̄^R < +0.25 | — | tetiklenmedi |

**Karar: TUT (A ve B yolu birlikte).** Bu kararla H03'ün İNCELE'si kapanıyor: kmeans artık TUT ve ebeveyn/birleşim bileşeni olabilir.

**Kırmızı bayrak taraması:**
- Görülmemiş-iyi tetiği yok.
- Bit-bit aynılık yok: seed'ler farklı ve kapı OK.
- n yeterli.
- Beklentinin tersi yok: Δ̄_taze +1.72, beklenti +0.6…+2.0 içinde.
- **Bayrak sayısı 0.**

Beklentiden sapmalar (bayrak değil, raporlanır):
- TREC +3.19, beklenti üst ucunu (+3.0) çok az aşıyor. AG +3.97 de üst ucu (+3.5) aşıyor. Kart bunu öngörmüştü: K0'ın AG çekilişi düşük ve şişirme etkisi ≈ +0.7. R20'ye karşı AG değeri +3.24.
- **CR +0.06**, beklenti alt ucunun (+0.3) altında. Yani **CR'de kmeans'in rastgeleye üstünlüğü taze seed'de tekrarlanmadı.** Tur 1'deki +2.63, büyük ölçüde baseline s8 uç kümesinin (0.778) ortalamaya dönüşüydü (tahlil-tur1 §3b'nin öngördüğü gibi).
- CR'de kalan tek kazanım kuyruk: min 0.870 (R20 min 0.778). Ancak p_min=0.105 ile kuyruk testi de sınırda.

**Ödünleşimler (M7):**

| Ölçü | s10–19 (kmeans − K0) | Tur 1 (s0–9, kmeans − baseline) | Yorum |
|---|---|---|---|
| TREC HUM | −3.1 (p=0.15) | −3.6 | Aynı yön tekrarlandı; bedel gerçek |
| TREC DESC | +5.4 (p=0.23) | +8.5 | Kazanç tekrarlandı ama küçük ve anlamsız |
| TREC ENTY | **+10.2 (p=0.019)** | +3.9 (vs baseline) | Taze seed'de kazancın asıl kaynağı ENTY |
| TREC macro-F1 | +2.78 (p=0.078) | +2.31 | |
| AG Sci/Tech | **+8.1 (p=0.043)**, std 0.103 → 0.051 | +8.8 (p=0.0085) | **Tekrarlandı** |
| AG Business | +5.6 (p=0.18) | +1.1 | |
| AG macro-F1 | **+4.13 (p=0.0039)** | | |
| SST-2 pos | −1.6 (neg +1.0) | pos −1.9 / neg +3.1 | Sınıf dengesi neg lehine kayıyor; tekrarlandı |
| CR neg | +1.2 (p=0.51) | — | CR'deki pos/neg dengelenmesi taze seed'de belirgin değil |
| AG eğitim süresi | 120 → 150 s (+%25) | +%29 | Tekrarlandı; nedeni merkeze yakın AG örneklerinin daha uzun olması (H04'te merkezlik kaldırılınca 119 s) |
| VRAM | max 2146 MB | 2157 MB | Sorun yok |

### Makale ana tablosu (rapor; karar değil): kmeans s0–19 (n=20) ↔ R20 (n=20), seed-eşli 80 çift

| Veri | kmeans (n=20) | R20 (n=20) | Δ [boot %95 GA] | eşli t p (Holm4) | Wilcoxon p | kazanç | std oranı (BF p) |
|---|---|---|---|---|---|---|---|
| SST-2 | 0.8866 ± 0.0128 (min 0.860) | 0.8858 ± 0.0159 (0.851) | +0.08 [−0.69, +0.89] | 0.848 (0.848) | 0.936 | 8/20 | 0.80 (0.91) |
| CR | 0.9036 ± 0.0143 (0.870) | 0.8901 ± 0.0312 (0.778) | +1.35 [+0.16, +2.93] | 0.080 (0.160) | 0.044 | 14/20 | 0.46 (0.24) |
| TREC | 0.8120 ± 0.0165 (0.787) | 0.7838 ± 0.0322 (0.707) | **+2.83** [+1.35, +4.31] | **0.0018 (0.0055)** | 0.0028 | 17/20 | 0.51 (**0.039**) |
| AG | 0.8597 ± 0.0113 (0.837) | 0.8290 ± 0.0246 (0.755) | **+3.08** [+2.03, +4.35] | **0.0001 (0.0003)** | 0.0002 | 18/20 | 0.46 (0.052) |
| **Δ̄** | | | **+1.83** | 80-çift z-Wilcoxon **p = 4.1e−6** | | 57/80 | |

- **"Anlamlı" ifadesi (D2) yalnız TREC ve AG için kullanılabilir.** Holm4 sonrası p < 0.01 ve pratik marj ≥ 2.8 puan.
- CR'de güven aralığı sıfırı dışlıyor (+0.16 alt sınır), ama eşli t Holm4'te 0.16. CR kazancı büyük ölçüde baseline s8'den geliyor; "anlamlı" denemez.
- SST-2'de ayrım yok. Doygun bölge ve SetFit hiperparametrelerinin SST-2'ye ayarlı olması (çıpa §6.11) bunu açıklıyor.
- **Uyarı:** Bu tablodaki s0–9 yarısı, kmeans'in seçildiği turun verisidir (kazananın laneti). Yansız tahmin s10–19 yarısıdır, yani §2'deki D̄_v değerleri. Makale ikisini ayrı satırlarda verir.

---

## 3. H04 — `kmeansrast` ablasyonu: kazanç merkezlikten mi, kapsamadan mı?

### Ölçüm (s10–19, kmeans s10–19 ile eşli; çiftler yalnız küme-içi üyede farklı)

| Veri | A_v (kmeansrast − kmeans) [GA] | eşli t p (Holm3) | Wilcoxon p (Holm3) | kmeans kazanır | R_v (vs K0) | G_v (kmeans vs K0) | π_v = R/G | std oranı [GA] (BF p) | min farkı | merkez_cos (rast / kmeans) |
|---|---|---|---|---|---|---|---|---|---|---|
| CR | −1.57 [−3.25, 0.00] | 0.105 (0.105) | 0.137 (0.137) | 7/10 | −1.51 | +0.06 | (tanımsız; G≈0) | 1.17 [0.66, 2.50] (0.71) | −1.78 | 0.600 / 0.795 |
| TREC | **−2.71** [−4.59, −0.86] | 0.026 (0.052) | 0.027 (0.055) | 7/10 | +0.49 | +3.19 | 0.15 | 1.67 [0.61, 3.20] (0.39) | −4.10 | 0.591 / 0.736 |
| AG | **−2.06** [−3.32, −0.83] | **0.013 (0.040)** | **0.0098 (0.029)** | 8/10 | +1.91 | +3.97 | 0.48 | 1.60 [0.79, 2.98] (0.38) | −3.90 | 0.458 / 0.660 |
| **3 veri** | **Ā = −2.11** | toplu 30-çift z-Wilcoxon **p = 0.0005** | | 22/30 | ΣR/3 = +0.30 | ΣG/3 = +2.41 | **π̄ = +0.12** [boot −0.60, +0.50] | | | |

**Ön-kayıtlı kural (birebir):**
- (0) n=10 × 3 ✓.
- (0b) Tek-değişken denetimi: `kume_boylari` 30/30 seed'de ebeveynle birebir aynı, boş küme 0, seçilen üyeler kendi kümesinde ✓. Merkez kosinüsü beklendiği gibi düşük (0.46–0.60 / 0.66–0.80).
- (1) Tavan tetiklenmedi:
  - en büyük A_v = −1.57, eşik > +2.0;
  - CR 0.882 < 0.909, AG 0.841 < 0.880;
  - TREC − R20 = +0.20, eşik > +4;
  - std/R20 ≥ 0.60.
- **(2) TUT ("merkezlik gerekli"): Ā = −2.11 ≤ −0.75 ✓ VE toplu p = 0.0005 < 0.05 ✓ → TUT.**
- (3) ÖLDÜR koşulu (Ā ≥ −0.25) sağlanmadı. ΣG/3 = +2.41 ≥ +0.5 olduğu için π̄ yorumlanabilir.
- Beklentiyle uyum: Ā beklenti aralığında (−2.5 … −0.5), π̄ = +0.12 aralıkta (−0.5 … +0.6), std oranları aralıkta (1.1–1.8). **Bayrak 0.**

**Yorum: kazanç merkezlikten mi, kapsamadan mı?**
- **Büyük çoğunluğu merkezlikten (tipiklik) geliyor.** Kümeleme ve tabakalama aynen korunup küme içi üye rastgele seçilince kmeans'in K0'a karşı kazancının yalnız ≈%12'si kalıyor (π̄ +0.12, GA [−0.60, +0.50]).
- Veri bazında tablo farklı:
  - **TREC'te kapsamanın payı ≈ 0** (π 0.15; kmeansrast R20'nin yalnız +0.20 puan üstünde).
  - **AG'de yaklaşık yarısı kapsamadan** (π 0.48; R +1.91). Cochran'ın tabakalama argümanı AG'de kısmen geçerli: 4 sınıf, geniş konu alt modları.
  - CR'de kmeans'in kendi kazancı ≈ 0. kmeansrast K0'ın −1.5 puan altında; bu yönüyle Chang 2021'deki IC-Random < Random sırasıyla uyumlu.
- **Varyans:** Merkezlik kaldırılınca std 1.2–1.7 kat artıyor ve min değer 1.8–4.1 puan düşüyor. Yani tipiklik hem ortalamayı hem kuyruğu taşıyor. Std GA'ları 1'i içerdiği için (BF p ≥ 0.38) varyans iddiası yalnız yön düzeyinde kurulabilir.
- **Sınıf düzeyi (mekanizmanın ara katmanı):**
  - TREC DESC kmeansrast'ta **−11.7 puan** (p=0.043) düşüyor (0.696 → 0.578; K0 0.642'nin de altında).
  - AG Sci/Tech −5.4 (p=0.047), AG Business −3.7 (p=0.016).
  - Bu sınıflar hata analizinin işaret ettiği zayıf sınıflardı (Z2/Z3). Kazancı orada taşıyan şey tipik örnek seçmek.
- **Ödünleşimin kaynağı:**
  - TREC HUM'da kmeansrast kmeans'ten +2.1 iyi (p=0.099). Yani kmeans'in HUM bedeli de merkezlikten geliyor: tipik HUM sorusu dar bir alt tipi temsil ediyor.
  - AG eğitim süresi kmeansrast'ta 119 s (K0 120, kmeans 150). **+%25 süre bedeli tamamen merkezlikten geliyor** (tipik AG örnekleri daha uzun).

---

## 4. H05 — `temizrast10` ablasyonu: H01'in koşullu TUT'unun akıbeti

### Ölçüm (s0–9, temiz10 ve baseline ile eşli)

| Veri | temizrast10 min (seed) | m_v = min(temiz10) − min(temizrast10) | B_v = temiz10 − temizrast10 | eşli t p (Holm2) | Wilcoxon p (Holm2) | K/E/K | temizrast10 − baseline | φ_v | std oranı vs temiz10 [GA] / vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| CR | **0.784 (s8)** | **+7.40** | +0.86 | 0.491 (0.491) | 0.836 (0.836) | 4/2/4 | +0.15 (p=0.76) | 0.15 | **2.13** [0.49, 4.44] / 0.96 |
| AG | 0.797 (s3) | +2.00 | **+1.57** | 0.027 (0.054) | 0.061 (0.121) | 7/0/3 | −0.64 (p=0.36) | −0.69 | 1.34 [0.66, 3.31] / 1.12 |
| **2 veri** | | **m_CR = +7.40** | **B̄ = +1.21** | 20-çift z-Wilcoxon p = 0.085 | | 11/2/7 | ≈ 0 | | |

**Ön-kayıtlı kural (birebir):**
- (0) n=10 × 2 ✓.
- **(0b) Determinizm/plasebo:** İşaretli=0 olan seed'lerde (CR s2 ve s3; AG'de böyle seed yok, işaretli sayısı 2–8) temizrast10, baseline ve temiz10 ile **birebir aynı**: Δval = 0, Δmacro-F1 = 0, 338 tahminde 0 fark ✓.
- Tanı denetimi:
  - `n_degisen` 20/20 seed'de temiz10 ile eşit.
  - `degisen_konumlar ∩ isaretli_konumlar = ∅` ✓.
  - Seçilen ∩ val = 0 ✓.
- (1) Tavan tetiklenmedi:
  - B_v > −3, en küçük +0.86;
  - CR 0.8846 < 0.909, AG 0.8298 < 0.880;
  - std/baseline 0.96 ve 1.12, eşik < 0.30.
- **(2) TUT ("kazanç işaretli örneklere özgü"): m_CR = +7.40 ≥ +2.0 ✓ VE B̄ = +1.21 ≥ +0.3 ✓ → TUT.**

**Kanıtın gücü (açıkça):**
- Kartın kuralı p istemiyor ve karar kurala göre verildi.
- Ortalama farkları istatistik olarak zayıf: CR p=0.49; AG t p=0.027, Holm2 sonrası 0.054; toplu p=0.085.
- **En güçlü kanıt kuyruk:**
  - CR s8'de temizrast10 **0.784** (baseline 0.778, temiz10 0.885).
  - s8 imzası sürüyor: pozitif sınıf doğruluğu 0.749 (baseline 0.707, temiz10 0.842).
  - CR std'si baseline düzeyine dönüyor (0.0387 ≈ 0.0401; temiz10'un 2.13 katı, beklenti 1.7–2.2 içinde).
- temizrast10'un baseline'a karşı farkı ≈ 0 (CR +0.15, AG −0.64), beklenti −0.5 … +0.8 ile uyumlu. Yani rastgele konum değiştirme (pertürbasyon) kazanç getirmiyor.
- Kart bir yanlılığı açıkça beyan ediyor: temiz10 s0–9 değerleri görülmüştü, bu yüzden B boş hipotez altında da pozitif yanlı. Bu yanlılık B ortalamasını etkiler. m_CR'yi (s8'in kurtulması) açıklamaz, çünkü s8'deki tek değişiklik 3 işaretli örnekte.
- B_AG +1.57, beklentinin (−0.5 … +1.0) üstünde. Bu bayrak değil: yön ön-kayıtlı ve tavan −3'ün ayna eşiğinden uzak. Bir kısmı yukarıdaki yanlılık ve AG'de temizrast10'un Sci/Tech'te düşmesi (0.667; baseline 0.696).

**Düzeltme notu (tahlil-tur1 ve H05 kartına):**
- Tahlil-tur1 "CR s8: 0.778 → 0.858" yazmıştı. Doğrusu **temiz10 s8 = 0.8846**. 0.858, temiz10'un CR minimumu ve s7'ye ait; "m_v +8.0" bir min−min farkıydı.
- H05 kartındaki "temiz10 s8 0.858" öncülü de aynı hatayı taşıyor.
- Kural min kullandığı için karar etkilenmiyor. s8 kurtarması aslında daha büyük: +10.7 puan.

**H01'in akıbeti:** Tahlil-tur1 §5'te H01'in TUT'u iki koşula bağlanmıştı: (a) `temizrast10` ablasyonu ve (b) K5 öncesi taze-seed doğrulaması.
- **(a) sağlandı.** H05 TUT, yani kuyruk düzelmesi işaretli örneklere özgü ve pertürbasyonla açıklanmıyor. H01 TUT kalıyor ve birleşim kartında bileşen olabiliyor.
- **(b) hâlâ açık:** temiz10 s10–19 ↔ K0 s10–19 (≈ 52 GPU-dk CR+AG; 4 veri ≈ 70 dk). H01'in ortalama kazancı küçük (Δ̄ +0.66, veri başına anlamsız). H03'te CR kazancının taze seed'de kaybolduğu görüldü; bu yüzden (b) K5 öncesi zorunlu.

---

## 5. H06 — `vekil8min` anti-vekil (H02 nedensellik testi)

*Koşumlar: `vekil8min_<v>` s0–9, kuyruk `tur2c-v2` (40/40 rc=0; `runs/20261004-16[2-5]*` ve `-17[0-3]*`). Ebeveyn: `vekil8_<v>` s0–9 (`tur1-v2`). R20 dondurulmuş.
Dışlananlar: `onucus_vekil8min_*` (8), `duman_vekil8min_*` (5). M1: H06.md mtime 12:24:35; ilk `vekil8min*` dizini 12:37:06 (kuyruksuz duman) → sıra doğru.
Ön-uçuş İHLAL'i (TREC 0.7034 < 0.709) tam koşumda yeniden ölçüldü: TREC ort 0.7323, aşama-3 kapısı GEÇTİ. s0–s1 değerleri ön-uçuşla birebir aynı (determinizm).*

### Uygulama denetimi (0b)
- `tani.skorlar` ve `aday_seedleri` 40/40 seed'de vekil8 ile **birebir aynı**.
- `secilen_k` = argmin, 40/40 doğru; min skorda eşitlik yok. `secilen_k` ≠ vekil8 `secilen_k`, 40/40.
- vekil8min ∩ vekil8 kesişimi SST-2, CR ve AG'de 0. TREC'te 0–2 örnek: bağımsız aday kümelerin doğal çakışması.
- Seçilen etiketler 40/40 `pool.parquet` ile aynı. Seçilen ∩ val: tam eşleşme 0.
  - Alfanümerik eşleşmede TREC s0'da 1 yakın kopya var: "per-capita income of Colombia", val'deki sürümünde fazladan virgül var.
  - Bu, TREC'in kendi tekrarıdır ve seçimden bağımsızdır. Etkisi en fazla 1/536. Üstelik bu seed vekil8min'in en kötü TREC değeri (0.683), yani yakın kopya sonucu iyileştirmiyor.
- Sınıf çöküşü yok. Baskın sınıfa giden tahmin payı en fazla: TREC 0.27, AG 0.34, SST-2 0.66, CR 0.73 (CR'de pozitif sınıf baskın; R20 ile aynı düzey).

### Ölçüm (val_accuracy, n=10)

| Veri | vekil8min (min) | vekil8 | **D_v = vekil8 − vekil8min** [boot %95 GA] | eşli t p (Holm4) | Wilcoxon p (Holm4) | K/E/K | **Q_v = vekil8min − R20** | Welch p (Holm4) [tek yönlü] | P_v = vekil8 − R20 | std/R20 |
|---|---|---|---|---|---|---|---|---|---|---|
| SST-2 | 0.8599 ± 0.0332 (0.798) | 0.8875 | **+2.76** [+0.63, +5.08] | 0.045 (0.045) | 0.037 (0.037) | 7/0/3 | **−2.59** | 0.039 (0.079) [0.020] | +0.17 | 2.09 |
| CR | 0.8701 ± 0.0235 (0.831) | 0.9065 | **+3.64** [+2.04, +5.27] | 0.0024 (0.0073) | 0.0059 (0.016) | 9/0/1 | **−2.00** | 0.062 (0.079) [0.031] | +1.64 | 0.75 |
| TREC | 0.7323 ± 0.0312 (0.683) | 0.7925 | **+6.03** [+3.86, +8.10] | 0.0005 (0.0020) | 0.0039 (0.016) | 9/0/1 | **−5.15** | 0.0005 (0.0019) [0.0002] | +0.87 | 0.97 |
| AG | 0.7885 ± 0.0408 (0.704) | 0.8445 | **+5.60** [+2.93, +8.49] | 0.0049 (0.0097) | 0.0039 (0.016) | 9/0/1 | **−4.05** | 0.013 (0.040) [0.007] | +1.55 | 1.66 |
| **4 veri** | | | **D̄ = +4.51** | toplu 40-çift z-Wilcoxon **p = 4.8e−7** | | 34/40 | **Q̄ = −3.45** (SE ≈ 0.60) | veri içi permütasyon p < 5e−5 | P̄ = +1.06 | |

- Toplu p, z ölçeğinden bağımsız: vekil8 std 4.8e−7 · R20 std 6.4e−7 · fark std 3.6e−7 · ölçeksiz 4.2e−7.
- Ayrıştırma tutarlı: D̄ = P̄ − Q̄ = 1.06 + 3.45.
- vekil8min, baseline'ın da altında: SST-2 −2.26 (p=0.094), CR −1.30 (p=0.40), TREC −5.43 (p<0.001), AG −4.77 (p=0.003).

### Ön-kayıtlı kural (birebir)

| Adım | Koşul | Bulgu | Sonuç |
|---|---|---|---|
| (0) | n<10 → YETERSİZ | n=10 × 4 | ✓ |
| (0b) | `tani.skorlar` vekil8'den farklı → İNCELE | 40/40 aynı, argmin 40/40 | ✓ |
| (1) tavan | herhangi bir D_v < −3.0 / CR ≥ 0.909 / AG ≥ 0.880 / SST-2–TREC Q_v > +3.0 / std/R20 < 0.30 | en küçük D_v +2.76 · CR 0.870 · AG 0.789 · Q_SST-2 −2.59, Q_TREC −5.15 · en küçük oran 0.75 | **tetiklenmedi** |
| **(2) H02 HAYATTA KALIR** | D̄ ≥ +1.0 **VE** Q̄ ≤ −0.5 | **+4.51 ≥ +1.0 ✓ VE −3.45 ≤ −0.5 ✓** | **SAĞLANDI** |
| (3) H02 ÖLDÜR | aksi hâlde | — | tetiklenmedi |

**Karar: H02 HAYATTA (nedensellik destekli).** Kart gereği H02 **İNCELE'de kalır**. Kapanışı için vekil8 taze-seed s10–19 ↔ K0 koşulmalı (aşağıda ve H02 "Tur 2 eki").
- Kartın p şartı yok. Testler, kararın şans payı taşımadığını gösteriyor:
  - D_v dört veride Holm4 < 0.05;
  - Q_v Holm4 sonrası TREC (0.002) ve AG (0.040) için anlamlı, SST-2 ve CR için 0.079 (tek yönlü ham p 0.020 ve 0.031);
  - Q̄ için permütasyon p < 5e−5.

### Kırmızı bayrak taraması ve beklenti sapması
- Görülmemiş-iyi tetiği yok, bit-bit aynılık yok, n yeterli. **Bayrak 0.**
- **Beklenti sapması (bayrak değil, açıkça yazılır).** Q̄ = −3.45, beklenen aralığın (−0.65 … 0) çok dışında. D̄ = +4.51 de beklenen aralığın (+0.5 … +2.0) üstünde. Kart P(H02 hayatta) ≈ 0.25 öngörmüştü. Yön ön-kayıtlı yönle aynı ve sapmanın mekanizması ölçüldü:
  1. **Kartın ρ girdisi yanlıştı.** Beklenti, tur 1'deki "seçilmiş kümeler içinde ρ ≈ 0" değerine dayanıyordu. Bu bir **aralık kısıtlaması** (range restriction) yanılgısıydı: vekil8'in seçtiği 10 kümenin hepsi 8 adayın tepesinden geliyor, bu yüzden skor ekseni daralmış.
     - Tam aralıkta (seed başına maks ve min aday, veri başına 20 küme) skor ↔ val Spearman: SST-2 +0.40 (p=0.085), CR **+0.68** (p=0.001), TREC **+0.74** (p=0.0002), AG **+0.76** (p=0.0001).
     - Veri içi sıralarla havuzlanmış 80 kümede **ρ = +0.64** (p = 1.4e−10). Kartın varsaydığı aralık [0, +0.35] idi.
  2. Kalite dağılımı sola çarpık: kötü kümeler seyrek ama derin bir kuyruk oluşturuyor (R20 çarpıklığı SST-2 −1.0, CR −2.4, AG −1.4). Bu yüzden alt kuyruk, simetrik N(0,1) hesabının öngördüğünden daha derin.
- Sapmanın kaynağı uygulama değil: (0b) birebir sağlandı; etiketler ve sınıf sayıları doğru; çöküş yok. Ön-uçuş İHLAL'i de aynı etkinin erken görüntüsüydü (şef teşhisi doğrulandı).
- Görülmemiş-kötü yönünde kartta bir eşik yok. vekil8min'in değerleri R20'nin alt kuyruğunda ama R20 aralığında. R20 minimumunun altında kalan seed sayısı: SST-2 3/10, TREC 2/10, AG 1/10, CR 0/10.

### Asimetri: "vekil iyi kümeyi seçmiyor, kötü kümeyi ayıklıyor"

| Veri | P_v (vekil8 − R20) | −Q_v (R20 − vekil8min) | orta nokta (vekil8+vekil8min)/2 − R20 [Welch p] | R20 çarpıklık | kusursuz vekil: üst / alt | **verim üst / alt** |
|---|---|---|---|---|---|---|
| SST-2 | +0.17 | +2.59 | −1.21 [0.076] | −1.03 | +1.49 / −2.58 | **0.11 / 1.01** |
| CR | +1.64 | +2.00 | −0.18 [0.83] | −2.40 | +2.65 / −5.09 | **0.62 / 0.39** |
| TREC | +0.87 | +5.15 | −2.14 [**0.033**] | −0.03 | +4.42 / −4.41 | **0.20 / 1.17** |
| AG | +1.55 | +4.05 | −1.24 [0.17] | −1.36 | +2.50 / −3.96 | **0.62 / 1.02** |
| **4 veri** | **+1.06** | **+3.45** | **−1.19** | | +2.76 / −4.01 | **0.38 / 0.86** |

*Kusursuz vekil:* 8 aday R20'nin ampirik dağılımından çekilir (200k tekrar) ve gerçek val'e göre sıralanır; tablo E[maks] − ort ve ort − E[min] değerlerini veriyor. *Verim:* gözlenen etkinin bu kusursuz değere oranı. Dağılımın çarpıklık payı böylece ayıklanmış oluyor.

**Yanıt: evet, belirgin bir asimetri var.** Çarpıklık payı ayıklandıktan sonra da sürüyor.
- **Alt kuyruk:** SST-2, TREC ve AG'de verim ≈ 1.0. Yani argmin, 8 aday arasından **neredeyse kusursuz biçimde en kötü kümeyi** buluyor.
- **Üst kuyruk:** argmax, mümkün kazancın yalnız %11–62'sini alıyor (ort. %38).
- TREC'in dağılımı simetrik (çarpıklık −0.03), yani çarpıklık burada bir şey açıklamıyor. Yine de verim üstte 0.20, altta 1.17. Orta nokta R20'nin −2.14 puan altında (p=0.033).
- CR ters görünüyor (0.62 / 0.39). Bunun nedeni CR'nin kusursuz alt değerini tek bir uç kümenin (baseline s8, 0.778) şişirmesi. CR'de iki yön de ölçülebilir ama ayırt edilemez.
- **Seçilmiş kümeler içi ρ (tur 1 tanısı) bu tabloyla uyumlu:**
  - seçilen-maks kümeler arasında ρ: −0.12 … +0.43, hiçbiri anlamlı değil;
  - seçilen-min kümeler arasında ρ: CR +0.59 (p=0.07), TREC +0.51, AG +0.37, SST-2 −0.25.
  - Vekil skoru düşük bölgede kaliteyi ayırıyor, yüksek bölgede ayıramıyor. Yorum: LogReg havuz doğruluğu, kümenin "bozuk" olup olmadığını ölçen bir eşik sinyali. İyi kümeler arasındaki farklar SetFit'in eğitim ve val gürültüsü düzeyinde kalıyor.
- Seçim tanısı: aday skor aralığı (maks − min) ile D_s arasındaki ρ TREC'te +0.56 (p=0.09), AG'de +0.56 (p=0.09), CR'de +0.32, SST-2'de −0.30. Aralık genişse fark büyüyor; yön kartın beklentisiyle uyumlu ama zayıf.
- **Pratik sonuç (kart değil, öneri):** Vekilin değeri "en iyiyi seçmek" değil, "**en kötüyü reddetmek**". H02'nin kendi mekanizması da tam bunu söylüyordu: Z1, kötü-küme kuyruğu.
  - Ancak vekil8 bu bilgiyi verimsiz kullanıyor: üst verim 0.38, P̄ +1.06 ve veri başına ayırt edilemez (p ≥ 0.067).
  - Reddetme tasarımı yeni bir kart gerektirir. Örnek: en düşük skorlu k adayı ele, kalanlardan rastgele seç; ya da kmeans kümesine vekil eşiği uygula. Bu kart "H02'nin tur 2 eki"ne referans verir; H02 değiştirilmez.

### Sınıf kırılımı (vekil8min − vekil8 eşli; vekil8min − R20 Welch)

| Veri | Sınıf | vekil8min | vekil8 | R20 | min − v8 (p) | min − R20 (p) | v8 − R20 |
|---|---|---|---|---|---|---|---|
| TREC | DESC | 0.546 | 0.615 | 0.618 | −6.9 (0.25) | −7.2 (0.091) | −0.3 |
| TREC | **ENTY** | 0.629 | 0.740 | 0.697 | **−11.0 (0.031)** | **−6.8 (0.048)** | +4.3 |
| TREC | ABBR | 0.950 | 0.887 | 0.881 | +6.2 (0.27) | +6.9 (0.085) | +0.6 |
| TREC | **HUM** | 0.795 | 0.838 | 0.845 | **−4.3 (0.041)** | **−5.0 (0.048)** | −0.7 |
| TREC | **NUM** | 0.890 | 0.953 | 0.927 | **−6.4 (0.011)** | −3.8 (0.19) | +2.6 |
| TREC | LOC | 0.871 | 0.877 | 0.898 | −0.6 (0.84) | −2.7 (0.29) | −2.1 |
| AG | World | 0.866 | 0.877 | 0.875 | −1.0 (0.64) | −0.9 (0.60) | +0.1 |
| AG | Sports | 0.964 | 0.958 | 0.963 | +0.6 (0.70) | +0.1 (0.91) | −0.5 |
| AG | Business | 0.694 ± 0.155 | 0.780 | 0.776 ± 0.089 | −8.6 (0.22) | −8.2 (0.15) | +0.4 |
| AG | **Sci/Tech** | 0.629 ± 0.158 | 0.763 | 0.701 ± 0.089 | **−13.4 (0.074)** | −7.2 (0.21) | **+6.2** |
| CR | pos | 0.892 | 0.933 | 0.906 | −4.1 (0.076) | −1.4 (0.49) | +2.7 |
| SST-2 | neg | 0.830 ± 0.108 | 0.865 | 0.877 | −3.5 (0.35) | −4.7 (0.21) | −1.2 |

| Veri | macro-F1 vekil8min / vekil8 / R20 (v8−min p) | ECE(15) vekil8min / vekil8 / R20 (eşli p) |
|---|---|---|
| SST-2 | 0.858 / 0.887 / 0.886 (0.047) | 0.036 / 0.035 / 0.033 (0.91) |
| CR | 0.860 / 0.899 / 0.882 (0.003) | 0.045 / 0.041 / 0.042 (0.51) |
| TREC | 0.690 / 0.744 / 0.738 (0.002) | **0.110** / 0.066 / 0.075 (**0.001**) |
| AG | 0.782 / 0.843 / 0.827 (0.004) | **0.052** / 0.029 / 0.038 (**0.009**) |

- **Kötü küme, zaten zayıf olan sınıfları vuruyor.** Bunlar hata analizinde Z2/Z3 olarak işaretlenen ve kmeans'in kazanç sağladığı sınıflarla aynı:
  - TREC'te ENTY −11.0, DESC −6.9;
  - AG'de Sci/Tech −13.4, Business −8.6. Bu iki sınıfın std'si 0.155–0.158 (R20'de 0.089); yani bazı seed'lerde bu sınıflar çöküyor.
  - Kolay sınıflar değişmiyor: AG World/Sports, TREC LOC.
- **vekil8'in üst kuyruk kazancı da aynı yerde:** AG Sci/Tech +6.2, TREC ENTY +4.3, NUM +2.6 (R20'ye karşı).
  - Üç kol (vekil8min, vekil8, kmeans) aynı noktaya varıyor: 8 örnekte küme kalitesi zor sınıflarda belirleniyor.
- **TREC HUM:** vekil8min'de −5.0, ama vekil8'de ≈ 0 (−0.7). kmeans'in HUM bedeli (−3.1/−3.6) merkezlikten geliyordu (H04); vekilde böyle bir bedel yok.
- **Kalibrasyon:** Kötü kümeler TREC ve AG'de ECE'yi 1.7 katına çıkarıyor (eşli p ≤ 0.009). vekil8'in ECE'si R20'den kötü değil. Kartta beklenen "aşırı güven" bedeli vekil8'de yok.
- Eğitim süresi ve VRAM vekil8 ile aynı: AG 111 / 107 s, VRAM en fazla 2139 MB, seçim 6.9 s (AG).
- **Ölçülmeyen ikincil:** seçilen kümenin `marj_ort`, `merkez_hiza` ve `cesitlilik_ic` değerleri hesaplanmadı. Bunlar `tani`'de yok ve gömme hesabı istiyor. Gerekirse `analiz_hata_kirilim.py` önbellekli gömmeyle CPU'da uzatılır (tur 4/K5 için, öneri).

### H02'nin akıbeti
- **H02 HAYATTA, İNCELE sürüyor** (H06 kural (2)).
- Tur 1'deki "vekil örneklem-dışı genellemiyor (ρ ≈ 0)" tanısının **düzeltilmesi** gerekiyor. ρ ≈ 0 değeri, yalnız seçilmiş (tepe) kümeler üzerinde ölçülmüştü; bu aralık kısıtlaması yanılgısıydı. Tam aralıkta vekil skoru val doğruluğunu güçlü sıralıyor (ρ +0.64). Bu sıralama alt bölgede belirgin, üst bölgede yok.
- **Nedensellik kanıtı sınırı:** Anti-vekil testi, vekil skorunun küme kalitesi hakkında gerçek bilgi taşıdığını gösteriyor. vekil8'in **kendi** kazancını kanıtlamıyor. P̄ = +1.06; veri başına Welch p: SST-2 0.75, CR 0.067, TREC 0.38, AG 0.074. Bu değerler tur 1'de görülmüş seed'lerden geliyor (kazananın laneti mümkün). Yukarıdaki asimetri bulgusu da tepedeki seçimin zayıf olduğunu söylüyor.
- **Tur 4 önerisi: "vekil8 taze-seed".** `vekil8_<v>` s10–19 ↔ K0 s10–19, eğitim-seed eşli, 4 veri, ≈ 1.15 GPU-sa (tur3-plan §5).
  - Kural H02'nin A yoluna göre ön-kayıtlı yazılmalı: Δ̄_taze ≥ +0.5 ∧ ∀v > −1.0 ∧ toplu p < 0.05.
  - Tavan olarak H02'nin ön-kayıtlı değeri CR 0.904 korunur ve **gevşetilmez**. Tur 2 kartlarının val-kalibre 0.909 eşiği yeni bir kartta açıkça beyan edilirse kullanılabilir; karar kullanıcının.
  - **Öncelik:** tur3-plan §5, gerekçesi "mekanizma desteksizdi" olduğu için H11'i öne koymuştu. Bu gerekçe artık geçerli değil. Mekanizma (alt kuyruk) destekli, ama beklenen ortalama kazanç küçük (~+1). H11 ile sıralama şef/kullanıcı kararıdır.
  - Bütçe 21.5'e çıktığı için ikisi birden sığabilir. Kalan bütçe tur 3 bitince yeniden hesaplanmalı.
  - Alternatif: aynı 1.15 GPU-sa ile "en kötüyü reddet" kartı. Bu kart, vekilin gerçekten çalıştığı bölgeyi hedefler.

---

## 6. S / D / I özeti

- **S (uygulama) — YEŞİL.**
  - Seed bağlı (Jaccard ≤ 0.074).
  - H04 tek-değişken (küme boyları 30/30 aynı).
  - H05 plasebo seed'leri birebir aynı.
  - Test anahtarı 0, seçilen∩val 0.
  - tur2b aşama-2 İHLAL'i yanlış alarmdı (n=338 val'de kesikli doğruluk tesadüfü; seçim kesişimi 0, 46 tahmin farklı; şef teşhisi doğrulandı). Arıza tablosuna satır eklendi.
- **D (davranış).**
  - kmeans etkisi TREC ve AG'de seviye olarak tekrarlandı (s0–9 ↔ s10–19 Welch p ≥ 0.5). CR'de ortalamaya döndü, SST-2'de etki yok.
  - Mekanizma ara katmanda üç yönden doğrulandı:
    1. kazanç zayıf sınıflarda (AG Sci/Tech, TREC ENTY/DESC) toplanıyor;
    2. merkezlik kaldırılınca tam bu sınıflar düşüyor;
    3. temiz10'da kuyruk yalnız işaretli örnekler çıkarılınca kapanıyor.
- **I (iddia).**
  - Ana taban R20 olmalı. Baseline'a karşı kurulan CR iddiaları s8 yüzünden şişkin.
  - "Anlamlı" kelimesi kmeans için TREC ve AG'de kullanılabilir (n=20 Holm4 < 0.01), SST-2 ve CR'de kullanılamaz.
  - Ödünleşimler raporlanır: TREC HUM −3, SST-2 sınıf kayması, AG eğitim +%25 (kaynağı merkezlik).
  - Val-kalibre tavan (CR 0.909) bu turda hiçbir kararı belirlemedi. Bütün CR ortalamaları 0.904'ün de altında.
- **H06 eki (S/D/I):**
  - S YEŞİL: skorlar 40/40 birebir, argmin 40/40 doğru. tur2c ön-uçuş İHLAL'i arıza değil, ölçülen etkiydi.
  - D: vekil skoru küme kalitesini tam aralıkta sıralıyor (ρ +0.64), ama asimetrik: alt kuyruk verimi ≈ 1, üst kuyruk 0.38. Kötü kümeler zayıf sınıfları (TREC ENTY/DESC, AG Sci/Tech/Business) vuruyor ve kalibrasyonu bozuyor.
  - I: Tur 1'deki "vekil genellemiyor (ρ ≈ 0)" cümlesi **geri çekilir**; o değer aralık kısıtlamasının ürünüydü. "vekil8 ortalamayı artırır" iddiası taze seed'e kadar **kurulamaz**. "Vekil kötü kümeyi tanır" iddiası kurulabilir; bilgi bütçesi (≈2000 havuz etiketi) aynı cümlede beyan edilir.

**Kart kararları:** H03b **TUT** · H04 **TUT** (merkezlik gerekli; π̄ +0.12) · H05 **TUT** (işaretli örneğe özgü; H01 koşul (a) sağlandı) · H06 → **H02 HAYATTA** (D̄ +4.51, Q̄ −3.45; H02 İNCELE sürer, kapanış vekil8 taze-seed).
**Kırmızı bayrak: 0.**
- tur2b aşama-2 yanlış alarmı, tur 1'de çözülmüş türden bir altyapı/kapı artığı; bayrak sayılmadı.
- H06'nın beklentiyi büyüklükçe aşması bayrak değil, "beklenti sapması" olarak yazıldı: yön aynı, mekanizma ölçüldü (§5).

---

## 7. Bütçe ve durma kuralı

| Kalem | GPU-saat (`.done sure_sn`, duvar) |
|---|---|
| Tur 1 sonu kullanılan (tahlil-tur1 §7) | ≈ 6.90 |
| tur2a (H03b, 40) | 1.143 |
| tur2b (duman 5 + ön-uçuş 10; aşama-2'de durdu) | 0.389 |
| tur2b-v2 (H04 30 + H05 20) | 1.669 |
| Kuyruksuz tur 2 dumanları (3) | 0.042 |
| Ara toplam (H03b+H04+H05) | ≈ 3.24 (metrics `toplam_sure_sn` ile 3.21; plan 3.38) |
| tur2c (H06 duman 4 + ön-uçuş 8; aşama-2'de durdu) | 0.244 |
| tur2c-v2 (H06 tam, 40) | 1.080 |
| **Tur 2 gerçekleşen (NİHAİ, H06 dahil)** | **≈ 4.56** (plan H06 dahil 4.93; oran 0.93). H06'nın kuyruksuz dumanı (0.012) yukarıdaki 0.042'nin içinde |
| **Kullanılan toplam (tur 2 sonu)** | **≈ 11.5 / 21.5** (bütçe 2026-10-04'te kullanıcı kararıyla 20 → 21.5; +1.5 varyans ayrıştırması için) |
| **Kalan (tur 2 sonu)** | **≈ 10.0 GPU-saat** · **tur 2/8 → 6 tur**. Şu an koşan tur 3 (tur3a) harcaması bu tabloya dahil değil; tur3-plan §5 "H06 sonrası kalan 8.40" değeri 20 GPU-sa tabanına göreydi, 21.5 tabanında ≈ 10.0 |

**Durma kuralı** (konu.md: "ardışık 2 turda Δacc (val, ortalama) < 0.5 puan"):
- tahlil-tur1 ve tur2-plan'daki tanımı uyguladım: turun performans kartının Δ̄ değeri, ebeveyni/kontrolü karşısında.
- Tur 2'nin tek performans kartı H03b. Δ̄_taze = **+1.72 ≥ 0.5** → **sayaç 0/2.**
- Şeffaflık notu: "önceki turun en iyisine göre artış" diye daha katı bir okuma yapılırsa tur 2 yeni bir strateji eklemedi. En iyi val ortalaması kmeans'te sabit kaldı (Δ̄ vs R20 s0–9 +1.94 → s10–19 +1.72). Bu okumayla sayaç 1/2 olurdu.
- Tanım kullanıcıyla netleştirilmeli. Tur 3 yeni bir aile getirmezse iki okuma arasındaki fark K5'in zamanlamasını belirleyecek.
- **Nihai (H06 sonrası):** H06 bir ablasyon/nedensellik kartı ve Δ kazancı üretmiyor; sayaç değişmez. **Tur 2 sonu durma sayacı 0/2** (gevşek okuma) · katı okumada 1/2.

---

## 8. Tur 3 / K5 önerisi

**Kazanan aday: `kmeans`** (TUT; mekanizması H04 ile açıklandı).
- Rastgeleye göre: TREC +2.8, AG +3.1 (n=20, anlamlı). CR +1.35 (sınırda). SST-2 0.
- İkincil aday: **temiz10** (TUT; mekanizması H05 ile açıklandı; ortalama etkisi küçük, taze seed doğrulaması eksik).

**Tur 3 (önerilen paket ≈ 3.0–3.5 GPU-sa; kalan ≈ 8.4'ten):**

| Sıra | Öneri | Gerekçe | Tahmin |
|---|---|---|---|
| 1 | **temiz10 taze-seed** s10–19 ↔ K0 (en az CR+AG; tercihen 4 veri) | H01'in açık koşulu (b). H03'ün CR dersi: ortalama kazanç taze seed'de kaybolabilir | 52–70 dk |
| 2 | **Birleşim kartı `kmeans→temiz10`** (M2: iki bileşen de artık TUT) s10–19 ↔ kmeans s10–19 | kmeans'in merkezleri de etiket-belirsiz olabilir. Asıl soru kuyruk ek getirisi; CR'de kmeans min 0.870 | ≈ 75 dk |
| 3 | **AL/belirsizlik ailesi** (katalog #3, haritanın zorunlu satırı) — tek yeni kart | Durma kuralı okumasından bağımsız olarak tur 3'ün Δ'sını yeni bir aileden üretmek gerekiyor | ≈ 80–90 dk |
| 4 (ops.) | "kümeleme yok + sınıf merkezine en yakın 8" (saf tipiklik; H04 TUT'un ön-kayıtlı devamı) | π̄ ≈ 0.1 kapsamanın gereksiz olabileceğini söylüyor. Ancak AG'de π 0.48, TREC HUM bedeli var (PATRON T3 TREC −7 uyarısı) | ≈ 75 dk |

**K5 öncesi gerekenler:**
- **Ablasyon tablosu bu hâliyle tam değil.**
  - Var: kmeans ↔ kmeansrast (merkezlik) ve temiz10 ↔ temizrast10 (işaretli örnek).
  - Eksik:
    - (i) H03 (b) alt örneklemsiz kmeans; AG'nin 20k alt örneklemi bir protokol tercihi;
    - (ii) kmeansrast SST-2 (kartta bilinçli olarak çıkarıldı; SST-2'de etki olmadığı için gerekli değil, bu yazılır);
    - (iii) kazanan birleşimse her bileşenin tek başına satırı (zaten var).
  - Asgari: `ablasyon.csv` mevcut 5 kolla üretilir (R20, kmeans, kmeansrast, temiz10, temizrast10); (i) bütçe kalırsa eklenir.
- **Taze-seed doğrulaması** her kazanan için: kmeans ✓; temiz10 eksik; birleşim seçilirse onun için de gerekli.
- **H06 sonucu (tamamlandı):** H02 ÖLMEDİ, başarısız denemeler tablosuna girmez. H02 İNCELE olarak kalır.
  - Kapanış tur 4 adayıdır: "vekil8 taze-seed" s10–19 ↔ K0, ≈ 1.15 GPU-sa (§5).
  - Koşulmazsa H02, makalede "vekil skoru kötü kümeyi tanır (anti-vekil −3.45 puan vs R20); en iyi-8 seçiminin ortalama kazancı doğrulanmadı" diye raporlanır.
- **Test kilidi açma koşulları:**
  1. kazanan yalnız val ile ve yazılı olarak dondurulmuş;
  2. yukarıdaki doğrulamalar bitmiş;
  3. durma kuralı ya da bütçe tetiklenmiş;
  4. kullanıcı onayı.
  - Test bir kez koşulur (D1): kazanan + R20 (baseline s0–9 ve K0 s10–19 aynı seed'lerle) ve gerekirse temiz10.
  - Holm ailesi önceden yazılır: 4 veri; birincil karşılaştırma kmeans ↔ rastgele, n=20 seed-eşli.
- **CR yorumu:** val tavanı (0.909 / 0.904) "8 = 64" iddiası için val'de kurulamaz. Bu iddia yalnız test'te ve Tunstall N=64 test değeriyle (0.904) bir kez sınanır.
