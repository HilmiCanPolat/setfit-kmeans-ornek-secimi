# Teşhis — kuyruk `tur4b` (H13, MiniLM gövdesi) aşama 3 İHLAL + tek-koşum İHLAL

*2026-10-04 · deney-tahlilci (Mod 1b) · yalnız val; test dosyaları açılmadı · GPU kullanılmadı (CPU).*
Girdi: `beklenti-tur4b-asama3.md`, `tek-kosum-tur4b-asama3.md`, `runs/2026100[4]-22*`/`-23*_minilm_*` (80 tam koşum + 1 regresyon, 2 duman, 8 ön-uçuş), `scripts/rakip_kos.py`, `hipotezler/H13.md`.
Betikler: `scripts/teshis_tur4b.py` (dondurulmuş gövde + grad-ckpt), `scripts/tahlil_tur4_h13.py` (kart kararı, sınıf kırılımı, sızıntı). Çıktılar: `sonuclar/analiz_cache/teshis_tur4b.json`, `tahlil_tur4_h13.json`.

## HÜKÜM
**KOD/PROTOKOL HATASI BULUNMADI → GERÇEK GÖVDE ETKİSİ.** Boru hattı tasarlandığı gibi çalışıyor: gövde gerçekten all-MiniLM-L6-v2, seçimler MPNet'le bit-bit aynı, eğitim gerçekleşmiş, grad-ckpt matematiği değiştirmiyor. SST-2/CR'deki düşük değerler, all-MiniLM-L6-v2'nin **dondurulmuş hâlinde de** duygu verilerinde zayıf olmasından kaynaklanıyor. Bu durum hem kendi ölçümümüzle hem MTEB kayıtlarıyla destekleniyor. Bozulan şey, kartın alt sınırı ve B_v beklentisi oldu. Bu ikisi Tunstall 2022 Tablo 5'ten türetilmişti; o tablo damıtma kurgusunda, başka bir MiniLM (paraphrase-MiniLM-L3-v2) için ve 6 verinin ortalamasıydı, yani yanlış kaynaklıydı. TREC'teki +4.07, sızıntı değil; MPNet'te ölçülen etkinin (+3.19) aynı sınıf deseniyle yinelenmesi. **Eşikler gevşetilmez**: ihlaller kayıtta kalır, kart ön-kayıtlı kurala göre **İNCELE** olur (aşağıda). Düzeltme ve yeniden koşum gerekmiyor.

## (a) Boru hattı denetimi — 80/80 tam koşum

| denetim | bulgu | sonuç |
|---|---|---|
| Gövde kimliği | `govde_model` = sentence-transformers/all-MiniLM-L6-v2, `govde_rev` = 1110a243… (80/80), `param_sayisi` = **22 713 216** (beklenen 22.0–23.5 M; MPNet 109.5 M). Yüklemede 103/103 ağırlık var; eksik/beklenmeyen anahtar uyarısı yok. Gömme boyutu 384 (CPU'da ayrıca kodlanarak teyit edildi; ‖e‖ = 1.00, çünkü modelin `Normalize` modülü var). | ✓ |
| max_seq_length | `model_body.max_seq_length = 256` (MPNet'le aynı; model kartı da çıkarımda 256 kesiyor; eğitimde 128 kullanılmış). | ✓ (protokol eşdeğer) |
| Hiperparametre | `config.json` komutu ebeveynle aynı, yalnız `--govde minilm6` eklenmiş. num_iterations 20, 1 epoch, batch 16, body lr 2e-5, max_length 256, LogReg başı, `--grad-ckpt` (ebeveyn K0 ve kmeans koşumları da grad_ckpt = 1). | ✓ |
| Eğitim gerçekleşti mi | `govde_adim`: SST-2/CR 40, AG 80, TREC 120 (= 2.5·N·C; MPNet'le aynı). Loss düşüyor: ilk 0.24–0.33 → son (adım 40/80/120) SST-2 0.15, CR 0.05–0.11, TREC 0.06–0.07, AG 0.04–0.07. | ✓ eğitim var. **Not:** MPNet aynı adımda 0.002–0.01'e iniyor; MiniLM aynı lr/adım bütçesinde **yakınsamıyor** (aşağıda yorum). |
| Seçim eşitliği | `havuz_idx` = ebeveyn `secim.json` **80/80**. | ✓ tek değişken |
| grad-ckpt (BertLayer) | MiniLM, sst2 s10, 16 örnek, train kipi (dropout açık), aynı RNG: loss 0.171323 / 0.171323, **gradyan maks. mutlak fark = 0.0** (‖g‖ = 2.84). Sarmalayıcı ya devrede ve matematiği koruyor ya da devrede değil; iki durumda da eğitim bozulmuyor. 40 adımlık CPU yeniden eğitimi (ckpt açık/kapalı) segfault ile (rc 139, ≈12. adım, ortam/RAM) tamamlanamadı. Tek-batch testi yeterli kabul edildi. | ✓ bozulma yok |
| Aşama-1 MPNet regresyonu | `regr_mpnet_kmeans_cr` s10 = 0.917160 = tur2a `20261004-125105_kmeans_cr_s10` (±1e-9). Aşama 1 GEÇTİ, aşama 2 GEÇTİ. | ✓ varsayılan yol bit-bit aynı |
| Cihaz/süre | 80/80 `cuda:0 GTX 1650`, hizli = 0. Toplam süre MiniLM/MPNet: SST-2 20.8/54.9 s, CR 19.9/50.3, TREC 28.4/70.9, AG 45.9/211.5 (oran 0.22–0.40; kart 0.3–0.5). | ✓ |

## (b) Gövdenin kendi gücü — dondurulmuş gövde + LogisticRegression (CPU, val)
Aynı 16 örnek (`runs/*minilm_{kol}_{v}_s1x/secim.json`, s10–19, iki kol), SetFit varsayılan başı (`LogisticRegression()`), val'in tamamı (SST-2 872, CR 338).

| veri / kol | MPNet donuk | MiniLM donuk | fark | MiniLM SetFit (tur4b) | MPNet SetFit (K0 / kmeans) |
|---|---|---|---|---|---|
| SST-2 rastgele | 0.823 (s10 0.836, s11 0.829) | **0.647** (s10 0.706, s11 0.682) | −17.6 | 0.676 | 0.889 |
| SST-2 kmeans | 0.862 | **0.676** | −18.6 | 0.704 | 0.886 |
| CR rastgele | 0.818 (s10 0.846, s11 0.805) | **0.681** (s10 0.639, s11 0.645) | −13.7 | 0.732 | 0.897 |
| CR kmeans | 0.860 | **0.680** | −18.0 | 0.737 | 0.898 |

- **Evet: MiniLM dondurulmuş hâliyle de SST-2'de ≈0.65, CR'de ≈0.68.** CR'de bu değer çoğunluk oranı 0.636'nın yalnız ~4 puan üstünde. SetFit ince ayarı MiniLM'e +3/+5 puan ekliyor, MPNet'e +6.6/+8. Gövdeler arasındaki fark (−21/−17 puan) neredeyse tamamen ön-eğitimli temsilden geliyor; eğitim hattından gelmiyor.
- Ölçek/normalizasyon payı yok: MPNet gömmelerini L2-normalize etmek (0.829/0.825) ya da MiniLM'de C = 100 almak (0.643/0.678) sonucu değiştirmiyor.
- **Sınıf kayması:** MiniLM SST-2 rastgele neg/poz 0.635/0.716, kmeans 0.792/0.620; CR rastgele 0.718/0.740, kmeans 0.872/0.660. Zayıf gövdede kmeans tahminleri negatife kaydırıyor; kazancın kaynağı negatif sınıf. MPNet'te bu kayma yok.
- **Yakınsama notu (protokol duyarlılığı, hata değil):** Hiperparametreler kartta bilerek MPNet'le eşit tutuldu. Son loss'un yüksek kalması (SST-2 0.15), lr 2e-5 × 40 adımın küçük gövde için az geldiğini düşündürüyor. Bu bir kod hatası değil, tek-değişken tasarımının bedeli. Makalede "MiniLM'e özgü hiperparametre ayarı yapılmadı" sınırlılığı olarak yazılır. İstenirse ayrı bir kartla (ör. H13b: lr ∈ {2e-5, 1e-4}) ölçülür; bu kartın kararı değişmez.

## (c) Literatür (kaynaklı)
- **Tunstall ve ark. 2022, SetFit** (https://arxiv.org/abs/2209.11055, §damıtma / Tablo 5): Tek MiniLM sonucu, **paraphrase-MiniLM-L3-v2 (≈15 M) öğrencinin damıtma** kurgusundan geliyor (öğretmen SetFit-MPNet + etiketsiz veri). Doğrudan few-shot eğitim yok, all-MiniLM-L6-v2 yok, duygu verisi için ayrı sayı yok. Kartın B_v beklentisi (−6…0, merkez −2.5) ve "K0 min − 15" alt sınırı **bu kaynağa dayandığı için uygun değildi**.
- **MTEB (Muennighoff ve ark. 2022, https://arxiv.org/abs/2210.07316), resmî sonuç deposu** `embeddings-benchmark/results`: Dondurulmuş gömme + LogReg, test accuracy (main_score).
  - all-MiniLM-L6-v2 (rev 8b3219a…): **AmazonPolarity 64.26**, **IMDb ≈ 61.8** (https://raw.githubusercontent.com/embeddings-benchmark/results/main/results/sentence-transformers__all-MiniLM-L6-v2/8b3219a92973c328a8e22fadcfa821b5dc75636a/AmazonPolarityClassification.json, aynı dizin `ImdbClassification.json`).
  - all-mpnet-base-v2 (rev 84f2bcc…): AmazonPolarity 67.14, IMDb 71.17.
  - Bu kayıtlar, all-MiniLM-L6-v2'nin ikili duygu sınıflandırmasında dondurulmuş hâlde ~0.62–0.64 düzeyinde kaldığını ve aynı ailenin MPNet'inden 3–9 puan geride olduğunu gösteriyor. Bizim donuk ölçümümüz (0.65/0.68) bununla tutarlı. Sınır: paraphrase-mpnet-base-v2'nin MTEB kaydı depoda bulunamadı, yani doğrudan MPNet karşılaştırması bizim (b) ölçümümüzdür.
- **Model kartı** (https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): Model 1.17 milyar cümle çiftiyle (Reddit, S2ORC, WikiAnswers, PAQ, StackExchange…) kontrastif olarak eğitilmiş. Amaç "information retrieval, clustering, sentence similarity". Sınıflandırma/duygu değerlendirmesi verilmiyor; eğitimde 128 token kullanılmış.
- **Sonuç:** "all-MiniLM-L6-v2 duygu analizinde zayıf" yorumu **destekleniyor** (kendi donuk ölçümümüz + MTEB). Bu, kart beklentisinin "yanlış kaynaklı" olduğuna daha iyi bir kaynakla varmamızı sağlıyor. Ancak eşik **geriye dönük gevşetilmez**: aralık ihlali kayıtta kalır ve makalede "beklenti yanlış kaynaklıydı" diye beyan edilir.

## (d) TREC +4.07 > +4.0 tavanı
- **Sızıntı:** Seçilen metinlerin val metinleriyle kesişimi (normalize, küçük harf) **0/960** (TREC); SST-2 0/320, CR 0/320, AG 0/640. Seçimler MPNet koşumlarıyla aynı (80/80) ve tur 2'de temiz bulunmuştu → **teyit**. Eğitim yalnız `pool.parquet`'ten.
- **Büyüklük:** G^m_TREC = +4.07, %95 GA [+1.70, +6.44], 9/10 çift pozitif. Tavanın 0.07 puan üstünde; GA tavanın iki yanını kapsıyor. MPNet'te +3.19 → I = +0.88 (kartın −2…+2 aralığında). PATRON'da (Yu 2023) zayıf rejimde (vanilla FT) TREC +11.3 → zayıf gövdede kazancın büyümesi kartın mekanizma satırındaki öngörüye uygun.
- **Kaynak:** Rastgele kol MiniLM'de **daha gürültülü değil**. minilm_rastgele_trec 0.788 ± 0.029 (min 0.748), K0 0.781 ± 0.043 (min 0.707), B_TREC = +0.67. Kazanç kmeans kolunun yükselmesinden geliyor (0.828 ± 0.018, MPNet kmeans 0.813), yani kmeans gövde etkisi +1.55. **Sınıf kırılımı (rastgele → kmeans), MiniLM | MPNet:** DESC +8.2 | +5.4; ENTY +10.7 | +10.2; ABBR −1.2 | +5.1; HUM −2.5 | −3.1; NUM +1.4 | +1.6; LOC +1.3 | 0.0. Desen MPNet'le aynı: DESC/ENTY kazancı ve HUM bedeli (H04'teki merkezlik bedeli). Tek fark ABBR: MiniLM rastgele kolu ABBR'de zaten 1.000.
- **Hüküm:** Sızıntı/protokol/rakip bozulması **yok**. Tavan aşımı, MPNet etkisinin aynı mekanizmayla, örnekleme gürültüsü içinde biraz büyük çıkması. Kural gereği İNCELE kaydı kalır.

## Tek-koşum kapısı (16 İHLAL)
Tüm ihlaller SST-2/CR'de ve alt sınırın (SST-2 K0 min − 15 = 0.701; CR çoğunluk + 10 = 0.736) altındaki koşumlar. Bunlar (b)'deki gövde zayıflığının dağılımı: MiniLM rastgele std SST-2 0.037 / CR 0.045, K0'ın 2.4–2.5 katı. Kartın ön gördüğü ×1.0–1.6'nın üstünde, ama aynı yönde. En düşük değerler (CR s18 0.615, s14 kmeans 0.621; SST-2 s15 kmeans 0.616, s16 rastgele 0.619) çoğunluk oranının üstünde ve donuk MiniLM dağılımının (s10–19, 0.60–0.72) içinde. Boru hattı arızası belirtisi (sabit sınıf tahmini, NaN, adım eksikliği) yok. BİLGİ satırları (eşit doğruluk, farklı küme) tesadüfi; tahminler 50–170 örnekte farklı.

## Önerilen düzeltme
**Kod düzeltmesi yok, yeniden koşum yok.** Öneriler:
1. Kapı raporları olduğu gibi kalsın (eşik gevşetilmez). Günlüğe "beklenti yanlış kaynaklı (MTEB + donuk ölçüm)" satırı eklendi.
2. Makalede beyan: (i) MiniLM için kapı alt sınırı/B_v beklentisi yanlış kaynaklıydı; (ii) MiniLM hiperparametreleri MPNet'ten aynen alındı, ayarlanmadı (yakınsama notu); (iii) TREC tavan aşımı soruşturuldu, sızıntı yok.
3. İsteğe bağlı, yeni kart (H13b, ≈0.3 GPU-sa): MiniLM body lr 1e-4 ile SST-2/CR iki kol. Bu bir H13 düzeltmesi değil, protokol-duyarlılık ablasyonu. Karar şefin/kullanıcının.

## Günlük arıza satırı önerisi
Eklendi → `gunluk/deney-gunlugu.md` (Arıza tablosu, 2026-10-04 tur4b).
