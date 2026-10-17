# Tur 4 tahlili (K4c) — 1.7 · Hangi 8 Örnek?

*deney-tahlilci · 2026-10-04 · Kaynaklar: `beklenti-tur4b-asama{1,2,3}.md`, `tek-kosum-tur4b-asama3.md`, `beklenti-tur4b-teshis.md`, `scripts/tahlil_tur4_h13.py` → `analiz_cache/tahlil_tur4_h13.json`. Metrik val_accuracy; test kilitli.*
*Bu dosya kart kart dolduruldu. **Tur 4 KAPANDI (2026-10-05; §7 genel özet).***

## 1. H13 — İkinci gövde (all-MiniLM-L6-v2 @1110a24), kmeans ↔ rastgele, seçimler MPNet'le birebir

### 1.1 Ölçüm okuması (n = 10 eşli seed, s10–19; puan)
| v | minilm_rastgele | minilm_kmeans | **G^m_v** [%95 GA] | eşli t (Holm4) | Wilcoxon (Holm4) | kazanan | G_v (MPNet) | **I_v** | **B_v** (rastgele) | B (kmeans) | std r / k (oran) | min r / k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SST-2 | 0.6764 | 0.7042 | **+2.79** [−0.28, +5.86] | 0.070 (0.141) | 0.106 (0.211) | 8/10 | −0.36 | +3.14 | **−21.27** | −18.13 | 0.037 / 0.035 (0.94) | 0.619 / 0.616 |
| CR | 0.7317 | 0.7373 | **+0.56** [−4.23, +5.35] | 0.797 (0.797) | 0.643 (0.643) | 6/10 | +0.06 | +0.50 | **−16.54** | −16.04 | 0.045 / 0.054 (1.21) | 0.615 / 0.621 |
| TREC | 0.7877 | 0.8284 | **+4.07** [+1.70, +6.44] | 0.004 (0.011) | 0.010 (0.029) | 9/10 | +3.19 | +0.88 | +0.67 | +1.55 | 0.029 / 0.018 (0.61) | 0.748 / 0.806 |
| AG | 0.8287 | 0.8600 | **+3.13** [+1.96, +4.30] | 0.0002 (0.0008) | 0.002 (0.008) | 10/10 | +3.97 | −0.84 | +0.70 | −0.14 | 0.014 / 0.009 (0.60) | 0.798 / 0.840 |

- **Ḡ^m = +2.64** (MPNet Ḡ = +1.72). Toplu z-skor Wilcoxon (40 çift): **p = 5.7·10⁻⁵**.
- macro-F1 (r → k): SST-2 0.673 → 0.702, CR 0.718 → 0.733, TREC 0.746 → 0.787, AG 0.827 → 0.859.
- Süre (MiniLM/MPNet toplam, s): SST-2 20.8/54.9, CR 19.9/50.3, TREC 28.4/70.9, AG 45.9/211.5 → 2.5–4.6 kat hızlı.
- Sınıf kırılımı (k − r): SST-2 neg +15.7 / poz −9.6; CR neg +15.4 / poz −8.0. Zayıf gövdede kmeans tahmini negatife kaydırıyor. TREC DESC +8.2, ENTY +10.7, HUM −2.5 (MPNet'teki HUM bedeli sürüyor). AG Business/Sci-Tech (sinif_2/3) +1.7/+6.5.

### 1.2 Kırmızı bayraklar
1. **(0c) Kapısız akıl denetimi — tetiklendi (CR):** minilm_rastgele_cr 0.7317 < çoğunluk + 10 = 0.7361 → kural "İNCELE (boru hattı/gövde hatası)". **Teşhis:** boru hattı temiz (gövde kimliği, seçim 80/80, hiperparametre, eğitim adımı, grad-ckpt gradyan eşitliği, MPNet regresyonu). Donuk MiniLM CR'de zaten 0.681 (çoğunluk 0.636). Gerçek gövde zayıflığı, MTEB'deki duygu sonuçlarıyla tutarlı (`beklenti-tur4b-teshis.md` §b–c).
2. **(1) Tavan — tetiklendi (TREC):** G^m 4.07 > 4.0. **Teşhis:** sızıntı 0/960, sınıf deseni MPNet'le aynı, GA [1.7, 6.4], I = +0.88 ∈ [−2, +2]. Etkinin biraz büyük bir yinelemesi; arıza değil.
3. **Beklenti tersi / dışı:** B_v SST-2 −21.3, CR −16.5 (kart −6…0). Kart beklentisi yanlış kaynaklı (Tunstall T5 damıtma). Daha iyi kaynak: MTEB all-MiniLM-L6-v2 AmazonPolarity 64.3 / IMDb ≈61.8 + kendi donuk ölçümümüz. TREC/AG'de B_v ≈ +0.7, yani MiniLM orada MPNet'e eşit: gövde etkisi **görev türüne bağlı** (duygu ↔ konu/soru tipi).
4. Bit-bit aynı sonuç yok. n = 10. (b) mutlak tavan aşılmadı (CR 0.737 < 0.909, AG 0.860 < 0.880). (c) B_v > +3 yok. (d) std oranı ≥ 0.60 > 0.30.
5. **Ödünleşim:** SST-2/CR'de MiniLM'in mutlak düzeyi K0'ın 17–21 puan altında. Seçim kazancı aktarılsa da MiniLM bu verilerde pratik bir seçenek değil (makale gizlemez, M7).

### 1.3 Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla)
| adım | koşul | sonuç |
|---|---|---|
| (0) | her v × kol n = 10 | ✓ |
| (0b) | havuz_idx = ebeveyn 80/80; rev 1110a24; param 22.71 M; hiperparametreler aynı | ✓ |
| (0c) | minilm_rastgele_v ≥ çoğunluk + 10 | **✗ CR (0.7317 < 0.7361) → İNCELE** |
| (1) | tavan | **✗ TREC +4.07 > +4.0 → İNCELE** |
| (2) TUT | Ḡ^m ≥ +0.5 ∧ ∀v G^m_v > −1.0 ∧ toplu p < 0.05 | **sağlanıyor** (+2.64; min CR +0.56; p = 5.7e-5) |
| (3) ÖLDÜR | Ḡ^m < +0.25 | sağlanmıyor |

**Karar: İNCELE (kapı İNCELE).** Ön-kayıtlı kurallar (0c) ve (1), (2)'den önce geliyor; ikisi de tetiklendi. Teşhis yapıldı (`beklenti-tur4b-teshis.md`) ve **KOD/PROTOKOL HATASI bulunmadı**. İki bayrak da açıklanıyor: (0c) gerçek gövde zayıflığı, (1) etkinin sızıntısız yinelemesi.
**Teşhis sonrası karar taslağı (kullanıcı seçer):** "TUT-bayraklı — seçim kazancı gövdeye aktarılıyor (Ḡ^m +2.64, p = 5.7e-5); TREC/AG'de anlamlı (Holm4 < 0.05), SST-2/CR'de yön pozitif ama anlamsız. (0c) ve (1) bayrakları teşhisle kapatıldı." Eşikler gevşetilmedi. Bayraklar makalede beyan edilir. Kart üstü değişmez.

**Ek rapor kuralı (|I_v| > 2 ∧ Holm p < 0.05):** I_SST-2 = +3.14, ancak G^m_SST-2 eşli testte Holm 0.14 → etkileşim olarak yazılmaz (yalnız yön).

**Öğrenilen:** MPNet uzayında seçilen tipik örnekler 5 kat küçük bir gövdeyi de rastgeleden iyi eğitiyor; kazanç TREC/AG'de MPNet'tekiyle aynı düzeyde (I ≈ ±0.9). Gövde seçimi doğruluğu görev türüne göre çok farklı etkiliyor: duygu verilerinde −17/−21 puan, konu/soru tipinde ≈0. Zayıf gövdede kmeans, SST-2/CR'de sınıf kayması üretiyor (negatif +15, pozitif −8/−10).

### 1.4 Sonraki tura öneri / bütçe
- Ablasyon (a) `minilm_kmeansoz` (seçim gömmesi = MiniLM) kartta yalnız ÖLDÜR/ZAYIF'ta açılıyor; TUT-bayraklı durumda isteğe bağlı (pratik boru hattı satırı, ≈0.5 GPU-sa). Öncelik düşük.
- İsteğe bağlı H13b (MiniLM lr 1e-4, SST-2/CR, ≈0.3 GPU-sa): yakınsama sorusu (son loss 0.15 ↔ MPNet 0.004). Protokol duyarlılığı. Bu kartın kararını etkilemez.
- Bütçe: tur4b gerçekleşen ≈ 0.75 GPU-sa (80 tam koşum `toplam_sure_sn` toplamı ≈ 2420 s + 11 regresyon/duman/ön-uçuş ≈ 300 s; `.done sure_sn` ile şef teyit eder; plan 0.85–1.05). Tur sayacı ve kalan bütçe tur 4 kapanışında şefle güncellenir.

## 1b. H13b — MiniLM gövde lr 2e-5 → 1e-4 (SST-2/CR; kuyruk tur4f 42/42) — **AYAR-BAŞARISIZ** (kart kuralı (4))

*2026-10-05 · Kaynak: `beklenti-tur4f-asama{1,3}.md`, `tek-kosum-tur4f-asama3.md`, `scripts/tahlil_tur4_h10_h13b.py` → `analiz_cache/tahlil_tur4_h10_h13b.json`. Yalnız val.*

### 1b.1 Ölçüm (n = 10 eşli seed, s10–19; puan)
| v | lr_rastgele | lr_kmeans | **G^lr** [%95 GA] | Holm2 t / W | kazanan | G^m (H13, 2e-5) | ΔG | **B^lr rastgele** [GA] | **B^lr kmeans** [GA] | son loss r / k (1e-4 ↔ 2e-5) |
|---|---|---|---|---|---|---|---|---|---|---|
| SST-2 | 0.6769 | 0.6883 | +1.14 [−1.49, +3.81] | 0.91 / 0.98 | 6/10 | +2.79 | −1.65 | +0.06 [−1.26, +1.34] | **−1.59** [−3.28, −0.03] | 0.0044 / 0.0029 ↔ 0.162 / 0.146 |
| CR | 0.7524 | 0.7479 | −0.44 [−5.92, +3.55] | 0.91 / 0.98 | 5/10 | +0.56 | −1.01 | +2.07 [−0.06, +3.96] | +1.07 [−1.07, +2.99] | 0.0018 / 0.0009 ↔ 0.110 / 0.055 |

- **B̄^lr = +0.40** (4 hücre). **Ḡ^lr = +0.35** (H13'te aynı iki veri +1.67). Toplu z-Wilcoxon (20 çift) p = 0.37.
- Kalibrasyon iyileşti: ECE SST-2 0.122/0.142 → 0.052/0.054, CR 0.139/0.119 → 0.076/0.082 (r/k).
- Sınıf kayması sürüyor (kmeans − rastgele): SST-2 neg +17.8 / poz −14.9; CR neg +14.1 / poz −8.8. Bu desen H13'te de vardı.
- MPNet'e kalan açık: SST-2 −21.2 / −19.7, CR −14.5 / −15.0 puan (r/k).

### 1b.2 Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla)
| adım | koşul | bulgu | sonuç |
|---|---|---|---|
| (0) | her v × kol n = 10 | 4 × 10 | ✓ |
| (0b) | havuz_idx = ebeveyn; body_lr = 1e-4; rev, param, adım aynı; komut farkı yalnız `--body-lr` | havuz 40/40; body_lr {1e-4}; rev 1110a24; param 22 713 216; adım 40 = 40; komut farkı {`--body-lr 0.0001`}; aşama-1 regresyonu bit-bit aynı (şef: val 0.754438, preds hash E2F287B4651D) | ✓ |
| (0c) | çöküş: bir sınıfın doğruluğu < 0.05 ya da loss NaN; bir hücrede ≥ 2 çöküş → İNCELE | **0 çöküş.** Tek-koşum İHLAL'i `minilm_lr_kmeans_cr` s14 (0.5680 < 0.5765): neg 0.992, poz 0.326, pozitif tahmin oranı 0.21 (val'de poz payı 0.636), son loss 0.00097 (sonlu), tahmin sabit değil. H13'te aynı seed 0.621. | tetiklenmedi |
| (1) | tavanlar (a)–(e) | en yüksek kol 0.7524 < MPNet 0.897; G^lr < +4/+5; B^lr maks +2.07 < +15; tek koşum maks 0.808 < 0.962 | tetiklenmedi |
| **(A)** | **B̄^lr ≥ +1.0** | **+0.40** | **✗** |
| (4) | (A) sağlanmadı | — | **AYAR-BAŞARISIZ** |

**Karar: AYAR-BAŞARISIZ.** lr 1e-4, MiniLM'in duygu verilerindeki doğruluğunu yükseltmedi. Kart gereği soru yanıtlanamadı sayılır: ek lr değeri koşulmaz (M9), G^lr yalnız rapor edilir ve TEYİT/ZAYIFLATIR kararına girmez.

**Tek-koşum İHLAL'inin teşhisi (s14):** Boru hattı denetimi 40/40 temiz ((0b)). Ön-kayıtlı çöküş tanımı sağlanmadı. Koşum, kmeans kolunun bilinen negatif kaymasının uç örneği: H13'teki aynı seed de 0.621 ile kolun en düşüğüydü. Meşru bir uç değer. Eşik gevşetilmedi. Satır günlüğün arıza tablosuna yazıldı.

### 1b.3 Yorum ve H13'e etkisi
- **Loss yakınsadı, doğruluk değişmedi.** Son embedding loss 30–60 kat düştü (0.05–0.16 → 0.001–0.004). Kartın "≤ 0.05" yakınsama beklentisi sağlandı, ama B̄^lr yalnız +0.40. Yani H13'te MiniLM'in SST-2/CR'de K0'ın 17–21 puan altında kalması **eğitimin yarım kalmasından değil, gövde temsilinden** geliyor. Bu, H13 teşhisini (`beklenti-tur4b-teshis.md` §b–c: donuk MiniLM SST-2 0.647 / CR 0.681; MTEB AmazonPolarity 64.3) bağımsız bir yoldan destekliyor. Kartın mekanizma satırındaki "sürebilir" kolu da bununla uyumlu.
- **H13 kararı değişmez** (kart (4): "H13 değişmez"). Kullanıcı onaylı **TUT-bayraklı** sürer. H13b yalnız beyanı ve sınırlılığı etkiler. Makale için önerilen beyan: "MiniLM'e aktarım TREC/AG'de anlamlı (Holm4 < 0.05). SST-2/CR'de seçim farkı iki öğrenme oranında da anlamsız (2e-5: +2.79/+0.56; 1e-4: +1.14/−0.44). Bu iki veride MiniLM'in mutlak düzeyi lr 1e-4 ile de değişmedi (B̄ +0.40); açık gövde temsilinden kaynaklanıyor." Sınırlılık: "lr ızgarası (3e-4, 5e-5) ve adım artışı denenmedi."
- **Rapor (karar dışı):** G^lr, MPNet yönünde küçüldü (ΔG −1.65 / −1.01). Bu PATRON'un zayıf ↔ güçlü rejim çıpasıyla aynı yönde, ancak (A) sağlanmadığı için yorumlanmaz.
- Kırmızı bayrak: **0** (tek-koşum İHLAL teşhisle kapandı).
- Bütçe: tur4f ≈ 0.249 GPU-sa (`.done`; metrics 0.234). Plan ≤ 0.3.

## 2. H12 — kmeans + vekil-ret (`kmeansvret`, tur4a) — **UYGULANAMAZ** (kart kuralı (0); GPU koşumu yok)

*Kaynak: H12 Sonuç "Aşama 0" (`varyantlar/kmeansvret/esik.json`, `varyantlar/_ortak/denetim/secim_denetimi_tur4_<v>.json`) + GPU'suz ek bulgu: `scripts/tahlil_tur4_h12_vekil.py` → `analiz_cache/tahlil_tur4_h12_vekil.json` (CPU, önbellek gömmeleri, s10–19).*

### 2.1 Ön-kayıtlı karar
| adım | koşul | bulgu | sonuç |
|---|---|---|---|
| (0) | k_v = 0 → C_v ≡ 0, UYGULANAMAZ_v; dört veride 0 → kart UYGULANAMAZ | k_v = 0 dört veride de, hem s10–19 hem s0–9 (80/80 kmeans kümesi τ_v'nin üstünde; takas 0) | **UYGULANAMAZ** |
| (0c) | tek değişken | küme boyları = kmeans; tetiklenmeyen seed'ler kmeans ile birebir; vekil skoru ≡ vekil8 (SST-2/CR/TREC maks \|fark\| 5e−7) | ✓ (AG skor eşdeğerliği ertelenmişti, ama AG'de en düşük kmeans skoru eşiğin +8.8 puan üstünde; karar etkilenmez) |

**Karar: UYGULANAMAZ (ÖLDÜR-eşdeğeri; tetiklenmedi).** GPU harcaması 0. `tur4a` kuyruğu yazılmadı. kmeans kazanan aday olarak kalır. Tur 6'daki "H12 TUT" kolları (taze doğrulama, `kmeansvretrast`) düşer.

### 2.2 Ölçülen (val'siz) ve makale yorumu
- kmeans kümelerinin vekil skoru, rastgele 8'li aday dağılımında medyan **%88–100 yüzdelikte** (s0–19: SST-2 98.8, CR 88.1, TREC 100, AG 100). En düşük kmeans kümesi bile eşiğin +2.8 (CR) … +8.8 (AG) puan üstünde. Rastgele kümelerde τ altı oran tanım gereği %12.5. K0 s10–19'da gözlenen: SST-2 1/10, CR 3/10, TREC 2/10.
- **2×2 hücrelerinin vekil skoru (s10–19; yüzdelik medyanı):**

| hücre | SST-2 | CR | TREC | AG |
|---|---|---|---|---|
| K0 (rastgele) | 71.2 | 46.2 | 45.0 | — (önbellek dışı örnek) |
| kmeansrast (yalnız kapsama) | — | 76.2 | 81.9 | 71.9 |
| tipik8 (yalnız merkezlik) | — | 60.0 | **92.5** | 98.8 |
| kmeans (ikisi) | 99.4 | 88.8 | 100 | 100 |

  "Merkezlik vekil skorunu yükseltiyor mu?" sorusunun yanıtı: **evet.** Hem merkezlik hem kapsama skoru yükseltiyor; en yüksek skor ikisi birlikteyken çıkıyor.
- **Vekilin kör noktası (yeni, makaleye değer):** tipik8 TREC kümeleri vekil skorunda rastgele dağılımın %92.5 yüzdeliğinde. Buna karşın val doğruluğu 0.709 ile 2×2'nin en düşüğü (K0'ın 7.2 puan altı; §3). Dondurulmuş gömme + LogReg vekili tipikliği ödüllendiriyor, ama SetFit'in kontrastif ince ayarında şablon yığılmasının bedelini görmüyor. Vekil, kötü kümenin yalnız bir türünü (aykırı, etiket-belirsiz) tanıyor.
- **Makale yorumu (D4 satırı):** "kmeans kümelerinin hiçbiri vekil-ret bölgesine (rastgele adayların alt 1/8'i) düşmüyor. Merkeze-en-yakın seçim, vekilin tanıdığı kötü-küme kuyruğunu zaten boşaltıyor. Ret filtresi ek getiri sağlayamaz; kmeans'in kalan kuyruğu (CR min 0.870, TREC 0.787) vekilin göremediği türden." Bu bulgu H08 (marj filtresi kmeans kümelerinin yalnız %0.6–1.9'una dokunuyor) ve H06 (vekilin alt-kuyruk verimi ≈ 1.0) ile tutarlıdır: tipiklik, marj temizliği ve vekil-ret aynı kuyruğu hedefliyor. "Oracle-etiketli havuz" kurgusu beyan edilir (bilgi bütçesi ≈ 2000 etiket).
- Kırmızı bayrak: **0.** Öğrenilen: GPU'ya para harcamadan, aşama 0'da mekanizma düzeyinde kapanan bir kart. Önceden yazılan "P(UYGULANAMAZ) ≈ 0.45" senaryosu gerçekleşti.

## 3. H10 — `tipik8` (kümelemesiz saf tipiklik; kuyruk tur3d 39/39) — **İNCELE (kural (1) AG std tetiği) → teşhis temiz → taslak TUT-bayraklı ("kapsama gerekli")**

*Kaynak: `beklenti-tur3d-asama{1,2,3}.md` (GEÇTİ), `tek-kosum-tur3d-asama3.md` (GEÇTİ), `scripts/tahlil_tur4_h10_h13b.py`, `tahlil_tur4_h10_std.py`, `tahlil_tur4_butce.py` (TREC çeşitlilik), `tahlil_tur4_h12_vekil.py`. Yalnız val.*

### 3.0 `rakip_kos.py` tur3d sırasında değişti: tutarlılık teyidi
- Değişiklik 23:31:31'de oldu (`--body-lr`, metrics'e `body_lr`/`govde_son_loss`). **12 koşum eski kodla** (CR s10–19, TREC s10–11), **18 koşum yeni kodla** (TREC s12–19, AG s10–19) çalıştı. `body_lr` alanının varlığından ayrıldı. Yeni kodda değer 2e-5, yani varsayılan.
- Komutlar iki grupta da aynı (`--veri v --seed s --n 8 --secim tipik8 --grad-ckpt`; `--body-lr` verilmedi). `govde_adim` (CR 40, TREC 120, AG 80), `grad_ckpt` = 1, gövde rev 6cc9279 30/30 aynı.
- **Seçim:** 30/30 koşumda alt örneklem, aynı seed'li kmeans ile aynı (alt_hash, sınıf başına; kmeans seçimi alt örneklemin içinde 30/30). tipik8 kümesi önbellekten yeniden hesaplandı ve `havuz_idx` ile 30/30 birebir aynı çıktı. Bu yeniden hesap iki kod grubunu da kapsıyor.
- **Eğitim:** Yeni kodun varsayılan yolu, şefin tur4f aşama-1 regresyonunda tur4b ile bit-bit aynı (val 0.754438, preds_val hash E2F287B4651D). TREC'te eski kodlu iki koşum (0.735, 0.668), yeni kodlu sekiz koşumun aralığında (0.669–0.737). **Tutarsızlık yok.**

### 3.1 Ölçüm (s10–19, n = 10, eşli; puan)
| v | tipik8 | kmeans | **T_v** [%95 GA] | eşli t (Holm3) | Wilcoxon (Holm3) | t8 > k | − K0 | − R20 | std t8/k (oran) | std/R20 | min t8 / k / K0 | Jaccard t8 (k) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CR | 0.8947 | 0.8976 | −0.30 [−1.83, +1.27] | 0.73 (0.73) | 0.70 (0.70) | 5/10 | −0.24 | +0.46 | 0.016 / 0.016 (0.98) | 0.50 | 0.873 / 0.870 / 0.867 | **0.260** (0.074) |
| TREC | 0.7090 | 0.8129 | **−10.39** [−11.68, −9.14] | 1.0e−7 (3.1e−7) | 0.002 (0.006) | 0/10 | **−7.20** | −7.48 | 0.028 / 0.018 (1.58) | 0.87 | **0.668** / 0.787 / 0.707 | 0.248 (0.072) |
| AG | 0.8454 | 0.8614 | **−1.60** [−2.29, −0.95] | 0.0016 (0.0033) | 0.004 (0.008) | 1/10 | +2.37 | +1.64 | 0.007 / 0.011 (0.65) | **0.296** | 0.833 / 0.843 / 0.755 | 0.092 (0.023) |

- **T̄ = −4.10** (kart beklentisi −2.5 … +0.3). Toplu 30 çift z-skor Wilcoxon **p = 8.9·10⁻⁵** (yön tipik8 < kmeans; tek yönlü 4.4·10⁻⁵).
- macro-F1 (t8 / k / K0): CR 0.889 / 0.891 / 0.890 · TREC **0.682** / 0.763 / 0.736 · AG 0.843 / 0.861 / 0.819.
- ECE (t8 / k / K0): CR 0.033 / 0.047 / 0.045 · TREC 0.083 / 0.061 / 0.079 · AG **0.064** / 0.030 / 0.036 (AG'de iki kat).
- Maliyet: AG eğitim 207 s ↔ kmeans 150 s (**+%38**; kart +%0…15 bekliyordu: en tipik AG örnekleri uzun). CR +%11, TREC +%2. Seçim süresi 0.12–0.30 s (kmeans 0.36–0.70 s). VRAM maks 2280 MB.

### 3.2 2×2 merkezlik × kapsama (s10–19, val; H04 + H10 + H03b + K0)
| | kapsama yok | kapsama var (k-means bölümleme) |
|---|---|---|
| **merkezlik yok** | K0: CR 0.8970 · TREC 0.7810 · AG 0.8217 | kmeansrast (H04): 0.8820 · 0.7858 · 0.8408 |
| **merkezlik var** | **tipik8 (H10): 0.8947 · 0.7090 · 0.8454** | kmeans (H03b): 0.8976 · 0.8129 · 0.8614 |

| v | yalnız kapsama (kmeansrast − K0) | yalnız merkezlik (tipik8 − K0) | ikisi (kmeans − K0) | toplamsal tahmin | **I_v** = (kmeans − tipik8) − (kmeansrast − K0) [GA], p |
|---|---|---|---|---|---|
| CR | −1.51 | −0.24 | +0.06 | −1.75 | +1.80 [−0.89, +4.73], 0.26 |
| TREC | +0.49 | **−7.20** | +3.19 | −6.71 | **+9.91** [+7.11, +12.72], 1.1·10⁻⁴ |
| AG | +1.91 | +2.37 | +3.97 | +4.28 | −0.31 [−2.01, +1.30], 0.74 |

**Yorum:**
- **TREC: güçlü pozitif etkileşim.** Merkezlik tek başına rastgeleden 7.2 puan kötü. Kapsama tek başına +0.5. İkisi birlikte +3.2. TREC'te kmeans kazancının tamamı etkileşimden geliyor. Merkezlik, ancak k-means bölümlerinin içinde uygulandığında işe yarıyor.
- **AG: yaklaşık toplamsal** (I −0.31, anlamsız). İki bileşen ayrı ayrı yaklaşık +2 puan veriyor, birlikte +4. Hacohen 2022'nin TPCNoClust < TypiClust yönü AG'de T = −1.6 ile tekrarlandı.
- **CR: hiçbir hücre K0'dan ayrışmıyor** (hepsi ±1.5 içinde). CR'de seçim etkisi yok; H03b'deki D̄_CR +0.06 bulgusu sürüyor.
- **H04 bulgusunun düzeltilmiş okuması:** H04, "kmeans kazancının ≈%90'ı merkezlikten" sonucuna varmıştı (π̄ +0.12). Bu, kapsama *varken* merkezliğin payıdır. 2×2 gösteriyor ki merkezlik kapsamasız uygulandığında TREC'te zararlı. Makale mekanizma satırı şöyle olmalı: **"kazanç küme içi tipiklikten gelir, ama tipiklik ancak kümeleme ile birlikte işler. Kümelemesiz tipiklik çok-modlu sınıflarda alt-mod yığılmasıyla çöker."** Ī = +3.80 (3 veri). Etkileşim testi kartta "ikincil"dir; TREC'te p = 1.1·10⁻⁴, CR/AG'de anlamsız.

### 3.3 TREC'te tipiklik çöküşü — kırılım
- **Sınıf (tipik8 − kmeans, Wilcoxon):** ENTY **−20.2** (p 0.002), NUM **−14.5** (0.002), LOC **−12.9** (0.002), HUM −6.4 (0.008), ABBR −7.5 (0.11), DESC +0.7 (0.83). K0'a göre de ENTY −10.0, NUM −12.6, LOC −13.0, HUM −9.5. Yalnız DESC +6.1 (K0'a göre).
- Tahmin dağılımı DESC'e kayıyor (tipik8 %25.1 ↔ val %21.5 ↔ kmeans %19.3). ENTY ve NUM'un payı düşüyor.
- **Seçilen örneklerin çeşitliliği** (önbellekteki MPNet gömmeleri; sınıf içi 1 − ortalama ikili kosinüs; s10–19 ortalaması):

| | CR | TREC | AG |
|---|---|---|---|
| tipik8 | **0.450** | **0.556** | **0.640** |
| kmeans | 0.636 | 0.736 | 0.834 |
| kmeansrast | 0.791 | 0.807 | 0.904 |
| K0 | 0.766 | 0.790 | — (önbellek dışı 267 örnek) |

  Kapsama (sınıf havuzunun seçilen 8'e en yakın kosinüs ortalaması): tipik8 0.462 / 0.406 / 0.287 ↔ kmeans 0.487 / 0.428 / 0.314. Burada tipik8, kmeansrast ve K0'dan yüksek; "kapsama" ölçüsü merkez-yakınlığı ödüllendiriyor, çeşitlilik ölçüsü ayırt ediyor.
- **TREC sınıf başına çeşitlilik (t8 ↔ k):** DESC 0.64 ↔ 0.83, ENTY 0.62 ↔ 0.81, NUM 0.58 ↔ 0.74, LOC 0.48 ↔ 0.68, HUM 0.51 ↔ 0.67, ABBR 0.50 ↔ 0.69.
- **Şablon yığılması** (seçilen soruların ilk iki kelimesi; 80 örnek/sınıf): NUM'da "how many" payı **%86** (kmeans %45), DESC'te "what is" **%76** (%39), HUM'da "who was" %48 (%28), LOC'ta "what u.s." %39 (kmeans'te en sık kalıp "what is", %24). Örnek, s10 LOC: "What U.S. city's skyline boasts the Gateway Arch?", "What U.S. state lived under six flags?", "What U.S. city is known as The Rubber Capital…". Sınıf merkezi baskın soru kalıbının üstüne düşüyor. Sekiz örnek tek bir alt-tipe yığılıyor ("kaç tane", "hangi ABD şehri"); "ne zaman / yıl", "ülke / dağ" gibi diğer alt-tipler temsil edilmiyor. Sonuçta NUM/LOC/ENTY'nin geri kalanı kayboluyor.
- **Seed bağlılığı:** Seed'ler arası Jaccard TREC 0.248, CR 0.260, AG 0.092 (kmeans 0.07 / 0.07 / 0.02). Aynı seed'li kmeans kümesiyle kesişim TREC 8.8/48, CR 1.7/16, AG 2.8/32.
- Literatür uyumu: PATRON (Yu 2023 Tablo 3/4) TPC ağırlıklı seçimde TREC −7.0 / −9.9 bildiriyor. Bizdeki −7.2 (vs K0) ve −10.4 (vs kmeans) bu aralıkta. Kartın TREC beklentisi (−4 … 0) bu çıpanın üst ucuna göre fazla iyimser kalmıştı.

### 3.4 Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla)
| adım | koşul | bulgu | sonuç |
|---|---|---|---|
| (0) | n = 10 her v | 3 × 10 | ✓ |
| (0b) | alt örneklem = ebeveyn | 30/30 (alt_hash; kmeans ⊂ alt; seçim yeniden hesap birebir) | ✓ |
| (0c) | ort. Jaccard > 0.25 → o veride std/kuyruk iddiası geçersiz; birebir aynı küme → R5 | **CR 0.260 > 0.25 → CR std/min iddiası geçersiz** (karar engellenmez); TREC 0.248, AG 0.092; birebir aynı küme yok (maks 0.45) | ✓ (CR kaydı) |
| (1) | T_v > +3 / CR ≥ 0.909 / AG ≥ 0.880 / TREC − R20 > +4 / std(t8)/std(R20) < 0.30 (Jaccard ≤ 0.25 ise) | T_v maks −0.30; CR 0.8947; AG 0.8454; TREC − R20 −7.48; std/R20 CR 0.50 (Jaccard muafiyeti zaten), TREC 0.87, **AG 0.296 < 0.30, Jaccard 0.092 ≤ 0.25** | **✗ İNCELE (AG std)** |
| (2) TUT | T̄ ≤ −0.75 ∧ toplu z-Wilcoxon p < 0.05 (tipik8 < kmeans) | −4.10; p = 8.9e−5; yön ✓ | **sağlanıyor** |
| (3) ÖLDÜR | T̄ ≥ −0.25 | — | sağlanmıyor |

**Karar: İNCELE (kural (1), AG std tetiği).** (1), (2)'den önce gelir.

**Teşhis (kartın sırasıyla: önce uygulama, sonra sızıntı; `tahlil_tur4_h10_std.py`):**
1. Uygulama: alt örneklem ebeveynle aynı ve seçilenler alt örneklemin merkeze en yakın 8'i. 30/30 doğrulandı (§3.0).
2. Sızıntı: seçilen ∩ val (normalize metin) AG 0/320, CR 0/160, TREC 0/480.
3. Tetiğin yönü: std tetiği, "görülmemiş kadar iyi" bir sonucu (yapay kararlılık, sızıntı) yakalamak için kondu. AG'de tipik8'in ortalaması kmeans'ten 1.6 puan **düşük**, R20'nin yalnız 1.6 üstünde. Sızıntı imzası yok.
4. Oranın kırılganlığı: oran 0.296 ve bootstrap %95 GA [0.15, 0.55], yani eşik GA'nın içinde. Oran R20'nin tek uç kümesine duyarlı (K0 s14 = 0.755). Bu küme hariç tutulunca oran 0.41. kmeans'in kendi AG oranı 0.46 (H03b'de tetiklenmedi).
5. Mekanizma: tipiklik AG'de seçim kaynaklı varyansı kaldırıyor. Kalan tek rastgelelik %50 alt örneklem (m = 1000 / ≈ 5000) ve eğitim seed'i; seçilenler hep sınıf merkezinin yakınında. Bu, kartın "Deterministik strateji tuzağı" bölümünde öngörülen etkinin, Jaccard düşük kalsa da (farklı ama eşdeğer tipik örnekler) ortaya çıkmasıdır.

→ **KOD/PROTOKOL HATASI YOK.** Bayrak açıklanıyor. **Teşhis sonrası karar taslağı: "TUT-bayraklı (kapsama gerekli)".** Ön-kayıtlı (2) sağlanıyor, (1) bayrağı teşhisle kapandı. Eşik gevşetilmedi. Bayrak makalede beyan edilir: "AG'de tipik8 std'si R20'nin 0.30'u; düşük ortalamayla birlikte, sızıntısız." H13 emsaline göre karar kullanıcınındır. *Gece yetkisiyle bu taslakla ilerlendi (kart Sonuç'u ve günlük bu taslağı "kullanıcı teyidi bekler" notuyla taşır).* (3+) tetiklenmedi, dolayısıyla tur 6'daki "tipik8 s0–9 taze" kalemi **düşer**.

### 3.5 Kırmızı bayrak ve beklenti sapmaları
- **Bayrak 1:** (1) AG std tetiği. Yukarıdaki teşhisle kapandı.
- **Beklenti sapması (bayrak değil):** TREC T = −10.4, kartın −4 … 0 aralığının dışında; yön aynı, büyüklük fazla. Mekanizma ölçüldü (§3.3: şablon yığılması, çeşitlilik 0.74 → 0.56, ENTY/NUM/LOC çöküşü). Büyüklük literatür çıpasının (PATRON TPC TREC −7/−10) içinde. Beklentinin tersi değil, bu yüzden İNCELE açmaz.
- **Ödünleşim (I-grubu):** AG'de ECE iki kat (0.030 → 0.064), eğitim süresi +%38. CR'de sınıf kayması: neg +4.3 (p 0.031), poz −2.9.
- (0c) CR kaydı: CR'de std/min karşılaştırması "yarı-deterministik" sayılır, raporlanmaz.

**Öğrenilen:** Kapsama gerekli. Kümelemesiz saf tipiklik kmeans'ten 4.1 puan geride (TREC −10.4, AG −1.6, CR ≈ 0) ve TREC'te rastgeleden bile 7.2 puan kötü. Neden: sınıf merkezi baskın soru kalıbına oturuyor ("how many", "what U.S. …") ve 8 örnek tek alt-tipe yığılıyor. kmeans'in kazancı merkezlik × kapsama etkileşimi: TREC'te tamamen etkileşimden, AG'de yaklaşık toplamsal. H04'ün "kazancın %90'ı merkezlikten" okuması "kapsama altında" koşuluyla yazılmalı. Vekil skoru bu çöküşü görmüyor (§2.2).

## 4. H16 — vekil8 taze-seed (tur4d 40/40; H02 kapanışı) — **TUT (kural (2), H02 A yolu)**

*2026-10-05 · Kaynak: `beklenti-tur4d-asama3.md` (GEÇTİ), `tek-kosum-tur4d-asama3.md`, `scripts/tahlil_tur4_h16_h15.py` → `analiz_cache/tahlil_tur4_h16_h15.json`. Yalnız val. Ayrıntılı tablo: H16 Sonuç.*

### 4.1 Ölçüm (n = 10 eşli seed, s10–19; puan)
| v | vekil8 | K0 | **Δ_v** [boot %95] | t (Holm4) | W (Holm4) | Δ^R_v | std/R20 | p_std / p_min | min v8 / K0 |
|---|---|---|---|---|---|---|---|---|---|
| SST-2 | 0.8983 | 0.8891 | +0.92 [+0.06, +2.02] | 0.116 (0.349) | 0.250 (0.609) | +1.25 | 0.40 | 0.008 / 0.000 | 0.890 / 0.851 |
| CR | 0.9033 | 0.8970 | +0.62 [−1.51, +2.25] | 0.563 (1.000) | 0.203 (0.609) | +1.32 | 0.67 | 0.460 / 0.500 | 0.852 / 0.867 |
| TREC | 0.7795 | 0.7810 | −0.15 [−3.75, +3.19] | 0.938 (1.000) | 1.000 (1.000) | −0.43 | 0.89 | 0.286 / 0.500 | 0.735 / 0.707 |
| AG | 0.8457 | 0.8217 | +2.40 [+0.89, +4.02] | 0.020 (0.079) | 0.020 (0.078) | +1.67 | 0.58 | 0.052 / 0.005 | 0.820 / 0.755 |

- **Δ̄_taze = +0.947**, Δ̄^R = +0.950, toplu z-Wilcoxon (40 çift) **p = 0.011**, kazanılan 24/40.
- AG'de K0'ın s14 uç kümesi (0.755) hariç tutulunca Δ_AG +1.94. n = 20 (s0–19 ↔ R20): Δ̄ +1.01; s0–9'da +1.06, s10–19'da +0.95. Büzülme yok.
- Ek tanı (karar değil): s10–19 adaylarının %19.1'i (61/320) τ_v altında; beklenen %12.5, binom p = 0.0009. Yani H12'nin τ_v'si örneklem dışında biraz yüksek kalibre. Bu, H12'nin UYGULANAMAZ kararını değiştirmez. Seçilen kümelerin hiçbiri τ altında değil. Seçilen skor ↔ val ρ havuzlanmış +0.23 (p 0.16); bu, aralık kısıtlaması (H06).
- Sınıf kırılımı: TREC ENTY +6.8 (H06'daki üst kuyruk kazancıyla aynı sınıf), AG Business +8.3. ECE ve macro-F1'de bedel yok.

### 4.2 Ön-kayıtlı karar
| adım | koşul | bulgu | sonuç |
|---|---|---|---|
| (0) | n = 10 × 4 | 40/40 | ✓ |
| (1) | Δ_v > +3 / CR ≥ 0.909 (kullanıcı onaylı; 0.904'ün de altında) / AG ≥ 0.880 / std/R20 < 0.30 | maks +2.40; 0.9033; 0.8457; min 0.40 | tetiklenmedi |
| (2) TUT | Δ̄_taze ≥ +0.5 ∧ ∀v Δ_v > −1.0 ∧ toplu p < 0.05 | +0.947; min TREC −0.15; p = 0.011 | **sağlanıyor** |

**Karar: TUT → H02 TUT (A yolu).** Kırmızı bayrak: 0. Veri başına Holm4 < 0.05 olan veri yok, bu yüzden iddia toplu düzeyde kurulur. TREC'te etki yok. Bilgi bütçesi (≈ 2000 havuz etiketi) beyan edilir.

**kmeans ile kıyas (rapor):** vekil8 − kmeans, s10–19 eşli: SST-2 +1.27 (p 0.005, düzeltmesiz), CR +0.56, TREC −3.34 (p 0.023), AG −1.57 (p 0.023); ortalama **−0.77**.

**Öğrenilen:** Vekil argmax'ının ortalama kazancı (≈ +1 puan) taze seed'de büzülmeden tekrarlandı. Mekanizma, kötü kümeden kaçınmak (H06). Vekil ve kmeans birbirini tamamlıyor: vekil duygu verilerinde, kmeans konu ve soru tipi verilerinde güçlü. Veri başına strateji seçimi val'e dayalı bir seçim olacağı için yapılmaz.

## 5. H15 — varyans ayrıştırması (tur4e 40/40) — **TUT ("kmeans seçim varyansını azaltır")**

*2026-10-05 · Kaynak: `beklenti-tur4e-asama{1,2,3}.md` (GEÇTİ), `scripts/tahlil_tur4_h16_h15.py`. Ayrıntılı tablo: H15 Sonuç.*

| kol | v | σ_eğitim | σ_toplam | σ_seç | **π_seç** [%90 GA] |
|---|---|---|---|---|---|
| rastgele | CR | 0.0090 | 0.0182 | 0.0159 | 0.76 [0.18, 1.00] |
| rastgele | TREC | 0.0076 | 0.0426 | 0.0419 | 0.97 [0.92, 0.99] |
| rastgele | AG | 0.0067 | 0.0303 | 0.0295 | 0.95 [0.82, 1.00] |
| kmeans | CR | 0.0041 | 0.0160 | 0.0155 | 0.94 [0.84, 1.00] |
| kmeans | TREC | 0.0074 | 0.0177 | 0.0161 | 0.82 [0.57, 1.00] |
| kmeans | AG | 0.0063 | 0.0112 | 0.0093 | 0.68 [0.33, 0.99] |

- **R_seç = 0.188**, %90 GA [0.10, 0.42]. Veri başına: CR 0.95, TREC 0.15, AG 0.10. σ_eğitim oranı (k/r): CR 0.45, TREC 0.97, AG 0.94.
- Kart kuralı: (0) 18 küme × 3 ✓; (0b) bayraklar (a)–(d) yok. (a) preds 18/18 farklı. (b) regresyon 3/3 bayt düzeyinde aynı. (c) yok. (d) havuz_idx 18/18 aynı. (2) R_seç ≤ 0.5 ∧ üst sınır < 1.0 → **TUT.** Kırmızı bayrak: 0.
- Rapor kuralları: π_seç(rastgele) ≥ 0.5 → 3/3 ✓. σ_eğitim oranı [0.5, 2] içinde → TREC ✓, AG ✓, CR ✗ (0.45). kmeans'te π_seç ≈ 0 olan veri yok.
- Beklenti sapması (yön aynı): eğitim gürültüsü kartın beklentisinden küçük (0.4–0.9 puan ↔ 0.8–1.5). İki kolda da varyansın çoğu seçimden geliyor.
- **Öğrenilen:** 8-shot SetFit'te seed varyansı esas olarak "hangi 8 örnek" sorusundan geliyor (%76–97). kmeans bu bileşeni TREC/AG'de %85–90 azaltıyor, CR'de azaltmıyor. kmeans'te kalan varyans da çoğunlukla seçimden geliyor (alt örneklem ve başlatma). Bu bileşen tur5c'deki H11'in hedefi.

## 6. Tur 4 bütçe ve durma sayacı — **KESİN**

### 6.1 Gerçekleşen (GPU-sa; `.done sure_sn` duvar saati)
| kalem | GPU-sa |
|---|---|
| Tur 3 sonu kullanılan (tahlil-tur3 §8.4) | 15.25 |
| tur3e (H07 onay kolu, 10) | 0.566 |
| tur4a (H12) | 0 (yalnız CPU aşama 0) |
| tur4b (H13, 91) | 0.765 |
| tur3d (H10, 39) | 1.438 (plan ×1.14) |
| tur4f (H13b, 42) | 0.249 |
| **tur4d (H16, 40)** | **1.123** (4043 s, şef kaydı; koşum `.done` toplamı 3881 s = 1.078; fark kuyruk yükü) — plan 1.14 |
| **tur4e (H15, 40)** | **1.271** (4577 s, şef kaydı; `.done` toplamı 4415 s = 1.226) — plan 1.25 |
| **Tur 4 toplam (tur3e dahil)** | **≈ 5.41** (plan tur 4 beklenen 4.95 + tur3e ≈ 0.6 = 5.55; oran 0.98) |
| **Kullanılan toplam** | **≈ 20.66 / 28** |
| **Kalan (tur5a başı)** | **≈ 7.34** |

Muhafazakâr olmak için şef kaydı (4043 / 4577 s) esas alındı. tur5a koşuyor; şu ana dek 4 koşum, 0.037 GPU-sa.

### 6.2 Kalan plan (tur 5 + K5)
| kalem | beklenen | üst | ×1.14 senaryosu |
|---|---|---|---|
| tur5a (H14 AG+TREC, 86) | 4.02 | 4.23 | 4.58 |
| tur5b (H14 CR, 40) | 0.61 | 0.64 | 0.70 |
| tur5c (H11, 39) | 1.24 | 1.30 | 1.41 |
| K5 yedeği (A+ ≈ 0.23 + reaper/yeniden koşum payı) | 0.80 | 0.80 | 0.80 |
| **Toplam** | **6.67** | **6.97** | **7.49** |
| **Bakiye (7.34 −)** | **+0.67** | **+0.37** | **−0.15** |

- Beklenen ve üst senaryoda paket sığıyor. ×1.14 senaryosunda (tur3d emsali) 0.15 açık oluşuyor. Bu durumda ön-kayıtlı sıra uygulanır (tur4-plan §4): **önce tur5c H11 düşer.**
- Bekçi eşikleri:
  - tur5b'den önce: gerçek kalan − 0.80 ≥ 0.64.
  - tur5c'den önce: gerçek kalan − 0.80 ≥ 1.30.
  - **Kritik nokta:** tur5a bittiğinde kalan < 2.74 (0.80 + 0.64 + 1.30) ise H11 düşer. tur5a ×1.14 gerçekleşirse kalan 2.76 olur; sınırda.
- **Tur 6: tetiklenen kol yok.** H12 UYGULANAMAZ, H10 (3+) değil, H08 ÖLDÜR, H16'nın ablasyon/tur 6 kolu yok. Bakiye (≤ 0.67) bir taze doğrulamaya yetmez. Tur 5 bitince doğrudan K5'e geçilir.

### 6.3 Durma sayacı (tahlil-tur1 §7 tanımı: turun performans kartının Δ̄'si kendi ebeveynine/kontrolüne karşı ≥ 0.5 ise sıfırlanır)
| Tur | En iyi Δ̄ (kart) | ≥ 0.5? | Sayaç (gevşek; tahlil-tur1 tanımı) | Katı okuma ("en iyi val ortalamasında artış") |
|---|---|---|---|---|
| 1 | +1.95 (H03) | evet | 0/2 | 0/2 |
| 2 | +1.72 (H03b) | evet | 0/2 | 1/2 |
| 3 | +0.35 (H07) | hayır | 1/2 | 2/2 |
| **4** | **+0.947 (H16 Δ̄_taze, vs K0)**; H12 tetiklenmedi (Δ yok) | **evet** | **0/2 (sıfırlandı)** | **2/2 sürüyor** (en iyi val ortalaması kmeans'te sabit: vekil8 − R20 +0.95 < kmeans +1.72) |

- **Tahlil-tur1 tanımıyla tur 4 sonu durma sayacı 0/2.**
- Şeffaflık: H16 bir kapanış kartı ve kontrolü K0 (rastgele), mevcut en iyi değil. Gevşek okuma bu yüzden sıfırlanıyor; katı okumada tur 2'den beri yeni bir en iyi yok.
- **Kullanıcı kararı (2026-10-04): tur 5 her durumda koşulur, sonra K5.** İki okuma da zamanlamayı değiştirmiyor. Tur 5'in kartları (H14 protokol/ölçekleme, H11 ablasyon) performans kartı değil; K5 tur 5'ten sonra gelir.

## 7. Tur 4 KAPANIŞI — genel özet

*2026-10-05, tur4d ve tur4e bitti. Tur 4'te açık kart kalmadı. Tur 5 (tur5a) koşuyor.*

### 7.1 Kart kararları (tur 4)
| Kart | Ne | Ebeveyn | Ana ölçüm | Karar | Bayrak |
|---|---|---|---|---|---|
| H12 | kmeans + vekil-ret | kmeans | k_v = 0 (4 veri, s0–19) | **UYGULANAMAZ** (GPU 0) | 0 |
| H13 | MiniLM gövdesi (seçim MPNet) | K0 / kmeans | Ḡ^m +2.64 (p 5.7e−5) | **İNCELE → TUT-bayraklı** (kullanıcı onaylı) | 2 (teşhisle kapandı) |
| H13b | MiniLM lr 1e-4 | H13 kolları | B̄^lr +0.40 | **AYAR-BAŞARISIZ** (H13 değişmez) | 0 (tek-koşum İHLAL teşhisle kapandı) |
| H10 | tipik8 (kümelemesiz tipiklik) | kmeans | T̄ −4.10 (TREC −10.4) | **İNCELE → taslak TUT-bayraklı ("kapsama gerekli")**, *kullanıcı teyidi bekler* | 1 (kapandı) |
| H16 | vekil8 taze-seed | K0 | Δ̄_taze +0.947 (p 0.011) | **TUT → H02 TUT** | 0 |
| H15 | varyans ayrıştırması | K0 / kmeans s10–12 | R_seç 0.188 [0.10, 0.42] | **TUT** | 0 |

Tur 4 kırmızı bayrak toplamı 3; üçü de teşhisle kapandı ve hiçbirinde kod/protokol hatası çıkmadı. Eşik gevşetilmedi.

### 7.2 Kazanan tablosu (s10–19 taze seed, val; R20 dondurulmuş taban)
| strateji | SST-2 | CR | TREC | AG | ort − R20 (puan) | durum |
|---|---|---|---|---|---|---|
| R20 (taban) | 0.8858 | 0.8901 | 0.7838 | 0.8290 | — | — |
| K0 rastgele_taze | 0.8891 | 0.8970 | 0.7810 | 0.8217 | ≈ 0.00 | kontrol |
| **kmeans** (H03b) | 0.8856 | 0.8976 | **0.8129** | **0.8614** | **+1.72** | **KAZANAN** (n=20: +1.83; TREC/AG Holm4 < 0.01) |
| vekil8 (H16) | **0.8983** | **0.9033** | 0.7795 | 0.8457 | +0.95 | **ikinci aday** (TUT; bilgi bütçesi ≈ 2000 etiket) |
| kmeanstemiz (H08) | 0.8861 | 0.8991 | 0.8134 | 0.8651 | +1.88 | ÖLDÜR (C̄ +0.16, p 0.18) |
| temiz10 (H07) | 0.8900 | 0.8973 | 0.7746 | 0.8408 | +0.35 | TUT yalnız AG kuyruğu |

- **Kazanan: kmeans tek başına.** vekil8 ikinci aday: ortalama kazancı doğrulandı (H16 TUT), ama kmeans'in yaklaşık yarısı kadar (+0.95 ↔ +1.72). Doğrudan kıyasta TREC ve AG'de kmeans'ten anlamlı biçimde kötü (−3.34 / −1.57, p 0.023), SST-2'de iyi (+1.27). Ayrıca farklı bir bilgi bütçesi kullanıyor (oracle-etiketli havuz), yani "8 etiket" koşulunda kmeans ile eşit şartlarda değil.
- **Makale konumu:** ana satır kmeans. vekil8, "havuz etiketi kullanan üst-sınır/vekil" bloğunda ayrı satır olarak yer alır. kmeanstemiz kazanan olarak seçilmez (ek bileşen getirmedi; kazananın laneti riski). Veri başına en iyi strateji seçimi yapılmaz.
- K5 ana tablosu tur 3'ten bu yana değişmedi.

### 7.3 Ablasyon ağacı (val, s10–19; ebeveyn → kol: etki)
```
rastgele (K0/R20)
├─ KAPSAMA × MERKEZLİK (2×2; H04, H10, H03b)
│   ├─ yalnız kapsama   kmeansrast  CR −1.51 · TREC +0.49 · AG +1.91         (vs K0)
│   ├─ yalnız merkezlik tipik8      CR −0.24 · TREC −7.20 · AG +2.37         (vs K0)  → "kapsama gerekli"
│   └─ ikisi            kmeans      CR +0.06 · TREC +3.19 · AG +3.97         (vs K0)  → KAZANAN
│        etkileşim I_v: CR +1.80 (ns) · TREC +9.91 (p 1e−4) · AG −0.31 (≈ toplamsal)
├─ FİLTRELER / VEKİLLER
│   ├─ marj filtresi   temiz10 (H01 TUT; H05 işaretli örnek; H07 AG kuyruğu DOĞRULANDI) Δ̄_taze +0.35
│   │    └─ kmeans + marj   kmeanstemiz (H08 ÖLDÜR, C̄ +0.16): kmeans seçimleri filtreye %0.6–1.9 takılıyor
│   ├─ vekil argmax    vekil8 (H02/H16 TUT, Δ̄_taze +0.95) ↔ anti-vekil vekil8min (H06, −3.45 vs R20)
│   │    └─ kmeans + vekil-ret  kmeansvret (H12 UYGULANAMAZ): kmeans kümeleri τ'nun 2.8–8.8 puan üstünde
│   └─ belirsizlik     belirsiz4 BT (H09 ÖLDÜR, Δ̄ −0.76)
├─ GÖVDE (seçim sabit, eğitim gövdesi değişir)
│   ├─ MiniLM          H13 TUT-bayraklı: Ḡ^m +2.64 (TREC/AG anlamlı; SST-2/CR gövde zayıf, −17…−21 puan)
│   └─ MiniLM lr 1e-4  H13b AYAR-BAŞARISIZ: açık gövde temsilinden
├─ VARYANS (H15 TUT): rastgele π_seç 0.76–0.97; kmeans σ²_seç'i TREC/AG'de %85–90 azaltır (R_seç 0.19)
└─ tur 5 (koşuyor/bekliyor): H14 N ∈ {4, 16} (ölçekleme; protokol, onaylı) · H11 alt örneklemsiz kmeans (H03 (b))
```
- Mekanizma cümlesi (makale): "Kazanç küme içi tipiklikten gelir, ancak tipiklik yalnız k-means bölümleme ile birlikte işler. Marj filtresi ve vekil-ret aynı kötü-küme kuyruğunu hedefler ve kmeans bu kuyruğu zaten boşaltır. Seçim kazancı gövdeye aktarılır; gövdenin mutlak düzeyi ise görev türüne bağlıdır."
- Eksik kalan ablasyon: H03 (b) alt örneklem etkisi (H11, tur5c; bütçe bekçisine bağlı). H13 (a) `minilm_kmeansoz` koşulmadı (TUT-bayraklı durumda isteğe bağlıydı).

### 7.4 Tur 4 S / D / I
- **S (uygulama): YEŞİL.** Tur 4'te 236 tam koşum (H13 80, H13b 40, H10 30, H16 40, H15 36, H07 onay 10) ve ayrıca aşama koşumları. Bit düzeyinde regresyonlar: tur4b MPNet, tur4f aşama 1, tur4e 3/3. Seçim denetimleri 30/30, 40/40, 80/80, 18/18. Test kilidi korundu: bu tahlilde `*_kilitli*` ve `test.parquet` açılmadı.
- **D (davranış):** Seçim varyansı baskın (H15). kmeans bu varyansı ve ortalamayı çok-modlu verilerde (TREC/AG) iyileştiriyor. Vekil argmax ortalamayı daha az ve duygu verilerinde iyileştiriyor. Tipiklik kapsamasız çöküyor.
- **I (iddia):** Kurulabilir: "kmeans kazanan" (değişmedi), "kazanç merkezlik × kapsama" (H10), "seçim kazancı gövdeye aktarılır" (H13, bayraklı), "kmeans seçim varyansını azaltır" (H15, TREC/AG), "vekil argmax ortalamayı ≈ +1 artırır" (H16, toplu). Kurulamaz: "vekil8 ≥ kmeans", "kmeans CR'de varyans azaltır", "kmeans duygu verilerinde kazanç sağlar".

### 7.5 Kullanıcı teyidi gerekenler (gece yetkisiyle önerilen seçenekle ilerlendi)
1. **H10 "TUT-bayraklı (kapsama gerekli)"** (İNCELE sonrası taslak; §3.4).
2. **H16 CR tavanı 0.909**: kullanıcı onaylıydı. CR 0.9033 iki tavanın da altında kaldığı için karar tavan seçiminden bağımsız. Teyit gerekmez, bilgi notu.
3. **Durma sayacı okuması:** gevşek 0/2, katı 2/2. Kullanıcı kararı gereği iki okuma da sonucu değiştirmiyor; tur 5 → K5.
4. **K5 test yöntemi ve açılacak kollar:** `sonuclar/k5-hazirlik.md` (test kilidi gece yetkisinin dışında).
