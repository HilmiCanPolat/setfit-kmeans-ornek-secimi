# Hata Analizi — SetFit rastgele N=8 baseline (K3.5)

*2026-10-03 · deney-tahlilci, mod HATA-ANALİZİ · girdi: 40 baseline koşumu (`runs/*_baseline_{sst2,cr,trec,agnews}_s{0..9}`),
yalnız **val** (test kilidi korundu; `test_kilitli.*` okunmadı).*

**Tekrar üretim (bu dosyadaki her sayı aşağıdaki çıktılardan):**
- `scripts/analiz_gomme.py` → eğitim-öncesi gövde gömmeleri (`paraphrase-mpnet-base-v2` @`6cc9279`, L2-normalize);
  referans = havuzun 2000'lik sabit-seed (1234) alt örneklemi; + tüm seçilen örnekler + val → `sonuclar/analiz_cache/gomme_<veri>.npz`.
- `scripts/analiz_hata_kirilim.py --detay` → `sonuclar/hata-kirilim.csv` + `analiz_cache/hata_kirilim_cikti.txt`
  (K5'te kazanan için `--varyant <ad>` ile aynı betik → önce/sonra; rol dosyasındaki `hata_kirilim.py`'nin karşılığı).
- `scripts/analiz_cr_s8.py` → `analiz_cache/cr_s8_cikti.txt` (CR s8 tanısı, vekil sıralaması, sınıf payları).

Özellik tanımları (seçilen 8×C kümesi için; hepsi eğitim-öncesi gömme uzayında, **yalnız havuz** bilgisiyle):
`tipiklik` = örneğin kendi sınıfının havuz merkezine kosinüsü · `marj` = kendi merkez − en yakın diğer merkez ·
`yogunluk` = referanstaki 10-NN ort. kosinüs (düşük = aykırı) · `knn_ayni_oran` = 10-NN'de aynı etiket payı (<0.5 → etiket
gürültüsü/belirsizlik şüphesi; `n_knn_uyumsuz` bunların sayısı) · `cesitlilik_ic` = sınıf içi ort. ikili kosinüs uzaklığı ·
`kapsama` = referans noktalarının aynı sınıftan seçilene en yüksek kosinüsünün ortalaması (`_min_sinif` = en kötü sınıf) ·
`merkez_ayrim` = seçilen sınıf merkezleri arası 1−kos · `merkez_hiza` = seçilen sınıf merkezi ↔ havuz sınıf merkezi kosinüsü ·
`vekil_lr_havuz` = seçilen kümeyle **dondurulmuş** gömmeler üzerinde LogReg → havuz referansında (seçilenler hariç) doğruluk
(seçim stratejisine açık, val görmez) · `tani_lr_val` = aynı LogReg'in val doğruluğu (**yalnız tanı**; strateji girdisi olamaz).

---

## 0. Ön denetimler
- **Sınıf dengesi:** `secim.json:sinif_basina` 40/40 koşumda her sınıf için tam 8 (`dengeli` = 10/10 her veri setinde).
  → Literatür çıpasının (§5 "kritik bulgu") tespiti **doğrulandı**: "sınıf-dengeli zorunlu seçim" baseline'ın kendisidir;
  ayrı bir kol olarak koşulursa Δ ≡ 0 (plasebo). Anlamlı karşıtlık ancak (a) *önsel-orantılı (tabakalı) bütçe dağıtımı*
  veya (b) etiketten bağımsız seçim ile kurulabilir (bkz. Z2).
- `preds_val.csv`'den yeniden hesaplanan doğruluk = `metrics.json:val_accuracy` (40/40, `acc_kontrol`). Seçilen
  örneklerin etiketleri `pool.parquet` ile birebir (assert).
- **Küçük tutarsızlık (düzeltme önerisi):** `replikasyon.md` SST-2 std'yi 0.0164, TREC std'yi 0.0186 yazıyor; aynı 10
  değerden (`beklenti-k3-baseline-v3-asama3.md` satır 6 ile aynı) örneklem std'si **0.0161 / 0.0189** (ort. 0.8824 / 0.7866).
  Kapı kararını etkilemez (ikisi de kapısız SARI), ama makaleye 0.0161/0.0189 girmeli.

## 1. Seed (= seçilen küme) varyansı

| Veri | ort | std | min | max | aralık | en kötü seed (z) | en kötü hariç ort ± std |
|---|---|---|---|---|---|---|---|
| SST-2 | 0.8824 | 0.0161 | 0.8532 | 0.9002 | 0.0470 | s3 (−1.82) | 0.8857 ± 0.0131 |
| CR | 0.8831 | **0.0401** | **0.7781** | 0.9142 | **0.1361** | **s8 (−2.62)** | 0.8948 ± 0.0167 |
| TREC-6 | 0.7866 | 0.0189 | 0.7593 | 0.8190 | 0.0597 | s1 (−1.44) | 0.7896 ± 0.0173 |
| AG News | 0.8362 | 0.0157 | 0.8030 | 0.8590 | 0.0560 | s2 (−2.11) | 0.8399 ± 0.0112 |

- CR std'sinin yarıdan fazlası tek bir kümeden: s8 çıkarılınca 0.0401 → 0.0167 (literatür 0.019 ile uyumlu).
  AG News'te s2 çıkarılınca 0.0157 → 0.0112. **Varyans, simetrik gürültüden çok sol kuyruktaki "kötü küme" olaylarından geliyor.**
- Ölçek: seed aralığı 4.7–13.6 puan; literatür §5'teki seçim stratejisi kazançları (+0.5…+2) bu aralığın çok altında.

### En kötü 2 / en iyi 2 seed (seçilen küme özellikleri)
| Veri | seed | val_acc | marj_ort | n_knn_uyumsuz | çeşitlilik | kapsama | merkez_hiza | vekil_lr_havuz |
|---|---|---|---|---|---|---|---|---|
| SST-2 | s3 / s1 (kötü) | 0.8532 / 0.8635 | 0.071 / 0.114 | 3 / 1 | 0.725 / 0.700 | 0.409 / 0.413 | 0.845 / 0.863 | **0.762** / 0.787 |
| SST-2 | s9 / s6 (iyi) | 0.8956 / 0.9002 | 0.127 / 0.067 | 1 / 3 | 0.750 / 0.771 | 0.422 / 0.394 | 0.863 / 0.850 | 0.847 / 0.792 |
| CR | s8 / s9 (kötü) | 0.7781 / 0.8609 | **0.072** / 0.116 | **4** / 1 | 0.748 / 0.808 | 0.387 / 0.396 | **0.787** / 0.815 | **0.701** / 0.819 |
| CR | s0 / s5 (iyi) | 0.9112 / 0.9142 | 0.092 / 0.149 | 1 / 1 | 0.787 / 0.748 | 0.400 / 0.402 | 0.822 / 0.816 | 0.810 / 0.856 |
| TREC | s1 / s2 (kötü) | 0.7593 / 0.7649 | 0.085 / 0.062 | 14 / 23 | 0.764 / 0.796 | 0.368 / 0.353 | 0.841 / 0.803 | 0.570 / 0.564 |
| TREC | s9 / s5 (iyi) | 0.8116 / 0.8190 | 0.065 / 0.075 | 19 / 18 | 0.781 / 0.786 | 0.362 / 0.373 | 0.825 / 0.827 | 0.569 / 0.585 |
| AG News | s2 / s8 (kötü) | 0.8030 / 0.8210 | 0.119 / 0.153 | 7 / 2 | 0.906 / 0.896 | 0.255 / 0.252 | 0.710 / 0.710 | 0.739 / 0.753 |
| AG News | s1 / s9 (iyi) | 0.8500 / 0.8590 | 0.135 / 0.131 | 5 / 1 | 0.893 / 0.906 | 0.248 / 0.247 | 0.718 / 0.675 | 0.748 / 0.752 |

Okuma: SST-2 ve CR'de en kötü seed, eğitim-öncesi vekil doğrulukta da **en düşük** (sıra 1/10). TREC ve AG News'te
iyi/kötü kümeler bu özelliklerle ayrılmıyor (farklar seed içi dağılımın içinde).

### CR seed 8 teşhisi (0.7781; diğer 9 seed ort. 0.8948 → kayıp 11.7 puan)
1. **Eğitim arızası değil:** `stdout.log` gövde kaybı 0.169 (adım 1) → 0.0066 (adım 40) normal iniş; 40 adım, 41.3 s,
   2112 MB — diğer CR koşumlarıyla aynı rejim.
2. **Karar yanlılığı:** pozitif tahmin oranı **0.485** (val gerçek 0.636; diğer seed'ler 0.577–0.704). Sınıf doğruluğu
   negatif 0.902 / **pozitif 0.707** (pozitifin 10-seed ort. 0.901, std 0.078 — CR'nin en oynak alt-grubu).
   Val'de oracle eşikle (yalnız tanı) doğruluk 0.861'e çıkıyor → **11.7 puanlık kaybın 8.3 puanı eşik/öncel kayması**,
   kalan ~3.4 puan sıralama kalitesi (AUC **0.910**, diğerleri ort. 0.950; oracle-eşik doğruluğu da 0.861 vs 0.909).
3. **Kök: seçilen negatif 8'in merkezi pozitif bölgeye kaymış.** Seçilen negatif merkezinin havuz negatif/pozitif
   merkezine kosinüs farkı **+0.089** (diğer 9 seed +0.162…+0.363; en düşük). İçerik: 3/8 negatif örnek 10-NN'de
   çoğunlukla pozitif komşulu ve karma/olumlu ifadeli — `2092` "it could be a little bit bigger, but it's easy to get
   used to" (marj **−0.176**, 10-NN aynı-etiket 0.0; seçilen tüm CR örneklerinin 5. yüzdeliği marj −0.011),
   `1244` "the karma is only 5 more, it's small, had a 20 gig drive and supports more formats…" (−0.063, 0.3),
   `878` "sometimes the pictures are on the dark side, but i'm able to fix that…" (0.044, 0.3). Pozitif 8'de de nötr/
   betimleyici cümleler var (`335` "the box is upstairs…", `322` "using the software itunes is relatively simple…",
   `1763` "the memory (40 gb) is staggering", marj −0.008). → **etiket-belirsiz/karma-duygu (muhtemel gürültülü
   etiket) örnekler + düşük tipik sınıf temsili**.
4. **Eğitim öncesi görünür:** s8 CR'de `marj_ort` (0.072 vs 0.136), `merkez_hiza` (0.787 vs 0.843), `vekil_ncm_havuz`
   (0.728 vs 0.849), `vekil_lr_havuz` (**0.701** vs 0.848) — dördünde de 10 seed içinde en düşük. `n_knn_uyumsuz` = 4
   (CR ort. 1.6, en yüksek). Yani bu küme **val'e bakmadan, yalnız havuzla** işaretlenebilirdi.

## 2. Küme özellikleri ↔ val doğruluğu (Spearman, veri içi n=10; havuz n=40 = veri içi z-skor)

| Özellik | SST-2 | CR | TREC | AG News | havuz n=40 ρ (p) | işaret+ |
|---|---|---|---|---|---|---|
| uzunluk_ort | +0.25 | −0.27 | +0.08 | +0.54 | +0.12 (0.44) | 3/4 |
| tipiklik_ort | −0.28 | +0.15 | +0.06 | −0.27 | −0.02 (0.91) | 2/4 |
| tipiklik_min | +0.53 | −0.04 | −0.01 | +0.56 | +0.31 (0.050) | 2/4 |
| yogunluk_ort (aykırılık⁻¹) | −0.42 | −0.21 | +0.24 | −0.09 | −0.12 (0.46) | 1/4 |
| n_knn_uyumsuz | +0.03 | −0.25 | −0.06 | −0.36 | −0.17 (0.31) | 1/4 |
| cesitlilik_ic | +0.31 | −0.04 | +0.16 | +0.01 | +0.09 (0.59) | 3/4 |
| kapsama | −0.21 | +0.18 | +0.26 | −0.24 | +0.04 (0.81) | 2/4 |
| kapsama_min_sinif | +0.06 | +0.57 | **+0.70 (p=0.02)** | −0.47 | +0.25 (0.12) | 3/4 |
| merkez_ayrim | +0.00 | −0.16 | −0.27 | −0.14 | −0.13 (0.41) | 0/4 |
| merkez_ayrim_min | +0.00 | −0.16 | +0.39 | **−0.73 (p=0.02)** | −0.17 (0.29) | 1/4 |
| merkez_hiza | +0.13 | +0.15 | +0.10 | −0.25 | +0.07 (0.68) | 3/4 |
| vekil_ncm_havuz | +0.29 | −0.03 | +0.50 | −0.06 | +0.22 (0.17) | 2/4 |
| **vekil_lr_havuz** | +0.47 | +0.15 | +0.55 | −0.08 | **+0.35 (0.025)** | 3/4 |
| tani_lr_val (yalnız tanı) | +0.70 | +0.49 | +0.32 | −0.16 | +0.44 (0.004) | 3/4 |

Yorum (dikkatli): 20 özellik × 5 test → çoklu karşılaştırma düzeltmesi yapılmadı; p<0.05 tek hücreler (TREC
kapsama_min_sinif, AG News merkez_ayrim_min) şansla beklenen sayı mertebesinde. **Tutarlı tek sinyal eğitim-öncesi
vekil doğruluk** (havuz ρ=+0.35, p=0.025; Pearson CR'de +0.85 — s8 aykırısı belirliyor, s8 hariç CR Spearman −0.18).
Vekil, en kötü seed'i SST-2 (s3) ve CR'de (s8) 1/10 sırada yakalıyor; TREC'te 3/10, AG News'te 6/10 (yakalamıyor).
**Ortalama çeşitlilik, kapsama, tipiklik, yoğunluk ve uzunluk rastgele kümeler arasında doğrulukla tutarlı ilişki
göstermiyor** (havuz |ρ| ≤ 0.13, işaret veri setine göre değişiyor). Eğitim-öncesi dondurulmuş LogReg'in seed std'si
SetFit'inkinden büyük (val: CR 0.050 vs 0.040, SST-2 0.030 vs 0.016, AG 0.028 vs 0.016, TREC 0.023 vs 0.019) — seçim
kaynaklı varyansın önemli kısmı eğitimden önce gömme uzayında mevcut; kontrastif ince ayar onu kısmen sönümlüyor.

## 3. Sınıf bazında kırılım (10 seed toplamı, val)
- **TREC-6:** DESC **0.594 ± 0.117** (min 0.409), ENTY 0.742 ± 0.080, HUM 0.834, LOC 0.901, NUM 0.924, ABBR 0.875 ± 0.118
  (ABBR val n=8 → binom SE 0.117: ABBR std'si **tamamen örnekleme gürültüsü**, sınıf-yorumu yapılamaz). DESC std'si
  binom SE'nin (0.046) **2.5 katı** → seçim kaynaklı. Hata kütlesi: DESC→ENTY %18.8, **DESC→ABBR %15.4**, ENTY→DESC %13.7,
  HUM→ENTY %8.7. Gömme uzayında havuz DESC noktalarının %37'si, ENTY'nin %49'u başka sınıf merkezine daha yakın
  (seçilenlerde %37 / %51) — yapısal örtüşme. Seçilen TREC örneklerinin %38'inde 10-NN aynı-etiket payı <0.5
  (CR %10, SST-2 %17, AG %12).
- **Dengeli öncelin bedeli (TREC):** ABBR havuzda %1.6 (76/4833), val'de %1.5, ama 8/48 = %16.7 eğitim payı alıyor →
  ABBR tahmin payı **0.057** (gerçek 0.015), ABBR kesinliği **0.228**. DESC tahmin payı 0.168 (gerçek 0.215).
- **AG News:** Sci/Tech **0.696 ± 0.078** (min 0.556), Business 0.797 ± 0.057 (min 0.680), World 0.886, Sports 0.967.
  Sci/Tech→Business **%29.9** + Business→Sci/Tech **%18.6** = hata kütlesinin **%48.5**'i; Sci/Tech→World %14.8.
  Sci/Tech tahmin payı 0.214 (gerçek 0.250).
- **CR:** negatif 0.851 ± 0.047, pozitif 0.901 ± **0.078** (min 0.707 = s8). Toplamda tahmin payı dengeli (pos 0.628 vs
  0.636) → CR'de sorun ortalama öncel değil, tek-küme kayması (s8, s6: negatif 0.748 / pozitif tahmin payı 0.704).
- **SST-2:** simetrik (neg 0.875 ± 0.042, pos 0.889 ± 0.038); hata %52/%48.

## 4. Kalibrasyon
| Veri | ECE (15 kutu) | ort. güven | güven (doğru) | güven (yanlış) | AUC |
|---|---|---|---|---|---|
| SST-2 | 0.033 ± 0.010 | 0.877 | 0.891 | 0.767 | 0.947 |
| CR | 0.038 ± 0.014 | 0.898 | 0.911 | **0.803** | 0.946 |
| TREC | **0.072 ± 0.017** | 0.840 | 0.874 | 0.714 | 0.957 (makro OvR) |
| AG News | 0.040 ± 0.017 | 0.810 | 0.839 | 0.660 | 0.958 (makro OvR) |
LogReg başı genel olarak iyi kalibre; TREC aşırı güvenli (güven 0.840 vs doğruluk 0.787). Hatalı tahminlerin güveni
yüksek (CR 0.80). ECE–doğruluk Spearman: CR −0.66, TREC −0.81 (kötü küme → kötü kalibrasyon), SST-2 +0.14, AG +0.62.
AUC–doğruluk her veri setinde pozitif (+0.47…+0.80). Hipotez kartları için M7 ikincil metriği olarak ECE izlenmeli.

## 5. Hız / bellek (GTX 1650, grad-ckpt; `metrics.json`)
| Veri | eğitim s (ort / min–max) | toplam s | eğitim VRAM MB (ort / max) | ayrılan VRAM max |
|---|---|---|---|---|
| SST-2 | 31.7 / 28.7–39.5 | 57.1 | 2111 / 2138 | 2330 |
| CR | 31.6 / 22.2–41.3 | 48.2 | 2113 / 2136 | 2320 |
| TREC | 56.0 / 52.1–62.7 | 72.2 | 2103 / 2106 | 2332 |
| AG News | 120.4 / 81.3–166.7 | 212.0 | 2131 / 2140 | 2674 |
Seçim stratejisi maliyet referansı: 2000 havuz + seçilen + val gömmesi (model yükleme dahil) 3 küçük veri setinde
toplam 47.3 s, AG News'te 47.8 s (bu analizin duvar saati). Gömme tabanlı seçim, eğitimin ≤ ~1 katı ek maliyet.

---

## Ölçülen zayıflıklar → hedef aile (manipülasyon kütüphanesi A10 ağırlıklı)

**Z1 — Sol kuyruk "kötü küme" olayları varyansı belirliyor (en büyük hata kütlesi).** CR s8: 0.7781 (z=−2.62),
diğerlerinden 11.7 puan geride; CR std'si 0.0401 → s8 hariç 0.0167. AG News s2 hariç std 0.0157 → 0.0112. Kötü kümenin
imzası: karma-duygu/etiket-belirsiz örnekler (s8 negatiflerinin 3/8'i 10-NN'de çoğunluk pozitif; marj −0.176'ya
kadar) ve kaymış sınıf merkezi (+0.089 vs +0.162…+0.363). Kaybın 8.3/11.7 puanı karar eşiği kayması.
→ **A10 aykırı/belirsiz eleme** (marj<0 veya 10-NN aynı-etiket payı <0.5 olanı rastgele yeniden çek; Karamcheti 2021
"kolektif aykırılar" gerekçesi) ve **A10 vekil-güdümlü seçim** ("K rastgele aday küme üret, havuz-vekil doğruluğu
(dondurulmuş LogReg, yalnız havuz) en yüksek olanı al" — val görmez). Beklenen: ortalama küçük (+0.3…+1), **std ve min'de**
belirgin iyileşme (CR min 0.778 → ≥0.86 hedefi); kart birincil metriği ort. + std + min (kuyruk) olmalı. Kontrol: A8
(head eşik/öncel düzeltmesi) tek başına s8'in 8.3 puanını kurtarabilir → seçim katkısını ayrıştırmak için ablasyon kolu.

**Z2 — Dengesiz/örtüşen sınıflarda eşit bütçe (TREC).** DESC 0.594 ± 0.117 (std = 2.5× binom SE); DESC→ABBR hataların
%15.4'ü; nadir ABBR'ye %16.7 eğitim payı → ABBR tahmin payı 0.057 vs gerçek 0.015, kesinlik 0.228. `kapsama_min_sinif`
TREC'te ρ=+0.70 (p=0.02, tek test — dikkat). → **A10 bütçe dağıtımı**: toplam 48 sabit, sınıf başına pay (i) havuz
öncesine orantılı (tabakalı) veya (ii) zorluğa/örtüşmeye orantılı (DESC/ENTY'ye fazla); ve **A10 sınıf-içi k-means
kapsama** özellikle en kötü kapsanan sınıfta. Bu, "sınıf-dengeli zorunlu seçim" maddesinin anlamlı hâlidir (dengeli =
baseline). Literatür: FASL'da AL kazancı dengesiz setlerde +2–7 makro-F1. Not: ABBR val n=8 → ABBR alt-grup sonucu
yorumlanamaz; TREC'te makro-F1 ikincil metrik olmalı. Kontrol: A8 öncel düzeltmesi (LogReg'e havuz önceli).

**Z3 — AG News Business↔Sci/Tech sınırı.** Sci/Tech 0.696 ± 0.078, Business 0.797 ± 0.057; iki yön toplam hata
kütlesinin %48.5'i. Seçilen Sci/Tech/Business örneklerinin %23/%20'si gömme uzayında başka sınıf merkezine daha yakın
(havuzda %20/%18 — yapısal). → **A10 sınır/tipiklik dengesi** (TypiClust: düşük bütçede tipik örnek; PATRON T3 AG +7.0,
TREC −7.0 — işaret veri setine bağlı) ve kapsama. Uyarı: AG News'te ortalama tipiklik ρ=−0.27, merkez_ayrim_min ρ=−0.73
(daha ayrık seçilmiş merkez → daha kötü; sezgiye ters, n=10) — "yalnız tipik seç" yanlış yön olabilir; sınır bölgesini
de kapsayan seçim (çeşitlilik + tipiklik hibriti) daha güvenli hipotez.

**Z4 (tasarıma girdi) — Rastgele kümeler arasında ortalama çeşitlilik/kapsama doğrulukla ilişkili değil.** Havuz ρ:
çeşitlilik +0.09, kapsama +0.04, tipiklik_ort −0.02, yoğunluk −0.12, uzunluk +0.12. → saf "maksimum çeşitlilik/kapsama"
(k-center/core-set) kartının beklentisi **düşük** tutulmalı (çıpa: core-set −2…+2); k-means kartında beklenen etki
ortalamada değil **varyans/kuyrukta** yazılmalı. Deterministik strateji tuzağına dikkat (çıpa §6.8).

## Önerilen hipotez yönleri (öncelik: hata kütlesi × başarı olasılığı / maliyet)
1. Vekil-güdümlü "en iyi K rastgele küme" seçimi (havuz-yalnız dondurulmuş LogReg) — Z1; ucuz (gömme bir kez).
2. Belirsiz/aykırı eleme + yeniden çekim (marj<0 veya kNN-etiket uyumsuz) — Z1, Z2; ucuz.
3. Sınıf-içi k-means (merkeze-en-yakın, seed'e bağlı init) — Z3/Z4; çıpadaki birincil strateji, kuyruk metriğiyle.
4. TREC'te bütçe dağıtımı (tabakalı vs dengeli vs zorluk-orantılı, toplam 48) — Z2.
5. Kontrol/ablasyon: A8 head öncel/eşik düzeltmesi (seçim etkisini karar yanlılığından ayırmak için).
Birincil metrik önerisi: val ort. + std + **min (en kötü seed)**; ikincil: makro-F1 (TREC), ECE, sınıf doğruluğu
(TREC DESC, AG Sci/Tech, CR pozitif).
