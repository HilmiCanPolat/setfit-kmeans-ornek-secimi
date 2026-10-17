# Teşhis — kuyruk `tur5b` (H14 N-ölçekleme, CR) aşama 3 İHLAL

*2026-10-05 · deney-tahlilci (Mod 1b) · yalnız val; test dosyaları açılmadı · GPU kullanılmadı (CPU, `CUDA_VISIBLE_DEVICES=""`).*
Girdi: `beklenti-tur5b-asama3.md`, `tek-kosum-tur5b-asama3.md`, `runs/20261005-0[7-8]*_{rastgele,kmeans}_n{4,16}_cr_s10..19` (40 tam koşum), N = 8 ebeveynleri (`rastgele_taze_cr`, `kmeans_cr` s10–19), `varyantlar/kmeans/secim.py`, `hipotezler/H14.md`, `sonuclar/hata-analizi.md`.
Betik: `scripts/teshis_tahlil_tur5b_h14.py` (tur5a betiğinin kopyası; `VERI` listesine CR eklendi, (a)/(b) yalnız CR için koşar, (f) CR mekanizma bölümü eklendi) → `sonuclar/analiz_cache/teshis_tahlil_tur5b_h14.json` (+ `_cikti.txt`).

## HÜKÜM
**ARIZA BULUNMADI. Üç ihlal de gerçek etki.**
1. **kmeans_n4_cr 0.9186 > 0.909 (mutlak tavan) ve std oranı 0.10 < 0.30:** Sızıntı yok, seçimler 10/10 yeniden üretildi, Jaccard 0.069 (yarı-deterministik değil). 10 seed'in tamamı 0.905–0.932 aralığında, %95 GA [0.914, 0.924]. Tavan seed gürültüsüyle aşılmış değil. Mekanizma: N = 4'te seçilen 8 örnek sınıfın en tipik (prototip) örnekleri. AUC 0.970 ile CR'deki **en yüksek** kol. Tahmin pozitif oranı 0.621, val oranına (0.636) yakın.
2. **kmeans_n16_cr 0.8601 (rastgele_n16'dan −4.08 puan, 9/10 seed negatif):** Arıza değil, sistematik. Farkın ≈ %70'i karar eşiğinin negatife kaymasından geliyor: AUC farkı yalnız −0.37 puan, önsel-eşleşik eşikle fark −4.08 → −1.30. Kayıp, val'in **atipik ve uzun pozitiflerinde** yoğunlaşıyor (düşük marj üçte-birinde 0.582 ↔ 0.783). Tur 1 CR s8 bulgusuyla belirti aynı (pozitif duyarlılık kaybı + eşik kayması). Kök farklı: s8'de seçilen negatif merkezi pozitife kaymıştı, burada kaymamış (aşağıda (b)).
3. **rastgele_n4_cr s11 0.6893 < 0.7169 (tek-koşum):** Sabit tahmin değil, çöküş değil. "Kötü küme" olayı: AUC 0.79, iki sınıf da ≈ 0.67–0.70. s19 (0.719) aynı imzayı taşıyor. Aynı seed'in N = 8 kümesi (bu 4 örneği içeriyor) 0.908 veriyor.

**Tavan gevşetilmez, kart değiştirilmez.** İhlaller makalede açıkça yazılır. Kabul kullanıcı teyidine bağlı.

## İhlaller
| kural | ölçülen | eşik | kaynak |
|---|---|---|---|
| kmeans_n4_cr ort. | **0.9186** ± 0.0085 (min 0.905, maks 0.932) | ≤ 0.909 | H14 (a), kullanıcı onaylı |
| std(kmeans_n4)/std(rastgele_n4) CR | **0.104** (Jaccard 0.069 < 0.25 → muafiyet yok) | ≥ 0.30 | H14 (c) — kapı denetlemiyordu, betik buldu |
| tek koşum rastgele_n4_cr s11 | **0.6893** | ≥ 0.7169 | H14 Bütçe (K0 min − 15) |
Diğer tavanlar geçti: G_CR(4) +7.25 ≤ +8.0. G_CR(16) −4.08 ≤ +5.0. Kesin sızıntı tavanı (ort. ≥ 0.924) hiçbir kolda yok. *Not:* tek seed olarak 0.924'ü geçenler: kmeans_n4 s10 0.929 / s12 0.932, rastgele_n4 s15 0.929, rastgele_n16 s18 0.929. Bu, rastgele kollarda da görülen ve tur 1'de teşhis edilmiş bir durum (onucus_rastgele_taze_cr_s10 0.929).

## (a) Sızıntı — seçilen ∩ val (CR, 4 kol × 10 seed)
| denetim | r4 / k4 / r16 / k16 (N = 8 r/k da) |
|---|---|
| normalize tam metin eşleşmesi | 0 / 0 / 0 / 0 (0 / 0) |
| ilk 60 karakter eşleşmesi | 0 / 0 / 0 / 0 (0 / 0) |
| en yakın val kosinüsü ≥ 0.95 | 0 / 0 / 0 / 0 (0 / 0) |
| koşum başına en yüksek seçilen–val kosinüsü (maks) | 0.892 / **0.871** / 0.892 / 0.923 |
- **CR'de sızıntı yok.** Tavanı aşan kmeans_n4, val'e en uzak seçimleri yapan kol (maks kosinüs 0.871). Kazanç val'e yakın örneklerden gelmiyor.

## (b) Protokol
| denetim | sonuç |
|---|---|
| sınıf başına sayı / `n_shot` / `n_egitim` | {4, 4} / {16, 16}; 40/40 ✓ |
| gövde adımı | 20 / 80 (= 2.5·N·C) ✓; N = 8: 40 |
| CPU yeniden üretim | rastgele (`create_samples`) ve kmeans (`_kmeans_sec`) **4 kol × 10 seed eşit** ✓ |
| kmeans k = N | `kume_boylari` ve `merkez_cos` uzunlukları 4 / 16 ✓ |
| alt örneklem N'den bağımsız | kmeans_n4 ve kmeans_n16 alt örneklemleri N = 8 ile **10/10 eşit** ✓ (CR m_c: neg 553 / pos 973) |
| içiçelik rastgele_4 ⊆ 8 ⊆ 16 | 10/10 ✓ |
| VRAM / grad-ckpt | ≤ 2139 MB, grad_ckpt = 1 ✓ |
| süre ~ N | eğitim rastgele 15 → 34 → 66 s, kmeans 12 → 27 → 57 s ✓ |
| şef ön kontrolü | Doğrulandı: pozitif tahmin oranı kmeans_n16 0.554 (val 0.636; rastgele_n16 0.634; kmeans_n4 0.621). Seçilen metin uzunluğu kmeans_n16 17.2 kelime (havuz pos 18.5 / neg 20.8; rastgele_n16 20.5) |

## (c) kmeans N16 CR düşüşünün mekanizması
### c1. Eşik mi, sıralama mı? (10 seed ort.; tanı amaçlı eşik ayarı val'de, karar için kullanılmaz)
| kol | acc | pozitif tahmin | AUC | önsel-eşleşik eşik acc | oracle eşik acc | acc neg | acc pos |
|---|---|---|---|---|---|---|---|
| rastgele_n16 | 0.9009 | 0.634 | 0.9499 | 0.9030 | 0.9112 | 0.867 | 0.921 |
| kmeans_n16 | 0.8601 | **0.554** | 0.9462 | 0.8899 | 0.8988 | **0.921** | **0.825** |
| kmeans_n8 | 0.8976 | 0.617 | 0.9621 | 0.9012 | 0.9118 | 0.885 | 0.905 |
| kmeans_n4 | 0.9186 | 0.621 | **0.9697** | 0.9231 | 0.9290 | 0.909 | 0.924 |
- Eşli (k16 − r16): acc **−4.08** (9/10 negatif). Önsel-eşleşik eşikle **−1.30** (7/10). Oracle eşikle −1.24. AUC −0.37. Yani açığın ≈ 2.8 puanı karar eşiğinin/önselin negatif yöne kaymasından, ≈ 1.3 puanı sıralama kalitesinden geliyor.
- kmeans_n16 içinde seed sırası, pozitif tahmin oranıyla neredeyse birebir örtüşüyor: Spearman(acc, pozitif tahmin) **+0.96**. AUC ile ilişki yok (+0.20). En kötü seed s14 (0.820) aynı zamanda en düşük pozitif oranlı seed (0.497).
- **Seed tutarlılığı:** 9/10 seed'de kmeans_n16 < rastgele_n16. Bootstrap GA [−5.95, −2.16]. Etki tek bir kötü kümeden gelmiyor, sistematik (tur 1 s8 tipi tek-küme olayından farklı).

### c2. Hangi val örneklerinde kaybediliyor? (10 seed ort. doğruluk; marj = val örneğinin havuz sınıf merkezlerine göre kendi − diğer kosinüs farkı)
| val alt kümesi | rastgele_n16 | kmeans_n16 | kmeans_n8 | kmeans_n4 |
|---|---|---|---|---|
| pozitif, düşük marj (alt 1/3) | 0.783 | **0.582** | 0.740 | 0.776 |
| pozitif, orta marj | 0.980 | 0.897 | 0.975 | 0.997 |
| pozitif, uzun (üst 1/3) | 0.863 | **0.674** | 0.854 | 0.891 |
| negatif, düşük marj | 0.666 | **0.795** | 0.705 | 0.734 |
| negatif, uzun | 0.846 | 0.915 | 0.867 | 0.895 |
- Kayıp, **atipik ve uzun pozitiflerde** (−20 / −19 puan). Bunun bir kısmı atipik negatiflerdeki kazançla (+13) dengeleniyor. Karar sınırı pozitif sınıfın içine doğru itilmiş. "Bir kusuru da olan" uzun ve karışık pozitif yorumlar negatif tahmin ediliyor.

### c3. Seçilen örnekler nasıl? (dondurulmuş MPNet; havuz merkezleri tam havuzdan)
| kol | uzunluk neg / pos (kelime) | marj neg / pos | marjı < 0 seçim | 10-NN uyumsuz seçim | neg merkez farkı* | pos merkez farkı* | dondurulmuş LR val (pozitif oranı) |
|---|---|---|---|---|---|---|---|
| havuz | 20.8 / 18.5 | 0.126 / 0.139 | — | — | — | — | — |
| rastgele_n16 | 21.7 / 19.4 | 0.125 / 0.138 | 3.3 | 3.8 | 0.244 | 0.251 | 0.871 (0.621) |
| kmeans_n16 | 18.9 / **15.6** | 0.151 / **0.204** | 1.0 | 2.4 | **0.265** | 0.313 | 0.865 (**0.557**) |
| kmeans_n8 | 18.6 / 16.9 | 0.172 / 0.221 | 0.2 | 0.6 | 0.271 | 0.318 | 0.863 (0.558) |
| kmeans_n4 | 16.4 / 17.5 | 0.195 / 0.247 | 0 | 0.3 | 0.271 | 0.320 | 0.862 (0.583) |
\* seçilen sınıf merkezinin kendi havuz merkezine kosinüsü − diğer havuz merkezine kosinüsü (hata-analizi.md'deki s8 ölçüsü; s8: +0.089, diğer seed'ler +0.162…+0.363).
- **"Merkeze yakın üyeler kısa/genel ifadeler mi?" Pozitifte evet.** kmeans_n16 pozitifleri 15.6 kelime (havuz 18.5, rastgele 19.4) ve çok tipik (marj 0.204 ↔ 0.138). En kötü seed s14'ten örnekler: "definitely a great camera", "overall, this product is awesome", "all in all, this is a great phone". Negatiflerde daha az belirgin (18.9 ↔ 20.8). Negatif seçimler "küçük bir kusurdan yakınma" tipi orta-sınır cümleleri içeriyor: "sure, it's a little bigger than the ipod, but not by much" (marj −0.07), "however, the battery life isn't as good as i would like". Yani CR'nin karışık/özellik-eleştirisi bölgesi eğitim kümesinde yalnız negatif etiketle temsil ediliyor.
- **"Negatif merkez pozitife mi kaymış?" Hayır.** kmeans_n16'nın neg merkez farkı 0.265, rastgeleden (0.244) **daha iyi**. Merkez hizası 0.953 ile kolların en yükseği. Tur 1 s8'den farkı şu: s8'de seçilen negatif merkezi kaymıştı (+0.089). Burada merkezler doğru yerde; sorun **sınıflar arası asimetrik kapsama** (pozitif = yalnız prototip övgü, sınır bölgesi = negatif). Belirti (pozitif duyarlılık kaybı + eşik kayması) iki durumda aynı, kök farklı.
- **Açıklanamayan kalıntı (dürüst not):** Asimetri N = 16'ya özgü değil. Pozitif−negatif marj farkı kmeans_n4/n8/n16'da ≈ +0.05 ile aynı. Dondurulmuş LR'nin pozitif oranı N = 8'de de düşük (0.558), ama SetFit N = 8'de 0.617'ye toparlıyor, N = 16'da toparlamıyor (0.554). Bu yüzden N = 16'ya özgü kısım SetFit eğitiminde (80 adım, 16 kümenin kenar üyeleri) oluşuyor. Protokol gereği **adım sayısı N ile birlikte değişiyor** (20 / 40 / 80). Seçim etkisi ile adım etkisi bu tasarımda ayrıştırılamaz. kmeans N'de monoton düşüyor (CR: 0.919 → 0.898 → 0.860; N4 − N8 10/10 seed pozitif, Wilcoxon p = 0.002). Rastgele ise N = 8 → 16'da düz (+0.4). Bu ters doz-yanıtın nedeni ölçülmedi. Hipotez olarak yazılır, bulgu olarak yazılmaz.

## (d) kmeans N4 CR 0.9186 — tavan aşımı gerçek mi?
- Sızıntı yok ((a)). Protokol birebir ((b)). Kalibrasyon temiz (pozitif oranı 0.621; sınıf doğrulukları 0.909 / 0.924 dengeli).
- **Karşılaştırma tabanları (val):** R20 / K0 rastgele N = 8 0.897 ± 0.018. rastgele_n16 0.901. kmeans N = 8 0.898. N = 8'deki en iyi CR kolu vekil8 0.9065, kmeans (s0–9) 0.9095 ve bunlar da 0.904 tavanında İNCELE almıştı (tur 1, "arıza yok"). kmeans_n4, CR'deki her N = 8 / 16 kolunun üstünde. Tavanın dayanağını (SetFit rastgele N = 64 CR 90.4, Tunstall 2022 Tablo 2, test) ≈ +1.5 puan, val-kalibre 0.909'u +0.96 puan aşıyor.
- **Yorum:** CR'de rastgele SetFit N = 8'den 64'e yalnız +1.9 puan kazanıyor (Tunstall 88.5 → 90.4), yani doygun. N = 4'ün en tipik 4 + 4 örneği, ikili duygu yönünü en temiz tanımlayan küme gibi görünüyor (AUC 0.970 en yüksek, seçimlerde marjı < 0 ya da 10-NN uyumsuz örnek neredeyse yok: 0 / 0.3). Bu bir "az örnekle prototip" etkisi. "kmeans N = 4 → 16 düşüşü" ile aynı olgunun iki yüzü. Mekanizma makul ama nedensel olarak ayrıştırılmadı (adım sayısı karışık).
- **Sonuç:** Arıza yok. Ölçüm makalede raporlanır ve tavan aşımı açıkça yazılır ("CR N = 4 kmeans, N = 64 rastgele literatür düzeyini ≈ 1 puan aşıyor; tek gövde, val, 10 seed").

## (e) rastgele_n4_cr s11 = 0.689 (ve s19 = 0.719)
| seed | acc | pozitif tahmin | AUC | oracle eşik | acc neg / pos | seçim marj ort (neg) | 10-NN uyumsuz |
|---|---|---|---|---|---|---|---|
| s11 | 0.689 | 0.562 | 0.792 | 0.757 | 0.675 / 0.698 | 0.115 (0.079) | 1 |
| s19 | 0.719 | 0.592 | 0.786 | 0.751 | 0.675 / 0.744 | **0.060** (0.023) | 2 (marj < 0: 2) |
| diğer 8 ort. | 0.882 | — | 0.953 | — | — | 0.148 | 0.75 |
- **Sabit tahmin yok** (40/40 koşumda `sabit_tahmin` = False). Eşik kayması da değil (oracle eşik bile 0.76). Sıralama kalitesi düşük (AUC 0.79). Bu, tur 1 hata analizindeki **Z1 "kötü küme"** olayı: 4 + 4 örneğin içinde karışık/sınır örnekler var (s19: 2 örneğin marjı < 0). Aynı seed'in N = 8 kümesi bu 4 örneği içeriyor (içiçelik) ve 0.908 veriyor. Yani 4 ek örnek olayı siliyor.
- Literatürle uyumlu: Pauli ve ark. 2023 (EMNLP, Tablo 2; SetFit-MPNet, 20 tekrar, test) CR N = 2 **75.5 ± 12.6**, N = 4 **86.8 ± 4.2**, N = 8 89.6 ± 1.5. Bizim rastgele N4 84.6 ± 8.2 (val), düzeyde −2.2 puan. Std daha büyük (2 kuyruk seed'i). Düşük N'de CR'nin ağır sol kuyruğu literatürde de görülüyor (N = 2 std 12.6).
- Tek-koşum alt sınırı (K0 min − 15) bu kuyruğu dışarıda bırakacak kadar dar kalmış. **Sınır değiştirilmez.** İhlal "arıza yok, bilinen kötü-küme olayı" diye kapanır.

## (f) Literatür (uydurma yok)
- **CR N = 4:** Pauli ve ark. 2023, *AncSetFit*, EMNLP 2023, Tablo 2 (https://aclanthology.org/2023.emnlp-main.692/). Değerler tur5a teşhisinde okunup kaydedildi (erişim 2026-10-05): CR 75.5 ± 12.6 / 86.8 ± 4.2 / 89.6 ± 1.5 (N = 2/4/8). Bu oturumda PDF yeniden metne çevrilemedi. Değerler proje kaydından alındı.
- **CR N = 16:** SetFit için doğrulanmış bir kaynak **bulunamadı**. Tunstall 2022 Tablo 2'de N = 8 ve N = 64 var (88.5 ± 1.9 / 90.4). Pauli 2023'te N = 16 sütununun olup olmadığı bu oturumda doğrulanamadı. **Sayı verilmedi.** Bizim rastgele_n16 0.901, Tunstall N = 8–64 aralığının içinde.
- **Seçim kazancının CR'de N = 16'da negatife dönmesi** için doğrudan bir SetFit kaynağı yok. Dolaylı bağlam (H14 kartındaki künyeler): Hacohen ve ark. 2022 (ICML), tipiklik avantajının bütçe büyüdükçe tersine döndüğünü gösteriyor. PATRON prompt rejiminde (Yu ve ark. 2023, ACL) TREC'te BERT-KM − Random bütçeyle işaret değiştiriyor (−1.3 / +3.4 / +0.6). Bunlar yön olarak uyumlu, ama sayısal çıpa değiller.

## Önerilen düzeltme / yeniden koşum
**Yok.** Kod/protokol düzeltmesi gerekmiyor, yeniden koşum yok, ek seed yok (M9).
**İsteğe bağlı ayrıştırma kolu (kart dışı; kullanıcı kararı; ≈ 0.2 GPU-sa):** `kmeans_n16_cr` için gövde adımı 20 ya da 40 ile 10 seed. "kmeans N = 16 düşüşü seçimden mi, adım sayısından mı?" sorusunu yanıtlar. Bakiye +0.56 GPU-sa (tur5c + K5 yedeği sonrası). Önerim: H11 (tur5c) ve K5 önceliklidir. Bu kol ancak makalede CR N = 16 bulgusu mekanizma iddiasıyla yazılacaksa koşulur. Aksi halde "ayrıştırılmadı" diye sınırlılığa yazılır.

## Kullanıcı teyidi gerekenler
1. kmeans_n4_cr mutlak tavan (0.909) ve std-oranı (0.10) İNCELE'lerinin "teşhisle kapatıldı, arıza yok" diye kabulü.
2. rastgele_n4_cr s11 tek-koşum ihlalinin "bilinen kötü-küme olayı, geçerli ölçüm" diye kabulü (koşum ölçüme dahil kalır).
3. İsteğe bağlı adım-ayrıştırma kolu: koşulsun mu, sınırlılık olarak mı yazılsın?

## Günlük arıza tablosu satır önerisi
| 2026-10-05 | tur5b aşama 3 İHLAL: kmeans_n4_cr 0.9186 > 0.909 (H14 (a)); betik ek: CR N4 std oranı 0.10 < 0.30; tek-koşum rastgele_n4_cr s11 0.689 < 0.717; ayrıca kmeans_n16_cr rastgeleden −4.08 (9/10) | sızıntı / N, k, adım yanlış / alt örneklem / sabit tahmin / eşik-kalibrasyon / negatif merkez kayması (s8 tipi) | `scripts/teshis_tahlil_tur5b_h14.py`: seçilen ∩ val (metin, önek, kosinüs), 40/40 CPU yeniden üretim, alt örneklem eşitliği, preds_val (pozitif oranı, AUC, önsel/oracle eşik), val marj/uzunluk kırılımı, seçilen merkez farkı, dondurulmuş LR vekili | Hata yok. k4: prototip etkisi (AUC 0.970). k16: eşik kayması (açığın ≈ %70'i; AUC −0.4) + atipik/uzun pozitiflerde −20 puan; negatif merkez kaymamış (0.265 ↔ 0.244), asimetrik kapsama. r4 s11/s19: Z1 kötü küme (AUC 0.79), sabit tahmin yok | Yok (tavanlar değişmez; kullanıcı teyidi) | Yok |
