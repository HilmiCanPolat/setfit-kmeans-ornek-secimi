# Tur 5 tahlili (K4c) — 1.7 · Hangi 8 Örnek?

*deney-tahlilci · 2026-10-05 · Kaynaklar: `beklenti-tur5a-asama{1,2,3}.md`, `tek-kosum-tur5a-asama3.md`, `beklenti-tur5a-teshis.md`, `scripts/teshis_tahlil_tur5a_h14.py` → `analiz_cache/teshis_tahlil_tur5a_h14.json`. Metrik val_accuracy; test kilitli (açılmadı).*
*Bu dosya kart kart doldurulur. **Durum: TUR 5 KAPANDI (2026-10-05). H14 KAPANDI (3 veri; §1.6 kesin, §1.1–1.5 AG + TREC ara kaydı olarak korunur). H11 KAPANDI: BEDELSİZ (§2). Kapanış ve durma sayacı §3.** Ek kaynaklar (tur5b): `beklenti-tur5b-asama3.md`, `tek-kosum-tur5b-asama3.md`, `beklenti-tur5b-teshis.md`, `scripts/teshis_tahlil_tur5b_h14.py`.*

## 1. H14 — N-ölçekleme (sınıf başına N ∈ {4, 16}; kmeans ↔ rastgele; s10–19) — **KESİN (3 veri, §1.6): TUT ("küçülür") — CR'de N = 16'da işaret değiştirir (−4.08); tavan İNCELE'leri (AG/TREC göreli, CR mutlak + std) teşhisle kapandı, kullanıcı teyidi**

### 1.1 Ölçüm okuması (n = 10 eşli seed, val; puan; N = 8 = ebeveynler kmeans_<v> / K0 rastgele_taze_<v>)
| v | N | rastgele ort ± std (min) | kmeans ort ± std (min) | **G_v(N)** [%95 bootstrap GA] | k > r | std oranı k/r | Jaccard (kmeans) |
|---|---|---|---|---|---|---|---|
| AG | 4 | 0.7574 ± 0.0349 (0.692) | 0.8536 ± 0.0114 (0.840) | **+9.62** [+7.43, +12.09] | 10/10 | 0.33 | 0.028 |
| AG | 8 | 0.8217 ± 0.0303 (0.755) | 0.8614 ± 0.0112 (0.843) | +3.97 [+2.30, +6.04] | 10/10 | 0.37 | 0.023 |
| AG | 16 | 0.8449 ± 0.0224 (0.798) | 0.8735 ± 0.0083 (0.857) | **+2.86** [+1.65, +4.23] | 9/10 | 0.37 | 0.022 |
| TREC | 4 | 0.6767 ± 0.0408 (0.623) | 0.7614 ± 0.0355 (0.713) | **+8.47** [+6.29, +10.71] | 10/10 | 0.87 | 0.069 |
| TREC | 8 | 0.7810 ± 0.0426 (0.707) | 0.8129 ± 0.0177 (0.787) | +3.19 [+0.54, +5.82] | 8/10 | 0.42 | 0.072 |
| TREC | 16 | 0.8160 ± 0.0162 (0.780) | 0.8487 ± 0.0144 (0.825) | **+3.26** [+1.73, +4.85] | 9/10 | 0.89 | 0.068 |

- **Ḡ(N) (AG + TREC):** Ḡ(4) = **+9.05**, Ḡ(8) = +3.58, Ḡ(16) = **+3.06**. Monotonluk Ḡ(4) ≥ Ḡ(8) ≥ Ḡ(16) ✓. Veri başına bakılınca AG monoton. TREC'te 8 → 16 düz (+3.19 → +3.26).
- **Birincil kontrast D = Ḡ(4) − Ḡ(16) = +5.98.** d_{v,s} = [g(4) − g(16)]/σ_v ile 20 değerin **20'si pozitif**. Wilcoxon (çift yönlü) **p = 8.8·10⁻⁵**.
- **Örnek eşdeğeri:** E (kmeans_8 − rastgele_16): AG **+1.65** [+0.50, +2.84], TREC −0.32 [−1.77, +1.18]. kmeans_4 − rastgele_8: AG +3.19 [+1.16, +5.54], TREC −1.96 [−3.94, 0.00]. kmeans_4 − rastgele_16: AG +0.87, TREC −5.47.
- **Ön-kayıtlı ikincil iddialar (Holm, 3 test; z = g/σ_v, tek yönlü Wilcoxon, 20 çift):** (i) Ḡ(16) > 0: p 9.9·10⁻⁵ → Holm **0.0002** ✓. (ii) Ḡ(4) > 0: p 4.4·10⁻⁵ → Holm **0.0001** ✓. (iii) E ≥ 0: p 0.109 → Holm 0.109 ✗ ("geride değil" anlamlı değil; AG'de lehte, TREC'te nötr).
- **Ayrıştırma (8 → 4):** rastgele AG −6.43, TREC −10.43. kmeans AG −0.78, TREC −5.15. **G(4)'ün büyümesi rastgele kolun düşüşünden geliyor.** kmeans N = 4'e karşı dirençli, ama yükselmiyor.
- **Sınıf kırılımı G(4) (k − r):** AG World +9.7 / Sports +4.5 / Business +9.4 / Sci/Tech +15.0. TREC DESC +7.0 / ENTY +16.4 / ABBR +18.8 (val 8) / HUM **−1.7** / NUM +12.4 / LOC +8.4. HUM bedeli (N = 8'de −3.1) her N'de sürüyor. N = 16: TREC DESC kmeans 0.797 ↔ rastgele 0.669.
- **macro-F1** (r → k): AG N4 0.754 → 0.853, N16 0.845 → 0.873. TREC N4 0.630 → 0.713, N16 0.770 → 0.808.
- **Maliyet:** Eğitim süresi N ile doğrusal (AG rastgele 51 / 120 / 257 s; TREC 28 / 55 / 110 s). Maks. VRAM 2156 MB. Gövde adımı 2.5·N·C ✓.

### 1.2 Kırmızı bayraklar
1. **Kural (1) göreli tavan G_v(4) > +8.0, AG ve TREC'te tetiklendi → İNCELE.** Teşhis (`beklenti-tur5a-teshis.md`) arıza bulmadı. Seçilen ∩ val metin eşleşmesi 0/80 koşum. Seçimler CPU'da 80/80 yeniden üretildi. k = N. Alt örneklem N'den bağımsız. Rastgele = `create_samples`, içiçe. Rastgele N4 Pauli ve ark. 2023 Tablo 2 (SetFit-MPNet AG N = 4: 76.5 ± 3.6) ile uyumlu. Tavan muhafazakâr-sezgisel kurulmuştu (prompt kazancı × 2), gözlenen değer PATRON vanilla aralığında. **Tavan gevşetilmez.** İNCELE "arıza yok" diye kapatılır. Kabul kullanıcı teyidine bağlı.
2. **Beklentinin çok üstünde (ters değil):** Ḡ(4) +9.05 (beklenen +1.5…+5.0). Ḡ(16) +3.06 (+0.5…+2.5). D +5.98 (−0.5…+3.5). AG G(4) +9.6 (+2…+6). TREC G(4) +8.5 (−1…+6). TREC G(16) +3.26 (0…+3). Kartın "SetFit = prompt benzeri rejim" ön kabulü N = 4'te tutmadı. Bu ön kabul makalede sınırlılık/öğrenilen olarak yazılır.
3. **Std beklentisi kısmen tutmadı:** rastgele std N = 4'te N = 8'in yalnız ×1.15 (AG) / ×0.96 (TREC) katı (beklenen ×1.2–1.6). kmeans/rastgele std oranının "N = 4'te en düşük" olması AG'de tuttu (0.33), TREC'te tutmadı (0.87; kmeans N4 TREC std 0.036).
4. **Uç-değer notu (saklanmaz):** AG kmeans_4 ≈ rastgele_16 (+0.87). Bu, kart (a) gerekçesindeki "N ile 4N'yi yakalama" sınırında. Aşılmıyor, TREC'te yok. Makalede "AG'de 4 kat örnek verimi" diye genelleştirilmez.
5. **Ödünleşim (I-grubu):** TREC HUM −1.7 (N4). TREC N16'da kmeans seçimlerinin val'de kosinüsü ≥ 0.98 olan kalıp-soru eşi var (16/960; rastgele 9/960). Metin eşleşmesi yok. Tipiklik seçiminin bilinen şablon yığılması (tahlil-tur4 §3.3).
6. Bit-bit aynı sonuç yok. n = 10/10 her hücrede. Tek-koşum kapısı GEÇTİ (eşit değerler tesadüfi; kümeler ve tahminler farklı).

### 1.3 Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla; AG + TREC = yedek tanımın veri kümesi, CR koşuyor)
| kural | koşul | ölçülen | durum |
|---|---|---|---|
| (0) n < 10 | her hücre × kol | 10/10 | ✓ geçti |
| (0b) tek değişken | kmeans `k = N`, alt örneklem N = 8 ile aynı; rastgele = `create_samples` | 40/40 + 40/40 yeniden üretim, alt örneklem 20/20 eşit | ✓ |
| (1) tavan | G_v(4) > +8 / G_v(16) > +5 / std oranı < 0.30 / mutlak ≥ 0.88 | +9.62, +8.47 / +2.86, +3.26 / ≥ 0.33 / 0.854, 0.874 | **İNCELE → teşhis: arıza yok** (kullanıcı teyidi) |
| (2) TUT | D ≥ +1.0 VE Wilcoxon p < 0.05 VE Ḡ(16) < Ḡ(8) | D +5.98; p 8.8·10⁻⁵; 3.06 < 3.58 | **sağlanıyor (AG + TREC)** |
| (3) ÖLDÜR | D < +0.25 | — | değil |
| (4) KARMA | kalan | — | — |

**Ara karar (taslak, karar kullanıcının): TUT-adayı, "seçim kazancı N arttıkça küçülür". CR beklemede.** Kesin karar 3 veriyle (CR dahil; 30 d değeri) verilir. Ön-kayıtlı yedek tanım ("D yalnız TREC + AG, 20 seed") yalnız CR hücreleri bütçe bekçisiyle düşerse geçerlidir. CR koştuğu için bu ara hesap kesin karar yerine geçmez.
**CR'ye duyarlılık (önceden hesap, ölçüm değil):** Ḡ(8)'in 3 veri değeri +2.41 (CR +0.06). (a) D ≥ +1.0 yalnız G_CR(4) − G_CR(16) < −8.97 olursa bozulur. ÖLDÜR (D < 0.25) için bu farkın < −11.2 olması gerekir. (b) **Ḡ(16) < Ḡ(8) koşulu G_CR(16) < +1.10 gerektirir.** Kartın CR beklentisi −1…+1 bu koşulu karşılıyor. Kesin TUT'un asıl riski bu koşul. (c) Wilcoxon: 20/20 pozitif d'ye 10 CR değeri eklenecek; p < 0.05'in bozulması için CR d'lerinin çoğunun güçlü negatif olması gerekir.
**Bulgunun şekli (makale için):** Kazancın küçülmesi esas olarak 4 → 8 aralığında: Ḡ +9.05 → +3.58 → +3.06. 8 → 16 neredeyse düz, Ḡ(16) hâlâ anlamlı pozitif (Holm 0.0002). Yani "kmeans N = 16'da da kazandırıyor; en çok N = 4'te, rastgele kolun merkezi tutturamadığı rejimde kazandırıyor". Bu sonuç PATRON vanilla rejimiyle (AG +5.4 → +2.4 → +1.1) yön olarak uyumlu, prompt rejimiyle uyumsuz. Ölçek uyarısı: PATRON'un bütçeleri toplam etiket cinsindendir (32/64/128).

### 1.4 Öğrenilen (ara)
SetFit N = 4'te güçlü önselli (prompt benzeri) bir rejimde davranmıyor. Rastgele seçimin düşüşü Pauli 2023 ile birebir. Merkeze-en-yakın kmeans seçimi bu düşüşü AG'de neredeyse tamamen (−0.8), TREC'te yarı yarıya (−5.2 ↔ −10.4) siliyor. N = 16'da kazanç +3 civarında sabitleniyor ve kartın beklediği +1.5'e inmiyor.

### 1.5 Sonraki adım / bütçe
- tur5b (CR N ∈ {4, 16}) sonucu gelince §1.3, aynı betiğe CR eklenerek 3 veriyle yeniden hesaplanır (betikte `VERI` listesi). Kesin karar o zaman verilir.
- **Bütçe:** tur5a gerçekleşen **4.13 GPU-sa** (86 koşum `toplam_sure_sn`; plan 4.02, ×1.03). Kullanılan ≈ 20.66 + 4.13 = **24.79 / 28**, kalan ≈ **3.21**. tahlil-tur4 §6.2'deki kritik eşik "tur5a sonrası kalan < 2.74 ise H11 düşer" idi. **3.21 ≥ 2.74 olduğu için H11 düşmez.** Plan: tur5b 0.61 + tur5c 1.24 + K5 yedeği 0.80 = 2.65, bakiye ≈ +0.56.

### 1.6 KESİN — 3 veri (AG + TREC + CR; 30 d) · tur5b eklendi · 2026-10-05
Kaynak: `scripts/teshis_tahlil_tur5b_h14.py` → `analiz_cache/teshis_tahlil_tur5b_h14.json` (+ `_cikti.txt`), `beklenti-tur5b-teshis.md`. Koşumlar: tur5b `runs/20261005-0[7-8]*_{rastgele,kmeans}_n{4,16}_cr_s10..19` (40 koşum; 0.61 GPU-sa).

**CR ölçüm okuması (n = 10 eşli seed, val; puan)**
| N | rastgele ort ± std (min) | kmeans ort ± std (min) | **G_CR(N)** [%95 GA] | k > r | medyan g | std oranı k/r | Jaccard |
|---|---|---|---|---|---|---|---|
| 4 | 0.8462 ± 0.0822 (0.689) | 0.9186 ± 0.0085 (0.905) | **+7.25** [+2.81, +12.43] | 9/10 | +3.55 | **0.10** | 0.069 |
| 8 | 0.8970 ± 0.0182 (0.867) | 0.8976 ± 0.0160 (0.870) | +0.06 [−0.95, +1.07] | 5/10 | +0.30 | 0.88 | 0.074 |
| 16 | 0.9009 ± 0.0277 (0.834) | 0.8601 ± 0.0242 (0.820) | **−4.08** [−5.95, −2.16] | 1/10 | −4.74 | 0.87 | 0.084 |
- G_CR(4)'ün %58'i iki rastgele kuyruk seed'inden geliyor: s11 +22.8, s19 +19.5. Bu ikisi çıkarılınca G_CR(4) = +3.77, medyan +3.55. Yani CR'de N = 4 kazancı esasen **rastgele kolun kötü-küme kuyruğunu kesmekten** geliyor (Z1).
- kmeans kolu CR'de N arttıkça **monoton düşüyor**: 0.919 → 0.898 → 0.860. N4 > N8 farkı 10/10 seed'de pozitif, p = 0.002. Rastgele N = 8 → 16'da düz (+0.4). AG ve TREC'te kmeans N ile artıyordu. Bu ters doz-yanıt CR'ye özgü (bkz. teşhis (c)).

**Üç veri toplamı**
| büyüklük | değer | ön-kayıtlı beklenti |
|---|---|---|
| Ḡ(4) / Ḡ(8) / Ḡ(16) | **+8.45 / +2.41 / +0.68** (monoton ✓) | +1.5…+5.0 / — / +0.5…+2.5 |
| D = Ḡ(4) − Ḡ(16) | **+7.77**; d 29/30 pozitif; Wilcoxon (çift yönlü) **p = 2.1·10⁻⁶** | −0.5…+3.5 |
| Holm (3 test) | (ii) Ḡ(4) > 0: **3.9·10⁻⁶ ✓** · (i) Ḡ(16) > 0: **0.18 ✗** (ara hesapta 0.0002 idi; CR'nin −4.08'i düşürdü) · (iii) E (k8 − r16) ≥ 0: 0.25 ✗ | — |
| E_CR | k8 − r16 −0.33; k4 − r8 **+2.16** [+1.07, +3.28]; k4 − r16 +1.78 | E −1.5…+1.5 |
| CR veri beklentisi | G(4) +7.25 (beklenen −1…+3; **üstünde**) · G(16) −4.08 (beklenen −1…+1; **altında**) | — |

**Kırmızı bayraklar (CR ile eklenenler)**
1. **Kural (1) tavan CR'de iki kez tetiklendi → İNCELE.** kmeans_n4_cr 0.9186 ≥ 0.909 (mutlak tavan). Std oranı 0.10 < 0.30 (Jaccard 0.069, muafiyet yok). Teşhis: **arıza yok.** Sızıntı 0. Seçimler 40/40 yeniden üretildi. k = N, alt örneklem eşit, kalibrasyon temiz. Sonuç bir prototip etkisi: AUC 0.970, kolların en yükseği. Tavan gevşetilmez. Kabul kullanıcı teyidine bağlı.
2. **Beklentinin tersi: G_CR(16) = −4.08 (9/10 seed).** Arıza yok, mekanizma **kısmen açıklandı**. Açığın ≈ %70'i karar eşiğinin negatife kaymasından geliyor: pozitif tahmin 0.554 ↔ 0.634, AUC farkı −0.37, önsel-eşleşik eşikle fark −1.30. Kayıp atipik ve uzun val pozitiflerinde (−20 puan). Seçilen pozitifler kısa, prototip övgüler (15.6 kelime). CR'nin karışık bölgesi yalnız negatif etiketle temsil ediliyor. Negatif merkez **kaymamış**, yani kök tur 1 s8'den farklı. N = 16'ya özgü kalıntı açıklanmadı: protokol gereği adım sayısı N ile birlikte değişiyor. Bu sonuç makalede **ödünleşim / I-grubu** olarak yazılır.
3. **Tek-koşum: rastgele_n4_cr s11 0.689.** Sabit tahmin yok. Bu bir kötü-küme olayı (AUC 0.79). Sol kuyruk Pauli 2023'ün CR std'leriyle (N = 2: 12.6, N = 4: 4.2) uyumlu. Ölçüm geçerli.
4. Bit-bit aynılık yok. Her hücrede n = 10/10.

**Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla; kesin tanım: 3 veri, 30 d)**
| kural | koşul | ölçülen | durum |
|---|---|---|---|
| (0) | n < 10 | 10/10 her hücre | ✓ |
| (0b) | k = N, alt örneklem N = 8 ile aynı, rastgele = `create_samples` | CR 40/40 + 10/10 + 10/10 | ✓ |
| (1) | tavanlar | AG/TREC G(4) > 8; CR k4 ≥ 0.909; CR std oranı 0.10 | **İNCELE → teşhis: arıza yok** (kullanıcı teyidi) |
| (2) TUT | D ≥ +1.0 VE p < 0.05 VE Ḡ(16) < Ḡ(8) | +7.77; 2.1·10⁻⁶; **0.68 < 2.41** (kritik koşul G_CR(16) < +1.10: −4.08 ✓) | **sağlanıyor** |
| (3) ÖLDÜR | D < +0.25 | — | değil |

**KARAR (taslak; karar kullanıcının): H14 → TUT ("SetFit'te k-means seçim kazancı N arttıkça küçülür").** İki koşula bağlı:
- (i) Üç tavan İNCELE'si (AG/TREC göreli, CR mutlak + std) kullanıcı tarafından "teşhisle kapandı, arıza yok" diye kabul edilmeli.
- (ii) CR nitelemesi metne girmeli.

Ara karardaki kritik koşul (G_CR(16) < +1.10) sağlandı, ama beklenen yoldan değil: CR'de kazanç küçülmedi, **işaret değiştirdi**. Bu yüzden ikincil iddia (i) "Ḡ(16) > 0" üç veride anlamlı değil (Holm 0.18). "kmeans N = 16'da hâlâ kazandırıyor" cümlesi yalnız AG (+2.86 [+1.65, +4.23]) ve TREC (+3.26 [+1.73, +4.85]) için, veri bazında GA ile yazılabilir.

**Öğrenilen (kesin)**
- Kazancın küçülmesi üç veride de esasen 4 → 8 aralığında: AG −5.65, TREC −5.28, CR −7.19 puan. 8 → 16'da AG ve TREC düz (−1.1 / +0.1), CR'de −4.1. Ḡ +8.45 → +2.41 → +0.68.
- N = 4 kazancı her veride **rastgele kolun düşüşünden** geliyor; kmeans bu düşüşe dirençli. CR'de rastgele düşüş iki kötü-küme seed'inde yoğunlaşıyor. Merkeze-en-yakın seçim düşük N'de bir kuyruk sigortası gibi çalışıyor.
- Kartın "SetFit = prompt benzeri güçlü önsel" ön kabulü N = 4'te tutmadı: G(4) üç veride de beklentinin üstünde. Davranış PATRON'un vanilla rejimine benziyor.
- CR (ikili, doygun duygu verisi): tipiklik seçimi N = 16'da zarar veriyor, çünkü prototip pozitifler sınırı pozitif sınıfa itiyor. Bu, Hacohen 2022'nin "tipiklik avantajı bütçeyle tersine döner" desenine yön olarak uyuyor. Sayısal çıpası yok. Nedeni (seçim mi, adım sayısı mı) ayrıştırılmadı.

**Makale için niteleme ("seçimin değeri N küçüldükçe artar")**
Önerilen ifade: *"Merkeze-en-yakın k-means seçiminin rastgeleye göre kazancı, sınıf başına örnek sayısı azaldıkça büyür: üç veri ortalaması N = 16 → 8 → 4 için +0.7 → +2.4 → +8.4 puan (D = +7.8, p < 10⁻⁵). Kazanç esas olarak N = 4'te rastgele seçimin kötü-küme kuyruğunu ortadan kaldırmasından gelir. N = 16'da kazanç veri setine bağlıdır: AG News ve TREC'te pozitif kalır (+2.9 / +3.3), ikili duygu verisi CR'de ise tersine döner (10 seed'in 9'unda −4.1 puan). CR'deki kaybın çoğu karar eşiğinin kaymasından kaynaklanır."*

Yazılmaması gerekenler:
- "Seçim her N'de kazandırır."
- "N = 4'te kmeans literatür tavanını aşar." Bu sonuç ancak sınırlılık ve tavan ihlali notuyla, tek gövde / val / 10 seed diye yazılır.
- CR N = 16 mekanizması için nedensel iddia (adım sayısı karışık).

CR N = 4 kazancı ortalama yerine **medyan (+3.55) ve kuyruk payıyla** birlikte verilmeli: ortalama +7.25'in %58'i iki seed'den geliyor.

**Bütçe:** tur5b gerçekleşen **0.61 GPU-sa** (40 koşumun `toplam_sure_sn` toplamı; plan 0.61). Kullanılan ≈ 24.79 + 0.61 = **25.40 / 28**, kalan ≈ **2.60**. Plan: tur5c 1.24 + K5 yedeği 0.80 = 2.04, bakiye ≈ +0.56. İsteğe bağlı CR N16 adım-ayrıştırma kolu ≈ 0.2 GPU-sa tutar ve kullanıcı kararıdır. Önerim: H11 ve K5'ten sonra, yalnız mekanizma iddiası yazılacaksa koşulsun.

## 2. H11 — `kmeanstam` (alt örneklemsiz k-means; tur5c) — **KAPANDI: BEDELSİZ** (yeni kazanan adayı değil; kmeans kazanan sabit)
Kaynak: `scripts/tahlil_tur5_h11.py` → `analiz_cache/tahlil_tur5_h11.json` (+ `_cikti.txt`); kapılar `beklenti-tur5c-asama1/2/3.md` (39/39 rc = 0, GEÇTİ). Koşumlar: `runs/20261005-08[2-4]*`, `-09[0-2]*_kmeanstam_{cr,trec,agnews}_s10..19` (30 tam; duman 3 + ön-uçuş 6 sayılmaz). Ebeveyn `kmeans_<v>` s10–19 (tur2a). Yalnız val, CPU.

### 2.1 Ölçüm okuması (n = 10 eşli seed; H_v = kmeanstam − kmeans, puan)
| v | kmeanstam ort ± std (min) | kmeans ort ± std (min) | **H_v** [%95 GA] | tam > km (eşit) | eşli t p (Holm3) | Wilcoxon p | Jaccard tam / km | std oranı vs km / vs R20 |
|---|---|---|---|---|---|---|---|---|
| CR | 0.8979 ± 0.0140 (0.867) | 0.8976 ± 0.0160 (0.870) | +0.03 [−0.74, +0.98] | 2/10 (1) | 0.95 (1.0) | 0.56 | **0.303** / 0.074 | 0.87 / 0.45 |
| TREC | 0.8131 ± 0.0108 (0.797) | 0.8129 ± 0.0177 (0.787) | +0.02 [−1.51, +1.55] | 4/10 (1) | 0.98 (1.0) | 1.0 | **0.303** / 0.072 | 0.61 / 0.34 |
| AG | 0.8563 ± 0.0120 (0.840) | 0.8614 ± 0.0112 (0.843) | −0.51 [−1.31, +0.31] | 3/10 (1) | 0.28 (0.83) | 0.26 | **0.311** / 0.023 | 1.07 / 0.49 |
- **H̄ = −0.15**; toplu 30 çift z-Wilcoxon (z ölçeği kmeans s10–19 std, çift yönlü) **p = 0.40**. Brown–Forsythe (std eşitliği) p 0.55 / 0.20 / 0.81.
- **Seed bağlılığı:** Jaccard üç veride de 0.30–0.31 (kmeans'te 0.02–0.07). Maks. ikili 0.52 / 0.43 / 0.60. Birebir aynı küme yok (0/45 çift). 10 seed'in seçtiği benzersiz örnek 56 / 177 / 102 (kmeans 97 / 308 / 266). Aynı seed'de kmeans ile kesişim 3.5/16, 10.5/48, 3.3/32.
- **Tek değişken (0b):** k = 8 ve m_c = \|P_c\| (30/30), P_c kmeans'le aynı. Küme boyu CR/TREC'te 2 kat, AG'de 5 kat (1000 → 4965–5035). 8/sınıf, tekrarsız.
- **Seçim tanısı:** merkez_cos tam havuzda biraz yüksek (0.807 / 0.740 / 0.690 ↔ 0.795 / 0.736 / 0.660). Yani seçim daha tipik, ama doğruluk değişmiyor.
- **İkincil:** macro-F1 farkı +0.17 / +0.10 / −0.51. ECE CR 0.036 ↔ 0.047, TREC/AG eşit. Sınıf kırılımı birbirini götürüyor: AG Business −4.8 (ham p 0.031) ↔ Sci/Tech +3.3; TREC HUM −3.2 (ham p 0.047) ↔ DESC +1.9, NUM +1.4; CR neg +3.2 ↔ poz −1.8. Düzeltilmemiş p'ler 13 sınıf testinden; çoklu test altında anlamlı değil.
- **Maliyet:** seçim 0.46 / 0.77 / 2.5 s (kmeans 0.36 / 0.40 / 0.70). Eğitim süresi eşit (AG 159 ↔ 150 s). VRAM ≤ 2128 MB.

### 2.2 Kırmızı bayraklar
1. **Yarı-deterministik işaret (kural gereği, bayrak değil):** ortalama Jaccard > 0.25 üç veride de. Kart kuralı: std/kuyruk iddiası geçersiz, yalnız ortalama kıyası kalır. TREC'teki std düşüşü (oran 0.61) varyans azaltma diye **yazılmaz**.
2. Tavan tetiklenmedi: maks H_v +0.03 ≤ +3; CR 0.898 < 0.909; AG 0.856 < 0.880; TREC − R20 +2.93 ≤ +4; std/R20 ≥ 0.34. Kesin sızıntı tavanları uzak.
3. Bit-bit aynılık yok (her veride 1 eşit seed var, kesikli doğrulukta tesadüf; kümeler farklı). n = 10/10. Beklentinin tersi yok.
4. Beklenti uyumu: H̄, CR ve TREC aralıkta. AG −0.51, beklenen aralığın (−0.5…+1.0) 0.01 altında; GA sıfırı kapsıyor, bayrak değil. Jaccard beklenen aralıkta. **Kırmızı bayrak: 0.**

### 2.3 Ön-kayıtlı karar (kart "Öldürme kuralı" sırasıyla)
| kural | koşul | ölçülen | durum |
|---|---|---|---|
| (0) | n < 10 | 10 × 3 | ✓ |
| (0b) | m ≠ \|P_c\| ya da k ≠ 8 | 30/30 doğru | ✓ |
| (0c) | iki seed birebir aynı küme | 0/45 | ✓; Jaccard > 0.25 → yalnız ortalama kıyası |
| (1) | tavanlar | hiçbiri | ✓ |
| (2) BEDELLİ | H̄ ≥ +0.5 ∧ p < 0.05 ∧ ∀v H_v > −1 | H̄ −0.15 | değil |
| **(3) BEDELSİZ** | −0.5 < H̄ < +0.5 | **−0.15** | **sağlanıyor** |
| (4) YARARLI | H̄ ≤ −0.5 ∧ p < 0.05 | — | değil |

**KARAR (taslak; karar kullanıcının): H11 → BEDELSİZ.** kmeanstam **yeni kazanan adayı değil**. Kural (2) tetiklenmediği için tur 6 taze doğrulaması (kmeanstam s0–9) açılmaz. **Kazanan: kmeans (%50 alt örneklemli), sabit.** K5 test kolları değişmez; `k5-hazirlik.md`'deki "test tur 5 bittikten sonra açılmalı" koşulu karşılandı.

### 2.4 Öğrenilen
- %50 alt örneklem k-means seçimine ortalama doğruluk bedeli getirmiyor. Görevi seed bağlılığını (seçim çeşitliliğini) sağlamak ve bunu maliyetsiz yapıyor. Tam havuzda k-means++ başlatmaları benzer çözümlere yakınsıyor: Jaccard 4–13 kat artıyor, 10 seed'in kapsadığı benzersiz örnek yarıya iniyor.
- Hakemin olası sorusu ("kmeans'in düşük std'si alt örneklemin yapay çeşitliliğinden mi?") yanıtlandı: alt örneklemli kmeans seçimleri neredeyse ayrık (Jaccard ≤ 0.07) ve yine dar dağılıyor (H03b, H15). Düşük std yapay değil.
- Merkez kestirimini iyileştirmek (daha yüksek merkez_cos) doğruluğa yansımıyor. Kazanç merkezliğin **varlığından** geliyor (H04), merkezin hassasiyetinden değil.
- Makale satırı: *"Alt örneklemsiz k-means aynı ortalamayı verir (Δ̄ −0.15 puan, p = 0.40), ama seçimleri seed'ler arasında %30 örtüşür; %50 alt örneklem seçim çeşitliliğini maliyetsiz sağlar."*

## 3. TUR 5 KAPANIŞI — bütçe, durma sayacı, deney paketi

### 3.1 Kart kararları (tur 5)
| Kart | Karar | Not |
|---|---|---|
| H14 N-ölçekleme | **TUT (taslak)** | Kullanıcı teyidi bekliyor: tavan/std İNCELE'lerinin "arıza yok" kabulü; CR N16 nitelemesi (§1.6) |
| H11 kmeanstam | **BEDELSİZ** | Kazanan değişmedi (§2) |

### 3.2 Bütçe (GPU-sa; metrics `toplam_sure_sn` toplamı)
| kalem | GPU-sa |
|---|---|
| Tur 4 sonu kullanılan | 20.66 |
| tur5a (H14 AG+TREC, 86) | 4.13 |
| tur5b (H14 CR, 40) | 0.61 |
| **tur5c (H11, 39)** | **1.24** (`.done` toplamı 1.255; plan 1.24) |
| **Tur 5 toplam** | **5.98** (plan 5.87, ×1.02) |
| **Kullanılan** | **≈ 26.64 / 28** |
| **Kalan** | **≈ 1.36** → K5 yedeği 0.80 (A+ k5-teyit ≈ 0.23 koşuyor) → bakiye ≈ +0.56 |
İsteğe bağlı CR N16 adım-ayrıştırma kolu (≈ 0.2) bakiyeye sığar; kullanıcı kararı (19:00 teyit listesi).

### 3.3 Durma sayacı (tahlil-tur1 §7 tanımı; tahlil-tur4 §6.3 devamı)
| Tur | En iyi Δ̄ (kart) | ≥ 0.5? | Sayaç (gevşek) | Katı okuma ("en iyi val ortalamasında artış") |
|---|---|---|---|---|
| 4 | +0.947 (H16) | evet | 0/2 | 2/2 |
| **5** | Kazananı geçebilecek tek kart H11: **H̄ −0.15** (kmeanstam − kmeans). H14 bir ölçekleme kartı; G(N) kazananın iyileştirmesi değil, sayaca girmez. | **hayır** | **1/2** | **2/2 (aşıldı; tur 2'den beri yeni en iyi yok)** |
- Sayaç gevşek okumada 1/2'de. Ancak **deney paketi kapandı**: (a) kullanıcı kararı "tur 5 → K5" (2026-10-04), (b) tetiklenen tur 6 kolu yok (H11 (2) değil, H12 UYGULANAMAZ, H10 (3+) değil, H08 ÖLDÜR), (c) kalan bütçe (≈ 1.36) bir taze doğrulamaya yetmiyor, K5 yedeğine ayrıldı.
- **Deney paketi KAPANDI. Kazanan: kmeans** (H03 → H03b TUT; ablasyon zinciri tam: merkezlik H04, kapsama H10, alt örneklem H11 nötr, marj filtresi H08 gereksiz). İkinci aday vekil8 (H16 TUT; bilgi bütçesi farklı). Sonraki adım K5 (A+: k5-teyit → hash-teyit → test bir kez aç).

### 3.4 Kullanıcı teyidi bekleyenler (19:00 listesi; tur 5'ten)
1. H14: tur5a/tur5b tavan + std İNCELE'lerinin "arıza yok" kabulü → TUT (CR nitelemeli).
2. rastgele_n4_cr s11 (0.689) geçerli ölçüm (Z1 kötü küme, sabit tahmin yok).
3. İsteğe bağlı CR N16 adım-ayrıştırma kolu (≈ 0.2 GPU-sa) mı, sınırlılık mı.
H11 için teyit gerekmez (kural (3), bayrak yok).
