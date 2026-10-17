# Teşhis — kuyruk `tur5a` (H14 N-ölçekleme, AG + TREC) aşama 3 İHLAL

*2026-10-05 · deney-tahlilci (Mod 1b) · yalnız val; test dosyaları açılmadı · GPU kullanılmadı (CPU, `CUDA_VISIBLE_DEVICES=""`).*
Girdi: `beklenti-tur5a-asama3.md`, `tek-kosum-tur5a-asama3.md`, `runs/20261005-0[3-7]*_{rastgele,kmeans}_n{4,16}_{agnews,trec}_s10..19` (80 tam koşum; duman 4 + ön-uçuş 2 sayılmadı), N = 8 ebeveynleri (`rastgele_taze_<v>`, `kmeans_<v>` s10–19), `scripts/rakip_kos.py`, `varyantlar/kmeans/secim.py`, `hipotezler/H14.md`.
Betik: `scripts/teshis_tahlil_tur5a_h14.py` → `sonuclar/analiz_cache/teshis_tahlil_tur5a_h14.json` (+ `_cikti.txt`).

## HÜKÜM
**ARIZA BULUNMADI → GERÇEK ETKİ.** Sızıntı yok. Protokol kart tanımına birebir uyuyor. Rastgele kolun N = 4 düzeyi, aynı gövdeyle (paraphrase-mpnet-base-v2) koşulan bağımsız SetFit ölçümüyle (Pauli ve ark. 2023, Tablo 2) uyumlu. Kazanç kmeans kolunun yükselmesinden gelmiyor. Rastgele kol N = 8 → 4'te literatürde beklenen ölçüde düşüyor, kmeans kolu ise bu düşüşe dirençli kalıyor. İhlal, kartın göreli tavanından (G_v(4) > +8.0) kaynaklanıyor. Bu tavan "prompt rejimindeki en büyük kazancın ≈ 2 katı" olarak, yani sezgisel kurulmuştu. Gözlenen +9.62 / +8.47 ise PATRON'un vanilla rejimi aralığında (TREC +11.3, ≈ 5/sınıf) kalıyor. **Tavan gevşetilmez ve kart değiştirilmez.** İhlal makalede açıkça yazılır: "N = 4'te göreli tavan aşıldı; teşhis: arıza yok". Sonucun kabulü kullanıcı teyidine bağlıdır.

## İhlaller
| kural | ölçülen | tavan | kaynak |
|---|---|---|---|
| kmeans_n4_agnews − rastgele_n4_agnews | **+9.62** [%95 GA +7.43, +12.09], 10/10 seed pozitif | +8.0 | H14 (b) |
| kmeans_n4_trec − rastgele_n4_trec | **+8.47** [+6.29, +10.71], 10/10 | +8.0 | H14 (b) |
Diğer tavanlar geçti: G_v(16) AG +2.86 / TREC +3.26 (≤ +5). AG kmeans mutlak değeri N4 0.8536 / N16 0.8735, ikisi de < 0.88. std oranı ≥ 0.30 (AG N4 0.33, TREC N4 0.87). Tek-koşum kapısı GEÇTİ.

## (a) Sızıntı — seçilen ∩ val
| denetim | AG (r4/k4/r16/k16) | TREC (r4/k4/r16/k16) |
|---|---|---|
| normalize tam metin eşleşmesi (`havuz_idx` → metin; küçük harf, boşluk sıkıştırma) | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| ilk 60 karakter eşleşmesi | 0 / 0 / 1 / 1 | 0 / 0 / 0 / 0 |
| en yakın val kosinüsü ≥ 0.98 (dondurulmuş MPNet) | 0 / 0 / 0 / 0 | 4 / 5 / 9 / 16 (240/240/960/960 seçim içinde) |
| koşum başına en yüksek seçilen–val kosinüsü (10 seed ort.) | 0.70 / 0.77 / 0.84 / 0.86 | 0.85 / 0.91 / 0.97 / 0.98 |
- Tam metin sızıntısı yok. Bu, veri manifestosundaki havuz ∩ val = 0 temizliğiyle tutarlı.
- AG'deki tek önek eşleşmesi aynı havuz örneği: "AT&T Wireless sells dedicated messaging device…". rastgele_n16 s19, kmeans_n16 s13 ve N = 8 kmeans s13'te seçilmiş. Val'deki karşılığı aynı olayın farklı ifadesi (cos 0.969) ve **etiketi farklı** (havuz Sci/Tech, val Business). Bu yüzden doğru sınıfa yardım etmez. İki kolda ve yalnız N = 16'da görülüyor, N = 4 kollarında yok. AG'nin bilinen yakın-kopya gürültüsüne bir örnek (manifest: train içi etiket çatışması 22).
- TREC'te kosinüs ≥ 0.98 olan çiftler kalıp sorulardan geliyor ("What is the … of …?"). Bunlar **iki kolda da** var. N = 4'te fark yok denecek kadar küçük (4 ↔ 5). N = 4 kazancını açıklayamaz. N = 16'da kmeans'te daha sık (16 ↔ 9): tipiklik seçiminin doğal sonucu, makalede I-grubu notu olarak yazılır.
- Kazancın kaynağı sızıntı olsaydı kmeans'in mutlak değeri sıçrardı. Tersine, kmeans N = 8 → 4'te **düştü** (AG −0.78, TREC −5.15).

## (b) Protokol
| denetim | sonuç |
|---|---|
| `secim.json` sınıf başına sayı | AG {4,4,4,4} / {16×4}; TREC {4×6} / {16×6}. 80/80 ✓; `n_shot` = N, `n_egitim` = N·C ✓ |
| Rastgele kolun kaynağı | `setfit.data.create_samples(havuz, N, s)` (Tunstall `create_fewshot_splits`'in çağırdığı resmî yol; K0 N = 8 ile aynı). `sample_dataset` **değil**. Bu bilinçli bir seçim: kart (0b) ve K0 ile tutarlı. CPU'da yeniden üretim **40/40 bit-bit eşit** (AG + TREC × N4/N16) |
| İçiçelik | rastgele_4 ⊆ rastgele_8 ⊆ rastgele_16: **10/10 seed, iki veri**. Pandas örneklemesinin beklenen davranışı. N = 4 rastgele kümesi, aynı seed'in N = 8 kümesinin ilk 4 örneğidir. Bu, kollar arasında gizli bir fark olmadığını gösterir |
| kmeans k | Her sınıfta `kume_boylari` ve `merkez_cos` uzunluğu = N (4 / 16) ✓. `_kmeans_sec` CPU'da yeniden üretildi: **40/40 eşit** |
| Alt örneklem (0b) | Sınıf başına alt örneklem indeks özeti N = 4, 8 ve 16'da **aynı** (20/20 seed × veri). m_c N'den bağımsız ✓ |
| Eğitim adımı | AG 40 / 160, TREC 60 / 240 = 2.5·N·C ✓ (N = 8: 80 / 120). grad_ckpt = 1, maks. VRAM 2156 MB (< 3500) |
| Süre ~ N | AG rastgele 51 → 120 → 257 s, kmeans 82 → 150 → 299 s. TREC rastgele 28 → 55 → 110 s, kmeans 25 → 52 → 105 s. N ile yaklaşık doğrusal ✓ |
| M1 | `H14.md` mtime 2026-10-04 18:02 < ilk N ≠ 8 koşumu 2026-10-05 03:17 ✓ |

## (c) Rastgele N = 4'ün düşüklüğü
| | ort ± std | min | sınıf ort. (en düşük) | < 0.30 sınıf hücresi |
|---|---|---|---|---|
| AG rastgele N4 | 0.7574 ± 0.0349 | 0.692 | World 0.78, Sports 0.90, Business 0.69, Sci/Tech 0.66 (min 0.396) | 0 / 40 |
| AG rastgele N8 (K0) | 0.8217 ± 0.0303 | 0.755 | 0.87 / 0.96 / 0.76 / 0.71 | 0 |
| TREC rastgele N4 | 0.6767 ± 0.0408 | 0.623 | DESC 0.43, ENTY 0.54, ABBR 0.76 (8 val), HUM 0.85, NUM 0.82, LOC 0.81 | 0 / 60 |
| TREC rastgele N8 (K0) | 0.7810 ± 0.0426 | 0.707 | DESC 0.64, ENTY 0.65, … | 0 |
- **Çöküş yok.** Hiçbir seed × sınıf hücresi 0.30'un altına düşmüyor. Düşüş geniş tabanlı: AG'de Business/Sci-Tech, TREC'te DESC/ENTY (çok-modlu sınıflar). Seed dağılımı tek modlu, uç küme yok (AG 0.69–0.81, TREC 0.62–0.74). Std N = 8'in ×1.15 (AG) / ×0.96 (TREC) katı. Kart beklentisi (×1.2–1.6) AG'de alt sınırda, TREC'te altında.
- **Literatür çıpası (yeni, aynı rejim):** Pauli, Derczynski ve Assent 2023, *AncSetFit*, EMNLP, Tablo 2 (https://aclanthology.org/2023.emnlp-main.692/; erişim 2026-10-05). SetFit, paraphrase-mpnet-base-v2, 20 tekrar, test kümesi. **AG News: N = 2 65.3 ± 6.2, N = 4 76.5 ± 3.6, N = 8 82.8 ± 2.4.** CR: 75.5 ± 12.6 / 86.8 ± 4.2 / 89.6 ± 1.5. Bizim AG rastgele N4 0.7574 ± 0.035, Pauli 76.5 ± 3.6'nın 0.8 puan içinde. N = 8 → 4 düşüşü bizde −6.43, Pauli'de −6.3. **Rastgele kol beklenen düzeyde.** TREC için SetFit N = 4 kaynağı bulunamadı; Pauli TREC'i yalnız geliştirme setinde kullanıyor, sayı vermiyor. Uydurulmadı. TREC'in iç tutarlılığı: rastgele N4/N8 = 0.866 (AG 0.922). Altı sınıflı, çok-modlu TREC'te daha dik bir düşüş beklenir.
- Aynı tablo, N = 4'te seçim/çıpa türü bir bilginin SetFit'te büyük kazanç getirebildiğini de gösteriyor. AncSetFit − SetFit (etiket anlamı çıpası; seçim değil, farklı mekanizma) AG'de N = 2'de +10.7, N = 4'te +5.1, N = 8'de +1.4. Kazancın N küçüldükçe hızla büyüdüğü bir desen bu.

## (d) Tavanın kaynağı uygun muydu?
- Kart (b): "G_v(4) > +8.0 = prompt rejimindeki en büyük seçim kazancı +3.4'ün ≈ 2 katı; vanilla +11.3 SetFit'te beklenmez". Bu bir **sezgisel ölçekleme**, doğrudan ölçülmüş bir değer değil. Ön kabul "SetFit güçlü önselli (prompt benzeri) rejimdir" idi. Ancak N = 4'te SetFit'in rastgele std'si (AG 3.5–3.6) PATRON vanilla (4.6) ile prompt arasında. Düzeyi (76.5) ise PATRON prompt 8/sınıf (83.1) yerine vanilla 8/sınıf (73.7) değerine daha yakın. Yani N = 4'te SetFit, vanilla rejime yaklaşıyor.
- Gözlenen G(4) değerleri (AG +9.6, TREC +8.5), PATRON vanilla BERT-KM aralığında kalıyor (AG +5.4 @8/sınıf, TREC +11.3 @≈5/sınıf) ve onu aşmıyor.
- **Sonuç:** Tavan "yanlış kaynaklı" değil, **muhafazakâr kaynaklı**. N = 4 rejimine özgü daha iyi bir çıpa (Pauli 2023) rastgele kolun normal olduğunu gösteriyor. Tavan sonradan değiştirilmez (çıpa ilkesi). İhlal, teşhisle kapatılan bir İNCELE olarak kayda geçer.
- Uç değer bayrağı (makalede saklanmaz): AG'de kmeans_4 (0.8536) ≈ rastgele_16 (0.8449). E = +0.87, yani "N örnekle 4N rastgeleye yetişme". Kart (a)'nın gerekçesine göre bu, PATRON'daki en iyi durumun (BERT-KM 32 ≈ rastgele 128) **sınırı**. Aşılmıyor ama sınırda. TREC'te kmeans_4, rastgele_16'nın −5.47 gerisinde. Bu yüzden genel bir "4× örnek verimi" iddiası yazılamaz.

## (e) Kazanç nereden geliyor?
| | rastgele 8 → 4 | kmeans 8 → 4 | ΔG = G(4) − G(8) | rastgele 8 → 16 | kmeans 8 → 16 |
|---|---|---|---|---|---|
| AG | **−6.43** | −0.78 | +5.65 | +2.32 | +1.21 |
| TREC | **−10.43** | −5.15 | +5.28 | +3.51 | +3.58 |
- Kazanç artışı **rastgele kolun düşüşünden** geliyor. kmeans N = 4'te yükselmiyor, yalnız daha az düşüyor (AG'de neredeyse hiç). Mekanizma kartla uyumlu (H14 (1)–(2)): az örnekte rastgele kümenin sınıf merkezini tutturma olasılığı düşüyor. Merkeze-en-yakın seçim (H04: kazancın ≈ %90'ı merkezlik) bunu sabitliyor.
- Sınıf bazında G(4) (k − r, puan): AG World +9.7, Sports +4.5, Business +9.4, Sci/Tech +15.0. TREC DESC +7.0, ENTY +16.4, ABBR +18.8 (8 val örneği; gürültülü), HUM −1.7, NUM +12.4, LOC +8.4. HUM bedeli (N = 8'de −3.1) N = 4'te de sürüyor. Kartın "k = 4 kapsama kaybı DESC/ENTY'yi düşürür" endişesi gerçekleşmedi: ENTY kazancı en büyüklerden biri.
- kmeans N = 4'te AG std 0.011 (rastgele 0.035; oran 0.33). Jaccard 0.028 < 0.25, yani yarı-deterministik değil. Kararlılık seçimin kendisinden geliyor.

## Önerilen düzeltme / yeniden koşum
**Yok.** Kod/protokol düzeltmesi gerekmiyor, yeniden koşum yok, ek seed yok (M9). tur5b (CR) aynı kodla koşmaya devam eder. Kart kuralları `tahlil-tur5.md` §1'de hesaplandı. Ara karar CR beklemede.
**Kullanıcı teyidi gerekenler:** (i) Tavan ihlalinin "teşhisle kapatıldı, arıza yok" diye kabulü. (ii) Pauli 2023'ün `literatur-cipa.md`'ye N = 4 çıpası olarak eklenmesi (yalnız ek kaynak; mevcut eşikler değişmez).

## Günlük arıza tablosu satır önerisi
| 2026-10-05 | tur5a aşama 3 İHLAL: kmeans_n4 − rastgele_n4 AG +9.62, TREC +8.47 > +8.0 (H14 (b)) | sızıntı / N yanlış / rastgele kolun yolu (create_samples ↔ sample_dataset) / k ≠ N / adım ölçeği / rastgele çöküşü / tavan yanlış kaynaklı | `scripts/teshis_tahlil_tur5a_h14.py`: seçilen ∩ val (metin, önek, kosinüs), seçimlerin 80/80 CPU yeniden üretimi, alt örneklem özeti, içiçelik, sınıf kırılımı, Pauli 2023 Tablo 2 çıpası | Hata yok. Rastgele N4 Pauli 2023 ile uyumlu (AG 75.7 ↔ 76.5; düşüş −6.4 ↔ −6.3). Kazanç rastgele düşüşünden geliyor (kmeans 8 → 4 AG −0.8). Tavan muhafazakâr-sezgisel; G(4) PATRON vanilla aralığında | Yok (tavan değişmez; İNCELE teşhisle kapandı, kullanıcı teyidi) | Yok |
