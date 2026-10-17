# v2 · Emotion · H19 "görülmemiş kadar iyi" (a) İNCELE teşhisi (deney-tahlilci, mod 1b/teşhis)

*Tarih: 2026-10-08. Tetik: VAL'de `kmeans_emotion` − `baseline_emotion` Δ = +7.93 puan > +5.0 (H19 eşik (a)). Eşik gevşetilmedi. Sıra kart gereği: sızıntı → boru hattı → Jaccard. Ek olarak mekanizma incelendi.*
*Betikler (CPU, `CUDA_VISIBLE_DEVICES=""`; ortak kod değiştirilmedi): scratchpad `emo_teshis.py` (40 koşumda sızıntı, boru hattı, dağılım, sınıf, önsel, tipiklik, Jaccard) ve `emo_repro.py` (kmeans seçiminin CPU'da yeniden üretimi).*

**Test kilidi beyanı.** `preds_test_kilitli.csv` ve `test_kilitli.json` açılmadı. `data/emotion/test.parquet` dosyasından **yalnız `text` sütunu** okundu (`columns=["text"]`). Bu, v1'deki gibi seçilen ∩ test kesişim **sayımı** içindi (normalize ve gevşek metin). Test etiketi, test tahmini ve test doğruluğu okunmadı. Aşağıdaki tüm sayılar VAL'e aittir.

## Hüküm: **GERÇEK ETKİ, ARIZA YOK** (val düzeyinde)
Kart kuralı gereği Emotion H19'da kalır ve "İNCELE (sızıntı yok, boru hattı temiz)" diye beyan edilir. Kararı test belirler (açılış-1).
Mekanizma iki parçalıdır:
1. **Kuyruk sigortası (baskın).** Kazanç, rastgelenin kötü seed'lerinde toplanıyor.
2. **Dağılımın tamamında kayma (ikincil).** Medyan farkı +5.8 puan. Rastgelenin iyi yarısında bile Δ +3.1.

Kazanç **önsel/çoğunluk sınıfı istismarı değildir.** En büyük kazanç azınlık sınıflarında. Makro-F1 kazancı, doğruluk kazancından büyük.

## 1. Sızıntı: YOK
| Denetim | Sonuç |
|---|---|
| Havuz ∩ val / havuz ∩ test (normalize tam metin; yeniden hesap, manifestle aynı) | **0 / 0** |
| Havuz ∩ val / havuz ∩ test (gevşek [0-9a-z]) | 1 / 0. Havuzdaki bu tek satır 40 koşumun hiçbirinde seçilmedi. |
| Seçilen ∩ val, kmeans 20 seed × 48 (normalize / gevşek) | **0 / 0** |
| Seçilen ∩ test, kmeans (yalnız metin sayımı; normalize / gevşek) | **0 / 0** |
| Aynı denetim, baseline 20 seed | 0 / 0 / 0 / 0 |
| Dosya erişimi | `secim.py` yalnız `havuz` ve havuz gömme önbelleğini okuyor. Önbellek anahtarı `pool_sha` + `model_rev` olarak doğrulanıyor. val/test okunmuyor. |

## 2. Boru hattı: TEMİZ
- **Etiket eşlemesi.** `splits.json` eşlemesi 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise; bu `dair-ai/emotion` sırasıdır. 40/40 koşumda `secim.json.etiketler` = `pool.label[havuz_idx]` ve `hf_train_idx` = `pool_train_idx[havuz_idx]`. 40/40 `preds_val.label` = `val.label`.
- **Sayım.** 40/40 koşumda sınıf başına tam 8 örnek var, toplam 48, tekrarsız. kmeans seçimlerinin sınıf dağılımı her seed'de 8×6 (dengeli; rastgele kolla aynı N).
- **Tek değişken (0b).** İki kolun komutu yalnız `--secim` ve `--seed` alanlarında farklı. Hiperparametreler aynı: lr 2e-5, 120 gövde adımı, R = 20, max_seq 256, grad-ckpt. Cihaz aynı (GTX 1650). Rastgele kol rakibin `create_samples` fonksiyonunu kullanıyor (SetFit `sample_dataset` yolu).
- **CPU yeniden üretimi.** kmeans `havuz_idx` 20/20 seed'de bit-bit aynı çıktı.
- **Metrik.** `val_accuracy` ve `val_macro_f1`, `preds_val.csv`'den yeniden hesaplandı; 40/40 tam eşleşme.
- **Val dengesiz** (joy 0.352, sadness 0.275, surprise 0.040; çoğunluk ikilisinin payı 0.627). Önsel kayması iddiası test edildi ve **tutmadı**:

| Ölçüt | kmeans | rastgele | Δ |
|---|---|---|---|
| Tahmin edilen joy payı (gerçek 0.352) | 0.244 | 0.214 | +0.030 |
| Tahmin edilen sadness payı (gerçek 0.275) | 0.226 | 0.223 | +0.003 |
| Çoğunluk ikilisi payı (gerçek 0.627) | 0.470 | 0.437 | +0.033 |
| Tahmin ↔ val önseli TVD | **0.166** | 0.196 | −0.030 (eşli p 0.07) |

Dengeli eğitim yüzünden iki kol da çoğunluğu az tahmin ediyor. kmeans gerçek önsele biraz daha yakın, ama payı yalnız +3 puan değişiyor. Bu, +7.9 puanlık kazancı açıklamaz. Kazanç azınlık sınıflarında daha büyük olduğu için açıklama yönü de ters düşüyor (§3).

## 3. Mekanizma
**Seed dağılımı (val doğruluğu, puan, n = 20 eşli).**

| | ort ± std | medyan | min | en kötü 3 | en iyi 3 | max |
|---|---|---|---|---|---|---|
| kmeans | 56.46 ± 3.65 | 55.75 | **50.50** | 51.33 | 61.50 | 64.50 |
| rastgele | 48.53 ± 5.90 | 49.95 | 37.80 | 39.00 | 55.77 | 57.10 |
| fark | **+7.93** (eşli medyan +7.05) | +5.80 | +12.7 | +12.3 | +5.7 | +7.4 |

- **Anlamlılık:** eşli t p = 9.1e-5, Wilcoxon p = 1.0e-4, kazanma 17/20. Kaybedilen 3 seed: s5 −4.7, s19 −2.3, s17 −0.1.
- **Kuyruk.**
  - Rastgele doğruluğu ile Δ arasında Spearman ρ = **−0.84** (p 3e-6). Rastgelenin alt yarısında Δ **+12.7**, üst yarısında +3.1 (7/10 pozitif).
  - "Felaket" seed sayısı (rastgele medyanı − 10 = 39.95 altı): kmeans **0**, rastgele 2 (s12 37.8, s6 38.6).
  - **kmeans'in en kötü seed'i (50.5), rastgelenin medyanından (49.95) yüksek.**
- **Std oranı** 0.62 (Brown–Forsythe p 0.022). (d) eşiği 0.30'un üstünde, yani tetik yok.
- **Makro-F1:** kmeans 53.53 ± 2.80, rastgele 44.27 ± 5.84, Δ **+9.26** (18/20, p 4.7e-6), std oranı 0.48. Dengeli doğruluk (sınıf geri çağırmalarının ortalaması) 58.62'ye karşı 48.88. Makro kazancın doğruluk kazancından büyük olması, kazancın çoğunluk istismarı olmadığını gösterir.

**Sınıf bazında val geri çağırma (puan, 20 seed ortalaması).**

| sınıf (val payı) | kmeans | rastgele | Δ | eşli p | kazanma |
|---|---|---|---|---|---|
| sadness (0.275) | 58.1 | 52.3 | +5.8 | 0.09 | 12/20 |
| joy (0.352) | 51.6 | 44.2 | +7.4 | 0.014 | 14/20 |
| love (0.089) | 54.5 | 35.4 | **+19.1** | 1e-5 | 19/20 |
| anger (0.138) | 58.6 | 52.6 | +6.1 | 0.016 | 14/20 |
| fear (0.106) | 63.9 | 58.0 | +5.9 | 0.042 | 13/20 |
| surprise (0.040) | 65.0 | 50.9 | **+14.1** | 3e-4 | 17/20 |

Kazanç 6/6 sınıfta pozitif. En büyükleri, rastgelenin en zayıf ve en değişken olduğu iki azınlık sınıfında (love, surprise). Sınıf geri çağırmalarının seed std'si de her sınıfta düşüyor (örnek: fear 12.5 → 6.2).

**Seçilen örneklerin niteliği.**
- **Tipiklik** (sınıf ortalamasına kosinüs, dondurulmuş MPNet): kmeans 0.640 ± 0.010, rastgele 0.496 ± 0.015. Havuz ortalaması 0.496, havuzun p90'ı 0.647. kmeans havuzun yaklaşık en tipik %10'undan seçiyor.
- **Uzunluk:** kmeans **10.4 kelime**, rastgele 19.1. Havuz ortalaması 19.2, val ortalaması 19.1.
- kmeans kısa, prototip niteliğinde "i feel X" cümleleri seçiyor (s0 örnekleri: "im feeling good now", "i am feeling spiteful"). Duygu sözcüğü baskın oluyor, gürültülü ve uzun tweet'ler dışarıda kalıyor.
- **Rastgele kolun kendi içinde** tipiklik ile doğruluk ilişkisizdir: ρ = −0.03. Tipiklik yayılımı dar (0.48–0.52); tipikliğe göre en alttaki 5 seed 48.1, en üstteki 5 seed 47.7. Yani etki "rastgelenin biraz daha tipik çekilişi" düzeyinde değil, rejim değişikliği düzeyinde. 40 koşum birlikte alındığında ρ = 0.62 çıkıyor, ama bu ilişkiyi kol farkı taşıyor.
- **[KEŞİF] Önsel ↔ doğruluk.** Her iki kolda TVD ile doğruluk ters ilişkili: rastgelede ρ −0.73, kmeans'te ρ −0.83. Tahmin dağılımını bozan seçimler doğruluğu düşürüyor. kmeans bu bozulmayı ortalamada azaltıyor (TVD −0.030); kuyruk sigortasının bir parçası bu olabilir. Nedensel iddia kurulmaz.

**Jaccard (0c, seed bağlılığı).** kmeans için ortalama ikili Jaccard **0.054** (max 0.129) ≤ 0.25, kural geçiyor. Rastgele için 0.002. 20 seed × 48 seçimde 565 benzersiz örnek var; en sık seçilen örnek 11/20 seed'de geçiyor. kmeans yarı-deterministik değil. Std düşüşü, aynı örneğin tekrar tekrar seçilmesinden gelmiyor.

## 4. Literatür çıpası
- **Rastgele kol çıpada.** Bizim val sonucumuz 48.53 ± 5.90. SetFit N = 8 Emotion için Tunstall ve ark. 2022 T2 test sonucu **48.8 ± 4.5** (https://arxiv.org/abs/2209.11055). Aşama V YEŞİL aralığı [0.4505, 0.5255] içinde. Rakip bozulmamış, yani Δ'yı şişiren bir "çökmüş rastgele" durumu yok.
- **kmeans mutlak eşiklerin altında.** kmeans 56.46 < (b) 0.762 (SetFit N = 64, Tunstall 2022 T2) ve < (c) 0.926 (tam veri FT).
- **Bağlam.** Bu, N = 8'den N = 64'e çıkışın sağladığı ≈ 27.7 puanlık kazancın yaklaşık %29'u kadar. Benzer büyüklükte seçim etkileri, zayıf öğrenici rejiminde literatürde var: PATRON T3/T4'te vanilla-FT TREC'te BERT-KM − rastgele +11.3 (https://ar5iv.labs.arxiv.org/html/2209.06995). +7.9 değeri "olanaksız" bölgede değil.
- **Kart beklentisiyle çelişki (beyan).**
  - H19 Emotion için Δ −2.0…+3.0 (merkez +0.5) öngörmüştü. Val sonucu bu aralığın çok üstünde. Kart, rakip std'si 4.5 olduğu için "kuyruk sigortası olası" notunu düşmüştü; gözlenen mekanizma bu notla uyumlu.
  - v1'deki "duygu verilerinde etki yok" gözlemi ikili SST-2 ve CR'den geliyordu. Emotion 6 sınıflı ve azınlık sınıflı; kartın C ile artan sigorta gerekçesi burada işliyor.
  - Bu bir **beklenti hatasıdır, arıza değildir.** Eşik ve beklenti değiştirilmez.

## 5. Kalan riskler / açılış-1 için notlar
- **Val → test aktarımı belirsiz.** Val, test dağılımıyla aynı resmi bölünmeden geliyor. kmeans ön-tanımlı; val üzerinde ayar ya da seçim yapılmadı, bu yüzden val'de seçim yanlılığı (kazananın laneti) yok. Yine de test Δ'sının > +5 kalması olasıdır. O durumda (a) testte de tetiklenir ve aynı beyan ("İNCELE: sızıntı yok, mekanizma kuyruk sigortası + tipik kısa prototip") kullanılır.
- **Uzunluk kayması.** kmeans 10 kelimelik prototip cümleler seçiyor; bu bir **ödünleşim adayıdır.** Uzun ya da karmaşık test cümlelerinde avantaj küçülebilir. Açılış sonrası **betimsel** bir uzunluk-kırılımı önerilir (karar değiştirmez; M7).
- **İzlenecek.** kmeans'in kaybettiği s5 (−4.7) rastgelenin en iyi seed'i (57.1). Kuyruk sigortası, iyi rastgele çekilişlerde küçük bir bedel çıkarabilir.

**Kırmızı bayrak sayısı: 0** (sızıntı 0, boru hattı 0, Jaccard geçti, std oranı > 0.30, mutlak eşik altı, rakip çıpada).
