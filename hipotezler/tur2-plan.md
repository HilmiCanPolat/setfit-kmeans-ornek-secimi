# Tur 2 Planı — 1.7 · Hangi 8 Örnek? (K4a, hipotez-tasarımcısı)

*2026-10-04. Girdi: kullanıcı onaylı tur 2 planı (≈3.3 GPU-saat; kalan 13.1), `sonuclar/tahlil-tur1.md` §5–7, H01–H03 Sonuç bölümleri.
Kartlar koşumdan önce yazıldı (M1). Kod yazılmadı, koşum başlatılmadı.*

## Sıralı liste

| Sıra | Kart | Ne | Ebeveyn | Veri × seed | Koşum (duman + ön-uçuş + tam) | GPU-dk | Kümülatif GPU-sa | Onay |
|---|---|---|---|---|---|---|---|---|
| 1 | **H03b** | kmeans taze-seed doğrulaması (H03 İNCELE kapanışı) | `rastgele_taze_<v>` s10–19 (K0; yeniden koşulmaz) | 4 × s10–19 | 0 + 0 + 40 = **40** | 71 | 1.19 | gerekmez* |
| 2 | **H04** | `kmeansrast` ablasyonu: küme-içi rastgele üye | `kmeans_<v>` s10–19 (H03b'nin koşumları) | CR, TREC, AG × s10–19 | 3 + 6 + 30 = **39** | 77 | 2.48 | gerekmez* |
| 3 | **H05** | `temizrast10` ablasyonu: rastgele konum değiştirme | `temiz10_<v>` s0–9 (H01, TUT) | CR, AG × s0–9 | 2 + 4 + 20 = **26** | 54 | **3.38** | gerekmez* |
| 4 (koşullu) | **H06** | `vekil8min` anti-vekil (H02 nedensellik) | `vekil8_<v>` s0–9 (H02) | 4 × s0–9 | 4 + 8 + 40 = **52** | 93 | 4.93 | gerekmez* (bütçe kararı) |

\* Hiçbir kart split, metrik ya da veriyi değiştirmiyor. **Ancak val-kalibre tavan bir karar eşiği değişikliğidir** (aşağıda). Şef bunu kullanıcıya açıkça bildirir.

Süre varsayımı: tur 1 ortalamaları kullanıldı. SST-2 55 s, CR 50 s, TREC 72 s, AG 210 s; kmeans/kmeansrast AG 250 s; duman ≈ 60 s/koşum; vekil8min'e seçim payı +15 s/koşum.

## Toplamlar ve bütçe uyumu

| Kapsam | Koşum | GPU-saat | Tur sonrası kalan (13.1'den) |
|---|---|---|---|
| Zorunlu paket (H03b + H04 + H05) | **105** | **3.38** | 9.7 (6 tur, ort. 1.6/tur) |
| Erken kapı tetiklenirse (H03b ÖLDÜR → H04 tam koşulmaz) | 75 | 2.34 | 10.8 |
| H06 dahil | 157 | 4.93 | 8.2 (6 tur, ort. 1.4/tur) |

- **Sığıyor mu?** Zorunlu paket 3.38 GPU-saat. Kullanıcının onayladığı ≈3.3'ün %2.4 üstünde; pratikte sınırın içinde. Tur 1'de plan 5.9, gerçekleşen ≈5.0 idi (oran 0.85). Aynı oranla beklenen gerçekleşme ≈ **2.9 GPU-saat**.
- **H06 kuralı:** H03b + H04 + H05 gerçekleşen süresi ≤ 3.4 GPU-saat ise ve kullanıcı/şef onaylarsa H06 bu turda koşulur. Aksi hâlde tur 3'ün başına kalır. H06 dahil 4.9 GPU-saat, 6 tur için 8.2 bırakır. Tur 3'te zorunlu AL/belirsizlik satırı (katalog #3, 4 veri × 10 seed ≈ 1.3–1.5) ve K5 öncesi taze-seed doğrulamaları bu bakiyeye sığar.

## Kuyruk düzeni (öneri; deney-yürütücü/şef)

1. **`tur2a`** = H03b, 40 tam koşum. Kod değişmediği için doğrudan aşama 3'tür; beklenti dosyası koşumdan önce yazılır (H03b "Bütçe" satırı).
2. **Kapı K-a (şef, ≈5 dk):** leaderboard'dan Δ̄_taze ve Δ̄^R hesaplanır. H03b kural (3) tetiklendiyse (Δ̄_taze < +0.25 veya Δ̄^R < +0.25) H04 satırları `tur2b`'den çıkarılır ve H04 "KOŞULMADI" olarak kapanır.
3. **`tur2b`** = H04 + H05, `--kademeli`: duman (5) → ön-uçuş (10; aşama-2 kapısı) → tam (50). H04'ün aşama-2 beklentisi `tani.kume_boylari`'nın aynı seed'li kmeans ile eşitliğini içerir. Bu yüzden `tur2a`'nın önce bitmesi gerekir.
4. **`tur2c`** (koşullu) = H06, `--kademeli`: 4 + 8 + 40.
Her kuyruk önceki turdaki gibi çift kanalla çalışır (`kos` + `izle`), `--grad-ckpt` ve `--paralel 1` ile.

## Tahlilin önerisinden sapmalar (gerekçeli)

- **H04 seed'i s0–9 değil s10–19, veri 4 değil 3.** kmeans s0–9 görüldü ve ön-kayıtlı beklentiyi aştı. s0–9'da ebeveynin şans payı ablasyon farkını boş hipotezde bile negatife iter (kazananın laneti). s10–19'da ebeveyn (H03b) ve varyant ikisi de görülmemiştir. Maliyet aynıdır. SST-2'de ayrıştırılacak kmeans etkisi yok (K0'a karşı −0.15), bu da 11 dk kazandırır.
- **H06'ya ikinci zorunlu koşul (Q̄ = vekil8min − R20 ≤ −0.5).** Kullanıcı planındaki "vekil8'den ≥1 puan kötü değilse ÖLDÜR" kuralı korundu. Ancak vekil8 s0–9 görüldüğü için boş hipotez altında bile E[vekil8 − vekil8min] ≈ +1.06'dır (vekil8'in R20 üstü payı). Tek başına bu kural boş hipotezi ≈ %50 geçirirdi.
- **Kart sayısı:** tur başına ≤3 yeni kart kuralı korunur. H03b yeni hipotez değil, H03'ün kapanışıdır; yeni kartlar H04, H05 ve H06'dır.

## Val-kalibre tavan (tur 2'de bütün kartlarda ortak) — GEVŞETME BEYANI

- **Sorun (tahlil-tur1 §3c):** 0.904 değeri N=64 *test* ortalamasıdır. Bizim ölçümümüz tek bir *val* kümesindedir (CR n=338, SE ≈ 1.7 puan). Val kümesinin ortak hatası bütün kolların seviyesini birlikte kaydırır.
- **Tanım:** T_v = R20_v + G_v. G_v, Tunstall 2022 Tablo 2'deki N=64 − N=8 SetFit_MPNet farkıdır: CR +1.9, AG +5.1. R20 tur 1'de dondurulmuştur (CR 0.8901, AG 0.8290). Anlam aynı kalır ("8 seçilmiş örnek = 64 rastgele örnek"), ama aynı val kümesinde kazanç olarak ölçülür.
- **Sonuç:** **CR 0.904 → 0.909 (+0.5 puan GEVŞETME)**; **AG 0.880 → 0.880 (değişmedi)**. SST-2/TREC'te kaynaklı tavan yok; Δ vs R20 > +4.0 (H03 kuralı) korunur. Std-oranı tetiği, R20'ye karşı < 0.30 olarak uygulanır. Kesin sızıntı tavanı CR 0.924 / AG 0.938 değişmedi.
- **Eşik tur 1 sonucuna göre ayarlanmadı:** tur 1'in kmeans_cr değeri (0.9095) yeni eşikte de tetiklerdi.
- **Kullanıcı reddederse:** 0.904 geçerli kalır. CR ≥ 0.904 çıkarsa sonuç İNCELE olur ve karar kullanıcıya gider (tahlil-tur1 §5 H03 son madde).

## Durma kuralı notu
Tur 2'nin Δ̄'si için performans kartı yalnız H03b'dir; H04, H05 ve H06 ablasyondur ve Δ kazancı üretmez. H03b TUT alırsa Δ̄ = Δ̄_taze ≥ +0.5 olur ve sayaç 0/2'de kalır. TUT almazsa tur 2 Δ̄ < 0.5 sayılır ve sayaç 1/2'ye çıkar. Bu durumda tur 3 yeni aile (AL/belirsizlik, katalog #3) ile açılmalıdır.
