# Konu Kartı — 1.7 · Hangi 8 Örnek? SetFit Az-Örnekli Sınıflandırmada Örnek Seçim Stratejileri

*Kaynak: konu-katalogu.json (yz5), oluşturulma: 2026-10-03*

| Alan | Değer |
|---|---|
| Kategori | 01 — Doğal Dil İşleme & LLM |
| Konu kodu / id | 1.7 / nlp-7 |
| İngilizce başlık | Which 8 Examples? Sample Selection Strategies for SetFit Few-Shot Classification |
| Zorluk | 1 · orkestra uyumu: Çok yüksek |
| Süre tahmini | 1 hafta (toplam birkaç saat) |
| Yayın hedefi | Bildiri / workshop |

## Veri seti
- **Ad:** SST-2 / CR / TREC / AG News alt kümeleri
- **Detay:** HF datasets ile iner · SetFit: sınıf başına 8 örnekle RoBERTa-Large’ın 3k tam eğitimine rakip (resmi iddia)
- **URL:** https://github.com/huggingface/setfit

## Rakip (otoriter yöntem / baseline)
- **Ad:** SetFit varsayılanı: rastgele N örnek seçimi
- **Kod / protokol:** setfit 1.2.0 + sentence-transformers
- **Literatürdeki sonuç (replikasyon çıpası):** Rastgele seçimde varyans çok yüksek — çok seed ile belgelenebilir

## Hedef ve metrik
- **Hedef:** Rastgele seçime karşı ortalama accuracy kazancı + varyans düşüşü
- **Ana metrik:** Accuracy (5 strateji × 10 seed × 4 veri seti)

## Katalogdaki iyileştirme stratejisi (manipülasyon adayları — ön-kayıt için ham liste)
1. Ajan veri setlerini indirir, rastgele-seçim baseline’ını 10 seed ile koşar
2. k-means çeşitlilik tabanlı seçim; embedding uzayında maksimum kapsama
3. Aktif öğrenme (belirsizlik) ve outlier eleme varyantları
4. Sınıf-dengeli zorunlu seçim
5. Katkı: seçim stratejisi × seed varyansı haritası

## Donanım / sistem
- **GPU:** 8GB yeter; küçük modelle CPU’da bile · bir eğitim 1–5 dk
- **Sistem:** Ubuntu 22.04 · setfit==1.2.0 + sentence-transformers (major sürüm sıçraması — pinleme şart)

## Kullanıcı notları / kısıtlar (elle doldur)
- Hesaplama hedefi (yerel / ssh / colab): **A — bu makine, GPU** (GTX 1650 4 GB, sürücü 560.70; `env/ortam-yerel.md`). Seçim: kullanıcı, 2026-10-03.
- Zaman bütçesi (saat) ve tur sayısı üst sınırı: **8 tur / 20 GPU-saat** (2026-10-04 kullanıcı onayıyla **21.5 GPU-saat**: +1.5 varyans ayrıştırması; ardından **28 GPU-saat**: +6.5 kmeans+vekil-ret, N-ölçekleme 4/16, ikinci gövde MiniLM). Durma kuralı: ardışık 2 turda Δacc (val, ortalama) < 0.5 puan → K5. Seed: 10 (kart gereği; baseline ve kazanan dahil). Bütçe değişikliği kullanıcıya sorulur.
- Kapsam: kartta olduğu gibi — 4 veri seti (SST-2, CR, TREC, AG News) × 5 strateji × 10 seed (kullanıcı, 2026-10-03).
- Kapsam dışı bırakılanlar: Türkçe veri (konu 1.8'in kapsamı); LLM/API tabanlı seçim.


## K5 kararı (2026-10-05)
Çıkış A (dar tezli iyileştirme). Makale: makale_workspace/setfit-kmeans-ornek-secimi.

- 2026-10-05 akşam: hakem M7 gereği dış baseline turu (val-only) — kullanıcı onayı; bütçe ~30.5 GPU-sa.
