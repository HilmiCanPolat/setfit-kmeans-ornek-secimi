# v2-g-v2 aşama 3 İHLAL teşhisi (2026-10-13, şef)

Kapı: `beklenti-v2-g-v2-asama3.md` → 4 üst-sınır İHLALİ (kart §"görülmemiş" → İNCELE; sıra: sızıntı → önek/havuzlama).

| hücre | baseline ort | kmeans ort | üst sınır |
|---|---|---|---|
| e5 × dbpedia14 | 0.9767 | 0.9764 | 0.973 |
| mMiniLM × ttc4900 | 0.742 | 0.7459 | 0.6267 |

1. **Sızıntı yok:** seçilen ∩ val metin eşleşmesi 0/10 koşum (iki hücre de).
2. **Tek değişken sağlam:** `havuz_idx` 10/10 koşumda H19 MPNet aynı-seed seçimiyle birebir (kural 0c).
3. **Yapılandırma doğru:** e5 `onek="query: "`, mMiniLM rev e8f8c211, govde alanları kartla uyumlu; kayıp yakınsamış (≈0.004–0.005).
4. **Yükselme iki kolda eşit** (seçim etkisi değil, gövde düzeyi): mMiniLM çok dilli; MPNet (İngilizce parafraz) Türkçede zayıf — kart mekanizma (c) bunu öngörmüştü. e5 DBpedia tavanı 0.4 puan aşıyor; iki kol aynı.

**Karar: BEKLENTİ HATASI** (üst referans MPNet düzeyine bağlanmıştı; çok dilli/güçlü gövdede yanlış). Arıza değil; hücreler korunur, eşik gevşetilmez, makalede beyan edilir. Tek-koşum kapısı GEÇTİ (91 koşum).
Açılış-2 notu: k = 5 → kartın önceden yazılı k-kuralı: Holm-5, sayım eşiği ⌈0.7·5⌉ = 4/5 (ek sabitleme gerekmez).
