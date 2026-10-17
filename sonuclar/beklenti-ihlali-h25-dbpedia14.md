# Beklenti ihlali / İNCELE — H25 `havuztc_dbpedia14` (2026-10-16 00:45, şef)

**Bulgu:** birleşik kapı (`kapi_birlesik --kuyruklar h25-yerel h25-yerel-v2 --asama 3 --yetim-disla`) 80/80 koşum rc=0; tek İHLAL:
`havuztc_dbpedia14` 10-seed val ortalaması **0.9735** > üst sınır **0.973** (H19 (b) tavanı; kartta İNCELE eşiği, KIRMIZI değil). Aşım 0.0005 (0.05 puan).
Diğer 79 kural + tüm tek koşum / süre / alan kuralları OK.

**Kartın sırası (H25 "görülmemiş eşik": sızıntı → tek değişken (0b) → kapsam):**
1. **Sızıntı — YOK.** Koşum öncesi CPU denetimi (`sonuclar/h25-cpu-denetim.md`, 2026-10-14, GEÇTİ): dbpedia14 × {havuzkm, havuztc} × s0–9 seçilen∩val = ∅ (metin), seçilen∩test = ∅ (manifest havuz∩test = 0). Koşumların `secim.json` `havuz_idx`'i bu denetimdeki seçimlerle **80/80 birebir** (2026-10-16 şef karşılaştırması).
2. **Tek değişken (0b) — GEÇTİ.** 0b-i etiket permütasyonu değişmezliği, 0b-iii n=C·N, 0b-iv alt/küme hash eşitliği CPU denetiminde OK. 0b-ii: `config.json` farkı ebeveynle (typiclust_dbpedia14 / kmeans_dbpedia14, s0) yalnız `--secim`, kimlik/etiket alanları ve kuyruk `kural.alt_sinir` (izleme eşiği, eğitimi etkilemez); eğitim argümanları aynı.
3. **Bağlam:** ebeveyn kollar aynı tavana zaten dayanıyor (val s0–9 ort.): kmeans 0.9728, typiclust 0.9711, baseline 0.9696; tek koşum maksimumları 0.975–0.978. Eşik (HAST, test makro-F1) val doğruluğuyla kıyaslanıyor; dbpedia14 tavan verisi.

**Karar (kart: "Sızıntı yoksa veri kalır ve İNCELE beyan edilir"; eşik gevşetilmez):** ARIZA YOK. dbpedia14 Aile 6/6b'de kalır; sonuç tablosunda `havuztc_dbpedia14` İNCELE (b) olarak işaretlenir ve bu teşhis beyan edilir. Yeniden koşum yok.
