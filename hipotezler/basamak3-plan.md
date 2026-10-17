# Basamak 3 Planı — H24 (7B ICL demo seçimi + SetFit ↔ ICL) · uygulama özeti

*Ön-kayıt: 2026-10-09 (dosya mtime esas), `H24.md` ile birlikte. Bu dosya yalnız tasarımdır: kod yazılmadı, koşum başlatılmadı. Bağlayıcı tanımlar `H24.md`'dedir; çelişki olursa kart geçerlidir.*

## 1. Kapsam
| Öğe | Seçim | Gerekçe |
|---|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct-AWQ` @`b250375`, fp16, vLLM + prefix caching | 4-bit 7B ≈ 5.5 GB → T4 16 GB'a sığar. Önek önbelleği olmadan maliyet ≈ 50× artar |
| Veri | emotion (C = 6, 48 demo ≈ 1.7k token), ttc4900 (7, 56 demo ≈ 7.7k, 128-token kesme), dbpedia14 (14, 112 demo ≈ 9.5k) | N·C demo bağlama sığıyor. Üç rejim var: duygu/gürültülü etiket, Türkçe konu, tavan. ng20 (160 uzun demo), banking77 ve clinc150 (616/1200 demo; çok-örnekli ayrı rejim) dışarıda → H25 adayı (isteğe bağlı) |
| Kollar × seed | {baseline, kmeans, typiclust, kcenter} × s0–9 × 3 veri = **120** + sıfır-atış 3 + teyit 2 | Demolar SetFit `secim.json` dosyalarından sha256 ile kopyalanır; yeniden seçim yapılmaz |
| Sabitler | Şablon birebir (kartta); demolar (etiket, havuz_idx) ile sıralanır, sonra seed'li permütasyon (rng 24000 + s) → **aynı seed'de etiket dizisi 4 kolda aynı**; greedy, max_tokens 12, stop "\n"; ayrıştırma kuralı kartta | Tek değişken = demo kimliği |
| Değerlendirme | val tam (1000 / 363 / 1000); test (yol B/C) emotion 2000, ttc 908, dbpedia 2000 (etiketsiz indeks alt örneklemi, rng 2410) | Bütçe; dbpedia SE ≈ 0.4 puan |

## 2. Akış (Kaggle; sıra bağlayıcı)
0. **Yerel CPU:** `varyantlar/icl/` kodu + paket (3 veri + 120 `secim.json` + sha256 manifesti + dbpedia test indeksleri). kcenter koşumları bitmediyse kcenter seçimleri CPU'da üretilir ve sonra hash ile teyit edilir. `kuyruk/v3-icl.beklenti.json` yazılır. Şablon sha256'sı ve indeks sha256'sı günlüğe girer.
1. **`icl-duman`** (≈ 0.5 T4-sa): vLLM sürüm pini; AWQ'nun sm75'te çalıştığı, prefix caching ve NaN yokluğu doğrulanır. 3 veri × (`icl_sifir` + `icl_baseline` s0) val'in ilk 100 örneği + tekrar (uyuşma ≥ %99). Ölçülenler: tok/s, önek tokenı, VRAM, geçersiz oranı, etiketlerin ilk-token ayrıklığı. **Karar yalnız süre ve geçersiz oranıyla verilir; duman doğrulukları karar girdisi değildir.** Geçersiz > %10 ise şablon ya da ayrıştırma düzeltmesi **H24b kartıyla** yapılır. H24b tam koşumdan önce yazılır, bütün kollara uygulanır ve gerekçesi yalnız geçersiz oranıdır. → **Bütçe merdiveni** (P ≤ 13 / ≤ 20 / > 20 T4-sa).
2. **`icl-a`** (T4×2, iki bağımsız süreç; GPU0: emotion → ttc4900, GPU1: dbpedia14): her veri için `icl_sifir` → `icl_baseline` s0–9 → **(0a) işlerlik + (0b) biçim kapısı, kernel içinde** → kmeans → typiclust → kcenter → (0e) A+ teyit (kmeans_emotion s3, baseline_ttc4900 s7).
3. **Yerel:** `cek.py` → `beklenti_kontrol.py --kuyruk v3-icl` → val tahlili (`icl_analiz.py`, test_* okunmaz).
4. **Test** (yalnız yol B/C): açılış-4 (`_v2_a4`) ya da açılış-1 Aile 5. Ön koşul: kullanıcı onayı.

## 3. Bütçe (tahmin; duman kesinleştirir)
| Kalem | T4-sa |
|---|---|
| Duman | 0.5 |
| 120 tam koşum (≈ 26 M önbelleksiz token @ 1000–2500 tok/s) | 2.9–7.2 |
| Önek doldurma + uzun önek dikkat okuması | ≈ 0.9 |
| Sıfır-atış 3 + teyit 2 + oturum kurulumu | ≈ 0.7 |
| **Toplam** | **≈ 4.5–9.5 (merkez 6.5)** · T4×2 iki süreçle duvar ≈ 3–5 sa |
| (isteğe bağlı) sıra ablasyonu (a) | +0.6 |

Plandaki "~10–13 sa Kaggle" içinde kalıyor. Kaggle önceliği: Basamak 3 > H22 D1-v1 > H22 v2 (basamak4-plan §9-5). Haftalık kota sıfırlanınca (≈ 10.10) ilk kernel olarak başlar.

## 4. Kullanıcı kararına bırakılan noktalar
1. **Test yolu (açılış-1'den ÖNCE):** **A** yalnız val (test açılmaz) · **B** ayrı açılış-4 (tasarımcı önerisi; kart şimdi donuyor, koşulsuz koşma taahhüdü) · **C** açılış-1'e Aile 5 (açılış-1, Basamak 3 bitene dek ertelenir).
2. **Kaggle bütçesi:** ≈ 6.5 T4-sa (üst 9.5). Merdiven: P > 13 ise dbpedia14 küçülür; P > 20 ise kullanıcıya sorulur.
3. **PROTOKOL BEYANI — onay:** dbpedia14 ICL testinin 2000'lik alt örneklemi ve 128-token kesme kuralı.
4. **T4×2'de iki paralel süreç** (veri başına tek GPU; "aynı donanım" kuralı veri düzeyinde korunur). Kabul edilmezse tek süreç kullanılır (duvar ≈ 2×).
5. Banking77 / CLINC150 dışarıda. İsteğe bağlı **H25** (Banking77 çok-örnekli, 616 demo, val-yalnız [KEŞİF], ≈ 2–4 T4-sa) istenirse ayrı kart yazılır.

## 5. Sıralama (Basamak 3)
| Kart | Kazanç (0–10) | P(bilgilendirici) | Maliyet | Oran | Gerekçe |
|---|---|---|---|---|---|
| H24c (SetFit ↔ ICL) | 7 (hakemin "neden LLM değil" sorusuna doğrudan yanıt; hangi yön çıkarsa çıksın yayınlanır) | 0.90 | ortak | — | H24a ile aynı koşumlar. Ek maliyet yalnız sıfır-atış |
| H24a (kmeans ↔ rastgele, ICL) | 6 (seçim bulgusunun sisteme özgü mü genel mi olduğu; olumsuz/İHMAL sonucu da makale değeri taşır) | 0.75 (AKTARILIR + KISMEN + İHMAL) | 6.5 T4-sa (hepsi) | ≈ 1.0 | Birincil karar, ana aile |
| H24b (typiclust/kcenter, ICL) | 3 | 0.6 | ≈ +50% (koşumların yarısı) | ≈ 0.4 | Bütçe merdiveninde kesilmez (seed ve kol sabit), yalnız veri küçülür |
| H25 (Banking77 çok-örnekli, aday) | 3 | 0.5 | 2–4 | ≈ 0.5 | Yazılmadı; kullanıcı isterse |

Kapanmış kartlara referans: H09 öldü (soğuk-başlangıç belirsizlik zararlı) → ICL'de belirsizlik kolu yok; Margatina 2023 de ICL'de belirsizlik örneklemesinin kötü olduğunu bildiriyor. H12 uygulanamadı ve H08 öldü (vekil/marj filtreleri ek getiri vermedi) → bunlar ICL'ye taşınmadı. H13b ayar başarısız → ICL şablonunda ayar taraması yapılmaz (tek ön-kayıtlı şablon; yalnız biçim kapısı düzeltmesi, H24b ile).
