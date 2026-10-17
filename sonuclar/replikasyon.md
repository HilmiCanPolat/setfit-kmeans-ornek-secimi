# Baseline Replikasyonu — SetFit rastgele N=8 (K3)

*2026-10-03 · kuyruk `k3-baseline-v3` (48/48 rc=0, 4908 s, GTX 1650) · metrik `val_accuracy` · 10 seed (0–9)*
Ayrıntılı kapı çıktıları: `replikasyon-cr.md`, `replikasyon-agnews.md`; beklenti kapıları:
`beklenti-k3-baseline-v3-asama2.md` (GEÇTİ), `beklenti-k3-baseline-v3-asama3.md` (GEÇTİ).

| Veri | Bizim (val, ort ± std, n=10) | min / max | Literatür (test) | Tolerans → kabul | Karar |
|---|---|---|---|---|---|
| CR | 0.8831 ± 0.0401 | 0.7781 / 0.9142 | 88.5±1.9 (Tunstall 2022 T2) / 89.6±1.5 (Pauli 2023 T2) | ±0.0225 → [0.8625, 0.9185] | **YEŞİL** (`replikasyon_kapisi.py` rc=0) |
| AG News | 0.8362 ± 0.0157 | 0.803 / 0.859 | 82.9±2.8 / 82.8±2.4 | ±0.03 → [0.798, 0.859] | **YEŞİL** (rc=0) |
| SST-2 | 0.8824 ± 0.0161 | 0.8532 / 0.9002 | çok-seed değer yok (tek model kartı 0.859) | — | **onaylı SARI** (kullanıcı kararı 2026-10-03: kapısız, protokol-eşdeğer) |
| TREC-6 | 0.7865 ± 0.0189 | 0.7593 / 0.8190 | değer yok (makaledeki TREC-QC 50 sınıf) | — | **onaylı SARI** |

*Std = örneklem std'si (n−1). SST-2/TREC satırları kapıdan geçmediği için 10 seed değerinden `statistics.stdev` ile hesaplandı (2026-10-03 düzeltmesi: ilk sürümde şef doğrulanmamış 0.0164/0.0186 yazmıştı; K3.5 tahlilcisi yakaladı).*

## Protokol farkları (makalede beyan)
- Kapı **val** üzerinde, literatür **test** değeri → yarı-genişlik 1.5× (çıpa §3; ön-kayıtlı). Test kilitli (K5'te bir kez).
- Eğitim seed'i = seçim seed'i (resmî betikte eğitim seed'i 42 sabit) — `rakip/KURULUM.md` R3.
- Gradyan checkpointing (`--grad-ckpt`): bellek tekniği; denklik testi agnews s0/s1'de val ve macro-F1 birebir aynı.
- Tam liste: `rakip/KURULUM.md` "Protokol farkları".

## İlk gözlem (K3.5'e girdi)
- **CR'de std 0.040, literatür std'sinin (0.019) ~2 katı** — seed 8 (0.7781) diğer seed'lerden (0.861–0.914) ~10 puan geride.
  Seçilen 8'li kümenin sonucu kökten değiştirebildiğinin doğrudan kanıtı; konunun tezinin hammaddesi.
- Seed 0/1 değerleri üç ayrı kuyrukta (k3-baseline, -v2, -v3) birebir aynı → koşum deterministik.

## Test (K5, tek açılış)
*2026-10-05 · deney-tahlilci · test kilidi 09:48:27'de bir kez açıldı (`sonuclar/.test_kilidi_acildi`). Kaynak: `sonuclar/test-sonuclari.json` (`kol_ozet.R20`, `literatur`), `test-sonuclari.md`. Yeni koşum yok. Rakip kol **R20** = rastgele seçim, baseline s0–9 ∪ K0 s10–19 (n = 20). Metrik `test_accuracy` (puan).*

| Veri | R20 test (ort ± std, n=20) | min / max | macro-F1 ort | Literatür (test, N=8) | Fark | Tolerans (±1 lit. std) | Karar |
|---|---|---|---|---|---|---|---|
| CR | 89.77 ± 2.82 | 79.26 / 92.55 | 89.06 | 88.5 ± 1.9 (Tunstall 2022 T2) / 89.6 ± 1.5 (Pauli 2023 T2) | +1.27 | \|1.27\| ≤ 1.9 | **tolerans içi** |
| AG News | 82.90 ± 2.12 | 77.08 / 85.30 | 82.69 | 82.9 ± 2.8 / 82.8 ± 2.4 | −0.00 | \|0.00\| ≤ 2.8 | **tolerans içi** |
| SST-2 | 88.86 ± 1.76 | 85.50 / 91.54 | 88.83 | çok-seed çıpa yok | — | — | **onaylı SARI** (korunur; kapısız) |
| TREC-6 | 81.00 ± 9.17 | 58.40 / 92.40 | 77.01 | çıpa yok (literatürdeki TREC-QC 50 sınıf) | — | — | **onaylı SARI** (korunur; kapısız) |

- Test'te de rakip literatürle uyumlu: CR ve AG, K3'teki val kapısının (1.5× yarı-genişlik) da içinde ([0.8625, 0.9185], [0.798, 0.859]).
- SST-2/TREC için literatür çıpası olmadığından kullanıcı onaylı SARI notu (2026-10-03) aynen geçerli. Test değeri bu satırlarda yalnız betimseldir.
- ⚠ TREC R20 test std'si 9.17 puan; val'de 3.2. Kaynak: 3/20 seed'de DESC→ABBR çöküşü (test DESC sorularının %85.5'i kısa tanım sorusu, val'de %28.7) **[TSB]**. Ayrıntı `sonuclar/karar.md` §1, `analiz_cache/k5_trec_seed_sinif.csv`, `k5_trec_desc_tanim.csv`. Bu bir replikasyon hatası değil, test kümesi alt-tip kayması. Rakip koduna dokunulmadı.
