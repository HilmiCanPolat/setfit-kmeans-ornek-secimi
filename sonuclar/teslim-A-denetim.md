# Teslim kontrol listesi §A denetimi — K5 öncesi (test kilidi gerektirmeyen maddeler)

*2026-10-05 · deney-tahlilci · kaynak: `.claude/skills/konudan-makale/references/teslim-kontrol-listesi.md` §A. Test kilitli dosyalar (`preds_test_kilitli.csv`, `test_kilitli.json`, `data/*/test.parquet`) açılmadı. GPU kullanılmadı. tur5c (H11 `kmeanstam`) bu denetim sırasında koşuyordu.*
Durum kodları: **VAR** · **KISMİ** (var ama eksik / güncel değil) · **YOK** · **K5'te** (test kilidi ya da kullanıcı kararı gerektirir).

| # | Madde | Durum | Kanıt yolu / not |
|---|---|---|---|
| 1 | `konu.md` + `konu.json`; kapsam dışı, bütçe, durma kuralı, hesaplama hedefi | **VAR** | `konu.md` §40–43 (hedef A, 8 tur / 20→21.5→28 GPU-sa, kapsam dışı: Türkçe veri, LLM seçim); durma kuralı `orkestrasyon_durumu.md` K1 satırı |
| 2 | `env/ortam-*.md`, `env/KURULUM.md`, `env/requirements.lock` | **VAR** | `env/ortam-yerel.md` + `.json`, `env/KURULUM.md`, `env/requirements.lock` (65 satır) |
| 3 | `notlar/literatur-cipa.md` + `references-cekirdek.bib` | **VAR** | iki dosya da var. Bib 30 künye (Tunstall 2022, Pauli 2023, Hacohen 2022, PATRON…). Üretmeye gerek olmadı. ⚠ Not: H13b kartında atıflanan Mosbach 2021 çekirdek bib'de yok (K6 literatür fazında eklenmeli) |
| 4 | `data/data_manifest.md` (indirme, hash, split, sınıf dağılımı, sayısal sızıntı, lisans, seed'li val) | **VAR** | `data/data_manifest.md` (+ `.json`). Val seed = 1234, sınıf-katmanlı, lisans tablosu var, sızıntı = 0 (orkestrasyon K2 satırı) |
| 5 | `rakip/KURULUM.md` (pinli commit, protokol farkları, süre/donanım); rakip kodu değişmemiş; `rakip_kos.py` metrics + progress | **VAR** | `rakip/KURULUM.md` (pip ↔ commit 22/22 özdeş, "Rakip koduna yama: YOK", §Protokol farkları R3). `scripts/rakip_kos.py` her koşumda `metrics.json` + `progress.json` yazıyor (`runs/*`) |
| 6 | `sonuclar/replikasyon.md` YEŞİL / onaylı SARI; ≥ 3 seed; seed'ler farklı | **VAR** | CR, AG **YEŞİL**. SST-2, TREC **kullanıcı onaylı SARI**. 10 seed, seed'ler farklı (std > 0) |
| 7 | `hata-analizi.md` + `hata-kirilim.csv` + `scripts/hata_kirilim.py` (kazanan için yeniden koşulmuş) | **VAR (bu denetimde tamamlandı)** | K3.5: `hata-analizi.md`, `hata-kirilim.csv`, `scripts/analiz_hata_kirilim.py` (rol dosyasındaki `hata_kirilim.py` karşılığı). **Kazanan:** `scripts/hata_kirilim_kazanan.py` → `hata-kirilim-kmeans-s10-19.csv`, `hata-kirilim-kmeans-s0-19.csv`, `hata-kirilim-kmeans.md` (önce/sonra). Önce/sonra **figürü** henüz yok (K6'da `kanit-cikarici`) |
| 8 | Her kart `hipotezler/H*.md` koşumdan önce, tek değişken, kaynaklı eşik, Sonuç dolu; `SIRALAMA.md` güncel | **KISMİ** | 18 kart var (H01–H16, H03b, H13b). Ön-kayıt kanıtı: her kuyruğun `kuyruk/<ad>.beklenti.json` mtime'ı `baslat.json:baslangic`'ten önce (23/23 ✓). Kart dosyalarının mtime/birth zamanı yeniden yazımlar yüzünden kanıt olarak kullanılamıyor. **Eksik:** `H14.md` Sonuç bölümü hâlâ şablon (karar `tahlil-tur5.md` §1.6'da, kullanıcı teyidi bekliyor). `H11.md` Sonuç şablon (tur5c koşuyor, beklenen). `SIRALAMA.md` son değişiklik 10-04 23:31: tur 4–5 sonuçları işlenmemiş |
| 9 | Her kuyruk: `.jsonl` + `.beklenti.json` + `runs/kuyruklar/<ad>.KUYRUK.done`; `beklenti-*.md`; durdurulanlar için teşhis | **KISMİ (raporlandı, üretilmedi)** | 24 jsonl / 24 beklenti.json ✓. `.KUYRUK.done` 20/23 başlatılmış kuyrukta var. **Eksik:** `k3-baseline` ve `tur1-v2` (ikisi de Claude Code reaper'ı tarafından kesildi; günlük arıza tablosunda kayıtlı; yerlerini k3-baseline-v2/v3 ve tur1-v3 aldı). `tur5c` koşuyor (beklenen). `k5-teyit` henüz başlatılmadı (K5'te). 4 KUYRUK-DURDU (k3-baseline-v2, tur1, tur2b, tur2c) için teşhis var ama adı `tesis-*.md` değil: `beklenti-tur1-asama2-teshis.txt`, `beklenti-tur2b-asama2-teshis.md`, `beklenti-tur2c-asama2-teshis.md`. k3-baseline-v2 teşhisi günlük arıza satırında (VRAM). Ek teşhisler: `beklenti-tur4b-teshis.md`, `-tur5a-`, `-tur5b-` |
| 10 | `kosum.py durum`: yarım/yetim yok; `runs/BILDIRIM.log` tam | **VAR** | `kosum.py durum` son satırı: `ÖZET: BITTI=964, KOSUYOR=1` (koşan = tur5c `kmeanstam`). Yetim 0. İki eski yetim rc=96 damgalı (`20261003-160403_onucus_sst2_s1`, `20261004-004936_kmeans_agnews_s2`). `BILDIRIM.log`: 966 BAŞLADI / 963 BİTTİ. Fark = 2 YETİM-DAMGA + 1 koşan. 23 KUYRUK-BAŞLADI / 20 KUYRUK-BİTTİ / 4 KUYRUK-DURDU |
| 11 | `sonuclar/leaderboard.csv/md` (val); n<3 makaleye girmez; eşleştirilmiş p | **VAR (bu denetimde üretildi)** | `leaderboard.csv` (965 koşum; SK `leaderboard.py`, eski 243 satırlık sürümün yerine). `leaderboard-val-final-{sst2,cr,trec,agnews}.md` (SK çıktısı; p yalnız baseline s0–9 ile). `leaderboard.md` (`scripts/leaderboard_val_final.py`; eşli kontrol s0–9 → baseline, s10–19 → K0, s0–19 → R20; duman/ön-uçuş hariç; n<3 işaretli: yalnız `kmeanstam_agnews` n=1, koşuyor). `leaderboard-tur1-*.md` dokunulmadı |
| 12 | `sonuclar/ablasyon.csv`: kazanan zincirindeki her değişiklik tek tek geri alınmış, ≥ 3 seed | **KISMİ (bu denetimde üretildi)** | `ablasyon.csv` + `ablasyon.md` (`scripts/ablasyon_val.py`): merkezlik (kmeansrast), kapsama (tipik8), seçim (K0 ve R20), marj filtresi ekleme (kmeanstemiz), 2×2 etkileşim. n = 10 (R20: 20). **Eksik satır:** alt örneklem (kmeanstam, H11) BEKLEMEDE, tur5c bitince betik yeniden koşar |
| 13 | Test kilidi bir kez açılmış; `*-test` varyantları; test leaderboard | **VAR (K5, 2026-10-05)** ⟵ *test gerektiriyordu* | Kilit 09:48:27'de bir kez açıldı (`sonuclar/.test_kilidi_acildi`; `test-sonuclari.json/.md`). A+ teyit: 8 `*-test_s10` koşumu, hash 8/8 aynı (`k5-hash-teyit.md`). Test leaderboard: `sonuclar/leaderboard-test.md` (`scripts/leaderboard_test.py`). Test sonrası betimsel analiz: `scripts/k5_betimsel_test_sonrasi.py` [TSB] |
| 14 | `sonuclar/karar.md` | **VAR** ⟵ *test gerektiriyordu* | `sonuclar/karar.md`: ön koşul hükmü KISMEN TUTARLI; öneri A (dar tez); B yedek; C desteklenmiyor. **Seçilen çıkış: KULLANICI KARARI BEKLENİYOR (19:00).** Seçim gelince `karar.md` + `konu.md`'ye yazılacak (şef) |
| 15 | `gunluk/deney-gunlugu.md`: tur satırları, arıza tablosu, bütçe sayacı, başarısız denemeler eksiksiz | **KISMİ** | Tur tablosu (ÖLDÜR satırları dahil), arıza tablosu ve bütçe maddeleri var. **Eksik:** ayrı "Başarısız denemeler" tablosu yok (H08, H09, H12, kmeansrast/tipik8 vb. tur satırlarına dağılmış). Bütçe sayacı başlık satırları eski yer tutucularla duruyor ("0 / K1'de yazılacak"); güncel değerler alttaki maddelerde |
| 16 | Deney kanıt paketi (yz5 §9) beşi | **KISMİ** | (1) günlük VAR (madde 15 eksikleriyle). (2) replikasyon tablosu VAR. (3) ablasyon VAR, H11 satırı beklemede. (4) ≥ 3 seed istatistik VAR (val; test K5'te). (5) başarısız denemeler analizi: ayrı tablo YOK |
| 17 | `orkestrasyon_durumu.md`: K0–K5 işaretli, açık koşum yok, K6 devir satırı | **KISMİ / K5'te** | K0–K3.5 [x]. K4 satırı **güncel değil** ("ŞU AN BURADA tur 3…"; gerçekte tur 5 son kuyruğu koşuyor). K5/K6 boş (beklenen). Açık koşum var (tur5c) |
| 18 | `dashboard/durum.js` güncel, kapı başına şef notu | **KISMİ / K5'te** | `dashboard/durum.js` son güncelleme 10-05 08:13 (tur5c başlangıcı), `notlar.jsonl` 27 not. K5 kapısı sonrası yeniden üretilecek |

## Test dışı eksikler (K5 öncesi kapatılabilir, CPU / yazı işi)
1. `H14.md` Sonuç bölümü (karar tahlil-tur5 §1.6'da; kullanıcı teyidinden sonra karta işlenmeli).
2. `SIRALAMA.md` ve `orkestrasyon_durumu.md` K4 satırı tur 4–5 durumuna güncellenmeli.
3. `gunluk/deney-gunlugu.md`: ayrı "Başarısız denemeler" tablosu (H08 ÖLDÜR, H09 ÖLDÜR, H12 UYGULANAMAZ, H06 anti-vekil, MiniLM gövde vb.) ve bütçe sayacı başlığının güncellenmesi.
4. `ablasyon.csv` alt örneklem satırı: tur5c bitince `scripts/ablasyon_val.py` yeniden koşturulmalı (`BEKLEMEDE` kümesinden `kmeanstam` çıkarılarak).
5. (Bilgi) `k3-baseline` ve `tur1-v2` `.KUYRUK.done` damgası yok. Bu iki kuyruk reaper kesintisinin kalıntısı ve günlükte kayıtlı. Damga üretilmedi.

## Tutarlılık bulguları (ayrıntı `ablasyon.md` §5, `hata-kirilim-kmeans.md` §3)
- Ablasyon değerleri tahlil-tur2/3/4/5 ve k5-hazirlik ile **birebir** (Δ, GA, Holm). Toplu p'ler tanım farkı nedeniyle farklı: tahliller z-ölçekli Wilcoxon, burada ham fark.
- ⚠ `k5-hazirlik.md` §1.1 "yansız yarı" SST-2 **−0.35** yazıyor. Doğrusu −0.3555 → **−0.36** (tahlil-tur2 de −0.36). Yuvarlama hatası.
- ⚠ `scripts/analiz_hata_kirilim.py` glob'u (`*_<varyant>_<veri>_s*`) `kmeans` için `minilm_kmeans` / `varayr_kmeans` / `duman_` / `onucus_` koşumlarını da yakalıyor, sonra gelen üstüne yazıyor. Baseline analizi bundan etkilenmedi (önekli baseline yok). Kazanan analizi sarmalayıcıyla düzeltildi.
- Bilgi: `leaderboard.md`'de baseline SST-2 0.8825, `replikasyon.md`'de 0.8824. Ham değer 0.88245, fark yalnız yuvarlamadan.

## K5 eki — test gerektiren maddeler (2026-10-05, deney-tahlilci, test açıldıktan sonra)
Test kilidi gerektiren maddeler ⟵ *test gerektiriyordu* işaretiyle güncellendi. Durumları:

| # | Madde | Test gerektiren kısım | Durum |
|---|---|---|---|
| 6 | Replikasyon | Rakibin test değeri literatür toleransıyla | **VAR**: R20 test CR 89.77 ↔ 88.5 ± 1.9, AG 82.90 ↔ 82.9 ± 2.8, ikisi de tolerans içinde. `replikasyon.md` §"Test (K5, tek açılış)" eklendi (4 veri; SST-2/TREC onaylı SARI korunur) |
| 7 | Hata analizi (kazanan, önce/sonra) | Test kırılımı | **KISMİ**: TREC test sınıf kırılımı var [TSB] (`analiz_cache/k5_trec_seed_sinif.csv`, `karar.md` §1). Dört verinin tamamı için test kırılımı yok; K6'da `kanit-cikarici` isteğe bağlı üretebilir |
| 11 | Leaderboard (val + test ayrı) | Test leaderboard | **VAR**: `leaderboard-test.md` |
| 12 | Ablasyon | Test'te ablasyon tutarlılığı | **VAR (Aile 3)**: bireysel anlamlılık yok, I_TREC +9.72 (p 0.040) tekrarlandı. `ablasyon.csv` test sütunu K6'da (`kanit-cikarici`) |
| 13 | Test kilidi / test leaderboard | — | **VAR** (yukarıda) |
| 14 | `karar.md` | — | **VAR**; seçilen çıkış: **KULLANICI KARARI BEKLENİYOR (19:00)** |
| 15 | Günlük | K5 satırı | **VAR**: tur tablosuna K5 satırı + bütçe satırı; "Başarısız denemeler B" tablosuna test'te düşen 3 alt iddia [K5]/[TSB] etiketiyle eklendi (TREC anlamlılığı, tipik8 TREC zararı, vekil8 AG sınırda) |
| 16 | Kanıt paketi (≥ 3 seed istatistik, test) | Test istatistiği | **VAR**: n = 20 / 10, Holm aileleri |
| 17 | `orkestrasyon_durumu.md` K5 satırı | Kullanıcı seçimi | **K5'te (açık)**: çıkış seçimi KULLANICI KARARI BEKLENİYOR (19:00); sonra şef işaretler |
| 18 | Dashboard | K5 kapısı notu | **K5'te (açık)**: şef |
