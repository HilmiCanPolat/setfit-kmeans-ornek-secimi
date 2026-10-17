# H26 uygulaması (deney-geliştirici, 2026-10-16)

Kart: `hipotezler/H26.md` sha256 `2c9d98f463183ccfc88d3b18dc144e792157854c0410c64994850c9e1180f9d3` (değiştirilmedi; eşik gevşetilmedi).
Kullanıcı kararları (2026-10-15 19:41): bütçe **S-D**; karar ailesi enron + amzcf (Aile 7); imdb yalnız S-D eki, **kapısız**; amzcf birincil metriği **MCC**; seed s0–19.
Hiçbir H26 koşumu yapılmadı. Hiçbir H26 val/test değeri görülmedi. GPU'da yalnız 1 regresyon dumanı koşuldu (v2 emotion, aşağıda).

## 1. Değişen / eklenen dosyalar
| dosya | değişiklik | sha256 |
|---|---|---|
| `scripts/rakip_kos.py` | `VERILER_V3 = ("enron","amzcf","imdb")` → `VERILER`'e eklendi (veri `data/<ad>/{pool,val,test}.parquet`, alanlar `text`/`label`, kesme 256 = `MAX_SEQ_GOVDE["mpnet"]`). `mcc()` yardımcısı (`sklearn.metrics.matthews_corrcoef`; kartın tanımı) ve `metrics.json`'a `val_mcc` (val tahminlerinden, `preds_val.csv` ile aynı tahmin). Docstring notu. `test_kilitli.json` **değişmedi** (test MCC yalnız açılış-5 betiğinde `preds_test_kilitli.csv`'den). Seçim/eğitim yolu değişmedi. | önce `d34689d0…`, sonra `39e4f9b2360b79d8d0f7cb7b0b9c88932b1b9e7e6741277967c6f172c18d66c2` |
| `varyantlar/_ortak/denetim_h26.py` (yeni) | CPU denetimi (eğitimsiz): (R) regresyon + (V3) H26 seçim denetimi (8/sınıf, tekrarsız, ∩val = ∅, ∩test = ∅ manifestten, seed bağlılığı, kmeans iki üretim birebir). `metrics.json` / preds / test okunmaz. | `d8acf2e80a1fb2041fff0bba72f34e2d36be43b8d0b2037b2a5114e6d6521b83` |
| `scripts/kuyruk_h26_yaz.py` (yeni) | `h26-g0`, `h26-r`, `h26-k` kuyrukları + beklenti dosyaları (var olanın üzerine yazmaz). | `341ba5b4e8497a37bab21eb634547108e68bbd403d2b0955189aafc9bf1ca924` |
| `varyantlar/_ortak/gomme.py`, `scripts/gomme_kur_v2.py`, `varyantlar/kmeans/secim.py`, rakip (setfit) | **değişmedi**. `gomme.veri_adi` `havuz.attrs["veri"]`'yi `rakip_kos.py`'den alır. Havuz > 20000 kuralı enron/imdb'ye kendiliğinden uygulanır. | — |

## 2. Regresyon (H25 `denetim_h25.py` yöntemi)
- **Seçim (CPU), `denetim_h26.py` (R) → GEÇTİ 46/46.** rastgele / kmeans / typiclust × v1+v2 verileri × s0, s10. Yeni kodun ürettiği `havuz_idx`, `etiketler` ve `sinif_basina`, runs/ altındaki eşleşen **yerel** koşumların hepsinin `secim.json`'u ile birebir aynı. Atlananlar: clinc150 kmeans/typiclust (yerel gömme önbelleği yok); v1 typiclust s0 ve banking77 kmeans/typiclust (yerel koşum yok). runs/ altındaki 170 Kaggle koşumu referans alınmadı. Bunun nedeni banking77 kmeans'ta önceden bilinen Kaggle↔yerel eşitlik bozmasıdır (H21 şef kararı 2026-10-13; yerelde 599/616 ve 588/616 kesişim). Bu farkın bu değişiklikle ilgisi olmadığı ayrıca sınandı: eski `rakip_kos.py` (scratch kopyası) ile yeni kod banking77 kmeans s0/s10'da birebir aynı seçimi üretiyor. Rapor: `sonuclar/h26-cpu-denetim.md`, `varyantlar/_ortak/denetim/secim_denetimi_h26.json`.
- **v2 duman val (GPU, 1 koşum, ön planda, 29.5 s):** `runs/20261016-004816_regr_h26_emotion_s0` (kosum.py, asama 1, kuyruksuz). Komut `--veri emotion --seed 0 --n 8 --secim rastgele --hizli --grad-ckpt`. Referans `runs/20261007-212736_duman_emotion_s0` (v2-rakip-yerel):
  - val_accuracy 0.345 = 0.345, val_macro_f1 birebir. Süre dışı bütün ortak metrics alanları birebir.
  - `preds_val.csv` sha256 aynı (`ff8ae5ef…`); `preds_test_kilitli.csv` sha256 aynı (`3d9168de…`, yalnız bayt hash'i; içerik okunmadı); `secim.json` birebir (süre hariç).
  - `val_mcc` 0.217189… = eski koşumun `preds_val.csv`'sinden hesaplanan MCC (yardımcının doğrulaması).
  - Yeni anahtar yalnız `val_mcc`; ötekiler H21'den.
- **V3 (CPU, rastgele, s0–19):** enron/amzcf/imdb → 60/60 seçim 16 örnek, 8/8, tekrarsız; seçilen∩val 0; seçilen∩test = ∅ (manifest v3 havuz∩test 0); s0–19 kümeleri ikişer farklı; C = 2. kmeans V3 denetimi gömme önbelleği gerektiriyor → `h26-g0`'dan sonra aynı betikle (aşağıda adım 2).

## 3. Kuyruk dosyaları (koşumdan önce sabitlendi)
| kuyruk | satır | içerik | jsonl sha256 | beklenti sha256 |
|---|---|---|---|---|
| `h26-g0` | 3 | `gomme_{enron,amzcf,imdb}` (gomme_kur_v2.py; tek aşama, kademeli değil). Beklenti `n_onbellek`: enron 20000, amzcf 4497, imdb 20000 (ana 20k ∪ ref 2k; ref ⊂ ana, CPU'da hesaplandı) | `63d877d680465d746c0e2ff3b965b335fc7a19a710947c33f448abca6d3662bb` | `bfd5ff359318f4e2d02ad6e3489382102d957dc84e14983bcce633afeec1104a` |
| `h26-r` | 62 | aşama 1: `duman_baseline_{enron,amzcf}` s0 `--hizli` (2) · aşama 3: `baseline_{enron,amzcf,imdb}` s0–19 (60) | `5998052ee032306403f949e604938f2084148ef12e8835c33e0164d1f20912fb` | `4ba1a6ec97c4e05053203b6d5e707276cdcd76e8a213a5cf022e9d7db75dc133` |
| `h26-k` | 62 | aşama 1: `duman_kmeans_{enron,amzcf}` s0 `--hizli` (2) · aşama 3: `kmeans_{enron,amzcf,imdb}` s0–19 (60); ebeveyn `baseline_<v>/s<s> (h26-r)` | `734e32434abf5f8a14c432a5be8453556f7cc7acbbb95ba340ed042711478df5` | `00abddceaebb9d9b0a46ded0920652638871ee7ad84c9f998d1b655d2eab4cdb` |

Komut gövdesi H19 ile birebir: `rakip_kos.py --veri <v> --seed <s> --n 8 --secim {rastgele|kmeans} --grad-ckpt`. İki kol arasındaki tek fark `--secim`. Canlı kural `{"nan_kes","min_adim":1,"sabit_sn":600,"ilerleme_zorunlu_sn":300}`, `alt_sinir` yok. Gerekçe: tek koşum alt sınırı tahlilde `_tek_kosum`'dan okunur; kart amzcf için "teşhis; ölçüm geçerli kalır" der; H21'de v2-teyit rc=95 dersi yaşandı. Süre sınırı: enron 12 dk, amzcf 5, imdb 16, duman 8, gömme 30/10/30.

**Beklenti = kartın Ek A'sı birebir.** Aşağıdaki uyarlamalar sınırları değiştirmedi ve dosyada `_uyarlama` alanında yazılı:
1. `3_h26r`/`3_h26k` → her kuyruğun kendi dosyasında `3` anahtarı. `beklenti_kontrol.py` `str(asama)` anahtarını arar.
2. amzcf `val_macro_f1` [0.45, 0.95] `_tek_kosum`'a taşındı (kartın izniyle). Ek A'daki `ikincil_aralik`+`varyant` satırı `beklenti_kontrol.py`'de varyanta bağlanmıyor ve bütün koşumlara (enron/imdb dahil) uygulanırdı.
3. enron tek koşum alt 0.469. Kartın kuralı: çoğunluk − 0.05, "manifest önseline göre güncellenir". Val çoğunluk 519/1000.
4. imdb (S-D): tek koşum alt 0.452 (aynı kural, val 502/1000), üst 1.0 (kartta KIRMIZI yok). `_alan` enron ile aynı. `aralik` kuralı yok (kapısız; sınır uydurulmadı).
5. `min_kosum` 60 (S-D).

## 4. Şefin çalıştıracağı komutlar (sırasıyla; WS kökünden, Git Bash)
Ortam: `export PYTHONIOENCODING=utf-8 NO_COLOR=1 HF_HUB_OFFLINE=1 HF_HOME='~\hf17'`, oturum `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` ile, boş RAM ≥ 3.5 GB. `PY=env/.venv/Scripts/python.exe`, `SK=<WS>/tools`.
1. **h26-g0** (≈ 0.43 sa): `$PY $SK/kuyruk.py --kok . kos h26-g0 --paralel 1` (bg) + `$PY $SK/kuyruk.py --kok . izle h26-g0` (Monitor). Ardından `$PY $SK/beklenti_kontrol.py --kok . --kuyruk h26-g0 --asama 3`.
2. **CPU denetimi (kmeans V3 dahil):** `CUDA_VISIBLE_DEVICES= $PY varyantlar/_ortak/denetim_h26.py` → çıkış 0 olmalı. `sonuclar/h26-cpu-denetim.md` üzerine yazılır; R bölümü yeniden üretilir.
3. **h26-r** (duman → aşama 3; ≈ 4.4 sa): `$PY $SK/kuyruk.py --kok . kos h26-r --kademeli --paralel 1` (bg) + `izle h26-r`. Aşama 1 kapısı otomatik. **Kartın geri düşme kuralı:** duman projeksiyonu S-D'nin 1.3 katını (≈ 10.8 GPU-sa) aşarsa aşama 3'ten önce kullanıcıya sorulur. Kural val değeri görülmeden uygulanır.
4. **Aşama V replikasyon kapısı (val; h26-k'dan ÖNCE, bağlayıcı).** `replikasyon_kapisi.py` her seferinde `sonuclar/replikasyon.md`'nin (K3 kaydı) üzerine yazar. Önce yedeklenir, sonra geri konur:
   ```
   cp sonuclar/replikasyon.md sonuclar/replikasyon.k3-yedek.md
   $PY $SK/replikasyon_kapisi.py --kok . --metrik val_accuracy --yon max --lit 0.901 --tolerans 0.0375 --baseline baseline_enron --kaynak "Tunstall 2022 SetFit T2 Enron N=8 90.1±3.4; H26 Aşama V: 2·3.4/√10→0.025 ×1.5 (val)"; cp sonuclar/replikasyon.md sonuclar/replikasyon-h26-enron.md
   $PY $SK/replikasyon_kapisi.py --kok . --metrik val_mcc --yon max --lit 0.403 --tolerans 0.1125 --baseline baseline_amzcf --kaynak "Tunstall 2022 SetFit T2 Amazon CF MCC N=8 40.3±11.8; H26 Aşama V: 0.075 ×1.5 (val)"; cp sonuclar/replikasyon.md sonuclar/replikasyon-h26-amzcf.md
   cp sonuclar/replikasyon.k3-yedek.md sonuclar/replikasyon.md
   ```
   Pencereler kartla aynı: enron YEŞİL [0.8635, 0.9385], SARI [0.826, 0.976]; amzcf MCC YEŞİL [0.2905, 0.5155], SARI [0.178, 0.628]. imdb kapısız. `val_mcc` `preds_val.csv` ile aynı tahminden hesaplanır (regresyonda sınandı). Kartın "preds_val.csv'den yardımcı" şartı bu yolla karşılanır; istenirse `rakip_kos.mcc(label, pred)` ile çapraz teyit edilebilir.
5. **h26-k** (yalnız kapı GEÇTİ/SARI-onaylı veriler; ≈ 4.4 sa): `$PY $SK/kuyruk.py --kok . kos h26-k --kademeli --paralel 1` (bg) + `izle h26-k`. Kapıyı geçemeyen veri olursa kuyruk yeniden yazılır (o veri olmadan, `h26-k-v2`). min_kosum düşülür, sınırlar değişmez.

## 5. Bütçe projeksiyonu (ölçülmüş sürelerden [HESAP]; kart S-D ≈ 8.3 GPU-sa, 6.5–9.2)
Uzunluk ölçümü: val metinleri, MPNet tokenizer, CPU. Test uzunluğu ölçülmedi (test kilidi); val vekil alındı.

| veri | ort. token (256'da kesik) | ≥ 256 payı | analog |
|---|---|---|---|
| enron | 174.9 | 0.42 | ng20 142.1 (0.24), ttc4900 248.4 (0.89) |
| imdb | 208.5 | 0.45 | aynı |
| amzcf | 26.4 | 0.00 | sst2 25.5, cr 22.4 |

Ölçülmüş yerel değerler (runs/, hizli 0, grad_ckpt 1, mpnet):
- Uzun metin eğitimi: ng20 ve ttc4900, rastgele/kmeans ortalaması **4.61–4.66 s/adım**. Bu değer uzunluktan bağımsız: batch 256'ya dolduruluyor.
- Kısa metin eğitimi: 0.65–0.79 s/adım.
- Değerlendirme: ng20 0.026 s/metin, sst2 0.0043 s/metin.
- Gömme: ng20 0.0324 s/metin, ttc4900 0.0457 s/metin.

Enron ve imdb değerlendirme hızı, ng20 değerinin kesik uzunluk oranıyla ölçeklenmesinden geliyor.

| kalem | kart | bu projeksiyon |
|---|---|---|
| enron koşum | 281 s | 186 + 3000 × 0.032 + 17 ≈ **299 s** |
| amzcf koşum | 68 s | 29 + 5499 × 0.0043 + 14 ≈ **67 s** |
| imdb koşum | 358 s | 186 + 6000 × 0.038 + 17 ≈ **432 s** |
| gömme (h26-g0) | ≈ 0.30 sa | 730 + 20 + 814 s ≈ **0.43 sa** |
| h26-r (2 duman + 60) | — | ≈ **4.4 sa** |
| h26-k (2 duman + 60) | — | ≈ **4.4 sa** (kmeans seçimi saniyeler) |
| teyit 2 (henüz yazılmadı) | 0.1 | 0.10 sa |
| **Toplam S-D** | **8.3 (6.5–9.2)** | **≈ 9.4 GPU-sa** (kartın 1.14 katı; aralık üstünü 0.2 sa aşıyor, 1.3× geri düşme eşiği 10.8'in altında) |

Farkın kaynağı: enron/imdb metinleri ng20'den uzun olduğundan değerlendirme ve gömme süreleri uzuyor. Eğitim süresi kartla aynı. Duvar saati ≈ 9.5 sa GPU + kapı/denetim araları.

## 6. Test kilidi
`rakip_kos.py` her koşumda `test_kilitli.json` ve `preds_test_kilitli.csv` yazar; bu yol değişmedi. Bu uygulamada yazılan hiçbir betik (`denetim_h26.py`, `kuyruk_h26_yaz.py`) `test_*` dosyalarını ya da `test.parquet`'i okumaz. Regresyonda yalnız `preds_test_kilitli.csv`'nin bayt sha256'sı karşılaştırıldı; bu kartın hash-teyit yöntemidir ve v2 emotion koşumudur, H26 verisi değildir. Açılış-5: kart, `scripts/v2_test_ac_h26.py`. Bu betik deney-yürütücü tarafından henüz yazılmadı.

## 7. Açık kalanlar (bu görevin dışında)
- `h26-teyit` kuyruğu (`baseline_enron-test` s10, `kmeans_amzcf-test` s10) ve `v2_test_ac_h26.py` (kartta deney-yürütücü işi) yazılmadı.
- Koşum sonrası `_tek_kosum`/`_alan` denetim betiği yazılmadı. `denetim_h21.py` emsali kullanılabilir. `beklenti_kontrol.py` bu iki bölümü okumaz.
