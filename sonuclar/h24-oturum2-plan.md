# H24 b3a OTURUM-2 planı — iki eşzamanlı kernel (b3a2 ∥ b3a3), T4×2, 4 GPU kuyruğu (LPT)

*Hazırlayan: deney-yürütücü, 2026-10-16. GÖNDERİLMEDİ: dataset yükleme ve push şefte (17 Eki 03:00 sonrası).
Kart `hipotezler/H24.md` değişmedi. Protokol, seçimler, motor (pinli `vllm0110_awq`) ve iş komutları aynı. Değişen yalnız
iş → GPU → kernel ataması. Val değerlerine bakılmadı: envanter yalnız rc/ad sayımıyla, süreler `.done` `sure_sn` alanından alındı.*

## 1. Envanter (doğrulandı: `kaggle/tamamlanan.json` 274 + `runs_kaggle/{b3a_o1,b3a}`)
| veri | baseline | kmeans | typiclust | kcenter | eksik |
|---|---|---|---|---|---|
| emotion | 10 | 10 | 10 | 10 | 0 |
| dbpedia14 (küçük: val 500/test 1000) | 10 | 10 | 10 | 6 (s0–5) | **kcenter s6–9 = 4** |
| ttc4900 | 10 | 5 (s0–4) | 0 | 0 | **kmeans s5–9 + typiclust 10 + kcenter 10 = 25** |
- sıfır-atış 3/3 ve kapılar `icl_kapi_{emotion,dbpedia14,ttc4900}_s0` rc=0, yani kapı GEÇTİ (kapi.py yalnız geçişte rc=0 döner).
- (0e) teyit: o1'de `icl_kmeans_emotion_teyit_s3` rc=1 (GPU0 sunucusu OOM, connection refused). `icl_teyitk_*` rc=3
  (teyit eksik). `icl_baseline_ttc4900_teyit_s7` rc=1. Dördü de tamamlanan.json'da yok, yeniden koşulacak.
- DW/runs içinde 103 ICL koşumu var; hepsi paketin `h24_onceki/` klasörüne kopyalandı.
- Kalan: 29 aşama-3 işi + teyit (2 blok × 3 iş) = **35 iş**.

## 2. (0e) teyit kararı — asılın aynı kernelde yeniden koşulması GEREKİR
- Kart (0e): "`icl_kmeans_emotion` s3 ve `icl_baseline_ttc4900` s7 **aynı oturumda yeniden koşulur**. Val tahmin uyuşması
  ≥ %99.5". Burada yeniden koşulan, adı geçen asıl koşumlardır. "Aynı oturum" için anlamlı tek gönderge asılın oturumudur:
  teyit tek başına bir koşum olduğundan başka bir okumada koşul boş kalır. Bu okuma yalnız bana ait değil, ilk ICL
  koşumundan önce de kayda geçmişti:
  - `varyantlar/h24/teyit.py` (2026-10-12): "asıl koşumla AYNI oturumda… asıl bu oturumda yoksa 'AYNI OTURUM DEĞİL', rc=3
    (kart: aynı oturum şartı)".
  - `kaggle/README.md`: "teyit asılla aynı oturumda".
  - Mekanik olarak da gerekli: teyit.py asılın `preds_val.csv` dosyasını aynı `runs/` altında arar. `h24_onceki`'de
    yalnız config/.done/metrics var.
- Asıllar önceki oturumlarda koştu (emotion s3 o1'de, ttc s7 v2'de). Bu yüzden her blok aynı kernelde ve aynı GPU
  sırasında ardışık koşar: **asıl-yeniden → teyit → teyitk**.
  - Asıl-yeniden, `icl_<kol>_<v>_teyitasil` adıyla `v3-icl-teyit` kuyruğunda, aşama 3'te koşar.
  - Komutu asılla birebir aynıdır: paketleyici `--veri…` çekirdeğini h24_onceki'deki asıl config'iyle karşılaştırır,
    uymazsa DUR verir.
  - teyitk komutunda yalnız `--asil` değeri `…_teyitasil_s<k>` olur.
- Analizdeki asıl koşum değişmez ve aynı (varyant, seed) için çift kayıt oluşmaz. Ayrı ad seçmemin nedeni şu: asılı aynı
  adla yeniden koşmak için tamamlanan.json'dan silmek gerekirdi. Bu da ttc s7'yi aşama-2 kuyruğuna sokar, aşama kapısını
  yeniden tetikler ve DW/runs'ta ikinci bir `icl_baseline_ttc4900_s7` yaratır.
- Bloklar: ttc → `b3a2_g0` sonu, emotion → `b3a2_g1` sonu (kart sırası: teyit en sonda).

## 3. Aşama kapıları — her GPU listesinde doğrulandı
- **Kod okuması (kaggle_kos.py).**
  - `ad ∈ tamamlanan` ise ATLANDI-paket olur ve `kosan_asamalar` set'ine eklenmez.
  - `beklenti_kontrol` kapısı yalnız aynı kuyruğun daha düşük aşaması **bu oturumda** koştuysa çalışır.
  - ttc4900 ve dbpedia14'ün aşama 1/2 işleri (sıfır + baseline s0–9 + kapı) v2/o1'de koştu ve kapıları geçti. b3a v2
    logunda: `KAPI v3-icl-ttc4900 aşama 1 rc=0`, `aşama 2 rc=0`, `icl_kapi_ttc4900_s0 rc=0`.
  - Bu yüzden oturum-2'de yeniden kapı koşmaz ve aşama-3 işleri ENGELLİ olmaz. Bu, README adım 5 ile b3a v2'deki
    dbpedia davranışının aynısıdır.
- **Paketleyici güvencesi.**
  - Aşama-3 işi alan her listenin başına o verinin 12 aşama-1/2 işi önek olarak konur. Bunlar ATLANDI-paket olarak
    özete düşer.
  - `--oturum2` modu bu 12 işin hem tamamlanan.json'da hem `h24_onceki/`'de olmasını şart koşar, eksikse DUR verir.
    Negatif sınamada `icl_kapi_ttc4900_s0` çıkarıldı ve DUR alındı.
- **Yerel kuru çalıştırma** (GPU yok; sahte `icl_kos.py`, gerçek kaggle_kos/kosum/beklenti_kontrol/teyit.py; scratchpad).
  4 listenin hepsinde rc=0 ve `engelli {}`.

  | liste | ATLANDI-paket | koşan rc=0 | KAPI satırı |
  |---|---|---|---|
  | b3a2_g0 | 24 | 9 | 0 |
  | b3a2_g1 | 12 | 10 | 0 |
  | b3a3_g0 | 24 | 8 | 0 |
  | b3a3_g1 | 24 | 8 | 0 |

  - Toplam 35 iş, her biri bir kez koştu.
  - dbpedia işleri `--kucuk` ile koştu.
  - Sahte birebir tahminlerle iki teyitk de GEÇTİ (`asil = …_teyitasil_s<k>`).
  - Negatif kontrol: ttc aşama 1/2 tamamlanan'dan çıkarıldığında aynı liste `KAPI v3-icl-ttc4900 aşama 1` ve `aşama 2`
    satırlarını basıyor, yani kapı mekanizması canlı.
- `--oturum2` bayrağı olmadan üretilen çıktı mevcut paketle birebir aynı: b3a/b3duman iş listeleri ve kernel.py/metadata
  aynı. Manifestte `oturum2` anahtarı yalnız bayrakla eklenir.

## 4. Kernel / GPU iş listeleri ve tahmini süreler
Süreler h24_onceki `.done` ortalamalarından alındı (dk): ttc baseline 36.7, ttc kmeans 45.7, dbpedia kcenter 31.6,
emotion kmeans 8.7. ttc typiclust/kcenter için ölçüm yok; ttc kmeans ortalaması (45.7) kullanıldı. Kurulum GPU0 için
10 dk, GPU1 için 12 dk (o1 7.8 / v2 9.7 dk, GPU1'e sunucu yüklemesi için +2 dk). LPT uygulandı: uzun birim önce, en az
yüklü kuyruğa. Teyit bloğu bölünmez. Liste içi sıra kart sırasıdır (kmeans → typiclust → kcenter → teyit).

| kernel | GPU0 | GPU1 | kernel duvar saati |
|---|---|---|---|
| **b3a2** | 343.7 dk (9 iş) | 349.3 dk (10 iş) | **≈ 5.8 sa** |
| **b3a3** | 361.6 dk (8 iş) | 349.6 dk (8 iş) | **≈ 6.0 sa** |

**b3a2_g0** — 33 satır: 24 ATLANDI önek (ttc4900 + dbpedia14) ve 9 koşacak iş.
| # | iş | kuyruk | dk |
|---|---|---|---|
| 1–3 | `icl_typiclust_ttc4900_s{1,5,9}` | v3-icl-ttc4900 a3 | 3×45.7 (tahmin) |
| 4–5 | `icl_kcenter_ttc4900_s{3,7}` | v3-icl-ttc4900 a3 | 2×45.7 (tahmin) |
| 6 | `icl_kcenter_dbpedia14_s7` | v3-icl-dbpedia14 a3 | 31.6 |
| 7 | `icl_baseline_ttc4900_teyitasil_s7` | v3-icl-teyit a3 | 36.7 |
| 8 | `icl_baseline_ttc4900_teyit_s7` | v3-icl-teyit a3 | 36.7 |
| 9 | `icl_teyitk_baseline_ttc4900_s7` | v3-icl-teyit a3 | ~0 |

**b3a2_g1** — 22 satır: 12 ATLANDI önek (ttc4900) ve 10 koşacak iş.
| # | iş | kuyruk | dk |
|---|---|---|---|
| 1–2 | `icl_kmeans_ttc4900_s{6,9}` | v3-icl-ttc4900 a3 | 2×45.7 |
| 3–4 | `icl_typiclust_ttc4900_s{3,7}` | v3-icl-ttc4900 a3 | 2×45.7 (tahmin) |
| 5–7 | `icl_kcenter_ttc4900_s{1,5,9}` | v3-icl-ttc4900 a3 | 3×45.7 (tahmin) |
| 8 | `icl_kmeans_emotion_teyitasil_s3` | v3-icl-teyit a3 | 8.7 |
| 9 | `icl_kmeans_emotion_teyit_s3` | v3-icl-teyit a3 | 8.7 |
| 10 | `icl_teyitk_kmeans_emotion_s3` | v3-icl-teyit a3 | ~0 |

**b3a3_g0** — 32 satır: 24 ATLANDI önek ve 8 koşacak iş.
| # | iş | kuyruk | dk |
|---|---|---|---|
| 1–2 | `icl_kmeans_ttc4900_s{5,8}` | v3-icl-ttc4900 a3 | 2×45.7 |
| 3–4 | `icl_typiclust_ttc4900_s{2,6}` | v3-icl-ttc4900 a3 | 2×45.7 (tahmin) |
| 5–7 | `icl_kcenter_ttc4900_s{0,4,8}` | v3-icl-ttc4900 a3 | 3×45.7 (tahmin) |
| 8 | `icl_kcenter_dbpedia14_s9` | v3-icl-dbpedia14 a3 | 31.6 |

**b3a3_g1** — 32 satır: 24 ATLANDI önek ve 8 koşacak iş.
| # | iş | kuyruk | dk |
|---|---|---|---|
| 1 | `icl_kmeans_ttc4900_s7` | v3-icl-ttc4900 a3 | 45.7 |
| 2–4 | `icl_typiclust_ttc4900_s{0,4,8}` | v3-icl-ttc4900 a3 | 3×45.7 (tahmin) |
| 5–6 | `icl_kcenter_ttc4900_s{2,6}` | v3-icl-ttc4900 a3 | 2×45.7 (tahmin) |
| 7–8 | `icl_kcenter_dbpedia14_s{6,8}` | v3-icl-dbpedia14 a3 | 2×31.6 |

Tam satırlar `kaggle/paket_h24/ws/isler/b3a{2,3}_g{0,1}.jsonl` dosyalarında, plan da `paket_manifest.json` → `oturum2`
altında.

**Duyarlılık.**
- ttc typiclust/kcenter işleri ttc kmeans'in en yavaşı kadar sürerse (54.2 dk), en uzun kuyruk ≈ 7.0 sa olur. Bu yine
  oturum korumasının (11.25 sa) çok altında. Koruma işini yine yapar: tahmini süre sınırı aşacaksa yeni iş başlatmaz.
- Zaman sınırı iş başına 80 dk (değişmedi). Ölçülmüş en uzun ttc işi 54.2 dk.

## 5. Kota tahmini
Kernel başına duvar saati b3a2 ≈ 5.8 sa ve b3a3 ≈ 6.0 sa, toplam **≈ 11.8 sa** (aralık ≈ 10.5–14). Bu, haftalık ~30
sa'lık GPU kotasından düşer. Hesap günlükteki varsayımla aynı: T4×2 oturumu kernel başına duvar saatiyle sayılır.
Kota şefe göre sorun değil. Kaggle T4×2'yi farklı ağırlıklandırıyorsa kota tüketimi buna göre değişir, plan değişmez.

## 6. Şefin komut sırası (17 Eki 03:00 sonrası; WS kökünde)
```bash
cd "<WS>"
# 0) (yalnız tamamlanan.json bu plandan sonra değiştiyse) paketi yeniden üret — pandas için venv python:
#    env/.venv/Scripts/python.exe kaggle/h24_paket_hazirla.py --kucuk-dbpedia --oturum2
# 1) Dataset yeni sürüm (private) ve hazır olmasını bekle
py -3.11 kaggle/yukle.py --paket kaggle/paket_h24 --dataset hilmicanpolat/fsv3-icl-paket -m "b3a oturum-2: b3a2+b3a3 (LPT 4 GPU), tamamlanan 274, teyit asil-yeniden"
py -3.11 -m kaggle datasets status hilmicanpolat/fsv3-icl-paket      # "ready" görünmeden push ETME (eski sürüm bağlanır)
# 2) İki kernel (eşzamanlı; b3a v2 ile aynı bayrak → T4×2)
py -3.11 -m kaggle kernels push -p kaggle/kernels/b3a2 --accelerator NvidiaTeslaT4
py -3.11 -m kaggle kernels push -p kaggle/kernels/b3a3 --accelerator NvidiaTeslaT4
# 3) İzleme (≈ 6 sa)
py -3.11 -m kaggle kernels status hilmicanpolat/fsv2-b3a2
py -3.11 -m kaggle kernels status hilmicanpolat/fsv2-b3a3
# 4) Çek (ikisi de COMPLETE olunca; runs_kaggle/b3a2, b3a3 → runs/, tamamlanan.json)
py -3.11 kaggle/cek.py b3a2      # beklenen: alınan 19, başarısız 0
py -3.11 kaggle/cek.py b3a3      # beklenen: alınan 16, başarısız 0 → tamamlanan toplam 309
# 5) Kapılar (yerel, CPU)
SK=../../.claude/skills/konudan-makale/scripts
for q in v3-icl-ttc4900 v3-icl-dbpedia14 v3-icl-teyit; do
  py -3.11 $SK/beklenti_kontrol.py --kok . --kuyruk $q --asama 3 --beklenti kuyruk/$q.beklenti.json; done
#    + runs_kaggle/b3a{2,3}/kaggle_durum_g{0,1}.json: "engelli" {} ve OTURUM-SINIRI yok
#    + runs/*_icl_teyitk_*/metrics.json "durum" = GEÇTİ (×2; val uyuşma ≥ 0.995; değer değil yalnız uyuşma okunur)
#    + envanter: 3 veri × 4 kol × 10 = 120 + sifir 3 (rc=0) → (0d) tamam
```
Yarım kalırsa README adım 5 uygulanır: cek → `h24_paket_hazirla.py --kucuk-dbpedia --oturum2`. Liste kalan işlerden
yeniden üretilir, bitenler atlanır. Sonra yukle ve aynı kernel(ler) yeniden push edilir.

## 7. Şef kararı gerekenler
1. **Teyit uygulaması.**
   - Kartın okuması: asıl ile teyit aynı oturumda olmalı (gerekçe §2).
   - Benim uyguladığım: asıl ayrı adla (`_teyitasil`) aynı kernel ve aynı GPU'da yeniden koşar. Analizdeki asıl koşum
     değişmez.
   - Alternatif: oturum-2'deki asıl-yeniden koşumu analizde asılın yerine geçirmek. Önermiyorum; çift kayıt ve aşama
     kapısı karışıklığı doğurur.
   - İsteğe bağlı ek: asıl(o1/v2) ↔ teyitasil(o2) oturumlar arası uyuşmayı betimsel olarak raporlamak. Kartta yok, karar
     vermez.
   - Not: `icl_analiz.py` yazılırken `_teyit` içeren varyantlar (`_teyit`, `_teyitasil`, `teyitk`) analizden
     dışlanmalı.
2. **Kartın Bütçe satırı ile çelişki.** Kartta "bir verinin bütün kolları aynı GPU'da" yazıyor. Bu plan ttc4900'ün
   aşama-3 işlerini 4 GPU'ya ve 2 kernele dağıtıyor. Fiilen bu kural oturumlar arasında zaten bozulmuştu: ttc baseline
   ve kmeans s0–4 v2'de, emotion kcenter o1 ile v2'de, dbpedia kmeans o1 ile v2'de koştu. Hepsi aynı model T4 ve aynı
   pinli motor. Bu sapmanın şef tarafından onaylanıp beyan edilmesi gerekiyor.
3. ttc typiclust/kcenter süreleri ölçülmedi; kmeans ortalamasıyla tahmin edildi (§4 duyarlılık).
