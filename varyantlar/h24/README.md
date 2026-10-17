# H24 — 7B ICL demo seçimi (Basamak 3; kart `hipotezler/H24.md`, plan `hipotezler/basamak3-plan.md`)

**Ebeveynden farkı (tek cümle):** `icl_<kol>_<v>` kolları, `icl_baseline_<v>` ile aynı şablon/kesme/sıra/decoding'i kullanır; değişen tek şey bağlamdaki 8·C demonun kimliğidir (SetFit `<kol>_<v>` koşumunun aynı seed'li `secim.json` → `havuz_idx`, sha256 ile kopya).

## Dosyalar
| dosya | işlev |
|---|---|
| `demo_hazirla.py`, `demo_capraz.py`, `demolar/` | 120 SetFit `secim.json` kopyası + `manifest.json` (hepsi `kaynak=setfit`; 40'ı önce yerel CPU'da üretilip SetFit koşumuyla havuz_idx birebir teyit edildi, sonra `--guncelle` ile SetFit kopyasına çevrildi) |
| `sablon.py`, `ayristir.py` | kart şablonu (sha `1ba88a83…`) ve ayrıştırma kuralı 1–6 |
| `beklenen_hazirla.py` → `beklenen_onek.json` | yerel ön-hesap (yalnız tokenizer): 123 önek sha'sı, etiket dizisi sha'sı, demo sha, değerlendirme indeks sha'ları (dbpedia14 test alt örneklemi `a83a4b5e…`). Koşumda `tek_degisken_yerel_ok` (0c) |
| `icl_kos.py` | tek koşum (veri, kol, seed) → `metrics.json` (yalnız val_), `preds_val.csv`, `--test`: `preds_test_kilitli.csv` + `test_kilitli.json` (metrik YOK) |
| `kapi.py` | (0a) işlerlik + (0b) biçim + (0d) n=10; rc=3 → aynı verinin kalan kolları başlamaz |
| `teyit.py` | (0e) A+ determinizm (val uyuşma ≥ 0.995; kilitli dosya yalnız hash) |
| `butce.py` | duman süresinden bütçe merdiveni (P ≤ 13 / ≤ 20 / > 20 T4-sa) |
| `sunucu.py`, `motor_denetim.py`, `motor_adaylari.json` | Kaggle'da uv venv + vLLM sunucusu; sm75'te AWQ/NaN/prefix caching denetimi; aday sırası vLLM 0.10.1.1 → 0.11.0 → 0.9.2(V0) → GPTQ → HF |
| `yerel_sinama.py` | GPU'suz sınama (birim + sahte sunucuyla kaggle_kos uçtan uca) |

## Nasıl koşulur (şef)
1. `python varyantlar/h24/beklenen_hazirla.py` (yapıldı; şablon/demolar değişirse yeniden).
2. `python kaggle/h24_paket_hazirla.py` → `python kaggle/yukle.py --paket kaggle/paket_h24 --dataset hilmicanpolat/fsv3-icl-paket -m "h24 duman"`
3. `python -m kaggle kernels push -p kaggle/kernels/b3duman --accelerator NvidiaTeslaT4` → bitince `python kaggle/cek.py b3duman`
   (`runs_kaggle/b3duman/motor_secimi.json`, `butce_projeksiyon.json`, `sonuclar/beklenti-v3-icl-duman-asama1.md`).
4. Merdiven kararı (yalnız süre) → `python kaggle/h24_paket_hazirla.py [--kucuk-dbpedia]` (motor seçimini kendisi alır) →
   `yukle.py ... -m "h24 tam"` → `kernels push -p kaggle/kernels/b3a` → `cek.py b3a`.
5. Yarım kalırsa: `cek.py b3a` → paket yeniden (tamamlananlar atlanır, önceki ICL metrikleri `h24_onceki/` ile kapıya gider) → yeniden push.
6. Yerel: `beklenti_kontrol.py --kok . --kuyruk v3-icl-<v> --asama 3`, `demo_capraz.py` (ICL demo sha'ları), sonra `icl_analiz.py` (henüz yazılmadı).
