# Kaggle koşucusu (v2: banking77, clinc150 — bütün kollar Kaggle T4'te)

Şef kararı (2026-10-07, sonuçlardan önce): bir verinin bütün kolları aynı donanımda. Kaggle: banking77, clinc150.

## Akış
1. `python kaggle/paket_hazirla.py` → `kaggle/paket/ws/` (kod, v2 verileri, T4 önbelleği, beklentiler, iş listeleri,
   `tamamlanan.json`, manifest) + `kaggle/kernels/<ad>/` (kernel.py + kernel-metadata.json; private, GPU T4, internet açık).
2. `python kaggle/yukle.py -m "<mesaj>"` → private Dataset `hilmicanpolat/fsv2-paket` (create/version; `-r zip -t`).
3. `python -m kaggle kernels push -p kaggle/kernels/<ad> --accelerator NvidiaTeslaT4` (yalnız şef; tam işler).
4. `python -m kaggle kernels status hilmicanpolat/fsv2-<ad>` → bitince `python kaggle/cek.py <ad>` →
   `runs_kaggle/<ad>/` → `runs/<YYYYmmdd-HHMMSS>_<varyant>_s<seed>/` (config: `donanim: kaggle-T4`, `kuyruk`, `cpu`,
   `kaggle_kernel`), `kaggle/tamamlanan.json` güncellenir.
5. Yarım kalan kernel: 1 → 2 (tamamlananlar paketle gider, kernel atlar) → aynı kernel'i yeniden push.
Kapılar yerelde: `beklenti_kontrol.py --kuyruk v2-*-kaggle --asama k`, `denetim_tur4_kosum.py --kuyruk ... --asama k`.

## Kerneller (sıra)
| ad | içerik | iş | tahmini süre (T4) |
|---|---|---|---|
| duman | önbellek + duman 2 + seçim-kontrol 16 | BİTTİ (v2) | 0.17 sa |
| b77a | rakip banking77 (ön-uçuş 2 + tam 20) + kmeans 20 + teyit kmeans_banking77-test s10 | 43 tam | 6.7–7.9 sa |
| b77b | typiclust + kcenter banking77 (duman 2 + 40) | 40 tam | 6.3–7.4 sa |
| c150a | rakip clinc150 (duman + ön-uçuş 2 + tam 20) + kmeans 20 | 42 tam | 7.6–8.2 sa |
| c150b | typiclust + kcenter clinc150 | 40 tam | 7.2–8.5 sa |

## Duman ölçümü (2026-10-07, `runs_kaggle/duman/`)
- Ortam: Python 3.13.15 (yerel 3.11.9), torch 2.6.0+cu124, setfit 1.2.0, sentence-transformers 6.1.0,
  transformers 5.18.0, sklearn 1.9.1, numpy 2.4.6, pandas 3.0.6; kurulum 4.1 dk/oturum. CPU Xeon @2.00GHz.
- Kaggle "T4 x2" verir; Trainer iki GPU görünce DataParallel'e geçip çöktü (duman v1) → koşucu `CUDA_VISIBLE_DEVICES=0`
  (yerel tek-GPU protokolüyle aynı).
- banking77 `--hizli` (154 adım): eğitim rastgele 52.5 s (0.341 s/adım), kmeans 62.3 s (0.405 s/adım); yerel GTX 1650
  109 s (0.708 s/adım) → T4 ≈ 2.1× hızlı. VRAM 2116–2124 MB (yerelle aynı). test_ anahtarı yok; kapılar GEÇTİ.
- Seçim determinizmi (`kaggle/secim_karsilastirma.json`): rastgele 4/4, typiclust 4/4, kcenter 4/4 yerelle BİREBİR;
  kmeans 0/5 birebir (∩ 593–600/616, clinc 1149/1200) — farkların TAMAMI 2 üyeli kümelerde merkez(=orta nokta)
  kosinüsünün kesin eşitliği; float32 yuvarlaması |ΔS| ≤ 5e-7 ile kırılıyor (platforma bağlı eşitlik bozma).
  Kaggle oturum 1 ↔ oturum 2: 18/18 birebir. Sonuç: aynı makinede deterministik; teyit asılla aynı oturumda (b77a).

## H24 (Basamak 3, ICL; 2026-10-12) — ayrı paket `hilmicanpolat/fsv3-icl-paket`
- Üretim: `python kaggle/h24_paket_hazirla.py [--kucuk-dbpedia]` → `kaggle/paket_h24/ws/` + `kernels/{b3duman,b3a}/`
  (kernel şablonu `h24_kernel_sablon.py`; v2 `paket_hazirla.py`/`fsv2-paket` DEĞİŞMEDİ).
- Yükleme: `python kaggle/yukle.py --paket kaggle/paket_h24 --dataset hilmicanpolat/fsv3-icl-paket -m "<mesaj>"`.
- `b3duman`: motor adayları sırayla (uv venv + vLLM sunucusu, sm75 denetimi) → 3 veri × (sifir + baseline s0) val ilk 100 + tekrar,
  T4×2 iki süreç; çıktı `motor_secimi.json` (pinlenir), `butce_projeksiyon.json`.
- `b3a`: yalnız pinli motor; GPU0 emotion → ttc4900 → (0e) teyit, GPU1 dbpedia14; kapı (0a)/(0b) kernel içinde.
- `kaggle_kos.py` eklemeleri (geriye uyumlu): `KAGGLE_KOS_GPU` env (vars. "0"), `--durum <ad>`, iş alanı `yeniden: n`.
- Oturum-2 (2026-10-16): `h24_paket_hazirla.py --kucuk-dbpedia --oturum2` → kalan işler iki eşzamanlı kernel `b3a2` ∥ `b3a3` × T4×2 (isler/b3a{2,3}_g{0,1}.jsonl, LPT); aşama 1/2 önek ATLANDI-paket; (0e) asıl `_teyitasil` adıyla teyitle aynı kernel/GPU'da yeniden. Plan: `sonuclar/h24-oturum2-plan.md`. Bayraksız davranış değişmedi.
