# H21 — gövde aktarımı (v2 Basamak 2)

**Ebeveynden farkı (tek cümle):** H19 kolları (`baseline_<v>`, `kmeans_<v>`, MPNet) ile aynı `havuz_idx` seçimleri, yalnız eğitilen SetFit gövdesi `bge_small` / `e5_small` (+ zorunlu `"query: "` öneki) / `mminilm12` (max_length 128) olarak değişir.

Kod: yeni dosya yok; `scripts/rakip_kos.py` genişletildi (`--govde {bge_small,e5_small,mminilm12}`, `--onek`, gövdeye özgü `MAX_SEQ_GOVDE`, `--secim-kaynak`). Varsayılanlarla eski davranış bit-bit aynı (regresyon `runs/20261012-235227_regr_h21_mpnet_emotion_s0` = `runs/20261007-210720_duman2_emotion_s0`: val, F1, preds_val SHA, preds_test_kilitli SHA).

- `secim_denetimi_h21.py`: koşum öncesi seçim denetimi (CPU). Çıktı `varyantlar/_ortak/denetim/secim_denetimi_h21.json`: 70/80 birebir; banking77 kmeans 0/10 (platforma bağlı eşitlik bozma, bkz. kaggle/README.md) → banking77 satırları `--secim-kaynak runs_kaggle/b77a/runs/<kol>_banking77_s<s>/secim.json`.
- `denetim_h21.py --kuyruk <ad> --asama <k>`: tek koşum kapısı (kural 0a/0c, alanlar, sızıntı, teyit hash eşitliği).
- Kuyruk yazıcı: `scripts/kuyruk_h21_yaz.py` (v2-gd 7 satır; v2-g 142 satır; düşen hücre için `--ad v2-g-v2 --disla <b>_<v>`).

Koşum (şef):
```
python SK/kuyruk.py --kok WS kos v2-gd --kademeli --paralel 1      # sonra ELLE: beklenti_kontrol --kuyruk v2-gd --asama 2 + denetim_h21 --kuyruk v2-gd --asama 2
python SK/kuyruk.py --kok WS kos v2-g  --kademeli --paralel 1      # aşama 2 kapısı otomatik; aşama 3 sonrası ELLE kapı + denetim_h21 --asama 3
```
Ortam: `HF_HOME=~\hf17 HF_HUB_OFFLINE=1` (üç model pinli revizyonla önbellekte; `refs/main` = pinli hash).
