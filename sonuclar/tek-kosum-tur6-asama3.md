# Tek-koşum kapısı (tur 4–5) — kuyruk `tur6` aşama 3 → **İHLAL**

| seviye | koşum | bulgu |
|---|---|---|
| İHLAL | kcenter_cr/s11 | val_accuracy 0.6361 < alt sınır 0.7169 → önce seçim/boru hattı tanısı |
| BİLGİ | kcenter_cr | s14=s19 val_accuracy eşit (0.8905) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.8793264823659961 vs 0.8750437137176144; farklı val tahmini: 20 |
| BİLGİ | kcenter_sst2 | s16=s18 val_accuracy eşit (0.8761) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.8761148557988288 vs 0.8759582101819217; farklı val tahmini: 96 |
| BİLGİ | typiclust_trec | s10=s13 val_accuracy eşit (0.8134) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7916961640055931 vs 0.763036575532204; farklı val tahmini: 84 |
| BİLGİ | typiclust_trec | s15=s19 val_accuracy eşit (0.8284) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7907815571552748 vs 0.7947646442965022; farklı val tahmini: 56 |

OK satırı: 727
