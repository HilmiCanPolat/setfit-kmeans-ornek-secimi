# Tek-koşum kapısı (tur 4–5) — kuyruk `tur4b` aşama 3 → **İHLAL**

| seviye | koşum | bulgu |
|---|---|---|
| İHLAL | minilm_kmeans_cr/s14 | val_accuracy 0.6213 < alt sınır 0.7361 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_kmeans_cr/s15 | val_accuracy 0.7041 < alt sınır 0.7361 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_kmeans_cr/s18 | val_accuracy 0.7071 < alt sınır 0.7361 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_kmeans_cr/s19 | val_accuracy 0.7130 < alt sınır 0.7361 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_kmeans_sst2/s15 | val_accuracy 0.6158 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_kmeans_sst2/s16 | val_accuracy 0.6778 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_cr/s13 | val_accuracy 0.6953 < alt sınır 0.7361 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_cr/s18 | val_accuracy 0.6154 < alt sınır 0.7361 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s11 | val_accuracy 0.6950 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s12 | val_accuracy 0.6732 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s13 | val_accuracy 0.6720 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s14 | val_accuracy 0.6686 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s15 | val_accuracy 0.6778 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s16 | val_accuracy 0.6193 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s18 | val_accuracy 0.6732 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| İHLAL | minilm_rastgele_sst2/s19 | val_accuracy 0.6227 < alt sınır 0.7009 → önce seçim/boru hattı tanısı |
| BİLGİ | minilm_kmeans_agnews | s10=s19 val_accuracy eşit (0.8550) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.8531136967371535 vs 0.8549978043471497; farklı val tahmini: 88 |
| BİLGİ | minilm_kmeans_trec | s11=s17 val_accuracy eşit (0.8246) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7782970881329363 vs 0.7892135795474816; farklı val tahmini: 58 |
| BİLGİ | minilm_kmeans_trec | s15=s16 val_accuracy eşit (0.8060) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7603303262037522 vs 0.7575101057742942; farklı val tahmini: 54 |
| BİLGİ | minilm_rastgele_agnews | s15=s16 val_accuracy eşit (0.8340) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.8308028743414967 vs 0.8343677133207901; farklı val tahmini: 170 |
| BİLGİ | minilm_rastgele_cr | s12=s14 val_accuracy eşit (0.7574) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7444776339565586 vs 0.7458646616541353; farklı val tahmini: 50 |
| BİLGİ | minilm_rastgele_cr | s12=s15 val_accuracy eşit (0.7574) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7444776339565586 vs 0.7262563211125158; farklı val tahmini: 62 |
| BİLGİ | minilm_rastgele_cr | s12=s17 val_accuracy eşit (0.7574) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7444776339565586 vs 0.7477795573675015; farklı val tahmini: 74 |
| BİLGİ | minilm_rastgele_cr | s14=s15 val_accuracy eşit (0.7574) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7458646616541353 vs 0.7262563211125158; farklı val tahmini: 56 |
| BİLGİ | minilm_rastgele_cr | s14=s17 val_accuracy eşit (0.7574) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7458646616541353 vs 0.7477795573675015; farklı val tahmini: 46 |
| BİLGİ | minilm_rastgele_cr | s15=s17 val_accuracy eşit (0.7574) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7262563211125158 vs 0.7477795573675015; farklı val tahmini: 68 |
| BİLGİ | minilm_rastgele_cr | s16=s19 val_accuracy eşit (0.7426) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.7292738839429566 vs 0.7292738839429566; farklı val tahmini: 44 |
| BİLGİ | minilm_rastgele_sst2 | s12=s18 val_accuracy eşit (0.6732) ama kümeler farklı (tesadüfi eşitlik); macro-F1 0.6722924103228154 vs 0.6669628247856204; farklı val tahmini: 362 |

OK satırı: 632
