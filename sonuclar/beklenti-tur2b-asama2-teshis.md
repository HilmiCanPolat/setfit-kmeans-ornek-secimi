# tur2b aşama 2 İHLAL teşhisi (2026-10-04, şef)
- Kural: `farkli_seedler_farkli` — onucus_kmeansrast_cr s10 ve s11 val_accuracy 0.860947 (=291/338) ikisinde de.
- Kanıt: `secim.json` havuz_idx — s10 ve s11 16'şar örnek, kesişim 0. `preds_val.csv` — 46/338 tahmin farklı. macro-F1 0.85688 vs 0.85526.
- Duman s10 (123511, tam protokol) = ön-uçuş s10 (140444) birebir → aynı seed determinizmi (beklenen).
- Hüküm: YANLIŞ ALARM (küçük val, n=338 → doğruluk ayrık değerli; tesadüfi eşitlik). Kod düzeltmesi yok.
- Eylem: `tur2b-v2` = tur2b'nin 50 aşama-3 satırı, beklenti aynen. Öneri (betik iyileştirme): farkli_seedler_farkli kuralı ikincil metrik (macro-F1) veya tahmin özeti de karşılaştırmalı.
