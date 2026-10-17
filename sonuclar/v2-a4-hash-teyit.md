# v2 açılış-4 (H24) A+ determinizm teyidi (hash)

*2026-10-17T10:26:02 · v2_test_ac_h24.py hash-teyit · Test DEĞERİ hesaplanmadı; preds_test_kilitli.csv yalnız bayt SHA-256. Kart (0e): hash farkı beyan edilir, açılışı engellemez; 'gecti' = val tahmin uyuşması ≥ 0.995 ×2.*

**(0e) val: GEÇTİ**

| Asıl | teyitasil | teyit | val uyuşma | test hash | Durum |
|---|---|---|---|---|---|
| icl_kmeans_emotion_s3 | 20261017-070349_icl_kmeans_emotion_teyitasil_s3 | 20261017-070827_icl_kmeans_emotion_teyit_s3 | 1.0 | False | FARKLI-hash (beyan; vLLM toplu-işlem belirsizliği) |
| icl_baseline_ttc4900_s7 | 20261017-033851_icl_baseline_ttc4900_teyitasil_s7 | 20261017-041155_icl_baseline_ttc4900_teyit_s7 | 1.0 | False | FARKLI-hash (beyan; vLLM toplu-işlem belirsizliği) |
