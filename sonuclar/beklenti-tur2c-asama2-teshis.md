# tur2c aşama 2 İHLAL teşhisi (2026-10-04, şef)
- Kural: aralik alt — onucus_vekil8min_trec ort 0.7034 (s0 0.6828, s1 0.7239) < 0.709 (baseline min 0.759 − 5 puan).
- Kanıt: secim.json — 48 örnek, 8/sınıf; tani: aynı 8 aday kümesi ve skorlar vekil8 ile ortak, secilen_k = argmin (s0 skor 0.517 = skor_min; vekil8 s0 = 0.583 = skor_maks); vekil8min∩vekil8 s0 = 0. Diğer veriler aralıkta.
- Hüküm: KOD HATASI DEĞİL — anti-vekil seçimi TREC'te gerçekten zararlı (R20 min 0.707 civarı). Bu, H06'nın ölçtüğü etkinin kendisi.
- Eylem: tur2c-v2 = 40 tam koşum, beklenti aynen (tur1-v2 / tur2b-v2 emsali).
