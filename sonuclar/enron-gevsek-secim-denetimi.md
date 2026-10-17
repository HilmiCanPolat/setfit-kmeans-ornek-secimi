# Enron gevşek eşleşme ↔ seçim denetimi (2026-10-17 20:09, şef)

Betik: scripts/denetim_enron_gevsek.py (yalnız metin normalize eşleme; etiket/tahmin/kilitli dosya okunmaz; Enron testi açılış-5'te açılmıştı).

- Gevşek ([0-9a-z]) havuz∩test satırları: havuz idx 4030, 5548, 9085, 12646, 17829 (5; h26-veri-hazirlik.md ile aynı sayı)
- runs/*enron*/secim.json: 43 dosya; bu 5 satırla kesişen: **0**

Sonuç: 5 satırın hiçbiri herhangi bir kol/seed'de seçilmedi. Hakem tur-2 n8 karşılandı.
