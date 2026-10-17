# -*- coding: utf-8 -*-
"""H24 çıktı ayrıştırma — kart H24 "Ayrıştırma (ayristir.py)" birebir:
 1. Çıktının ilk satırı.
 2. Baştaki `Label:` öneki, tırnaklar ve noktalama atılır.
 3. Normalize: casefold; Türkçe katlama ı→i, ş→s, ğ→g, ü→u, ö→o, ç→c; boşluk ve `_` silinir.
 4. Normalize etiketle tam eşleşme → o etiket.
 5. Yoksa ve normalize etiketlerden TAM OLARAK BİRİ çıktının alt dizesiyse → o etiket.
 6. Aksi → geçersiz (−1); yanlış sayılır.
Uygulama ayrıntısı (kartta yazmayan, tanımı değiştirmeyen): "İ" casefold'da i + U+0307 verir → önce "i"ye
çevrilir; noktalama = Unicode P* kategorisi + ASCII string.punctuation (tırnaklar dahil), her konumda silinir
(etiket adlarında noktalama yok; boşluk/_ zaten silindiği için çok kelimeli çıktılar birleşir).
"""
import re
import string
import unicodedata

_TR = str.maketrans({"ı": "i", "ş": "s", "ğ": "g", "ü": "u", "ö": "o", "ç": "c", "İ": "i", "Ş": "s", "Ğ": "g",
                     "Ü": "u", "Ö": "o", "Ç": "c"})
_ONEK = re.compile(r"^\s*label\s*:\s*", re.IGNORECASE)


def _noktalamasiz(s):
    return "".join(ch for ch in s if not (unicodedata.category(ch).startswith("P") or ch in string.punctuation))


def normalize(s):
    s = s.translate(_TR).casefold().replace("̇", "")
    s = s.translate(_TR)  # casefold sonrası kalan (ör. büyük harften gelen) Türkçe harfler
    return re.sub(r"[\s_]+", "", s)


def temizle(cikti):
    ilk = (cikti or "").split("\n", 1)[0]
    ilk = _ONEK.sub("", ilk.strip(), count=1)
    return _noktalamasiz(ilk)


class Ayristirici:
    def __init__(self, etiketler_ad):
        self.etiketler = list(etiketler_ad)
        self.norm = [normalize(e) for e in self.etiketler]
        if len(set(self.norm)) != len(self.norm):
            raise ValueError(f"normalize etiketler çakışıyor: {self.norm}")

    def __call__(self, cikti):
        n = normalize(temizle(cikti))
        if not n:
            return -1
        if n in self.norm:
            return self.norm.index(n)
        alt = [i for i, e in enumerate(self.norm) if e and e in n]
        return alt[0] if len(alt) == 1 else -1
