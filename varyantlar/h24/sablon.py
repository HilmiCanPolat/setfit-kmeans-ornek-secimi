# -*- coding: utf-8 -*-
"""H24 ICL şablonu — kart H24 "Uygulama notu" birebir (sha256 günlüğe; bütün kollarda aynı).

- system: SYSTEM (birebir)
- user  : {tanim}\\nLabels: {etiket_1}, …, {etiket_C}\\n\\nExamples:\\n\\n
          (her demo) Text: {demo}\\nLabel: {etiket}\\n\\n
          Now classify this text. Answer with the label only.\\n\\nText: {sorgu}\\nLabel:
  Sıfır-atış (demosuz, "aynı şablon"): "Examples:\\n\\n" bloğu ve demolar yok; geri kalan birebir.
- apply_chat_template(add_generation_prompt=True), tokenize=False → istem dizesi.
- Etiket dizeleri: veri setinin ClassLabel adları (data/<v>/splits.json etiket_adlari), sınıf-id sırası.
- Metinler: yeni satır → boşluk; Qwen tokenizer ile ilk 128 token (özel token eklenmeden), aşıyorsa kesilip geri
  çözülür (aşmıyorsa metin aynen).
- Demo sırası: (etiket, havuz_idx) kanonik sıralama → π_s = np.random.default_rng(24000 + s).permutation(8·C).
  Sınıf başına tam 8 demo olduğundan aynı seed'de etiket dizisi 4 kolda birebir aynı (etiket_dizisi_sha256).
"""
import hashlib
import json

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct-AWQ"
MODEL_REV = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
# Geri dönüş (kart: yalnız dumanda, tam koşumdan önce, bütün kollar için)
MODEL_GPTQ_REPO = "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"
MODEL_GPTQ_REV = "e9c932ac1893a49ae0fc497ad6e1e86e2e39af20"
MODELLER = {"awq": (MODEL_REPO, MODEL_REV, "awq"), "gptq": (MODEL_GPTQ_REPO, MODEL_GPTQ_REV, "gptq")}
PARAM_SAYISI = 7_615_616_512  # Qwen2.5-7B (model kartı: 7.61B; 4-bit nicemlemede mantıksal parametre sayısı)

SYSTEM = "You are a precise text classifier. Answer with exactly one label from the list and nothing else."
TANIM = {
    "emotion": "Each text is an English Twitter message; the label is the emotion it expresses.",
    "ttc4900": "Each text is a Turkish news article (lowercased, truncated); the label is its news category.",
    "dbpedia14": "Each text is a Wikipedia abstract (title + content); the label is the type of the described entity.",
}
BAS = "{tanim}\nLabels: {etiketler}\n\n"
ORNEK_BASLIK = "Examples:\n\n"
DEMO = "Text: {metin}\nLabel: {etiket}\n\n"
SORU = "Now classify this text. Answer with the label only.\n\nText: {sorgu}\nLabel:"
KESME_TOKEN = 128
PERM_TABAN = 24000
DECODING = {"temperature": 0.0, "max_tokens": 12, "stop": ["\n"], "n": 1, "logprobs": 20}
MAX_MODEL_LEN = 16384
CF_GIRDI = "N/A"  # Zhao 2021 içeriksiz girdi (bağlamsal kalibrasyon, [KEŞİF])


def sablon_sha256():
    """Şablonun tanımlayıcı sabitleri (veriden bağımsız) — her koşumun metrics/config'ine yazılır."""
    d = {"system": SYSTEM, "tanim": TANIM, "bas": BAS, "ornek_baslik": ORNEK_BASLIK, "demo": DEMO, "soru": SORU,
         "kesme_token": KESME_TOKEN, "perm_taban": PERM_TABAN, "decoding": DECODING, "model": MODEL_REPO, "rev": MODEL_REV,
         "yeni_satir": "bosluk", "sifir_atis": "Examples blogu yok"}
    return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def sha_metin(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def etiket_adlari(splits_json):
    ea = splits_json["etiket_adlari"]
    return [ea[str(i)] for i in range(len(ea))]


class Kesici:
    """Yeni satır → boşluk; ilk KESME_TOKEN token (add_special_tokens=False); aşıyorsa decode. Önbellekli."""

    def __init__(self, tok, n=KESME_TOKEN):
        self.tok, self.n, self._c = tok, n, {}
        self.kesilen = 0

    def __call__(self, metin):
        if metin in self._c:
            return self._c[metin]
        m = str(metin).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        ids = self.tok(m, add_special_tokens=False)["input_ids"]
        if len(ids) > self.n:
            m = self.tok.decode(ids[: self.n])
            self.kesilen += 1
        self._c[metin] = m
        return m


def demo_sirasi(havuz_idx, etiketler, seed, C, n_shot=8):
    """Kanonik (etiket, havuz_idx) sıralaması → seed'li permütasyon. Dönüş: [(havuz_idx, etiket), ...]."""
    import numpy as np
    ciftler = sorted(zip([int(e) for e in etiketler], [int(i) for i in havuz_idx]))
    say = {}
    for e, _ in ciftler:
        say[e] = say.get(e, 0) + 1
    if sorted(say) != list(range(C)) or any(say[c] != n_shot for c in range(C)):
        raise ValueError(f"demo kümesi sınıf başına {n_shot} değil: {say}")
    perm = np.random.default_rng(PERM_TABAN + int(seed)).permutation(len(ciftler))
    return [(ciftler[i][1], ciftler[i][0]) for i in perm]


def user_mesaji(veri, etiketler_ad, demolar, sorgu):
    """demolar: [(metin_kesilmis, etiket_adi), ...] (boş = sıfır-atış)."""
    s = BAS.format(tanim=TANIM[veri], etiketler=", ".join(etiketler_ad))
    if demolar:
        s += ORNEK_BASLIK + "".join(DEMO.format(metin=m, etiket=e) for m, e in demolar)
    return s + SORU.format(sorgu=sorgu)


def istem(tok, veri, etiketler_ad, demolar, sorgu):
    msg = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_mesaji(veri, etiketler_ad, demolar, sorgu)}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


SORGU_ISARETI = "\u0000H24SORGU\u0000"


def onek(tok, veri, etiketler_ad, demolar):
    """Bütün sorgularda ortak önek dizesi (istemin sorgu metnine kadarki kısmı) — prefix caching birimi."""
    tam = istem(tok, veri, etiketler_ad, demolar, SORGU_ISARETI)
    i = tam.index(SORGU_ISARETI)
    return tam[:i], tam[i + len(SORGU_ISARETI):]
