# -*- coding: utf-8 -*-
"""H24 yerel ön-hesap (GPU'suz, YALNIZ tokenizer; koşumdan ÖNCE) → varyantlar/h24/beklenen_onek.json

Her (kol, veri, seed) için (120) + sıfır-atış (3): önek sha256 / token sayısı, etiket_dizisi_sha256, demo havuz_idx sha256,
sablon_sha256; veri başına değerlendirme indekslerinin sha256'sı (dbpedia14 test alt örneklemi dahil; kart: "indeks
listesinin sha256'sı ilk koşumdan önce günlüğe yazılır"), ilk-token ayrıklığı, en uzun istem (< max_model_len).
Denetimler (kart (0c) ön-koşulu): aynı (veri, seed)'de etiket dizisi 4 kolda birebir; demo sha = manifest; demo sırası
iki kez hesaplanınca aynı (determinizm). Kaggle'da icl_kos.py aynı değerleri yeniden hesaplar ve metrics'e
`onek_sha_yerel_eslesme` / `etiket_dizisi_yerel_eslesme` / `tek_degisken_yerel_ok` yazar.
Test dosyasından YALNIZ satır sayısı okunur (parquet altbilgisi; içerik okunmaz) — dbpedia14 için 5000 teyidi.
Kullanım: HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python varyantlar/h24/beklenen_hazirla.py
Çıkış: 0 tamam · 2 denetim başarısız
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import sys  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import icl_kos as K  # noqa: E402
import sablon  # noqa: E402

KOLLAR = ("baseline", "kmeans", "typiclust", "kcenter")
VERILER = ("emotion", "ttc4900", "dbpedia14")


def main():
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sablon.MODEL_REPO, revision=sablon.MODEL_REV)
    man = json.loads((K.H / "demolar" / "manifest.json").read_text(encoding="utf-8"))["girdiler"]
    s_sha = sablon.sablon_sha256()
    out = {"olusturma": datetime.now().isoformat(timespec="seconds"), "sablon_sha256": s_sha,
           "model": sablon.MODEL_REPO, "model_rev": sablon.MODEL_REV, "tokenizers": __import__("tokenizers").__version__,
           "transformers": __import__("transformers").__version__, "veri": {}, "girdiler": {}}
    hata = []
    for v in VERILER:
        dk = K.WS / "data" / v
        spl = json.loads((dk / "splits.json").read_text(encoding="utf-8"))
        ad = sablon.etiket_adlari(spl)
        C = len(ad)
        val = pd.read_parquet(dk / "val.parquet", columns=["text"])["text"]
        n_test = K.test_satir_sayisi(dk)
        v_idx, t_idx = K.degerlendirme_idx(v, len(val), n_test)
        vk = tk = None
        if v == "dbpedia14":
            vk, tk = K.degerlendirme_idx(v, len(val), n_test, kucuk=True)
        kes = sablon.Kesici(tok)
        sorgu = [kes(t) for t in val]
        ayrik, ilk = K.ilk_token_bilgisi(tok, ad)
        tablo = K.demo_tablosu(dk)
        out["veri"][v] = {"C": C, "etiketler": ad, "n_val": len(v_idx), "n_test_tam": n_test, "n_test": len(t_idx),
                          "val_idx_sha256": sablon.sha_obj(list(v_idx)), "test_idx_sha256": sablon.sha_obj(list(t_idx)),
                          "val_idx_kucuk_sha256": sablon.sha_obj(list(vk)) if vk else None,
                          "test_idx_kucuk_sha256": sablon.sha_obj(list(tk)) if tk else None,
                          "ilk_token_ayrik": ayrik, "etiket_ilk_token": ilk, "val_kesilen": kes.kesilen}
        if v == "dbpedia14":
            out["veri"][v]["test_alt_orneklem"] = "np.sort(np.random.default_rng(2410).choice(5000, 2000, replace=False))"
        sorgu_tok_max = None
        for kol in ("sifir",) + KOLLAR:
            for s in ((0,) if kol == "sifir" else range(10)):
                demolar, dizi, hsha = [], [], None
                if kol != "sifir":
                    e = man[f"{kol}_{v}_s{s}"]
                    dp = K.H / "demolar" / e["dosya"]
                    if K.sha_dosya(dp) != e["sha256"] or e.get("kaynak") != "setfit":
                        hata.append(f"{kol}_{v}_s{s}: demo sha/kaynak"); continue
                    dj = json.loads(dp.read_text(encoding="utf-8"))
                    sira = sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], s, C)
                    if sira != sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], s, C):
                        hata.append(f"{kol}_{v}_s{s}: demo sırası deterministik değil")
                    for hi, et in sira:
                        if int(tablo.at[hi, "label"]) != et:
                            hata.append(f"{kol}_{v}_s{s}: havuz {hi} etiketi")
                        demolar.append((kes(tablo.at[hi, "text"]), ad[et]))
                        dizi.append(et)
                    hsha = K.sha_liste(dj["havuz_idx"])
                    if hsha != e["havuz_idx_sha256"]:
                        hata.append(f"{kol}_{v}_s{s}: havuz_idx sha ≠ manifest")
                onek, son = sablon.onek(tok, v, ad, demolar)
                n_onek = len(tok(onek, add_special_tokens=False)["input_ids"])
                if sorgu_tok_max is None:
                    sorgu_tok_max = max(len(tok(q + son, add_special_tokens=False)["input_ids"]) for q in sorgu)
                if n_onek + sorgu_tok_max + sablon.DECODING["max_tokens"] > sablon.MAX_MODEL_LEN:
                    hata.append(f"{kol}_{v}_s{s}: istem > max_model_len")
                anahtar = f"sifir_{v}" if kol == "sifir" else f"{kol}_{v}_s{s}"
                out["girdiler"][anahtar] = {
                    "onek_sha256": sablon.sha_metin(onek), "onek_token": n_onek,
                    "etiket_dizisi_sha256": sablon.sha_obj(dizi) if dizi else None, "havuz_idx_sha256": hsha,
                    "sablon_sha256": s_sha, "demo_kelime_ort": round(sum(len(m.split()) for m, _ in demolar) / len(demolar), 2) if demolar else None}
        out["veri"][v]["sorgu_token_max"] = sorgu_tok_max
        out["veri"][v]["demo_kesilen_toplam"] = kes.kesilen - out["veri"][v]["val_kesilen"]
        for s in range(10):
            d = {out["girdiler"][f"{k}_{v}_s{s}"]["etiket_dizisi_sha256"] for k in KOLLAR if f"{k}_{v}_s{s}" in out["girdiler"]}
            if len(d) != 1:
                hata.append(f"{v} s{s}: etiket dizisi kollar arasında farklı ({len(d)})")
        o = [out["girdiler"][f"baseline_{v}_s{s}"]["onek_token"] for s in range(10)]
        print(f"[beklenen] {v}: C={C} val={len(v_idx)} test={len(t_idx)} önek token (baseline) {min(o)}–{max(o)} "
              f"sorgu max {sorgu_tok_max} ilk-token ayrık={ayrik} val kesilen={out['veri'][v]['val_kesilen']} "
              f"test_idx_sha={out['veri'][v]['test_idx_sha256'][:16]}")
        del tablo
    out["hatalar"] = hata
    (K.H / "beklenen_onek.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[beklenen] şablon sha {s_sha} · {len(out['girdiler'])} girdi · hata {len(hata)}" + (f": {hata[:5]}" if hata else ""))
    return 2 if hata else 0


if __name__ == "__main__":
    sys.exit(main())
