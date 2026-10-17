# -*- coding: utf-8 -*-
"""H24 motor denetimi (duman; sm75 = T4): çalışan vLLM sunucusuna karşı
  (1) AWQ/GPTQ çekirdeği çalışıyor mu (yanıt geliyor, çıktı boş değil),
  (2) NaN yok (ilk-token top-20 logprob'ları sonlu),
  (3) prefix caching etkin mi (sunucu /metrics prefix-cache sayaçları; yoksa süre sezgisi: 16 sorgu < 4 × önek doldurma),
  (4) iki geçiş metin uyuşması (bilgi), kaba tok/s.
İstemler gerçek: dbpedia14 baseline s0 demoları (en uzun önek, ≈10k token) + val'in ilk 16 satırı; emotion sıfır-atış 16.
Doğruluk HESAPLANMAZ (duman doğrulukları karar girdisi değildir).
Kullanım (venv python): python varyantlar/h24/motor_denetim.py --sunucu http://127.0.0.1:8000 --out <json>
Çıkış: 0 GEÇTİ · 1 BAŞARISIZ
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import icl_kos as K  # noqa: E402
import sablon  # noqa: E402


def istemler(tok, veri, kol, n=16):
    import pandas as pd
    dk = K.WS / "data" / veri
    spl = json.loads((dk / "splits.json").read_text(encoding="utf-8"))
    ad = sablon.etiket_adlari(spl)
    kes = sablon.Kesici(tok)
    demolar = []
    if kol != "sifir":
        man = json.loads((K.H / "demolar" / "manifest.json").read_text(encoding="utf-8"))
        e = man["girdiler"][f"{kol}_{veri}_s0"]
        dj = json.loads((K.H / "demolar" / e["dosya"]).read_text(encoding="utf-8"))
        havuz = K.demo_tablosu(dk)
        for hi, et in sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], 0, len(ad)):
            demolar.append((kes(havuz.at[hi, "text"]), ad[et]))
        del havuz
    onek, son = sablon.onek(tok, veri, ad, demolar)
    val = pd.read_parquet(dk / "val.parquet", columns=["text"])["text"].head(n)
    return onek, [onek + kes(t) + son for t in val]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sunucu", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sablon.MODEL_REPO, revision=sablon.MODEL_REV)
    m = K.SunucuMotor(a.sunucu, 256)
    dec = sablon.DECODING
    sonuc = {"motor_surum": m.surum, "model_adi": m.model_adi, "denetimler": {}}
    ok = True
    for veri, kol in (("dbpedia14", "baseline"), ("emotion", "sifir")):
        onek, ist = istemler(tok, veri, kol)
        n_onek = len(tok(onek, add_special_tokens=False)["input_ids"])
        m0 = m.metrikler()
        t0 = time.time()
        m.uret([onek], dec, max_tokens=1)
        t_w = time.time() - t0
        m1 = m.metrikler()
        t0 = time.time()
        r1 = m.uret(ist, dec)
        t_1 = time.time() - t0
        m2 = m.metrikler()
        t0 = time.time()
        r2 = m.uret(ist, dec)
        t_2 = time.time() - t0
        lps = [v for r in r1 + r2 for v in r["ilk_lp"].values()]
        sonlu = bool(lps) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in lps)
        bos = sum(1 for r in r1 if not r["metin"].strip()) / len(r1)
        d1 = {k: m2.get(k, 0) - m1.get(k, 0) for k in m2 if "prefix_cache" in k}
        q = next((d1[k] for k in d1 if "queries" in k), None)
        h = next((d1[k] for k in d1 if "hits" in k), None)
        isabet = (h / q) if q else (m2.get("vllm:gpu_prefix_cache_hit_rate"))
        sezgi = t_1 < 4 * max(t_w, 1e-3)
        pc_ok = (isabet is not None and isabet > 0.5) if (kol != "sifir" and isabet is not None) else (sezgi if kol != "sifir" else True)
        d = {"onek_token": n_onek, "isinma_sn": round(t_w, 2), "gecis1_sn": round(t_1, 2), "gecis2_sn": round(t_2, 2),
             "bos_cikti_orani": bos, "logprob_sonlu": sonlu, "n_logprob": len(lps),
             "metin_uyusma_1_2": sum(x["metin"] == y["metin"] for x, y in zip(r1, r2)) / len(r1),
             "prefix_cache_isabet": isabet, "prefix_cache_sezgi": sezgi, "prefix_cache_ok": bool(pc_ok),
             "metrik_delta_prefix": d1, "ornek_cikti": [r["metin"] for r in r1[:5]],
             "metrik_adlari": sorted(k for k in m2 if "prefix" in k or "token" in k)[:40],
             "isinma_metrik_delta": {k: m1.get(k, 0) - m0.get(k, 0) for k in m1 if k.endswith("_total")}}
        sonuc["denetimler"][f"{veri}_{kol}"] = d
        ok = ok and sonlu and bos < 0.5 and bool(pc_ok)
        print(f"[motor_denetim] {veri}/{kol}: önek {n_onek} tok, ısınma {t_w:.1f}s, geçiş1 {t_1:.1f}s, geçiş2 {t_2:.1f}s, "
              f"boş {bos:.2f}, sonlu {sonlu}, isabet {isabet}, sezgi {sezgi} → {'OK' if (sonlu and bos < 0.5 and pc_ok) else 'SORUN'}")
    sonuc["gecti"] = bool(ok)
    Path(a.out).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
