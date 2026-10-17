# -*- coding: utf-8 -*-
"""H24 ICL koşucusu — Qwen2.5-7B-Instruct-AWQ @b250375, bağlam içi sınıflandırma (kart H24 + basamak3-plan.md).

Bir koşum = (veri, kol, seed). Demolar SetFit secim.json kopyasından (varyantlar/h24/demolar/, sha256 manifestle
doğrulanır); seçim YAPILMAZ. Şablon/kesme/sıra: sablon.py; ayrıştırma: ayristir.py. Greedy, max_tokens 12, stop "\\n",
logprobs 20 (yalnız ikincil metrik). Sorgular sabit sırayla (val, sonra test; dosya sırası), sabit parti
(--parti = sunucunun max_num_seqs) ile ve SIRALI gönderilir.

Motorlar (--motor; varsayılan env H24_MOTOR, yoksa vllm-sunucu):
  vllm-sunucu : kernel'in GPU başına başlattığı vLLM OpenAI sunucusu (env H24_SUNUCU, örn. http://127.0.0.1:8000);
                model oturumda bir kez yüklenir, önek prefix caching ile koşum başına bir kez doldurulur
                (ısınma isteği = yalnız önek, max_tokens 1 → onek_doldurma_sn).
  hf          : kart geri dönüşü — transformers + elle önek KV yeniden kullanımı (DynamicCache kopyası), parti 1.
Model (--model; env H24_MODEL): awq (birincil) | gptq (geri dönüş @e9c932a). Seçim YALNIZ dumanda, bütün kollar için.

Çıktılar ({RUN_DIR} = --out klasörü; SetFit köprüsüyle aynı sözleşme):
  metrics.json  val_accuracy, val_macro_f1, gecersiz_oran(i), tahmin dağılımı, alt_grup, ikincil [KEŞİF] ilk-token /
                kalibrasyon doğrulukları, süreler, tok/s, önek tokenı, VRAM, hash'ler. test_ anahtarı YOK.
  preds_val.csv idx,label,tahmin,ham_cikti,gecerli,ilk_token_tahmin,kalibre_tahmin,etiket_lp
  config.json   (kaggle_kos yazar) + "icl" alanı: motor/sürümler/model rev/sablon_sha256/etiket_dizisi_sha256/kaynak demo
  progress.json {"adim","max_adim","asama"} her partide; sonda val_accuracy (kosum.py --kural)
  --test (yol B/C): preds_test_kilitli.csv (idx,tahmin,ham_cikti,gecerli,ilk_token_tahmin,kalibre_tahmin; ETİKET YOK) +
                test_kilitli.json (n, idx sha, dosya sha; METRİK YOK). Test etiketi bu betikte HİÇ OKUNMAZ.

Kullanım: python varyantlar/h24/icl_kos.py --veri emotion --kol baseline --seed 0 --out {RUN_DIR}/metrics.json
          [--test] [--val-ilk 100 --tekrar] [--kucuk] [--motor hf --model awq]
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
H = Path(__file__).resolve().parent
WS = H.parents[1]
sys.path.insert(0, str(H))
import ayristir  # noqa: E402
import sablon  # noqa: E402

KOLLAR = ("sifir", "baseline", "kmeans", "typiclust", "kcenter")


def atomik_json(yol, veri):
    yol = Path(yol)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def ilerleme(rd, **kw):
    try:
        atomik_json(rd / "progress.json", {**kw, "zaman": time.strftime("%Y-%m-%dT%H:%M:%S")})
    except OSError:
        pass


def sha_dosya(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_liste(x):
    """demo_hazirla.sha_liste ile AYNI tanım (havuz_idx kimliği; o modül CUDA'yı kapattığı için import edilmez)."""
    return hashlib.sha256(json.dumps([int(i) for i in x], separators=(",", ":")).encode()).hexdigest()


# ───────────────────────── değerlendirme indeksleri ─────────────────────────
def degerlendirme_idx(veri, n_val, n_test, kucuk=False):
    """val: tam (emotion 1000, ttc 363, dbpedia 1000). test: emotion 2000, ttc 908 tam; dbpedia14 5000'den 2000
    (etiketsiz: np.sort(default_rng(2410).choice(5000, 2000, replace=False))). --kucuk (bütçe merdiveni 13<P≤20,
    yalnız dbpedia14): test = aynı çekimin ilk 1000'i (sıralı), val = default_rng(2410).choice(1000,1000)[:500] (sıralı)."""
    import numpy as np
    val = list(range(n_val))
    test = list(range(n_test))
    if veri == "dbpedia14":
        assert n_test == 5000, n_test
        ch = np.random.default_rng(2410).choice(5000, 2000, replace=False)
        test = sorted(int(i) for i in (ch[:1000] if kucuk else ch))
        if kucuk:
            val = sorted(int(i) for i in np.random.default_rng(2410).choice(n_val, n_val, replace=False)[:500])
    elif kucuk:
        raise SystemExit("--kucuk yalnız dbpedia14 için (kart bütçe merdiveni)")
    return val, test


def test_satir_sayisi(dk):
    """Kilitli test dosyasının YALNIZ satır sayısı (parquet altbilgisi; içerik/etiket okunmaz)."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(dk / "test.parquet").metadata.num_rows


def demo_tablosu(dk):
    """Demo metin/etiket tablosu, index = havuz_idx (pool.parquet satır sırası). Kaggle paketinde pool.parquet yerine
    demo_havuz.parquet (yalnız 40 demo dosyasının birleşimindeki satırlar; sütunlar havuz_idx,text,label) bulunur —
    metin baytları aynı (paket manifestinde sha); öneklerin eşitliği beklenen_onek.json ile koşumda denetlenir."""
    import pandas as pd
    if (dk / "pool.parquet").exists():
        return pd.read_parquet(dk / "pool.parquet", columns=["text", "label"]).reset_index(drop=True)
    return pd.read_parquet(dk / "demo_havuz.parquet").set_index("havuz_idx")


# ───────────────────────── motorlar ─────────────────────────
class SunucuMotor:
    def __init__(self, url, parti):
        self.url, self.parti = url.rstrip("/"), parti
        mods = self._get("/v1/models")
        self.model_adi = mods["data"][0]["id"]
        try:
            self.surum = self._get("/version").get("version")
        except Exception:  # noqa: BLE001
            self.surum = None
        self.ad = "vllm-sunucu"

    def _get(self, yol, ham=False):
        with urllib.request.urlopen(self.url + yol, timeout=60) as r:
            b = r.read()
        return b.decode("utf-8") if ham else json.loads(b)

    def _post(self, govde, deneme=41):
        veri = json.dumps(govde).encode("utf-8")
        for k in range(deneme):
            try:
                req = urllib.request.Request(self.url + "/v1/completions", data=veri, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=3600) as r:
                    return json.loads(r.read())
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if k == deneme - 1:
                    raise
                print(f"[icl_kos] sunucu hatası ({e}); 30 s sonra yeniden ({k + 1}/{deneme - 1})")
                time.sleep(30)

    def metrikler(self):
        """Prometheus /metrics → {ad: toplam} (etiketler toplanır). Sürüme göre adlar değişir; ham kaydedilir."""
        try:
            txt = self._get("/metrics", ham=True)
        except Exception:  # noqa: BLE001
            return {}
        out = {}
        for satir in txt.splitlines():
            if not satir.startswith("vllm:") or " " not in satir:
                continue
            ad, deger = satir.rsplit(" ", 1)
            ad = ad.split("{", 1)[0]
            try:
                out[ad] = out.get(ad, 0.0) + float(deger)
            except ValueError:
                pass
        return out

    def uret(self, istemler, dec, max_tokens=None, ilerle=None):
        sonuc = []
        for i in range(0, len(istemler), self.parti):
            parca = istemler[i:i + self.parti]
            g = {"model": self.model_adi, "prompt": parca, "max_tokens": max_tokens or dec["max_tokens"],
                 "temperature": dec["temperature"], "stop": dec["stop"], "n": dec["n"], "logprobs": dec["logprobs"],
                 "seed": 0}
            r = self._post(g)
            ch = sorted(r["choices"], key=lambda c: c["index"])
            assert len(ch) == len(parca), (len(ch), len(parca))
            for c in ch:
                lp = c.get("logprobs") or {}
                tl = lp.get("top_logprobs") or []
                tokens = lp.get("tokens") or []
                sonuc.append({"metin": c.get("text") or "", "ilk_lp": dict(tl[0]) if tl and tl[0] else {},
                              "n_cikti": len(tokens), "bitis": c.get("finish_reason")})
            if ilerle:
                ilerle(len(sonuc))
        return sonuc


class HFMotor:
    """Kart geri dönüşü: transformers + elle önek KV yeniden kullanımı. Greedy, parti 1."""

    def __init__(self, repo, rev):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.cuda = torch.cuda.is_available()
        import transformers
        tv = tuple(int("".join(c for c in x if c.isdigit()) or 0) for x in transformers.__version__.split(".")[:2])
        dt = torch.float16 if self.cuda else torch.float32
        # transformers < 4.56 'dtype' anahtarını tanımaz (sessizce yapılandırmaya geçer → fp32); sürüme göre ad
        kw = {"revision": rev, ("dtype" if tv >= (4, 56) else "torch_dtype"): dt}
        if self.cuda:
            kw["device_map"] = "cuda"
        self.m = AutoModelForCausalLM.from_pretrained(repo, **kw)
        self.m.eval()
        self.dev = next(self.m.parameters()).device
        eos = self.m.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
        self.ad, self.surum = "hf", None
        import transformers
        self.surum = f"transformers {transformers.__version__}"
        self.onek_ids, self.onek_cache, self.tok = None, None, None
        self.parti = 1

    def onek_hazirla(self, tok, onek):
        torch = self.torch
        self.tok = tok
        self.onek_ids = tok(onek, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            out = self.m(input_ids=torch.tensor([self.onek_ids], device=self.dev), use_cache=True)
        self.onek_cache = out.past_key_values

    def metrikler(self):
        return {}

    def _bir(self, istem, dec, max_tokens):
        torch, tok = self.torch, self.tok
        ids = tok(istem, add_special_tokens=False)["input_ids"]
        k = 0
        if self.onek_cache is not None:
            lim = min(len(self.onek_ids), len(ids) - 1)
            while k < lim and ids[k] == self.onek_ids[k]:
                k += 1
        if k > 0:
            cache = copy.deepcopy(self.onek_cache)
            cache.crop(k)
        else:
            cache = None
        x = ids[k:]
        uretilen, ilk_lp = [], {}
        with torch.no_grad():
            for adim in range(max_tokens):
                out = self.m(input_ids=torch.tensor([x], device=self.dev), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                logit = out.logits[0, -1].float()
                if adim == 0:
                    lps = torch.log_softmax(logit, -1)
                    v, ix = torch.topk(lps, dec["logprobs"])
                    for val, j in zip(v.tolist(), ix.tolist()):
                        ilk_lp.setdefault(tok.decode([j]), val)
                nxt = int(logit.argmax())
                if nxt in self.eos:
                    break
                uretilen.append(nxt)
                metin = tok.decode(uretilen, skip_special_tokens=True)
                if any(s in metin for s in dec["stop"]):
                    break
                x = [nxt]
        metin = tok.decode(uretilen, skip_special_tokens=True)
        for s in dec["stop"]:
            metin = metin.split(s, 1)[0]
        return {"metin": metin, "ilk_lp": ilk_lp, "n_cikti": len(uretilen), "bitis": None}

    def uret(self, istemler, dec, max_tokens=None, ilerle=None):
        out = []
        for i, p in enumerate(istemler):
            out.append(self._bir(p, dec, max_tokens or dec["max_tokens"]))
            if ilerle and (i + 1) % 16 == 0:
                ilerle(len(out))
        if ilerle:
            ilerle(len(out))
        return out


# ───────────────────────── yardımcılar ─────────────────────────
def vram_mb(gpu):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,name", "--format=csv,noheader,nounits", "-i", str(gpu)],
                           capture_output=True, text=True, timeout=30)
        mem, ad = r.stdout.strip().split(",", 1)
        return float(mem), ad.strip()
    except Exception:  # noqa: BLE001
        return None, None


def ilk_token_bilgisi(tok, etiketler_ad):
    ilk = []
    for e in etiketler_ad:
        ids = tok(e, add_special_tokens=False)["input_ids"]
        ilk.append((ids[0], tok.decode([ids[0]])))
    ayrik = len({i for i, _ in ilk}) == len(ilk)
    return ayrik, [s for _, s in ilk]


def etiket_lp(ilk_lp, ilk_str):
    return [ilk_lp.get(s) for s in ilk_str]


def ilk_token_tahmin(lps):
    ok = [(v, i) for i, v in enumerate(lps) if v is not None]
    return max(ok)[1] if ok else -1


def kalibre_tahmin(lps, q_cf):
    p = [math.exp(v) if v is not None else 0.0 for v in lps]
    z = sum(p)
    if z <= 0:
        return -1
    sk = [(pi / z) / qi for pi, qi in zip(p, q_cf)]
    return max(range(len(sk)), key=lambda i: sk[i])


def cf_dagilimi(ilk_lp_cf, ilk_str):
    """Zhao 2021 içeriksiz girdi dağılımı (etiket ilk tokenları üzerinde, normalize). Top-20 dışı etiket → en küçük
    görülen olasılık (taban)."""
    if not ilk_lp_cf:
        return None
    taban = math.exp(min(ilk_lp_cf.values()))
    q = [math.exp(ilk_lp_cf[s]) if s in ilk_lp_cf else taban for s in ilk_str]
    z = sum(q)
    return [x / z for x in q]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri", required=True, choices=sorted(sablon.TANIM))
    p.add_argument("--kol", required=True, choices=KOLLAR)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test", action="store_true", help="yol B/C: kilitli test tahminleri (metrik YOK)")
    p.add_argument("--val-ilk", type=int, default=None, help="DUMAN: val'in ilk N satırı")
    p.add_argument("--tekrar", action="store_true", help="DUMAN: aynı val sorgularını ikinci kez koş (mini determinizm)")
    p.add_argument("--kucuk", action="store_true", help="bütçe merdiveni (13<P≤20): dbpedia14 val 500 / test 1000")
    p.add_argument("--motor", default=os.environ.get("H24_MOTOR", "vllm-sunucu"), choices=("vllm-sunucu", "hf"))
    p.add_argument("--model", default=os.environ.get("H24_MODEL", "awq"), choices=sorted(sablon.MODELLER))
    p.add_argument("--sunucu", default=os.environ.get("H24_SUNUCU", "http://127.0.0.1:8000"))
    p.add_argument("--parti", type=int, default=int(os.environ.get("H24_PARTI", "256")))
    p.add_argument("--tokenizer-yerel", default=None, help="(yerel sınama) tokenizer yolu")
    a = p.parse_args()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()
    ilerleme(rd, adim=0, asama="yukleme")

    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    from transformers import AutoTokenizer

    repo, rev, nicem = sablon.MODELLER[a.model]
    tok = AutoTokenizer.from_pretrained(a.tokenizer_yerel or sablon.MODEL_REPO,
                                        **({} if a.tokenizer_yerel else {"revision": sablon.MODEL_REV}))
    # ── veri
    dk = WS / "data" / a.veri
    spl = json.loads((dk / "splits.json").read_text(encoding="utf-8"))
    etiketler_ad = sablon.etiket_adlari(spl)
    C = len(etiketler_ad)
    val = pd.read_parquet(dk / "val.parquet").reset_index(drop=True)
    n_test_tam = test_satir_sayisi(dk)
    v_idx, t_idx = degerlendirme_idx(a.veri, len(val), n_test_tam, a.kucuk)
    if a.val_ilk:
        v_idx = v_idx[:a.val_ilk]
    kes = sablon.Kesici(tok)
    ayr = ayristir.Ayristirici(etiketler_ad)

    # ── demolar (SetFit secim.json kopyası; sha manifestle)
    demo_bilgi = {"kaynak": None}
    demolar = []
    etiket_dizisi = []
    if a.kol != "sifir":
        man = json.loads((H / "demolar" / "manifest.json").read_text(encoding="utf-8"))
        k = f"{a.kol}_{a.veri}_s{a.seed}"
        e = man["girdiler"][k]
        dp = H / "demolar" / e["dosya"]
        sh = sha_dosya(dp)
        if sh != e["sha256"]:
            print(f"[icl_kos] HATA: demo dosyası sha {sh} ≠ manifest {e['sha256']}")
            return 3
        dj = json.loads(dp.read_text(encoding="utf-8"))
        assert dj["veri"] == a.veri and int(dj["seed"]) == a.seed and int(dj["n_shot"]) == 8, dj.get("veri")
        havuz = demo_tablosu(dk)
        sira = sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], a.seed, C)
        for hi, et in sira:
            if int(havuz.at[hi, "label"]) != et:
                print(f"[icl_kos] HATA: havuz {hi} etiketi {havuz.at[hi, 'label']} ≠ secim.json {et}")
                return 3
            demolar.append((kes(havuz.at[hi, "text"]), etiketler_ad[et]))
            etiket_dizisi.append(et)
        del havuz
        demo_bilgi = {"kaynak": e["kaynak"], "kaynak_run_id": e.get("kaynak_run_id"), "dosya_sha256": sh,
                      "havuz_idx_sha256": sha_liste(dj["havuz_idx"]), "sira_havuz_idx": [h for h, _ in sira]}
    onek, son = sablon.onek(tok, a.veri, etiketler_ad, demolar)
    sorgu_v = [kes(t) for t in val["text"].iloc[v_idx]]
    istem_v = [onek + q + son for q in sorgu_v]
    assert istem_v[0] == sablon.istem(tok, a.veri, etiketler_ad, demolar, sorgu_v[0])
    onek_token = len(tok(onek, add_special_tokens=False)["input_ids"])
    sorgu_tok_v = [len(tok(q + son, add_special_tokens=False)["input_ids"]) for q in sorgu_v]
    if onek_token + max(sorgu_tok_v) + sablon.DECODING["max_tokens"] > sablon.MAX_MODEL_LEN:
        print(f"[icl_kos] HATA: önek {onek_token} + sorgu {max(sorgu_tok_v)} > max_model_len {sablon.MAX_MODEL_LEN}")
        return 3
    istem_t, sorgu_tok_t = [], []
    if a.test:
        test_txt = pd.read_parquet(dk / "test.parquet", columns=["text"])["text"]  # YALNIZ metin; etiket okunmaz
        sorgu_t = [kes(t) for t in test_txt.iloc[t_idx]]
        istem_t = [onek + q + son for q in sorgu_t]
        sorgu_tok_t = [len(tok(q + son, add_special_tokens=False)["input_ids"]) for q in sorgu_t]
        del test_txt
    ayrik, ilk_str = ilk_token_bilgisi(tok, etiketler_ad)
    s_sha = sablon.sablon_sha256()
    print(f"[icl_kos] veri={a.veri} kol={a.kol} seed={a.seed} C={C} demo={len(demolar)} önek_token={onek_token} "
          f"val={len(istem_v)} test={len(istem_t)} kesilen={kes.kesilen} ilk_token_ayrık={ayrik} motor={a.motor}/{a.model}")

    # ── motor
    t_m = time.time()
    if a.motor == "vllm-sunucu":
        motor = SunucuMotor(a.sunucu, a.parti)
    else:
        motor = HFMotor(repo, rev)
    motor_yukleme = time.time() - t_m
    m0 = motor.metrikler()
    dec = sablon.DECODING
    t_onek = time.time()
    if a.motor == "hf":
        motor.onek_hazirla(tok, onek)
    else:
        motor.uret([onek], dec, max_tokens=1)  # ısınma: önek bir kez doldurulur (prefix cache)
    onek_sn = time.time() - t_onek
    cf = motor.uret([onek + sablon.CF_GIRDI + son], dec)[0]  # bağlamsal kalibrasyon girdisi [KEŞİF]
    q_cf = cf_dagilimi(cf["ilk_lp"], ilk_str) if ayrik else None

    toplam = len(istem_v) * (2 if a.tekrar else 1) + len(istem_t)
    yapilan = [0]

    def ilerle_fn(asama, taban):
        return lambda n: ilerleme(rd, adim=taban + n, max_adim=toplam, asama=asama)

    t_v = time.time()
    rv = motor.uret(istem_v, dec, ilerle=ilerle_fn("val", 0))
    val_sn = time.time() - t_v
    yapilan[0] = len(rv)
    tekrar = None
    if a.tekrar:
        t_r = time.time()
        rv2 = motor.uret(istem_v, dec, ilerle=ilerle_fn("tekrar", yapilan[0]))
        ayni_metin = sum(x["metin"] == y["metin"] for x, y in zip(rv, rv2)) / len(rv)
        ayni_tahmin = sum(ayr(x["metin"]) == ayr(y["metin"]) for x, y in zip(rv, rv2)) / len(rv)
        tekrar = {"metin_uyusma": ayni_metin, "tahmin_uyusma": ayni_tahmin, "sure_sn": round(time.time() - t_r, 2)}
        yapilan[0] += len(rv2)
    rt, test_sn = [], 0.0
    if istem_t:
        t_t = time.time()
        rt = motor.uret(istem_t, dec, ilerle=ilerle_fn("test", yapilan[0]))
        test_sn = time.time() - t_t
    m1 = motor.metrikler()
    vram, gpu_ad = vram_mb(os.environ.get("H24_GPU", "0"))
    if a.motor == "hf" and motor.cuda:
        vram = motor.torch.cuda.max_memory_allocated() / 2**20

    # ── val metrikleri
    yv = val["label"].to_numpy()[v_idx]
    pv = np.array([ayr(r["metin"]) for r in rv])
    gecerli = pv >= 0
    acc = float((pv == yv).mean())
    f1 = float(f1_score(yv, pv, labels=list(range(C)), average="macro", zero_division=0))
    lps_v = [etiket_lp(r["ilk_lp"], ilk_str) for r in rv]
    it_v = np.array([ilk_token_tahmin(x) for x in lps_v]) if ayrik else None
    kt_v = np.array([kalibre_tahmin(x, q_cf) for x in lps_v]) if (ayrik and q_cf) else None
    dag = {etiketler_ad[c]: float((pv == c).mean()) for c in range(C)}
    dag["gecersiz"] = float((pv < 0).mean())
    en_sik = max(range(C), key=lambda c: (pv == c).mean())
    yanlilik = float((pv == en_sik).mean() - (yv == en_sik).mean())
    alt_grup = {f"sinif_{c}": float((pv[yv == c] == c).mean()) for c in range(C) if (yv == c).any()}
    with open(rd / "preds_val.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "label", "tahmin", "ham_cikti", "gecerli", "ilk_token_tahmin", "kalibre_tahmin", "etiket_lp"])
        for j, (i, r) in enumerate(zip(v_idx, rv)):
            w.writerow([i, int(yv[j]), int(pv[j]), r["metin"], int(gecerli[j]), "" if it_v is None else int(it_v[j]),
                        "" if kt_v is None else int(kt_v[j]), json.dumps(lps_v[j])])
    # ── test: KİLİTLİ — yalnız tahmin, etiket yok, metrik yok
    if rt:
        pt = [ayr(r["metin"]) for r in rt]
        lps_t = [etiket_lp(r["ilk_lp"], ilk_str) for r in rt]
        with open(rd / "preds_test_kilitli.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["idx", "tahmin", "ham_cikti", "gecerli", "ilk_token_tahmin", "kalibre_tahmin", "etiket_lp"])
            for j, (i, r) in enumerate(zip(t_idx, rt)):
                w.writerow([i, pt[j], r["metin"], int(pt[j] >= 0), ilk_token_tahmin(lps_t[j]) if ayrik else "",
                            kalibre_tahmin(lps_t[j], q_cf) if (ayrik and q_cf) else "", json.dumps(lps_t[j])])
        atomik_json(rd / "test_kilitli.json", {
            "_uyari": "KİLİTLİ — açılış betiği dışında OKUNMAZ; bu dosyada metrik yok (yalnız kimlik)",
            "n": len(rt), "idx_sha256": sablon.sha_obj(list(t_idx)), "dosya": "preds_test_kilitli.csv",
            "dosya_sha256": sha_dosya(rd / "preds_test_kilitli.csv"), "veri": a.veri, "kol": a.kol, "seed": a.seed,
            "kucuk": bool(a.kucuk)})

    # ── süre / token
    sure_cikarim = val_sn + test_sn + (tekrar["sure_sn"] if tekrar else 0.0)
    cikti_tok = sum(r["n_cikti"] for r in rv) + sum(r["n_cikti"] for r in rt)
    sorgu_tok = sum(sorgu_tok_v) + sum(sorgu_tok_t)
    n_sorgu = len(rv) + len(rt)
    sunucu_delta = {k: round(m1[k] - m0.get(k, 0.0), 3) for k in m1 if k.endswith("_total") or k.endswith("_count")}
    isabet = None
    for qa, ha in (("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total"),
                   ("vllm:gpu_prefix_cache_queries_total", "vllm:gpu_prefix_cache_hits_total")):
        if sunucu_delta.get(qa):
            isabet = sunucu_delta.get(ha, 0.0) / sunucu_delta[qa]
    if isabet is None and "vllm:gpu_prefix_cache_hit_rate" in m1:
        isabet = m1["vllm:gpu_prefix_cache_hit_rate"]
    try:
        import torch
        torch_surum = torch.__version__
    except Exception:  # noqa: BLE001
        torch_surum = None
    import transformers
    import tokenizers
    toplam_sn = time.time() - t_bas
    metrics = {
        "val_accuracy": acc,
        "val_macro_f1": f1,
        "gecersiz_oran": float((~gecerli).mean()),
        "gecersiz_orani": float((~gecerli).mean()),
        "val_ilk_token_accuracy": float((it_v == yv).mean()) if it_v is not None else None,
        "val_kalibre_accuracy": float((kt_v == yv).mean()) if kt_v is not None else None,
        "kesif_anahtarlari": ["val_ilk_token_accuracy", "val_kalibre_accuracy"],
        "ilk_token_ayrik": ayrik, "etiket_ilk_token": ilk_str,
        "tahmin_dagilimi": dag, "en_sik_tahmin": etiketler_ad[en_sik], "etiket_yanliligi": yanlilik,
        "alt_grup": alt_grup,
        "n_val": len(rv), "n_test_tahmin": len(rt), "val_ilk": a.val_ilk, "kucuk": 1 if a.kucuk else 0,
        "tekrar": tekrar,
        "tekrar_tahmin_uyusma": tekrar["tahmin_uyusma"] if tekrar else None,
        "tekrar_metin_uyusma": tekrar["metin_uyusma"] if tekrar else None,
        "egitim_sure_sn": 0.0,
        "cikarim_sure_sn": round(sure_cikarim, 2), "val_sure_sn": round(val_sn, 2), "kilitli_tahmin_sure_sn": round(test_sn, 2),
        "onek_doldurma_sn": round(onek_sn, 3), "motor_yukleme_sn": round(motor_yukleme, 2),
        "toplam_sure_sn": round(toplam_sn, 2), "t4_saniye": round(toplam_sn, 2),
        "sorgu_basina_ms": round(1000 * sure_cikarim / max(1, n_sorgu + (len(rv) if a.tekrar else 0)), 2),
        "onek_token": onek_token, "sorgu_token_ort": round(sorgu_tok / max(1, n_sorgu), 1), "cikti_token_toplam": cikti_tok,
        "onbelleksiz_token_tahmini": sorgu_tok + cikti_tok,
        "onbelleksiz_tok_s": round((sorgu_tok + cikti_tok) / max(1e-9, val_sn + test_sn), 1),
        "prefix_cache_isabet": isabet, "sunucu_metrik_delta": sunucu_delta,
        "max_vram_mb": vram, "cihaz": f"cuda:{os.environ.get('H24_GPU', '0')} / {gpu_ad}" if gpu_ad else ("hf-cpu" if a.motor == "hf" else "?"),
        "motor": motor.ad, "motor_surum": motor.surum, "torch_surum": torch_surum,
        "transformers_surum": transformers.__version__, "tokenizers_surum": tokenizers.__version__,
        "model": repo, "model_rev": rev, "nicemleme": nicem, "param_sayisi": sablon.PARAM_SAYISI,
        "veri": a.veri, "kol": a.kol, "seed": a.seed, "sinif_sayisi": C, "n_demo": len(demolar),
        "kesme_token": sablon.KESME_TOKEN, "kesilen_metin": kes.kesilen, "max_model_len": sablon.MAX_MODEL_LEN,
        "decoding": dec, "parti": motor.parti,
        "sablon_sha256": s_sha, "onek_sha256": sablon.sha_metin(onek),
        "etiket_dizisi_sha256": sablon.sha_obj(etiket_dizisi) if etiket_dizisi else None,
        "demo_havuz_idx_sha256": demo_bilgi.get("havuz_idx_sha256"), "demo_dosya_sha256": demo_bilgi.get("dosya_sha256"),
        "demo_kaynak": demo_bilgi.get("kaynak"), "demo_kaynak_run_id": demo_bilgi.get("kaynak_run_id"),
        "val_idx_sha256": sablon.sha_obj(list(v_idx)),
        "cf_cikti": cf["metin"],
    }
    # (0c) yerel ön-hesap (beklenen_hazirla.py, yerel tokenizer; koşumdan ÖNCE): önek, etiket dizisi, demo kimliği, şablon
    bek = H / "beklenen_onek.json"
    metrics["onek_sha_yerel_eslesme"] = metrics["etiket_dizisi_yerel_eslesme"] = metrics["tek_degisken_yerel_ok"] = None
    if bek.exists():
        bj = json.loads(bek.read_text(encoding="utf-8")).get("girdiler", {}).get(
            f"{a.kol}_{a.veri}_s{a.seed}" if a.kol != "sifir" else f"sifir_{a.veri}")
        if bj:
            metrics["onek_sha_yerel_eslesme"] = bj.get("onek_sha256") == metrics["onek_sha256"]
            metrics["etiket_dizisi_yerel_eslesme"] = bj.get("etiket_dizisi_sha256") == metrics["etiket_dizisi_sha256"]
            metrics["tek_degisken_yerel_ok"] = bool(metrics["onek_sha_yerel_eslesme"] and metrics["etiket_dizisi_yerel_eslesme"]
                                                    and bj.get("havuz_idx_sha256") == metrics["demo_havuz_idx_sha256"]
                                                    and bj.get("sablon_sha256") == s_sha)
            if not metrics["tek_degisken_yerel_ok"]:
                print("[icl_kos] İNCELE (0c): yerel ön-hesapla uyuşmazlık (önek/etiket dizisi/demo/şablon) — bkz. metrics")
    atomik_json(out, metrics)
    cfgp = rd / "config.json"
    icl_cfg = {k: metrics[k] for k in ("motor", "motor_surum", "torch_surum", "transformers_surum", "model", "model_rev",
                                        "nicemleme", "sablon_sha256", "onek_sha256", "etiket_dizisi_sha256",
                                        "demo_havuz_idx_sha256", "demo_kaynak", "demo_kaynak_run_id", "decoding", "parti")}
    icl_cfg.update({"gpu_index": os.environ.get("H24_GPU", "0"), "demo_dosya_sha256": demo_bilgi.get("dosya_sha256"),
                    "demo_sirasi_havuz_idx": demo_bilgi.get("sira_havuz_idx")})
    try:
        cfg = json.loads(cfgp.read_text(encoding="utf-8")) if cfgp.exists() else {}
        cfg["icl"] = icl_cfg
        atomik_json(cfgp, cfg)
    except Exception as e:  # noqa: BLE001
        print(f"[icl_kos] UYARI: config.json güncellenemedi: {e}")
    ilerleme(rd, adim=toplam, max_adim=toplam, asama="bitti", val_accuracy=acc)
    print(f"[icl_kos] val_accuracy={acc:.4f} f1={f1:.4f} geçersiz={metrics['gecersiz_oran']:.3f} önek={onek_token} tok "
          f"({onek_sn:.1f}s) çıkarım={sure_cikarim:.1f}s tok/s≈{metrics['onbelleksiz_tok_s']} isabet={isabet} "
          f"tekrar={tekrar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
