# -*- coding: utf-8 -*-
"""H24 yerel GPU'suz sınama (7B KOŞMAZ; yalnız tokenizer + sahte OpenAI uyumlu sunucu).

A) Birim: ayrıştırma (kart kuralları 1–6), 128-token kesme, demo sırası determinizmi + etiket dizisinin 4 kolda eşitliği,
   şablonun birebir metni (system/user/generation prompt), önek + sorgu = tam istem.
B) Uçtan uca (--paket <SINAMA ws kopyası>; GERÇEK paket klasöründe ÇALIŞMAZ): kopyadaki test.parquet SAHTE metinlerle
   ezilir (gerçek test okunmaz), mini iş listesi kaggle_kos.py ile sahte sunucuya karşı koşulur:
   emotion: sifir → baseline s0–9 → kapı → kmeans s0–1 → teyit (kmeans s0) ; dbpedia14 sifir (--test, 5000→2000 alt örneklem);
   yeniden-deneme sınaması (bilerek bozuk iş, a2 → 2 deneme sonra ENGELLİ). Denetim: metrics şeması (val_ anahtarları,
   test_ anahtarı YOK), kilitli dosyalarda etiket/metrik yok, kapı/beklenti kapısı/teyit sonuçları, (0c) yerel eşleşme.
Sahte sunucu: sorgunun gerçek val etiketini demolu istemde ~%75, sıfır-atışta ~%60 olasılıkla (istem sha'sına bağlı,
deterministik) döndürür; ~%2 geçersiz; ilk-token logprob'ları etiket ilk tokenlarıyla.
Kullanım: HF_HUB_OFFLINE=1 python varyantlar/h24/yerel_sinama.py [--paket <scratch>/paket_h24/ws]
Çıkış: 0 hepsi geçti · 1 başarısız
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("RAYON_NUM_THREADS", "2")
sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import ayristir  # noqa: E402
import sablon  # noqa: E402

SONUC = []


def kontrol(ad, kosul, ayrinti=""):
    SONUC.append((ad, bool(kosul)))
    print(f"[{'OK ' if kosul else 'HATA'}] {ad}" + (f" — {ayrinti}" if ayrinti else ""))


def birim(tok, ws):
    E = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    a = ayristir.Ayristirici(E)
    for cikti, bek in [("joy", 1), ("Joy", 1), (" Label: joy.", 1), ('"fear"', 4), ("Surprise!", 5), ("sadness\nmore", 0),
                       ("I think it's anger", 3), ("joy or love", -1), ("", -1), ("none", -1), ("LABEL:LOVE", 2)]:
        kontrol(f"ayrıştırma emotion {cikti!r}", a(cikti) == bek, f"{a(cikti)} ≠ {bek}" if a(cikti) != bek else "")
    T = ["siyaset", "dunya", "ekonomi", "kultur", "saglik", "spor", "teknoloji"]
    t = ayristir.Ayristirici(T)
    for cikti, bek in [("Dünya", 1), ("KÜLTÜR", 3), ("sağlık", 4), ("Spor", 5), ("İKTİSAT", -1), ("Ekonomi.", 2), ("Teknoloji haberi", 6)]:
        kontrol(f"ayrıştırma ttc {cikti!r}", t(cikti) == bek, f"{t(cikti)} ≠ {bek}" if t(cikti) != bek else "")
    D = ["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder", "MeanOfTransportation", "Building",
         "NaturalPlace", "Village", "Animal", "Plant", "Album", "Film", "WrittenWork"]
    d = ayristir.Ayristirici(D)
    for cikti, bek in [("Educational Institution", 1), ("Mean_Of_Transportation", 5), ("Natural place", 7), ("office holder", 4),
                       ("Album (music)", 11), ("Film", 12), ("Written work", 13), ("Plant/Animal", -1)]:
        kontrol(f"ayrıştırma dbpedia {cikti!r}", d(cikti) == bek, f"{d(cikti)} ≠ {bek}" if d(cikti) != bek else "")
    # 128-token kesme
    k = sablon.Kesici(tok)
    uzun = "bu çok uzun bir haber metnidir ve ekonomi ile ilgilidir " * 60
    ku = k(uzun)
    n_ku = len(tok(ku, add_special_tokens=False)["input_ids"])
    kontrol("kesme: uzun metin ilk 128 token (yeniden tokenleştirme ≤ 130)", ku != uzun and n_ku <= 130 and uzun.startswith(ku[:50]), f"{n_ku} token")
    kontrol("kesme: tam 128 token önek", tok(uzun, add_special_tokens=False)["input_ids"][:128] == tok(ku, add_special_tokens=False)["input_ids"][:128])
    kisa = "satır bir\nsatır iki"
    kontrol("kesme: kısa metin aynen (yeni satır → boşluk)", k(kisa) == "satır bir satır iki")
    # demo sırası + etiket dizisi
    man = json.loads((H / "demolar" / "manifest.json").read_text(encoding="utf-8"))["girdiler"]
    for v, C in (("emotion", 6), ("ttc4900", 7), ("dbpedia14", 14)):
        for s in (0, 7):
            diz = set()
            for kol in ("baseline", "kmeans", "typiclust", "kcenter"):
                dj = json.loads((H / "demolar" / man[f"{kol}_{v}_s{s}"]["dosya"]).read_text(encoding="utf-8"))
                s1 = sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], s, C)
                s2 = sablon.demo_sirasi(list(reversed(dj["havuz_idx"])), list(reversed(dj["etiketler"])), s, C)
                kontrol(f"demo sırası girdi sırasından bağımsız + deterministik {kol}_{v}_s{s}", s1 == s2)
                diz.add(tuple(e for _, e in s1))
            kontrol(f"etiket dizisi 4 kolda aynı {v} s{s}", len(diz) == 1)
        dj = json.loads((H / "demolar" / man[f"baseline_{v}_s0"]["dosya"]).read_text(encoding="utf-8"))
        d0 = [e for _, e in sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], 0, C)]
        d1 = [e for _, e in sablon.demo_sirasi(dj["havuz_idx"], dj["etiketler"], 1, C)]
        kontrol(f"sıra seed'e bağlı {v}", d0 != d1)
    # şablon birebir
    dem = [("i feel great", "joy"), ("so sad", "sadness")]
    ist = sablon.istem(tok, "emotion", E, dem, "what a day")
    beklenen_user = ("Each text is an English Twitter message; the label is the emotion it expresses.\nLabels: sadness, joy, love, anger, fear, surprise"
                     "\n\nExamples:\n\nText: i feel great\nLabel: joy\n\nText: so sad\nLabel: sadness\n\n"
                     "Now classify this text. Answer with the label only.\n\nText: what a day\nLabel:")
    kontrol("şablon: system birebir", "<|im_start|>system\nYou are a precise text classifier. Answer with exactly one label from the list and nothing else.<|im_end|>" in ist)
    kontrol("şablon: user birebir", f"<|im_start|>user\n{beklenen_user}<|im_end|>" in ist)
    kontrol("şablon: generation prompt sonda", ist.endswith("<|im_start|>assistant\n"))
    ist0 = sablon.istem(tok, "emotion", E, [], "what a day")
    kontrol("şablon: sıfır-atışta Examples bloğu yok", "Examples:" not in ist0 and "Labels: sadness, joy, love, anger, fear, surprise\n\nNow classify" in ist0)
    o, son = sablon.onek(tok, "emotion", E, dem)
    kontrol("önek + sorgu + son = tam istem", o + "what a day" + son == ist)
    print("\n--- örnek istem (emotion, 2 demo) ---\n" + ist + "\n---")


# ───────────────────────── sahte sunucu ─────────────────────────
class Sahte:
    tok = None
    gercek = {}  # metin → etiket adı (val)
    sayac = {"istek": 0, "sorgu": 0}


def _yanit(prompt, max_tokens):
    ad = prompt.split("\nLabels: ", 1)[1].split("\n", 1)[0].split(", ")
    sorgu = prompt.rsplit("\nText: ", 1)[1].split("\nLabel:", 1)[0]
    h = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16) / 16**8
    p = 0.75 if "Examples:" in prompt else 0.60
    g = Sahte.gercek.get(sorgu)
    if h < 0.02:
        metin = "I am not sure"
    elif g is not None and h < p:
        metin = g
    else:
        metin = ad[int(h * 1e6) % len(ad)]
    if max_tokens == 1:
        metin = ""
    ilk = {}
    for i, e in enumerate(ad):
        t0 = Sahte.tok.decode([Sahte.tok(e, add_special_tokens=False)["input_ids"][0]])
        ilk[t0] = -0.05 if e == metin else -3.0 - 0.1 * i
    toks = Sahte.tok(metin, add_special_tokens=False)["input_ids"] if metin else []
    return {"text": metin, "finish_reason": "stop",
            "logprobs": {"tokens": [Sahte.tok.decode([t]) for t in toks], "top_logprobs": [ilk] + [{}] * max(0, len(toks) - 1)}}


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _j(self, o, ct="application/json"):
        b = (json.dumps(o) if ct == "application/json" else o).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/v1/models":
            self._j({"data": [{"id": "qwen"}]})
        elif self.path == "/version":
            self._j({"version": "sahte-0"})
        elif self.path == "/metrics":
            n = Sahte.sayac["sorgu"]
            self._j(f"vllm:prefix_cache_queries_total{{model=\"q\"}} {n * 100}\nvllm:prefix_cache_hits_total{{model=\"q\"}} {n * 95}\n", "text/plain")
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        g = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        pr = g["prompt"] if isinstance(g["prompt"], list) else [g["prompt"]]
        Sahte.sayac["istek"] += 1
        Sahte.sayac["sorgu"] += len(pr)
        self._j({"choices": [{"index": i, **_yanit(p, g.get("max_tokens", 12))} for i, p in enumerate(pr)]})


def uctan_uca(tok, ws):
    import pandas as pd
    ws = Path(ws).resolve()
    DW = H.parents[1]
    assert (ws / "paket_manifest.json").exists(), ws
    assert DW / "kaggle" / "paket_h24" not in [ws.parent, ws.parent.parent] and not str(ws).startswith(str(DW)), \
        "yerel sınama yalnız scratch kopyasında (gerçek paket/DW değil)"
    # sahte test metinleri (gerçek test dosyası ezilir, OKUNMAZ)
    for v, n in (("emotion", 2000), ("ttc4900", 908), ("dbpedia14", 5000)):
        val = pd.read_parquet(ws / "data" / v / "val.parquet")
        t = [val["text"].iloc[i % len(val)] + f" [sahte {i}]" for i in range(n)]
        pd.DataFrame({"text": t, "label": [-1] * n}).to_parquet(ws / "data" / v / "test.parquet", index=False)
    kes = sablon.Kesici(tok)
    for v in ("emotion", "dbpedia14"):
        spl = json.loads((ws / "data" / v / "splits.json").read_text(encoding="utf-8"))
        ad = sablon.etiket_adlari(spl)
        val = pd.read_parquet(ws / "data" / v / "val.parquet")
        Sahte.gercek.update({kes(tx): ad[int(y)] for tx, y in zip(val["text"], val["label"])})
    Sahte.tok = tok
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Isleyici)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # mini iş listesi: paketteki gerçek b3a/b3duman işlerinden türetilir (komutlar aynı; yalnız val-ilk ve seçim)
    tam = [json.loads(l) for l in (ws / "isler" / "b3a_g0.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tam += [json.loads(l) for l in (ws / "isler" / "b3a_g1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    duman = [json.loads(l) for l in (ws / "isler" / "b3duman_g0.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sec = []
    for j in tam:
        v_ = j["varyant"]
        if v_.startswith(("icl_sifir_emotion", "icl_baseline_emotion", "icl_kapi_emotion")) or (v_ == "icl_kmeans_emotion" and j["seed"] in ("0", "1")) \
                or v_ == "icl_sifir_dbpedia14":
            sec.append(j)
    sec.append({**next(j for j in tam if j["varyant"] == "icl_kmeans_emotion_teyit"), "seed": "0",
                "komut": [c.replace("--seed", "--seed") for c in next(j for j in tam if j["varyant"] == "icl_kmeans_emotion_teyit")["komut"]]})
    sec[-1]["komut"][sec[-1]["komut"].index("--seed") + 1] = "0"
    tk = next(j for j in tam if j["varyant"] == "icl_teyitk_kmeans_emotion")
    tk = {**tk, "seed": "0", "komut": [c.replace("_s3", "_s0") for c in tk["komut"]]}
    sec.append(tk)
    sec.append(duman[0])
    bozuk = {**sec[1], "kuyruk": "sinama-yeniden", "varyant": "icl_baseline_emotion_bozuk", "seed": "99", "asama": 2,
             "komut": [c if c != "0" else "99" for c in sec[1]["komut"]], "yeniden": 1}
    bozuk["komut"][bozuk["komut"].index("--seed") + 1] = "99"
    sec.append(bozuk)
    sec.append({**bozuk, "varyant": "icl_baseline_emotion_engelli", "yeniden": 0})
    for j in sec:
        if "icl_kos.py" in " ".join(j["komut"]) and "--val-ilk" not in j["komut"]:
            j["komut"] = j["komut"] + ["--val-ilk", "40"]
        j["zaman_siniri_dk"] = 10.0
    (ws / "isler" / "sinama.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in sec), encoding="utf-8")
    cikti = ws.parent / "cikti_sinama"
    if cikti.exists():
        shutil.rmtree(cikti)
    cikti.mkdir()
    env = {**os.environ, "H24_SUNUCU": f"http://127.0.0.1:{port}", "H24_GPU": "0", "KAGGLE_KOS_GPU": "", "H24_MOTOR": "vllm-sunucu",
           "H24_PARTI": "64", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    print(f"\n[uçtan uca] sahte sunucu :{port}; {len(sec)} iş → kaggle_kos.py", flush=True)
    r = subprocess.run([sys.executable, str(ws / "kaggle_kos.py"), "--ws", str(ws), "--is", "isler/sinama.jsonl", "--cikti", str(cikti),
                        "--durum", "kaggle_durum_sinama.json"], env=env, cwd=str(ws), timeout=3000)
    srv.shutdown()
    kontrol("kaggle_kos rc=0", r.returncode == 0)
    durum = json.loads((cikti / "kaggle_durum_sinama.json").read_text(encoding="utf-8"))
    oz = dict((a, b) for a, b in durum["ozet"])
    runs = cikti / "runs"
    gerekli = ["val_accuracy", "val_macro_f1", "gecersiz_oran", "egitim_sure_sn", "cikarim_sure_sn", "toplam_sure_sn", "onbelleksiz_tok_s",
               "param_sayisi", "cihaz", "alt_grup", "sablon_sha256", "etiket_dizisi_sha256", "demo_havuz_idx_sha256", "onek_token",
               "prefix_cache_isabet", "tek_degisken_yerel_ok"]
    for d in sorted(runs.glob("icl_*")) + sorted(runs.glob("duman_icl_*")):
        dn = json.loads((d / ".done").read_text(encoding="utf-8"))
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
        if d.name.startswith(("icl_kapi", "icl_teyitk", "icl_baseline_emotion_bozuk", "icl_baseline_emotion_engelli")):
            continue
        eksik = [k for k in gerekli if k not in m]
        testk = [k for k in m if k.lower().startswith("test")]
        kontrol(f"{d.name}: rc=0, şema tam, test_ anahtarı yok", dn["rc"] == 0 and not eksik and not testk, f"rc={dn['rc']} eksik={eksik} test={testk}")
        if m.get("kol") != "sifir":
            kontrol(f"{d.name}: (0c) yerel ön-hesapla eşleşme", m.get("tek_degisken_yerel_ok") is True)
        ptk = d / "preds_test_kilitli.csv"
        if ptk.exists():
            with open(ptk, encoding="utf-8") as fh:
                bas = next(csv.reader(fh))
            tj = json.loads((d / "test_kilitli.json").read_text(encoding="utf-8"))
            kontrol(f"{d.name}: kilitli dosyada etiket sütunu / metrik yok", "label" not in bas and not any(k in tj for k in ("accuracy", "dogruluk", "f1")),
                    f"n={tj['n']}")
    m0 = json.loads((runs / "icl_sifir_dbpedia14_s0" / "metrics.json").read_text(encoding="utf-8"))
    tj = json.loads((runs / "icl_sifir_dbpedia14_s0" / "test_kilitli.json").read_text(encoding="utf-8"))
    bek = json.loads((ws / "varyantlar" / "h24" / "beklenen_onek.json").read_text(encoding="utf-8"))
    kontrol("dbpedia14 kilitli test = 2000'lik etiketsiz alt örneklem (idx sha = yerel ön-hesap)",
            tj["n"] == 2000 and tj["idx_sha256"] == bek["veri"]["dbpedia14"]["test_idx_sha256"], f"n={tj['n']}")
    kontrol("dbpedia14 128-token kesme etkin (kesilen > 0)", m0["kesilen_metin"] > 0, f"kesilen={m0['kesilen_metin']}")
    kp = json.loads((runs / "icl_kapi_emotion_s0" / "metrics.json").read_text(encoding="utf-8"))
    kontrol("kapı (0a)/(0b)/(0d) koştu ve n=10", kp["n_baseline"] == 10 and "kapi_gecti" in kp, f"geçti={kp['kapi_gecti']} base={kp['baseline_val_ort']} sıfır={kp['sifir_val']}")
    ty = json.loads((runs / "icl_teyitk_kmeans_emotion_s0" / "metrics.json").read_text(encoding="utf-8"))
    kontrol("teyit (0e): val uyuşma 1.0 + kilitli hash eşit (deterministik sahte sunucu)", ty.get("val_tahmin_uyusma") == 1.0 and ty.get("kilitli_dosya_hash_esit") is True)
    kontrol("beklenti kapısı a1→a2 ve a2→a3 koştu", (cikti / "sonuclar" / "beklenti-v3-icl-emotion-asama1.md").exists()
            and (cikti / "sonuclar" / "beklenti-v3-icl-emotion-asama2.md").exists())
    kontrol("yeniden deneme: bozuk iş 2 kez denendi, sonra kuyruk ENGELLİ",
            sum(1 for a, _ in durum["ozet"] if a == "icl_baseline_emotion_bozuk_s99") == 2 and str(oz.get("icl_baseline_emotion_engelli_s99", "")).startswith("ENGELLİ"),
            json.dumps({k: v for k, v in durum["ozet"] if "bozuk" in k or "engelli" in k}, ensure_ascii=False))
    dm = json.loads((runs / "duman_icl_sifir_emotion_s0" / "metrics.json").read_text(encoding="utf-8"))
    kontrol("duman: tekrar uyuşması anahtarı (mini determinizm)", dm.get("tekrar_tahmin_uyusma") == 1.0)
    # bütçe projeksiyonu betiği (duman şemasıyla)
    for v in ("ttc4900", "dbpedia14"):
        kopya_d = runs / f"duman_icl_baseline_{v}_s0"
        kopya_d.mkdir(exist_ok=True)
        (kopya_d / "metrics.json").write_text(json.dumps(dm), encoding="utf-8")
    shutil.copytree(runs / "duman_icl_sifir_emotion_s0", runs / "duman_icl_baseline_emotion_s0", dirs_exist_ok=True)
    rb = subprocess.run([sys.executable, str(H / "butce.py"), "--runs", str(runs), "--out", str(cikti / "butce.json")], capture_output=True, text=True)
    kontrol("butce.py çalışır (sahte süre)", rb.returncode == 0, rb.stdout.strip()[-200:])
    print("[uçtan uca] sahte sunucu istek/sorgu:", Sahte.sayac)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paket", default=None, help="SINAMA kopyası ws (h24_paket_hazirla.py --hedef <scratch> çıktısı)")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sablon.MODEL_REPO, revision=sablon.MODEL_REV)
    birim(tok, None)
    if a.paket:
        uctan_uca(tok, a.paket)
    n_h = sum(1 for _, ok in SONUC if not ok)
    print(f"\n[yerel_sinama] {len(SONUC) - n_h}/{len(SONUC)} geçti" + (f" · HATA: {[x for x, ok in SONUC if not ok]}" if n_h else ""))
    return 1 if n_h else 0


if __name__ == "__main__":
    sys.exit(main())
