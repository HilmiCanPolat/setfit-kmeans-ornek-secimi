# tur3e ön-denetim: temizrast10_agnews s10-19 seçimini GPU/gömme modeli olmadan yeniden kurar.
# Ebeveyn marjı/işaretleri temiz10_agnews aynı seed secim.json tani'sinden alınır (anlık gömme yerine).
import os, sys, json, glob
os.environ["CUDA_VISIBLE_DEVICES"] = ""
WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, WS + r"\varyantlar\temiz10")
import numpy as np, pandas as pd
import secim as S, gomme
gomme._kodla = lambda metinler: (_ for _ in ()).throw(RuntimeError("model yüklenmemeli"))
_orj_gom = gomme.gom
def gom_yok(veri, havuz, idx):
    z = gomme.yukle(veri); out = np.zeros((len(idx), z["emb"].shape[1]), np.float32); n = 0
    for j, i in enumerate(idx):
        k = z["konum"].get(int(i))
        if k is None: n += 1
        else: out[j] = z["emb"][k]
    return out, n
gomme.gom = gom_yok
_orj_h = S._hazirla
TANI = {}
def hazirla(havuz, n, seed):
    H = _orj_h(havuz, n, seed); t = TANI[seed]
    assert [int(i) for i in H["sel"]] == t["ebeveyn_havuz_idx"], "ebeveyn != temiz10 ebeveyni"
    assert all(abs(H["tau"][int(c)] - v) < 1e-5 for c, v in t["tau"].items()), "tau farklı"
    H["m_sel"] = np.array(t["ebeveyn_marj"]); H["isaretli"] = [i in set(t["isaretli_konumlar"]) for i in range(len(H["sel"]))]
    return H
S._hazirla = hazirla
havuz = pd.read_parquet(WS + r"\data\agnews\pool.parquet")
val = pd.read_parquet(WS + r"\data\agnews\val.parquet"); test = pd.read_parquet(WS + r"\data\agnews\test.parquet")
nz = lambda s: " ".join(str(s).lower().split())
VAL = set(map(nz, val.text)); TEST = set(map(nz, test.text))
def run(pat): 
    from pathlib import Path; return sorted(str(x) for x in Path(WS, "runs").glob(pat))
def kur(seed):
    t10 = [r for r in run(f"*_temiz10_agnews_s{seed}") if "onucus" not in r][-1]
    TANI[seed] = json.load(open(t10 + r"\secim.json", encoding="utf-8"))["tani"]
    sel = S.sec_temizrast10(havuz, 8, seed); return sel, S.sec_temizrast10.TANI, TANI[seed], os.path.basename(t10)
# doğrulama: tur2 s0-1 gerçek temizrast10 koşumlarıyla birebir mi
for s in (0, 1, 2):
    sel, t, _, _ = kur(s)
    gercek = [r for r in run(f"*_temizrast10_agnews_s{s}") if "onucus" not in r and "duman" not in r][-1]
    g = json.load(open(gercek + r"\secim.json", encoding="utf-8"))
    print("yontem-dogrulama s%d" % s, "BIREBIR" if g["havuz_idx"] == sel and g["tani"]["degisen_konumlar"] == t["degisen_konumlar"] else "FARKLI", os.path.basename(gercek))
ok = True; satir = []; kumeler = []
for s in range(10, 20):
    sel, t, t10, ad = kur(s)
    y = havuz.label.values[sel]; sb = np.bincount(y, minlength=4).tolist()
    nv = sum(nz(x) in VAL for x in havuz.text.values[sel]); nt = sum(nz(x) in TEST for x in havuz.text.values[sel])
    c1 = sb == [8]*4 and len(set(sel)) == 32
    c2 = nv == 0 and nt == 0
    c3 = t["n_degisen"] == t10["n_degisen"] == t["n_isaretli"]
    c4 = set(t["degisen_konumlar"]).isdisjoint(t["isaretli_konumlar"])
    # sınıf başına değişen sayısı = sınıf başına işaretli sayısı
    yE = havuz.label.values[t["ebeveyn_havuz_idx"]]
    c5 = all(sum(1 for p in t["degisen_konumlar"] if yE[p] == c) == sum(1 for p in t["isaretli_konumlar"] if yE[p] == c) for c in range(4))
    ok &= c1 and c2 and c3 and c4 and c5
    kumeler.append(set(sel))
    print(f"s{s} {ad} sb={sb} ∩val={nv} ∩test={nt} isaretli={t['n_isaretli']} degisen={t['n_degisen']} (temiz10 {t10['n_degisen']}) degisen∩isaretli=∅:{c4} sinif-esit:{c5} -> {'GECTI' if c1 and c2 and c3 and c4 and c5 else 'KALDI'}")
    satir.append(dict(seed=s, havuz_idx=sel, degisen_konumlar=t["degisen_konumlar"], isaretli_konumlar=t["isaretli_konumlar"], n_degisen=t["n_degisen"]))
J = max(len(a & b) / len(a | b) for i, a in enumerate(kumeler) for b in kumeler[i+1:])
print("seed-arasi maks Jaccard", round(J, 3), "| s12 (isaretli 0) temiz10/K0 ile ayni:", satir[2]["havuz_idx"] == TANI[12]["ebeveyn_havuz_idx"])
print("TOPLAM", "GECTI" if ok and J < 1 else "KALDI")
json.dump({"aciklama": "tur3e koşum öncesi seçim denetimi (temizrast10_agnews s10-19); ebeveyn marjı temiz10 s10-19 secim.json'dan, gömme modeli yüklenmedi, GPU yok", "gecti": bool(ok and J < 1), "maks_jaccard": J, "seedler": satir},
          open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
