"""ICL (0e) teyit çiftlerinin kilitli test tahminlerinin BETİMSEL kıyası (açılış-4 sonrası; kullanıcı onayı 2026-10-17, hakem tur-2 N8). Karar vermez."""
import sys, glob, json, pathlib
import pandas as pd
WS = pathlib.Path(sys.argv[1]); R = WS / "runs"
def bul(desen):
    L = sorted(glob.glob(str(R / desen)));  assert len(L) >= 1, desen;  return pathlib.Path(L[-1])
ciftler = [("icl_kmeans_emotion_s3", "*_icl_kmeans_emotion_teyitasil_s3", "*_icl_kmeans_emotion_teyit_s3"),
           ("icl_baseline_ttc4900_s7", "*_icl_baseline_ttc4900_teyitasil_s7", "*_icl_baseline_ttc4900_teyit_s7")]
out = []
for ad, a, t in ciftler:
    asil = bul(f"*_{ad}"); A = pd.read_csv(bul(a) / "preds_test_kilitli.csv"); T = pd.read_csv(bul(t) / "preds_test_kilitli.csv")
    O = pd.read_csv(asil / "preds_test_kilitli.csv")
    assert (A.idx.values == T.idx.values).all() and (A.idx.values == O.idx.values).all()
    v = ad.split('_')[2]; y = pd.read_parquet(WS / 'data' / v / 'test.parquet', columns=['label'])['label'].reset_index(drop=True)
    acc = lambda d: float((d.tahmin.values == y.iloc[d.idx.values].values).mean())
    r = {"cift": ad, "n": len(A),
         "ayni_oturum_tahmin_uyusma": float((A.tahmin == T.tahmin).mean()),
         "ayni_oturum_ham_uyusma": float((A.ham_cikti == T.ham_cikti).mean()),
         "ayni_oturum_ilk_token_uyusma": float((A.ilk_token_tahmin == T.ilk_token_tahmin).mean()),
         "ayni_oturum_etiket_lp_uyusma": float((A.etiket_lp == T.etiket_lp).mean()),
         "oturumlar_arasi_tahmin_uyusma (asil↔teyitasil)": float((O.tahmin == A.tahmin).mean()),
         "acc_asil": acc(O), "acc_teyitasil": acc(A), "acc_teyit": acc(T)}
    r["maks_acc_farki_puan"] = 100 * max(r["acc_asil"], r["acc_teyitasil"], r["acc_teyit"]) - 100 * min(r["acc_asil"], r["acc_teyitasil"], r["acc_teyit"])
    out.append(r)
p = WS / "sonuclar" / "h24-teyit-test-betimsel.json"; p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for r in out: print(json.dumps(r, ensure_ascii=False))

