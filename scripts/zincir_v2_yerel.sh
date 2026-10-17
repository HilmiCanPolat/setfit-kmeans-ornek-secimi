#!/usr/bin/env bash
# v2 yerel kuyruk zinciri (2026-10-07, şef; kullanıcı yokken ilerleme güvencesi).
# Sıra: v2-rakip-yerel bitince → v2-g0-yerel → v2-k-yerel → v2-t1-yerel → v2-t2-yerel (teyit ayrı).
# Bir kuyruk sıfır dışı çıkışla biterse (KUYRUK-DURDU / beklenti ihlali / arıza) zincir DURUR; şef teşhis eder.
set -u
cd "$(dirname "$0")/.."
PY=./env/.venv/Scripts/python.exe
KQ=../../.claude/skills/konudan-makale/scripts/kuyruk.py
export HF_HOME="$HOME/hf17" HF_HUB_OFFLINE=1 NO_COLOR=1 PYTHONIOENCODING=utf-8

durum() { "$PY" "$KQ" --kok . liste 2>/dev/null | grep -E "^$1 " ; }

echo "[zincir] v2-rakip-yerel bekleniyor"
until durum v2-rakip-yerel | grep -qE "BİTTİ|ÖLDÜ|DURDU"; do sleep 120; done
if ! durum v2-rakip-yerel | grep -q "BİTTİ 92/92"; then
  echo "[zincir] DURDU: v2-rakip-yerel tamam değil → $(durum v2-rakip-yerel)"; exit 2
fi

for q in v2-g0-yerel v2-k-yerel v2-t1-yerel v2-t2-yerel; do  # teyit: beklentisi asıl koşumlardan sonra yazılır, şef ayrı başlatır
  if [ ! -f "kuyruk/$q.jsonl" ]; then echo "[zincir] DURDU: kuyruk/$q.jsonl yok"; exit 2; fi
  echo "[zincir] BAŞLIYOR $q $(date +%F_%H:%M)"
  "$PY" "$KQ" --kok . kos "$q" --kademeli --paralel 1
  rc=$?
  echo "[zincir] BİTTİ $q rc=$rc $(date +%F_%H:%M)"
  if [ $rc -ne 0 ]; then echo "[zincir] DURDU: $q rc=$rc"; exit $rc; fi
done
echo "[zincir] TAMAM"
