#!/usr/bin/env bash
# Deploy A/B seguro e rollback do modelo GGUF ajustado no Samsung S20 FE 5G.
# Uso:
#   ./deploy_s20fe.sh /caminho/para/gemma4-e2b-ha-ptbr-imatrix-Q4_K_M.gguf
#   ./deploy_s20fe.sh --rollback

set -euo pipefail

SERIAL="${PHONE_ADB_SERIAL:-$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')}"
if [[ -z "$SERIAL" ]]; then
  echo "[deploy] ERRO: nenhum dispositivo ADB detectado. Defina PHONE_ADB_SERIAL." >&2
  exit 1
fi
TERMUX_HOME="/data/data/com.termux/files/home"
MODELS_DIR="${TERMUX_HOME}/models"
START_SCRIPT="${TERMUX_HOME}/start_llm.sh"
BACKUP_SCRIPT="${TERMUX_HOME}/start_llm.sh.bak"
HEALTH_URL="http://127.0.0.1:8088/health"

restart_and_wait() {
  echo "[deploy] Reiniciando sessão tmux 'llm' no S20 FE..."
  adb -s "$SERIAL" shell "run-as com.termux /data/data/com.termux/files/usr/bin/tmux kill-session -t llm 2>/dev/null || true"
  adb -s "$SERIAL" shell "run-as com.termux pkill -x llama-server 2>/dev/null || true"
  sleep 2
  adb -s "$SERIAL" shell "run-as com.termux env HOME=$TERMUX_HOME PREFIX=/data/data/com.termux/files/usr PATH=/data/data/com.termux/files/usr/bin:/system/bin LD_LIBRARY_PATH=/data/data/com.termux/files/usr/lib TMPDIR=/data/data/com.termux/files/usr/tmp ${TERMUX_HOME}/.termux/boot/start_llm.sh"

  echo "[deploy] Aguardando $HEALTH_URL responder..."
  for i in $(seq 1 45); do
    if curl -sf "$HEALTH_URL" | grep -q '"ok"'; then
      echo "[deploy] llama-server ONLINE em ${i}s!"
      return 0
    fi
    sleep 2
  done
  echo "[deploy] ERRO: timeout aguardando llama-server ficar pronto." >&2
  return 1
}

if [[ "${1:-}" == "--rollback" ]]; then
  echo "[rollback] Restaurando start_llm.sh original..."
  adb -s "$SERIAL" shell "run-as com.termux cp '$BACKUP_SCRIPT' '$START_SCRIPT'"
  restart_and_wait
  echo "[rollback] Concluído com sucesso!"
  exit 0
fi

LOCAL_GGUF="${1:-}"
if [[ -z "$LOCAL_GGUF" || ! -f "$LOCAL_GGUF" ]]; then
  echo "Uso: $0 <caminho_arquivo.gguf> | --rollback" >&2
  exit 1
fi

FILENAME="$(basename "$LOCAL_GGUF")"
TMP_SD="/sdcard/Download/${FILENAME}"
TARGET_PATH="${MODELS_DIR}/${FILENAME}"

echo "[deploy] Verificando espaço livre no S20 FE..."
adb -s "$SERIAL" shell "df -h /data"

echo "[deploy] Enviando ${FILENAME} via ADB..."
adb -s "$SERIAL" push "$LOCAL_GGUF" "$TMP_SD"

echo "[deploy] Movendo para ${TARGET_PATH} dentro do Termux..."
adb -s "$SERIAL" shell "cat '$TMP_SD' | run-as com.termux sh -c 'cat > \"$TARGET_PATH\"'"
adb -s "$SERIAL" shell "rm -f '$TMP_SD'"

echo "[deploy] Criando backup de start_llm.sh (se ainda não existir)..."
adb -s "$SERIAL" shell "run-as com.termux sh -c '[ -f \"$BACKUP_SCRIPT\" ] || cp \"$START_SCRIPT\" \"$BACKUP_SCRIPT\"'"

echo "[deploy] Atualizando parâmetro -m em start_llm.sh para ${TARGET_PATH}..."
adb -s "$SERIAL" shell "run-as com.termux sed -i 's|-m ${MODELS_DIR}/[^ ]*|-m ${TARGET_PATH}|g' '$START_SCRIPT'"

restart_and_wait
echo "[deploy] Pronto! Agora rode o benchmark pós-treino:"
echo "  python3 /home/leonardo/.gemini/antigravity-cli/scratch/gemma4-ha-ptbr/scripts/eval_benchmark.py --output /home/leonardo/.gemini/antigravity-cli/scratch/gemma4-ha-ptbr/results/finetuned_eval.json"
