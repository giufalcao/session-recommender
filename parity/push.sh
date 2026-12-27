#!/usr/bin/env bash
# Envia o pacote como dataset privado e roda o notebook de paridade no Kaggle.
# Uso: KAGGLE_USER=<usuario> ./parity/push.sh <sample|full>
set -euo pipefail
stage="${1:-}"
case "$stage" in
  sample) slug=otto-paridade-amostra; title="OTTO paridade amostra" ;;
  full) slug=otto-paridade-completa; title="OTTO paridade completa" ;;
  *) echo "uso: $0 <sample|full>" >&2; exit 2 ;;
esac
owner="${KAGGLE_USER:?defina KAGGLE_USER com o seu usuário do Kaggle}"
dataset="$owner/session-recommender-paridade"
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
bundle="$tmp/bundle"
kernel="$tmp/kernel"
mkdir -p "$bundle/notebooks" "$bundle/parity" "$bundle/tests" "$bundle/configs" "$kernel"

(cd "$root" && uv build --quiet --wheel -o "$bundle")
rm -f "$bundle/.gitignore"  # uv writes one into its output folder
cp "$root"/configs/*.yaml "$bundle/configs/"
cp "$root"/tests/*.py "$bundle/tests/"
cp "$root"/notebooks/*.py "$bundle/notebooks/"
cp "$root"/parity/*.py "$bundle/parity/"
version="$(git -C "$root" rev-parse --short HEAD)"
echo "$version" > "$bundle/VERSION"
cat > "$bundle/dataset-metadata.json" <<JSON
{"title": "session-recommender-paridade", "id": "$dataset", "licenses": [{"name": "unknown"}]}
JSON

# Datasets and notebooks are private by default; nothing here passes --public.
if kaggle datasets status "$dataset" >/dev/null 2>&1; then
  kaggle datasets version -p "$bundle" -m "$version" --dir-mode zip
else
  kaggle datasets create -p "$bundle" --dir-mode zip
fi
for _ in $(seq 60); do
  sleep 10
  [[ "$(kaggle datasets status "$dataset" 2>&1)" == *ready* ]] && break
done

sed -e "s/^STAGE = .*/STAGE = \"$stage\"/" -e "s/^VERSION = .*/VERSION = \"$version\"/" "$root/parity/notebook.py" > "$tmp/notebook.py"
uvx --quiet jupytext --to ipynb -o "$kernel/notebook.ipynb" "$tmp/notebook.py"
cat > "$kernel/kernel-metadata.json" <<JSON
{
  "id": "$owner/$slug",
  "title": "$title",
  "code_file": "notebook.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": false,
  "enable_tpu": false,
  "enable_internet": false,
  "dataset_sources": ["$dataset"],
  "competition_sources": ["otto-recommender-system"],
  "kernel_sources": [],
  "model_sources": []
}
JSON
kaggle kernels push -p "$kernel" -t 21600  # a stuck run stops after 6 h
