#!/usr/bin/env bash
# Rebuild the ignored inputs from the repository root. Reuse verified downloads.
set -euo pipefail
mkdir -p data/raw/hupd data/raw/pedantic data/raw/patentscore data/processed

check_sha() {
  if command -v sha256sum >/dev/null; then
    echo "$1  $2" | sha256sum -c -
  else
    echo "$1  $2" | shasum -a 256 -c -
  fi
}

fetch() {
  local path=$1 hash=$2 url=$3
  if [[ -s "$path" ]] && check_sha "$hash" "$path"; then return; fi
  curl -fL --retry 3 -o "$path.tmp" "$url"
  check_sha "$hash" "$path.tmp"
  mv "$path.tmp" "$path"
}

# HUPD (Suzgun et al., NeurIPS 2023), January 2016 sample
fetch data/raw/hupd/sample-jan-2016.tar.gz \
  c8db7a2e730f04a95946847d39a74b4a9ea53b0f4fd357bb8789abd77684e37f \
  https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/sample-jan-2016.tar.gz
uv run --locked python -I -c "import tarfile,sys; tarfile.open(sys.argv[1]).extractall(sys.argv[2], filter='data')" \
  data/raw/hupd/sample-jan-2016.tar.gz data/raw/hupd/
compgen -G 'data/raw/hupd/sample/2016/*.json' >/dev/null || { echo "Missing HUPD applications" >&2; exit 1; }

# PEDANTIC (Knappich et al., 2025). Verify before running the restricted converter.
fetch data/raw/pedantic/dataset.pkl \
  62f48a5bda178ec59a7ad5647b6718db0a81a35435bff097469b6d7f4562cb98 \
  https://media.githubusercontent.com/media/boschresearch/pedantic-patentsemtech/HEAD/data/dataset.pkl
uv run --locked python -I scripts/convert_pedantic.py data/raw/pedantic/dataset.pkl data/processed/pedantic.jsonl.tmp
mv data/processed/pedantic.jsonl.tmp data/processed/pedantic.jsonl

# PatentScore (Yoo et al., EMNLP 2025), 400 expert-rated claims
fetch data/raw/patentscore/PatentScore.csv \
  4e67005d8cb70d2405ab17e9c0ac1a9587d723837207ff1a668e3cefd7f34233 \
  https://raw.githubusercontent.com/Yongmin-Yoo/PatentScore/HEAD/PatentScore.csv
echo "data ready"
