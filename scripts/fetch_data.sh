#!/usr/bin/env bash
# Download the public data used by the project (~0.7 GB) and convert PEDANTIC to JSONL.
# Run from the repository root:  bash scripts/fetch_data.sh
set -euo pipefail
mkdir -p data/raw/hupd data/raw/pedantic data/raw/patentscore data/processed

# HUPD (Suzgun et al., NeurIPS 2023): January-2016 sample, 26.8k applications
curl -L --fail -o data/raw/hupd/sample-jan-2016.tar.gz \
  https://huggingface.co/datasets/HUPD/hupd/resolve/main/data/sample-jan-2016.tar.gz
uv run python -I -c "import tarfile,sys; tarfile.open(sys.argv[1]).extractall(sys.argv[2], filter='data')" \
  data/raw/hupd/sample-jan-2016.tar.gz data/raw/hupd/

# PEDANTIC (Knappich et al., 2025): 14k claims with examiner 112(b) labels (Git LFS object)
curl -L --fail -o data/raw/pedantic/dataset.pkl \
  https://media.githubusercontent.com/media/boschresearch/pedantic-patentsemtech/HEAD/data/dataset.pkl
echo "62f48a5bda178ec59a7ad5647b6718db0a81a35435bff097469b6d7f4562cb98  data/raw/pedantic/dataset.pkl" | shasum -a 256 -c
uv run python -I scripts/convert_pedantic.py data/raw/pedantic/dataset.pkl data/processed/pedantic.jsonl

# PatentScore (Yoo et al., EMNLP 2025): 400 GPT-4 claims with three expert ratings
curl -L --fail -o data/raw/patentscore/PatentScore.csv \
  https://raw.githubusercontent.com/Yongmin-Yoo/PatentScore/HEAD/PatentScore.csv
echo "data ready"
