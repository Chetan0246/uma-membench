#!/bin/sh
# Regenerate every paper artefact purely from a dataset directory (M7).
#
#   scripts/reproduce_paper.sh <dataset_dir> <paper_out_dir>
#
# Writes into <paper_out_dir>:
#   paper_audit.json            dataset audit (verification, device, duration, roofline, CV)
#   paper_summary.json          headline metrics ready to cite in LaTeX
#   modeled_nmc_*.csv           the Modeled NMC tables (labelled as modelled)
#   paper_tables.md             the same tables as Markdown, with their provenance
#   fig1..fig4 .pdf + .png      the four IEEE CAL figures
#
# No hardware is touched: only metadata.json + raw.csv + contention.json are read.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

DATASET=${1:?usage: scripts/reproduce_paper.sh <dataset_dir> <paper_out_dir>}
OUT=${2:?usage: scripts/reproduce_paper.sh <dataset_dir> <paper_out_dir>}
DPI=${DPI:-300}

mkdir -p "$OUT"

echo "== auditing $DATASET"
python3 analysis/tests/audit_paper_dataset.py "$DATASET" --out "$OUT"

echo "== paper artefacts (tables, summary, figures)"
python3 analysis/paper.py --input "$DATASET" --output "$OUT" --dpi "$DPI"

echo
echo "paper artefacts in $OUT:"
ls "$OUT" | sed 's/^/  /'
echo
echo "verify by eye / by LaTeX: fig1..fig4.pdf are vector PDFs sized"
echo "  7.16 in (fig1, fig4) and 3.5 in (fig2, fig3); the .png files are previews."
