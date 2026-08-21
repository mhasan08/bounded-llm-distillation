# Results

- `raw/` contains the 24 discriminator result files (four teacher-candidate
  comparisons × two discriminator backbones × three seeds) and the complete
  query-efficiency metrics JSON.
- `summary/` contains compact CSV tables used in the repository README.

Recompute the discriminator aggregation with:

```bash
python scripts/summarize_discriminator_results.py \
  --results-dir results/raw \
  --output results/summary/discriminator_recomputed.csv
```

Accuracy and AUC in the paper are reported as the mean and population standard
deviation over seeds 42, 50, and 100. Distinguishing advantage is unscaled:
`abs(mean_accuracy - 0.5)`.
