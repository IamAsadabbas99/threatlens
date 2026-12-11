# Dataset

ThreatLens is trained on the public **CICIDS2017** intrusion-detection benchmark:
2,830,743 labelled network flows captured over five days (Monday–Friday) in
2017, with 78 numeric flow features and a label column.

## Provenance

- Original release: Canadian Institute for Cybersecurity, University of New
  Brunswick. <https://www.unb.ca/cic/datasets/ids-2017.html>
- Archive used: `MachineLearningCSV.zip` from the public Hugging Face mirror
  <https://huggingface.co/datasets/bencorn/CICIDS2017> (unofficial convenience
  mirror; no credentials required).
- SHA-256: `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928`
- Size: 235,102,953 bytes (≈0.82 GiB extracted).

## Getting the data

```bash
python scripts/download_data.py
```

The script downloads, verifies the checksum, and extracts the eight CSVs to
`data/raw/MachineLearningCVE/`. It refuses to extract unsafe archive paths and
reports a clear error on checksum mismatch. Use `--skip-download` to work from
an existing archive, or `--force` to re-download.

## Redistribution

The CICIDS2017 files are **not committed** to this repository and are ignored by
Git. The dataset has no explicit redistribution licence in its original
release; users should download it from the source and cite the authors.

The committed demo flows under `reports/demo_flows.parquet` are **synthetic
flows generated from aggregate per-family statistics**, clearly labelled in the
dashboard. They are not raw CICIDS2017 rows. All headline evaluation metrics are
computed on the real, held-out test split.

## Citation

> Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. "Toward
> Generating a New Intrusion Detection Dataset and Intrusion Traffic
> Characterization." *Proceedings of the 4th International Conference on
> Information Systems Security and Privacy (ICISSP)*, 2018.

## Known data-quality issues

- Labels contain mojibake in the Web Attack family (for example `Web Attack � XSS`);
  ThreatLens canonicalises them.
- Some flows contain `+inf`/`-inf` in rate features; the cleaner replaces them
  with `NaN` and the preprocessor imputes training medians.
- `Heartbleed` (11 rows) and `Infiltration` (36 rows) are too rare for reliable
  per-class evaluation and are grouped under `Other`.
- Exact duplicate rows exist; they are removed before splitting.
