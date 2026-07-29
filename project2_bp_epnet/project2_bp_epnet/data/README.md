# Data directory

Dataset CSV files are not bundled.

Run:

```bash
python download_data.py
```

This creates:

- `breast_cancer_uci15.csv`
- `pima_diabetes_openml37.csv`

The program then preserves row order and applies the fixed partitions specified
by Yao and Liu (1997), p. 703.
