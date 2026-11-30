# Data

Raw data is not stored in this repo. Each partner downloads it locally.

## PTB-XL (version 1.0.3)

Source: https://physionet.org/content/ptb-xl/1.0.3/ (open access, no credentialing)

Download into this folder so the path is `data/ptb-xl-1.0.3/`:

```bash
cd data
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
mv physionet.org/files/ptb-xl/1.0.3 ptb-xl-1.0.3 && rm -rf physionet.org
```

Or download the ZIP from the PhysioNet page and unzip it here.

The folder should contain `ptbxl_database.csv`, `scp_statements.csv`,
`records100/` (used for training) and `records500/`.

Cite: Wagner et al. (2020), PTB-XL, a large publicly available
electrocardiography dataset. Scientific Data.
