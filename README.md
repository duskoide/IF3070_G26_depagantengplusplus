# IF3070_G26_depagantengplusplus

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027, Group 26.

The notebook `src/notebook.ipynb` prepares the data, trains the from-scratch models and the scikit-learn baselines, and writes the Kaggle submissions to `output/`.

## Repository layout

```
data/                # competition files, not committed
  classification/
  regression/
docs/                # report (PDF)
output/              # submissions and saved models
src/notebook.ipynb
requirements.txt
```

## Data

The competition data is not in the repository, because the Kaggle rules do not allow redistributing it. Download it from the two competition pages. Each page needs a Kaggle account that has joined the competition.

- Classification: https://www.kaggle.com/competitions/t2-if3070-c-2026-2027/data
- Regression: https://www.kaggle.com/competitions/t2-if3070-r-2026-2027/data

"Download All" gives `t2-if3070-c-2026-2027.zip` and `t2-if3070-r-2026-2027.zip`. Put both zips in `data/` and extract each one into a folder named after its task. From the repository root:

```bash
python -m zipfile -e data/t2-if3070-c-2026-2027.zip data/classification
python -m zipfile -e data/t2-if3070-r-2026-2027.zip data/regression
```

`python -m zipfile` works on Linux, macOS and Windows without any extra tool. `unzip` or a file manager gives the same result.

The result must look like this:

```
data/classification/train.csv
data/classification/test.csv
data/classification/sample_submission.csv
data/regression/train.csv
data/regression/test.csv
data/regression/sample_submission.csv
```

The files must sit directly inside `data/classification/` and `data/regression/`, not in a nested folder. Git ignores everything under `data/`, so nothing there gets committed by accident.

## Running locally

Python 3.14 with the pinned versions:

```bash
pip install -r requirements.txt
jupyter lab
```

With Nix, `nix develop -c jupyter lab` gives the same environment.

Open `src/notebook.ipynb` and use **Kernel → Restart Kernel and Run All Cells**. Jupyter can start from the repository root or from `src/`, the notebook finds `data/` and `output/` in both cases.

## Running on Google Colab

Upload `src/notebook.ipynb` to Colab. Then upload the two zips from the Kaggle pages with the Files panel on the left, into `/content`, and run this in a new cell:

```python
!python -m zipfile -e /content/t2-if3070-c-2026-2027.zip /content/data/classification
!python -m zipfile -e /content/t2-if3070-r-2026-2027.zip /content/data/regression
```

The notebook then reads `/content/data/<task>/` and writes to `/content/output/`. Colab clears `/content` when the runtime ends, so the upload has to be repeated on every new runtime, and files in `/content/output/` must be downloaded before closing.

## Selecting the task

`CFG.TASK` in the Settings cell selects the competition, either `'classification'` or `'regression'`.

## Task split

| Member | NIM | Tasks |
|---|---|---|
| Naufalziyadh Alif Bintang S | 18224077 | |
| Rafi Putra Nugraha | 18224079 | |
| Ahmad Rizal Fahmi | 18224085 | |
| Muhammad Afif Habiburrahman | 18224099 | |
| Radhitya Nanda Dhevara | 18224111 | |
