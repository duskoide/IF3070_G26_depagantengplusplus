# IF3070_G26_depagantengplusplus

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027, Kelompok 26.

| Notebook | Tugas | Hasil | Metrik Kaggle |
|---|---|---|---|
| `src/notebook.ipynb` | Klasifikasi (deteksi phishing) | `output/submission_classification.csv` | AUC |
| `src/regression.ipynb` | Regresi (rating pemain sepak bola) | `output/submission_regression.csv` | RMSE |

Model from scratch ada di `src/`: `knn.py`, `dtl.py`, `naive_bayes.py` dan `linear_regression.py`.

## Hasil Submission

| Notebook | Tugas | Model final | Metrik | Skor Kaggle |
|---|---|---|---|---|
| `src/notebook.ipynb` | Klasifikasi (deteksi phishing) | KNN from scratch, fitur dibobot akar kuadrat mutual information, jarak Manhattan, k=25, vote berbobot jarak | AUC | 0.988 |
| `src/regression.ipynb` | Regresi (rating pemain sepak bola) | Linear Regression from scratch dengan gradient descent, interaksi posisi, dan whitening PCA | RMSE | 0.418 |

File yang dikirim ke Kaggle ada di `output/submission_classification.csv` dan `output/submission_regression.csv`.

## Setup

Unduh data dari halaman kompetisi [klasifikasi](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027/data) dan [regresi](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027/data), simpan kedua zip di `data/`, lalu ekstrak:

```bash
python -m zipfile -e data/t2-if3070-c-2026-2027.zip data/classification
python -m zipfile -e data/t2-if3070-r-2026-2027.zip data/regression
```

## Menjalankan

Dengan pip (Python 3.14):

```bash
pip install -r requirements.txt
jupyter lab
```

Atau dengan Nix, versi paket sama dengan `requirements.txt`:

```bash
nix develop -c jupyter lab
```

Buka notebook, lalu jalankan **Restart Kernel and Run All Cells**. Hasil submission tersimpan di `output/` dan identik dengan file yang dikirim ke Kaggle. Seed sudah diatur di awal notebook.

Tanpa Jupyter Lab, notebook juga bisa dijalankan dari terminal:

```bash
cd src
jupyter nbconvert --to notebook --execute notebook.ipynb --inplace
jupyter nbconvert --to notebook --execute regression.ipynb --inplace
```

Perkiraan waktu: klasifikasi sekitar 20 menit dan regresi sekitar 15 menit.

## Pembagian Tugas

| Nama | NIM | Tugas |
|---|---|---|
| Naufalziyadh Alif Bintang S | 18224077 | DTL (CART) |
| Rafi Putra Nugraha | 18224079 | Data Cleaning, Tuning KNN dan Linear Regression |
| Ahmad Rizal Fahmi | 18224085 | Linear Regression |
| Muhammad Afif Habiburrahman | 18224099 | KNN |
| Raditya Nanda Dhevara | 18224111 | Naive Bayes |
