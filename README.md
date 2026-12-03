# IF3070_G26_depagantengplusplus

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027, Kelompok 26.

- `src/notebook.ipynb`: klasifikasi (deteksi phishing)
- `src/regression.ipynb`: regresi (rating pemain sepak bola)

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

```bash
pip install -r requirements.txt
jupyter lab
```

Buka notebook, lalu jalankan **Restart Kernel and Run All Cells**. Hasil submission tersimpan di `output/`.

## Pembagian Tugas

| Nama | NIM | Tugas |
|---|---|---|
| Naufalziyadh Alif Bintang S | 18224077 | |
| Rafi Putra Nugraha | 18224079 | |
| Ahmad Rizal Fahmi | 18224085 | |
| Muhammad Afif Habiburrahman | 18224099 | |
| Radhitya Nanda Dhevara | 18224111 | |
