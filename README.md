# Experiment 01: Exploratory Data Analysis of Student Performance

Educational Data Mining and Learning Analytics — VIT Bhopal University

## Aim
Analyze student performance using descriptive statistics, visualizations, Pearson correlation and IQR-based outlier detection. Evaluate a supplementary logistic regression pass/fail classifier using accuracy, precision and recall.

## Files
- `Student_Performance_EDA.ipynb` — executed Jupyter notebook with saved code, tables and plots used in the practical report.
- `experiment.py` — standalone Python version; prints statistics and saves plots and the CSV alongside the script.
- `students.csv` — 150 synthetic student records generated with NumPy random seed 42.
- `output.txt` — saved console output of the Python experiment.
- `requirements.txt` — Python dependencies (core library versions used for execution).

## Run locally
Python 3.13.5 was used for the original execution.

```sh
python -m pip install -r requirements.txt
jupyter notebook Student_Performance_EDA.ipynb
```
In Jupyter, run all cells from top to bottom. Alternatively, run `python experiment.py` to regenerate the CSV and plot files.

## Results
| Metric | Value |
| --- | ---: |
| Records | 150 |
| Mean final score | 61.95 |
| Median final score | 62.00 |
| Standard deviation | 15.15 |
| IQR outliers | 4 |
| Test-set accuracy | 80.00% |
| Test-set precision | 78.95% |
| Test-set recall | 88.24% |

The classification uses a stratified 80/20 split, with a simulated pass threshold of 60/100 (positive class). The classifier is supplementary: accuracy, precision and recall are not metrics of EDA itself. The dataset is synthetic, not actual university student data. The results are illustrative and should not be generalized to real students.
