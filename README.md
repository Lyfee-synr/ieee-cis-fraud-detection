# Detecting fraudulent card transactions (IEEE-CIS)

Coursework for CMP6202 Artificial Intelligence and Machine Learning, Birmingham City University, 2026-27.

The task is binary classification: predict whether an online card transaction is fraud (`isFraud = 1`) or legitimate. Only 3.5% of the transactions are fraud, so the main metric is PR-AUC, not accuracy.

## Result

The final model is a LightGBM trained on 540,540 transactions (Appendix E). A first version was trained on 100,000 transactions (Appendix D). Every choice was made with stratified 5-fold cross-validation on the development rows. Each version was then scored once on its own hold-out set of 50,000 transactions that had not been used before.

| Measure | First version (D.10) | Final model (E.7) |
|---|---|---|
| Development rows | 100,000 | 540,540 |
| Cross-validation PR-AUC | 0.737 ± 0.012 | 0.919 ± 0.007 |
| Hold-out PR-AUC (95% bootstrap interval) | 0.765 (0.746 to 0.784) | 0.943 (0.934 to 0.952) |
| Hold-out ROC-AUC | 0.936 | 0.987 |
| Recall / precision at the chosen threshold | 0.765 / 0.547 | 0.913 / 0.856 |
| PR-AUC on later transactions, trained on days 1 to 151 only | 0.569 | 0.697 |
| PR-AUC on unseen clients (cross-validation by client) | not measured | 0.560 |

The last two rows matter. The hold-out sets cover the same period as the training data and share clients with it: 1,345 of the 1,749 frauds in the second hold-out set come from clients who already have a known fraud in the development rows. Lower scores should be expected on future payments and on new clients.

## Files

| Path | Content |
|---|---|
| `notebook/CMP6202_IEEE_Fraud.ipynb` | full notebook with outputs |
| `notebook/CMP6202_IEEE_Fraud.py` | the same code as a script, for reading (it needs Colab and Google Drive to run) |
| `notebook/IEEE_Fraud_Kaggle_short.ipynb` | short version, also [on Kaggle with its outputs](https://www.kaggle.com/code/kimyeontanv/ieee-cis-fraud-detection-short-lightgbm-version): retrains the first version on 100,000 rows with 5-fold cross-validation, without an API key and without scoring a hold-out set |
| `results/` | tables and settings saved by Appendices D and E |
| `figures/` | charts from Appendices D and E |
| `scripts/make_figures.py` | redraws the chart that compares the ten algorithms |
| `requirements.txt` | Python packages |

Sections 0 to 2 of the notebook cover setup, the dataset and the exploratory analysis. **Appendix D holds the main comparison of methods, and Appendix E the final model with more data.** Appendices A and B are earlier experiments. Appendix C contains ideas that were not run.

## Data and licence

The data is not in this repository. It comes from the Kaggle competition [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection), provided by Vesta Corporation. **Licence:** the dataset has no open licence such as CC0 or CC BY. Its use is set by the competition rules. The [competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) allow academic use (7A) but do not allow passing the data on to people who have not accepted the rules (7B), so this page links to the exact source instead. For the same reason, the output of cell 1.2b, which prints five transactions, was removed from the notebook.

The notebook downloads the files and draws the same samples again with a fixed seed (`random_state = 42`):

1. cell 2.2b takes a stratified sample of 100,000 transactions (development set);
2. cell D.0 takes a stratified hold-out set of 50,000 transactions from the remaining rows;
3. cell E.1 takes a second hold-out set of 50,000 transactions from the rows that are still unused. All other rows form the larger development set.

## How to run

**To read the results only,** open the [notebook in Colab](https://colab.research.google.com/github/Lyfee-synr/ieee-cis-fraud-detection/blob/main/notebook/CMP6202_IEEE_Fraud.ipynb) or on GitHub. The outputs are saved in it, so nothing has to be run and no Kaggle account is needed.

**To rerun a short version without an API key,** open the [Kaggle notebook](https://www.kaggle.com/code/kimyeontanv/ieee-cis-fraud-detection-short-lightgbm-version). Sign in, accept the competition rules, click **Copy & Edit** and then **Run All**. It retrains the first version on the same 100,000 transactions in about 13 minutes on a CPU and gives the same cross-validation PR-AUC (0.737). It does not score a hold-out set.

**To run the full notebook again,** you need your own free Kaggle account. Colab Secrets belong to each user, so the notebook cannot use the author's token, and no token is stored here.

The notebook was written for Google Colab with Google Drive. The project used Colab Pro with the high-memory runtime.

1. Sign in to Kaggle, open the [competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules), join the competition (Late Submission) and accept the rules.
2. In Kaggle, open **Settings > API** and create a new token. Copy it. In Colab, open **Secrets** (the key icon on the left), add a secret with the name `KAGGLE_API_TOKEN`, paste the token as its value and switch on **Notebook access**. Never write the token in a cell. Cell 0.4 then downloads the data by itself.
3. In Google Drive, create a folder whose name matches `AI*ML*`, for example `AI&ML`. The notebook creates the subfolder `project_ieee` in it. Without this folder the notebook still runs, but it saves everything in a temporary folder that is lost when the runtime ends.
4. To reuse the saved results, copy the files from `results/` to `project_ieee/outputs/metrics/`. Without them, the long experiments run again.
5. Open the notebook in Colab with the link above and run sections 0 to 2 in order. This part is enough to check that the data and the samples are rebuilt correctly.
6. Run cells B.0 and B.1, then all of Appendix D in order. Cell D.0 frees the full table from memory, so run section 1 again if you want to go back to it.
7. Cell D.10 is locked with `RUN_FINAL = False`, because the hold-out set was meant to be used once. To reproduce the final score, set it to `True` and run the cell. Cell D.10b needs the predictions that D.10 saves.
8. Appendix E runs on its own in a new session, starting from cell E.0. It needs about 55 GB of RAM and a T4 GPU, and takes about 4 hours. Cell E.7 is locked in the same way with `RUN_FINAL_E = False`.
9. To redraw Tables E.1 to E.5 and Figures E.1 to E.4 without training, set `OUT` to the `results/` folder, import `numpy as np`, `pandas as pd` and `Path`, and run cells E.8 and E.9.

Appendices A, B (from B.2) and C are not needed for the final result.

**Running time.** With the saved tables, the longest steps are the seed comparison in D.8e (about 20 minutes) and the time check in D.9 (about 6 minutes). Without them, the parameter searches alone take several hours. Very small differences between runs are normal, because LightGBM uses several threads.

To redraw the algorithm chart without Colab:

```
pip install pandas numpy matplotlib
python scripts/make_figures.py results/table_D_2_algorithms.csv figures/algorithms_report.png
```

## Reference

IEEE Computational Intelligence Society and Vesta Corporation (2019) *IEEE-CIS Fraud Detection*. Kaggle. Available at: https://www.kaggle.com/competitions/ieee-fraud-detection
