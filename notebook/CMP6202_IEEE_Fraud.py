# Code written with help from Claude (Anthropic). See report Section 1.3.
# %% [markdown]
# # **CMP6202: Detecting Fraudulent Card Transactions**
#
# **Module:** CMP6202 Artificial Intelligence and Machine Learning, Birmingham City University
# **Dataset:** IEEE-CIS Fraud Detection (Kaggle competition, real online card transactions from Vesta Corporation; 590,540 transactions, 432 features + the target)
# **Task:** supervised learning. I predict whether a transaction is fraud (`isFraud` = 1) or legitimate (`isFraud` = 0), so it is a binary classification problem.
# **Models:** Logistic Regression, Gaussian Naive Bayes, KNN, SVM, MLP, Decision Tree, Random Forest, HistGradientBoosting, XGBoost and LightGBM, compared on the same folds
# **Final model:** LightGBM trained on 540,540 rows (Appendix E), PR-AUC 0.943 on a second hold-out set and 0.697 on later transactions. The first version (D.8, 100,000 rows) scored 0.765 and 0.569 (D.10)
#
# ### <font color="#3E9B6E">Contents</font>
# 0. Setup
# 1. Introduction
# 2. Exploratory data analysis (2.1 Questions, 2.2 Splitting, 2.3 EDA, 2.4 Conclusions)
# 3. Experimental design
# 4. Predictive modelling
# 5. Evaluation and further improvements
# 6. Conclusion
#
# **Where each part is.** Sections 3 to 5 grew out of a series of experiments, so the code for them is in the appendices:
#
# | Report section | In this notebook |
# |---|---|
# | 3. Experimental design | D.0-D.1 (hold-out set, cross-validation), D.3-D.7 (imbalance, scaling, missing values, encoding, feature selection) |
# | 4. Predictive modelling | D.2 (ten algorithms on the same folds) |
# | 5. Evaluation and further improvements | D.8 (LightGBM tuning), D.8c-D.8e (XGBoost tuning, other versions, final choice), D.9 (decision threshold), D.10 (final hold-out test, run once) |
# | 5. More training data | Appendix E (learning curve, larger models, second hold-out test, later-period and unseen-client checks) |
# | Earlier experiments | Appendix A (split strategies), Appendix B (first model search), Appendix C (follow-up ideas) |
#
# The references are in the last cell.

# %% [markdown]
# ## <font color="#C2185B">0. Setup</font>
# Before looking at the data I load the libraries, connect Google Drive, set up the folders and download the competition files. Every section after this one uses these settings.

# %% [markdown]
# ### <font color="#3E9B6E">0.1 Import libraries</font>
# I import everything here, once, following the Week 2 lab (cells 2-3). The versions are printed underneath so anyone can check which setup gave these results.

# %%
# Code written with help from Claude (Anthropic). See report Section 1.3.
# 0.1 Libraries
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from IPython.display import display, Markdown

# print the versions, so the notebook can be rerun with the same setup
print('Python', sys.version.split()[0])
print('pandas', pd.__version__, '| numpy', np.__version__)
print('scikit-learn', sklearn.__version__, '| matplotlib', matplotlib.__version__)

# %% [markdown]
# ### <font color="#3E9B6E">0.2 Connect to Google Drive</font>
# Everything I save (the sample, the train/test files, tables and charts) is kept on Google Drive, the same way as in the Week 2 lab (cells 4-5). The first time it runs, Colab asks for permission.

# %%
# 0.2 Connect Google Drive
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# %% [markdown]
# ### <font color="#3E9B6E">0.3 Folders, random seed and colours</font>
# I set all the folder paths once, here. `RANDOM_STATE = 42` is used every time something random happens, so running the notebook again gives exactly the same numbers ([scikit-learn glossary: random_state](https://scikit-learn.org/stable/glossary.html#term-random_state)).
#
# `show()` is a small helper. It prints a table with its number and title, and saves it as a CSV so I can use it in the report. In every chart green means a legitimate transaction and pink means fraud.

# %%
# 0.3 Folders and settings
# my Drive folder is called 'AI&ML ' (there's a space at the end), so I find it with glob
matches = glob.glob('/content/drive/MyDrive/AI*ML*')
# without such a folder, everything is saved in a temporary folder of the runtime instead
PROJECT = Path(matches[0]) / 'project_ieee' if matches else Path('project_ieee').resolve()
DATA_DIR = PROJECT / 'data'
FIG_DIR = PROJECT / 'outputs' / 'figures'
MET_DIR = PROJECT / 'outputs' / 'metrics'
for folder in [DATA_DIR, FIG_DIR, MET_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42   # same number every run -> same sample, same split, same results
TARGET = 'isFraud'

# my colours: green = legitimate / main, pink = fraud / highlight
from matplotlib.colors import LinearSegmentedColormap
GREEN, PINK = '#3E9B6E', '#E8779B'
DARK_GREEN, DARK_PINK = '#1F5E40', '#C2185B'
LIGHT_GREEN, LIGHT_PINK = '#E8F5EE', '#FCE4EC'
GREEN_PINK = LinearSegmentedColormap.from_list('green_pink', [PINK, 'white', GREEN])  # -1 pink, 0 white, +1 green
plt.rcParams.update({
    'axes.prop_cycle': plt.cycler(color=[GREEN, PINK, DARK_GREEN, DARK_PINK]),
    'boxplot.boxprops.color': DARK_GREEN, 'boxplot.whiskerprops.color': DARK_GREEN,
    'boxplot.capprops.color': DARK_GREEN, 'boxplot.medianprops.color': PINK,
    'boxplot.flierprops.markeredgecolor': PINK, 'axes.titlecolor': DARK_GREEN,
})

# %%
# 0.3b Helper to show and save a table
def show(title, table, filename=None, precision=2):
    # print a table with its title, and save it as a csv if I give a file name
    display(Markdown('**' + title + '**'))
    styled = table.style.hide(axis='index').format(precision=precision).set_table_styles([
        {'selector': 'th', 'props': [('background-color', PINK), ('color', 'white'), ('text-align', 'center')]},
        {'selector': 'td', 'props': [('color', DARK_GREEN), ('border-bottom', '1px solid ' + LIGHT_PINK)]},
        {'selector': 'tbody tr:nth-child(odd)', 'props': [('background-color', 'white')]},
        {'selector': 'tbody tr:nth-child(even)', 'props': [('background-color', LIGHT_GREEN)]}])
    display(styled)
    if filename:
        table.to_csv(MET_DIR / filename, index=False)

print('Project folder:', PROJECT)

# %% [markdown]
# ### <font color="#3E9B6E">0.4 Download the data</font>
# The files can only be downloaded by a Kaggle account that has accepted the competition rules. Rule 7A allows the data for academic research and education, but rule 7B does not allow me to pass the files on to anyone who has not accepted the rules ([competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)). So I do not put the data in my submission. Instead this cell downloads it with `kagglehub` ([kagglehub on GitHub](https://github.com/Kaggle/kagglehub)), and the sampling code below rebuilds exactly the same sample. My Kaggle token is kept in Colab Secrets, so it never appears in the notebook.

# %%
# 0.4 Download the competition files
import os
import kagglehub
from google.colab import userdata

# my Kaggle token is saved in Colab Secrets (key icon on the left) as KAGGLE_API_TOKEN
try:
    os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')
except Exception:
    print('No KAGGLE_API_TOKEN secret found, kagglehub will look for other Kaggle credentials')
RAW_DIR = Path(kagglehub.competition_download('ieee-fraud-detection'))

for f in sorted(RAW_DIR.glob('*.csv')):
    print(f.name, round(f.stat().st_size / 1e6, 1), 'MB')

# %% [markdown]
# ## <font color="#C2185B">1. Introduction</font>
# This section describes where the data comes from and what I am trying to predict.

# %% [markdown]
# ### <font color="#3E9B6E">1.1 Dataset identification</font>
# The data comes from the Kaggle competition *IEEE-CIS Fraud Detection* (IEEE Computational Intelligence Society, 2019). The transactions are real online card payments from Vesta Corporation, an e-commerce payment company. They were collected by Vesta's fraud protection system, so unlike a Kaggle Playground dataset the rows are not generated by a computer.
#
# There are two files that are joined by `TransactionID`: a transaction table and an identity table. Not every transaction has identity information ([Kaggle data page](https://www.kaggle.com/competitions/ieee-fraud-detection/data)). Many column names are masked (for example `C1`, `V45`, `id_31`) because of privacy and Vesta's contracts with its security partners ([Data Description post by the competition host](https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203)).
#
# First I load both training files and join them.

# %%
# 1.1a Load both training files and join them on TransactionID
transactions = pd.read_csv(RAW_DIR / 'train_transaction.csv')
# float32 halves the memory (the full table does not fit in Colab's RAM otherwise);
# TransactionAmt stays float64 because I check its decimals in 2.3.1g
small = [c for c in transactions.select_dtypes('float64').columns if c != 'TransactionAmt']
transactions[small] = transactions[small].astype('float32')
identity = pd.read_csv(RAW_DIR / 'train_identity.csv')
small = list(identity.select_dtypes('float64').columns)
identity[small] = identity[small].astype('float32')
print('Transaction table:', transactions.shape[0], 'rows,', transactions.shape[1], 'columns')
print('Identity table:   ', identity.shape[0], 'rows,', identity.shape[1], 'columns')

# left join: keep every transaction, identity columns stay empty when there is no match
raw = transactions.merge(identity, on='TransactionID', how='left')
raw['has_identity'] = raw['TransactionID'].isin(identity['TransactionID'])
print('Joined:', raw.shape[0], 'rows,', raw.shape[1] - 1, 'columns')
print('Transactions with identity information:', round(raw['has_identity'].mean() * 100, 2), '%')
print('Memory used:', round(raw.memory_usage(deep=True).sum() / 1e9, 2), 'GB')
del transactions

# %% [markdown]
# The dataset has more than 400 columns, so instead of one row per column, Table 1.1 groups the columns the way the competition host describes them. For each group it shows the meaning, how many columns there are, how many are stored as text and the average share of missing values (on the full training file).

# %%
# 1.1b Table 1.1 Column groups
import re
groups = [
    ('TransactionID', r'^TransactionID$', 'row id, used to join the two files'),
    ('isFraud', r'^isFraud$', 'target: 1 = fraud, 0 = legitimate'),
    ('TransactionDT', r'^TransactionDT$', 'seconds from a hidden reference date (not a real timestamp)'),
    ('TransactionAmt', r'^TransactionAmt$', 'payment amount in USD'),
    ('ProductCD', r'^ProductCD$', 'product code (could also be a service)'),
    ('card1-card6', r'^card\d$', 'card type, category, issuing bank, country'),
    ('addr1-addr2', r'^addr\d$', 'billing region and billing country'),
    ('dist1-dist2', r'^dist\d$', 'distances, e.g. billing address to IP address'),
    ('P_ / R_emaildomain', r'^[PR]_emaildomain$', 'purchaser and recipient email domain'),
    ('C1-C14', r'^C\d+$', 'counts, e.g. addresses linked to the card (masked)'),
    ('D1-D15', r'^D\d+$', 'time gaps, e.g. days since previous transaction'),
    ('M1-M9', r'^M\d$', 'match flags, e.g. name on card matches address'),
    ('V1-V339', r'^V\d+$', 'features engineered by Vesta (ranking, counting)'),
    ('id_01-id_38', r'^id_\d+$', 'identity: network, browser, OS, device (masked)'),
    ('DeviceType, DeviceInfo', r'^Device', 'device type and device model'),
]
rows = []
for name, pattern, meaning in groups:
    cols = [c for c in raw.columns if re.match(pattern, c)]
    rows.append({'Group': name, 'Meaning': meaning, 'Columns': len(cols),
                 'Text columns': sum(1 for c in cols if not pd.api.types.is_numeric_dtype(raw[c])),
                 'Avg missing %': raw[cols].isnull().mean().mean() * 100})
table_1_1 = pd.DataFrame(rows)
show('Table 1.1 Column groups of the joined training file (590,540 rows)', table_1_1, 'table_1_1_column_groups.csv')
print('Columns counted:', table_1_1['Columns'].sum())

# %% [markdown]
# Source of the meanings: the Data Description post by the competition host (Lynn@Vesta). `has_identity` is a column I added in 1.1a and is not counted here.
#
# **Observation:** 339 of the 434 columns are V features built by Vesta, so most of the table is masked. Identity (85% empty), device (78%) and distance (77%) columns have the largest gaps.

# %% [markdown]
# ### <font color="#3E9B6E">1.2 Supervised learning task identification</font>
# The target is `isFraud`. Vesta labels a transaction as fraud when the card owner reported a chargeback, and also marks later transactions linked to the same account, email or billing address as fraud. A transaction with no report after 120 days is labelled legitimate (competition host, Data Description post). So some fraud that was never reported may be hidden among the legitimate rows. Because the target has two classes this is a binary classification task. Table 1.2 and Figure 1.1 show how the two classes are split in the full training file.

# %%
# 1.2 Class balance of isFraud in the full training file
counts = raw[TARGET].value_counts().sort_index()
table_1_2 = pd.DataFrame({'isFraud': ['0 (legitimate)', '1 (fraud)'], 'Transactions': counts.values,
                          'Share %': (counts / counts.sum() * 100).values})
show('Table 1.2 isFraud in the full training file', table_1_2, 'table_1_2_target.csv')

fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(['Legitimate (0)', 'Fraud (1)'], counts.values, color=[GREEN, PINK])
ax.bar_label(bars, labels=[f'{v:,}\n({p:.2f}%)' for v, p in zip(counts.values, table_1_2['Share %'])])
ax.set_ylim(0, counts.max() * 1.25)
ax.set_ylabel('Transactions')
ax.set_title('Figure 1.1 Legitimate and fraud transactions')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_1_1_target.png', dpi=150)
plt.show()

# %%
# 1.2b The first five transactions (columns with a clear meaning only)
display(raw[['TransactionID', 'TransactionDT', 'TransactionAmt', 'ProductCD', 'card1', 'card4', 'card6', TARGET]].head())

# %% [markdown]
# **Observation:** Only 20,663 of 590,540 transactions (3.50%) are fraud. A model that always says "legitimate" would be 96.5% accurate, so accuracy is not a useful main metric.

# %% [markdown]
# ## <font color="#C2185B">2. Exploratory data analysis</font>
# In this section I ask questions about the data, split it, explore the training set and decide what the findings mean for pre-processing and modelling.

# %% [markdown]
# ### <font color="#3E9B6E">2.1 Question(s) identification</font>
# These are the questions I answer in Section 2.3. Each one leads to a decision about pre-processing or modelling.
#
# | # | Question | Type | What the answer decides |
# |---|---|---|---|
# | Q1 | Is the data good enough to use (six data-quality dimensions)? How much is missing, and are there messy labels, duplicates or impossible values? | data quality | which columns to drop, how to impute, how to clean text (3.3) |
# | Q2 | How rare is fraud, and does the fraud rate change over time (week and hour of the day)? | target | metrics, class weights or resampling, time-based validation (3.2, 3.3) |
# | Q3 | Are fraud transactions different in amount? | univariate and multivariate | log transform of `TransactionAmt` (3.3) |
# | Q4 | Does the fraud rate change with product and card type (`ProductCD`, `card4`, `card6`), and how many different values do coded categories like `card1` and `addr1` have? | multivariate | which categorical features matter, one-hot or frequency encoding (3.3) |
# | Q5 | Do the email domain and the device say something about fraud? | multivariate | grouping rare and messy categories (3.3) |
# | Q6 | Is missing information itself a sign of fraud? | multivariate | missing-value indicators instead of plain imputation (3.3) |
# | Q7 | How much do the 339 `V` columns and the 14 `C` columns repeat each other? | multivariate | feature selection or dropping redundant columns (3.3, 5) |
# | Q8 | Which numerical columns carry the most information about fraud? | multivariate | which features to keep or try first (3.3, 5) |

# %% [markdown]
# ### <font color="#3E9B6E">2.2 Splitting the dataset</font>
# The full file has 590,540 transactions and more than 400 columns, which is far more than this module needs. Week 3 (2026), slide 3 asks for at least 3,000 rows and recommends 3,000 to 5,000. Here fraud is rare (Table 1.2), so 5,000 rows would give only about 175 fraud cases and around 35 in the test set, which is too few to evaluate a model. I take a stratified random sample of **100,000** transactions instead, which keeps the fraud share of the full file. That gives about 3,500 fraud cases, about 700 of them in the test set. A first version used 20,000 rows (about 140 fraud cases in the test set); the models in Appendix B reached their limit on that size (B.9), so I moved to 100,000 rows, about one sixth of the file, which Colab still trains in reasonable time.
#
# Fraud detection is used on future transactions, and Kaggle's own test file comes later in time than the training file (2.2a). So for this first split, which I also use for the EDA, I do not split at random. I sort the sample by `TransactionDT`, keep the first 80% as the training set and the last 20% as the hold-out test set. A random split would let the model learn from transactions that happen after the ones it is tested on, which is a kind of leakage (Week 2, slides 15-19 and 25; [scikit-learn: TimeSeriesSplit](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split)). I split **before** any exploration, and the EDA uses the training set only.
#
# **The final results use a different split.** My lecturer advised a stratified split, so Appendix A compares the two and Appendix D uses stratified random folds on the 100,000-row sample plus a new stratified hold-out set of 50,000 other transactions, scored once in D.10. Time-ordered checks (D.1b, D.2b, D.9, D.10) show how much lower the score is on later transactions.

# %%
# 2.2a Is Kaggle's test file later in time than the training file?
kaggle_test_dt = pd.read_csv(RAW_DIR / 'test_transaction.csv', usecols=['TransactionDT'])['TransactionDT']
print('Kaggle train: day', round(raw['TransactionDT'].min() / 86400, 1), 'to day', round(raw['TransactionDT'].max() / 86400, 1))
print('Kaggle test:  day', round(kaggle_test_dt.min() / 86400, 1), 'to day', round(kaggle_test_dt.max() / 86400, 1))
print('Kaggle test rows:', len(kaggle_test_dt), '(no isFraud column, so I cannot use it for evaluation)')

# %%
# 2.2b Stratified random sample of 100,000 transactions
# https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
SAMPLE_SIZE = 100000
sample, _ = train_test_split(raw, train_size=SAMPLE_SIZE, stratify=raw[TARGET], random_state=RANDOM_STATE)
sample = sample.sort_values('TransactionDT').reset_index(drop=True)   # oldest first
print('Sample:', len(sample), 'rows |', int(sample[TARGET].sum()), 'fraud |',
      round(sample[TARGET].mean() * 100, 2), '% fraud')

# %%
# 2.2c Time-based split: first 80% (oldest) = train, last 20% (newest) = test
cut = int(len(sample) * 0.8)
train = sample.iloc[:cut].copy()
test = sample.iloc[cut:].copy()

rows = []
for name, part in [('Full file', raw), ('Sample', sample), ('Train', train), ('Test', test)]:
    rows.append({'Set': name, 'Rows': len(part), 'Fraud': int(part[TARGET].sum()),
                 'Fraud %': part[TARGET].mean() * 100,
                 'First day': part['TransactionDT'].min() / 86400, 'Last day': part['TransactionDT'].max() / 86400})
show('Table 2.1 Sample and time-based split', pd.DataFrame(rows), 'table_2_1_split.csv')

# saved on my private Drive only (competition rule 7B), not shared
train.to_csv(DATA_DIR / 'train.csv', index=False)
test.to_csv(DATA_DIR / 'test.csv', index=False)
print('Train ends on day', round(train['TransactionDT'].max() / 86400, 1), '| test starts on day', round(test['TransactionDT'].min() / 86400, 1))

# %% [markdown]
# **Observation:** The sample keeps the 3.50% fraud rate of the full file. In this first, time-based split, the first 141 days are for training and the last 42 for testing. Appendix D later replaces the split with a stratified one and a new hold-out set.

# %% [markdown]
# ### <font color="#3E9B6E">2.3 EDA process and results</font>
# From here on I only look at the **training set** (80,000 transactions). `features` is the list of input columns: everything except the row id, the target and my `has_identity` helper column.

# %%
# 2.3 Input columns
features = [c for c in train.columns if c not in ['TransactionID', TARGET, 'has_identity']]
numeric = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]
text = [c for c in features if c not in numeric]
print(len(features), 'input columns:', len(numeric), 'numerical and', len(text), 'stored as text')

# %% [markdown]
# #### <font color="#3E9B6E">2.3.1 Q1 Data quality</font>
# Week 3 (2026), slide 7 lists six dimensions of data quality: **accuracy** (values are correct), **completeness** (values are not missing), **consistency** (the same thing is recorded the same way), **timeliness** (the data is up to date), **believability** (the data can be trusted) and **interpretability** (the data is easy to understand). I check them one by one.
#
# ##### a) Completeness

# %%
# 2.3.1a How many columns are missing how much?
missing = train[features].isnull().mean() * 100
bands = [('No missing values', missing == 0),
         ('Up to 50% missing', (missing > 0) & (missing <= 50)),
         ('50-90% missing', (missing > 50) & (missing <= 90)),
         ('Over 90% missing', missing > 90)]
rows = []
for name, mask in bands:
    rows.append({'Missing share': name, 'Columns': int(mask.sum()), 'Columns %': mask.mean() * 100})
show('Table 2.2 Columns by share of missing values (training set)', pd.DataFrame(rows), 'table_2_2_missing_bands.csv')
print('Missing cells in the whole training table:', round(train[features].isnull().mean().mean() * 100, 2), '%')
print('Rows with no missing value at all:', int(train[features].notnull().all(axis=1).sum()))

# %%
# 2.3.1a2 Table 2.2b The 15 emptiest columns, and the columns with no missing values
per_column = missing.sort_values(ascending=False).reset_index()
per_column.columns = ['Column', 'Missing %']
show('Table 2.2b The 15 columns with the most missing values (training set)', per_column.head(15), 'table_2_2b_missing_columns.csv')
per_column.to_csv(MET_DIR / 'missing_per_column.csv', index=False)   # full list of all columns for the appendix
print('Columns over 90% missing:', list(per_column.loc[per_column['Missing %'] > 90, 'Column']))
print('Columns with no missing values:', list(per_column.loc[per_column['Missing %'] == 0, 'Column']))

# %%
# 2.3.1b Figure 2.1 Average missing share per column group
rows = []
for name, pattern, meaning in groups:
    cols = [c for c in features if re.match(pattern, c)]
    if cols:
        rows.append({'Group': name, 'Missing %': train[cols].isnull().mean().mean() * 100})
group_missing = pd.DataFrame(rows).sort_values('Missing %')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(group_missing['Group'], group_missing['Missing %'],
        color=[PINK if v > 50 else GREEN for v in group_missing['Missing %']])
for i, v in enumerate(group_missing['Missing %']):
    ax.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=8)
ax.set_xlim(0, 110)
ax.set_xlabel('Average missing values in the group (%)')
ax.set_title('Figure 2.1 Missing values by column group (pink = over 50%)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_1_missing_groups.png', dpi=150)
plt.show()

# %% [markdown]
# ##### Hidden missing values, constant and ID-like columns
# `isnull()` only finds empty cells. Missing data can also hide behind text such as "unknown" or "NaN", or behind special numbers such as -999. I also look for columns with a single value (no information) and columns that are different in almost every row (they behave like an ID).

# %%
# 2.3.1b2 Hidden missing values, sentinel numbers, constant and ID-like columns
HIDDEN = {'', '?', '-', 'na', 'n/a', 'nan', 'null', 'none', 'unknown', 'missing', 'not available'}
for c in text:
    s = train[c].dropna().astype(str).str.strip().str.lower()
    hits = s[s.isin(HIDDEN)]
    if len(hits):
        print('Hidden missing in', c, hits.value_counts().to_dict())

# special numbers that are often used instead of an empty cell
rows = []
for c in numeric:
    for v in [-999, -99, -1, 999, 9999]:
        n = int((train[c] == v).sum())
        if n:
            rows.append({'Column': c, 'Value': v, 'Rows': n})
sentinels = pd.DataFrame(rows, columns=['Column', 'Value', 'Rows'])
print('Columns containing -999, -99, -1, 999 or 9999:', sentinels['Column'].nunique())
if len(sentinels):
    show('Table 2.2d Possible sentinel values, 10 largest counts (training set)',
         sentinels.sort_values('Rows', ascending=False).head(10), 'table_2_2d_sentinels.csv')

n_unique = train[features].nunique()
print('Constant columns (one value only):', list(n_unique[n_unique <= 1].index))
print('ID-like columns (unique in over 90% of rows):', list(n_unique[n_unique > 0.9 * len(train)].index))

# %% [markdown]
# ##### Why are values missing?
# Week 3 (2026), slide 42 separates three cases: **MCAR** (missing completely at random), **MAR** (missing because of another column I can see) and **MNAR** (missing because of the value itself). If the share of missing identity data changes a lot with `ProductCD`, the missingness depends on another known column, which points to MAR rather than MCAR. I also check whether whole groups of columns go missing together.

# %%
# 2.3.1b3 Table 2.2c Missing identity data by product, and missing patterns per group
by_product = train.groupby('ProductCD').agg(Transactions=('has_identity', 'size'),
                                          identity_missing=('has_identity', lambda s: (~s).mean() * 100))
by_product = by_product.reset_index().rename(columns={'identity_missing': 'Identity missing %'})
show('Table 2.2c Share of transactions without identity data, by ProductCD (training set)', by_product, 'table_2_2c_missing_by_product.csv')

for name, pattern in [('D1-D15', r'^D\d+$'), ('M1-M9', r'^M\d$'), ('id_01-id_38', r'^id_\d+$'), ('V1-V339', r'^V\d+$')]:
    cols = [c for c in features if re.match(pattern, c)]
    n_patterns = len(train[cols].isnull().T.drop_duplicates())
    print(f'{name}: {len(cols)} columns, {n_patterns} different missing patterns')

# %% [markdown]
# **Observation:** 45.25% of all cells are empty and no row is complete. 217 columns are 50-90% empty and 12 are over 90% empty. `id_15` also hides 1,693 "unknown" values, and `V305` has a single value. Identity data is missing for every product W payment but for at most 10.2% of the others, so the gaps depend on another column (MAR, not MCAR).
#
# ##### b) Consistency and interpretability of the text columns
# Missing values are not the only problem. Text columns can write the same thing in different ways, which a model would treat as different categories. Table 2.3 lists every text column with its number of different values.

# %%
# 2.3.1c Table 2.3 Text columns
rows = []
for c in text:
    rows.append({'Column': c, 'Different values': train[c].nunique(),
                 'Missing %': train[c].isnull().mean() * 100,
                 'Most common values': ', '.join(train[c].value_counts().index[:3].astype(str))})
table_2_3 = pd.DataFrame(rows).sort_values('Different values', ascending=False)
show('Table 2.3 Text columns in the training set', table_2_3, 'table_2_3_text_columns.csv')

# %%
# 2.3.1d The same thing written in different ways
for col, word in [('P_emaildomain', 'yahoo'), ('P_emaildomain', 'hotmail'),
                  ('id_30', 'windows'), ('id_31', 'chrome'), ('DeviceInfo', 'samsung')]:
    values = train[col].dropna()
    found = values[values.str.lower().str.contains(word)].value_counts()
    print(f'{col} containing {word!r}: {len(found)} different labels, e.g. {list(found.index[:5])}')

# %%
# 2.3.1d2 Labels that only differ in upper/lower case or spaces
rows = []
for c in text:
    raw_n = train[c].nunique()
    clean_n = train[c].dropna().astype(str).str.strip().str.lower().nunique()
    if raw_n != clean_n:
        rows.append({'Column': c, 'Different values': raw_n, 'After lower case and strip': clean_n})
if rows:
    show('Table 2.3b Text columns with case or space differences (training set)', pd.DataFrame(rows), 'table_2_3b_case.csv')
else:
    print('No text column changes when I lower-case and strip it')

# %% [markdown]
# **Observation:** The same thing is written in many ways: 39 Chrome labels, 103 Samsung labels and 7 Yahoo domains. Grouping email domains by provider is tested in D.6.
#
# ##### c) Consistency: duplicates

# %%
# 2.3.1e Duplicate transactions and contradictions
print('Repeated TransactionID:', int(train['TransactionID'].duplicated().sum()))
same_rows = train.drop(columns=['TransactionID', 'TransactionDT']).duplicated().sum()
print('Rows identical to another row (ignoring id and time):', int(same_rows))

# same inputs but a different label would be a contradiction
twins = train[train.duplicated(subset=features, keep=False)]
if len(twins):
    labels = twins.groupby(features, dropna=False)[TARGET].nunique()
    print('Groups with the same features but a different isFraud:', int((labels > 1).sum()))
else:
    print('No two rows share all input values, so there can be no contradictions')

# %% [markdown]
# ##### Leakage check
# A column that "knows the answer" (for example something recorded after the fraud was reported) would give a model a perfect score that does not work on new data. A quick test is the ROC-AUC of each numerical column on its own ([scikit-learn: roc_auc_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)). 0.5 means no signal, and a single column above 0.95 would be suspicious. Here AUC is only used as a screening number, not to evaluate a model.

# %%
# 2.3.1e2 Table 2.4b Single-column ROC-AUC (leakage screen)
from sklearn.metrics import roc_auc_score
rows = []
for c in numeric:
    ok = train[c].notna()
    if train.loc[ok, TARGET].nunique() == 2 and train.loc[ok, c].nunique() > 1:
        auc = roc_auc_score(train.loc[ok, TARGET], train.loc[ok, c])
        rows.append({'Column': c, 'Non-missing': int(ok.sum()), 'AUC': auc, 'Strength': max(auc, 1 - auc)})
auc_table = pd.DataFrame(rows).sort_values('Strength', ascending=False)
show('Table 2.4b The 10 numerical columns with the strongest single-column AUC (training set)', auc_table.head(10), 'table_2_4b_single_auc.csv')
print('Columns with strength above 0.95:', list(auc_table.loc[auc_table['Strength'] > 0.95, 'Column']))

# %% [markdown]
# **Observation:** No repeated ID and only 13 rows that match another row apart from ID and time. The strongest single column (`D5`, `V258`) has an AUC strength of 0.74, far below 0.95, so I see no sign of leakage.

# %% [markdown]
# ##### d) Accuracy and believability
# I look at the range of some numerical columns and count outliers with the 1.5 x IQR rule from the boxplot (Week 3 (2026), slides 21-22). I also count negative values, because columns like `dist1` (a distance) or `C1` (a count) should not be negative.

# %%
# 2.3.1f Table 2.4 Ranges, outliers and negative values
rows = []
for col in ['TransactionAmt', 'dist1', 'C1', 'C13', 'D1', 'D4', 'D15']:
    s = train[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    outliers = ((s < lower) | (s > upper)).sum()
    rows.append({'Column': col, 'Non-missing': len(s), 'Min': s.min(), 'Median': s.median(), 'Max': s.max(),
                 'Upper fence': upper, 'Outliers %': outliers / len(s) * 100,
                 'Negative values': int((s < 0).sum()), 'Skewness': s.skew()})
show('Table 2.4 Ranges, IQR outliers and negative values (training set)', pd.DataFrame(rows), 'table_2_4_ranges.csv')

# %%
# 2.3.1g Amounts with three decimals (possibly converted from another currency)
amt = train['TransactionAmt']
three_dec = amt.round(2) != amt.round(3)
print('Amounts with 3 decimals:', int(three_dec.sum()), f'({three_dec.mean() * 100:.1f}%)')
print('addr1 missing when amount has 3 decimals:', round(train.loc[three_dec, 'addr1'].isnull().mean() * 100, 1), '%')
print('addr1 missing otherwise:                 ', round(train.loc[~three_dec, 'addr1'].isnull().mean() * 100, 1), '%')

# %% [markdown]
# **Timeliness:** the data was released for the 2019 competition and covers about six months (day 1 to day 183, 2.2a). Fraud patterns change over time, so a model trained on it may need retraining on newer data. **Interpretability:** most column names are masked by Vesta, so I can only describe groups (Table 1.1), not single columns like `V45`.
#
# **Observation:** 11.2% of amounts are above the IQR fence, but they are plausible payments, so I keep them. `D4` and `D15` have two negative values each. 10.8% of amounts have three decimals, and 94.4% of those have no `addr1`, which may point to converted foreign currency.

# %% [markdown]
# **Table 2.4c Data quality summary (six dimensions, Week 3 (2026), slide 7)**
#
# | Dimension | What I checked | Result (training set) |
# |---|---|---|
# | Accuracy | IQR outliers, negative values, special numbers (2.3.1b2, 2.3.1f) | 11.20% of `TransactionAmt` values are IQR outliers, but large payments can be real. Only 2 negative values each in `D4` and `D15` (min -53). `-1` appears in masked `id` columns (637 rows at most, in `id_06`), so it may be a real value or a code. |
# | Completeness | empty cells and hidden missing values (2.3.1a, 2.3.1b2) | 45.25% of all cells are empty, 12 columns are over 90% empty, `id_15` has 1,693 "unknown" values, and `V305` has only one value. |
# | Consistency | label spelling, case, duplicates, contradictions (2.3.1c-e) | 39 Chrome labels and 103 Samsung labels for the same things; 1 `DeviceInfo` label differs only in case or spaces; 0 repeated IDs, 13 rows identical to another row apart from ID and time, 0 contradictions. |
# | Timeliness | time span (2.2a) | about six months of transactions, released for the 2019 competition. |
# | Believability | source, label rules, leakage screen (1.2, 2.3.1e2, 2.3.1g) | real Vesta data; no single column has a strength above 0.95 (highest 0.74), so no obvious leakage; 10.8% of amounts have three decimals; some fraud may never have been reported. |
# | Interpretability | column names (1.1) | most columns are masked (C, D, M, V, id), so I can explain groups but not single columns. |

# %% [markdown]
# #### <font color="#3E9B6E">2.3.2 Q2 How rare is fraud, and does it change over time?</font>
# Table 2.1 already gives the fraud share in each set. Figure 2.2 shows the number of transactions and the fraud rate for every week of the training set.

# %%
# 2.3.2a What does guessing give?
fraud_share = train[TARGET].mean()
print('Accuracy if I always predict legitimate:', round((1 - fraud_share) * 100, 2), '%')
print('Recall of that rule: 0 % (it never finds a fraud)')
print('PR-AUC of a random guess = share of fraud:', round(fraud_share, 4))

# %%
# 2.3.2 Figure 2.2 Weekly transactions and fraud rate (training set)
week = (train['TransactionDT'] // (7 * 86400)).astype(int)
weekly = train.groupby(week)[TARGET].agg(['size', 'mean'])
# the training set ends on day 140, so the last week only has a few transactions; I leave it out
weekly = weekly[weekly['size'] >= 100]

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(weekly.index, weekly['size'], color=LIGHT_GREEN, edgecolor=GREEN, label='Transactions')
ax.set_xlabel('Week since the reference date')
ax.set_ylabel('Transactions')
ax2 = ax.twinx()
ax2.plot(weekly.index, weekly['mean'] * 100, color=PINK, marker='o', label='Fraud rate')
ax2.set_ylabel('Fraud rate (%)')
ax2.set_ylim(0, weekly['mean'].max() * 100 * 1.3)
ax.set_title('Figure 2.2 Transactions (bars) and fraud rate (pink line) per week')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_2_weekly_fraud.png', dpi=150)
plt.show()
print('Weekly fraud rate: min', round(weekly['mean'].min() * 100, 2), '% | max', round(weekly['mean'].max() * 100, 2), '%')

# %% [markdown]
# **Observation:** The weekly fraud rate moves between 2.05% and 4.61%, so fraud is not stable over time. A time-based check is needed next to the random folds (D.1b, D.2b, D.9).

# %% [markdown]
# `TransactionDT` is in seconds, so `(TransactionDT // 3600) % 24` gives an hour of the day. The reference time is hidden, so hour 0 is not necessarily midnight, but the daily cycle is still visible (this idea is from Kaggle discussions of the competition, so I treat it as an assumption). Figure 2.3 shows the fraud rate for each hour.

# %%
# 2.3.2b Figure 2.3 Fraud rate by hour of the day (training set)
hour = (train['TransactionDT'] // 3600) % 24
hourly = train.groupby(hour)[TARGET].agg(['size', 'mean'])

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(hourly.index, hourly['size'], color=LIGHT_GREEN, edgecolor=GREEN)
ax.set_xlabel('Hour of the day (0-23, relative to the hidden reference time)')
ax.set_ylabel('Transactions')
ax2 = ax.twinx()
ax2.plot(hourly.index, hourly['mean'] * 100, color=PINK, marker='o')
ax2.set_ylabel('Fraud rate (%)')
ax2.set_ylim(0, hourly['mean'].max() * 100 * 1.3)
ax.set_title('Figure 2.3 Transactions (bars) and fraud rate (pink line) by hour')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_3_hourly_fraud.png', dpi=150)
plt.show()
print('Hour with the highest fraud rate:', hourly['mean'].idxmax(), f"({hourly['mean'].max() * 100:.1f}%, {hourly.loc[hourly['mean'].idxmax(), 'size']} transactions)")
print('Hour with the lowest fraud rate: ', hourly['mean'].idxmin(), f"({hourly['mean'].min() * 100:.1f}%)")

# %% [markdown]
# **Observation:** The fraud rate is highest at hour 9 (10.8%) and lowest at hour 15 (2.2%). Hour 9 has only 315 transactions, so its rate is uncertain, but `hour` is worth adding as a feature.

# %% [markdown]
# #### <font color="#3E9B6E">2.3.3 Univariate analysis</font>
# Table 2.5 gives the location (mean, median) and spread (std, IQR) of the main numerical columns, plus skewness and kurtosis (Week 3 (2026), slides 24-32; Week 5, slides 29-30). Then I look more closely at `TransactionAmt`, the only numerical column with a clear meaning. Week 5, slide 28 says that many algorithms assume normal distributions, and slide 34 suggests transforms such as log(x). I use `log1p` (log of 1 + x), which also works for very small amounts ([NumPy: log1p](https://numpy.org/doc/stable/reference/generated/numpy.log1p.html)).

# %%
# 2.3.3a Table 2.5 Descriptive statistics of the main numerical columns
rows = []
for col in ['TransactionAmt', 'card1', 'addr1', 'dist1', 'C1', 'C13', 'C14', 'D1', 'D15']:
    s = train[col].dropna()
    rows.append({'Column': col, 'Count': len(s), 'Mean': s.mean(), 'Median': s.median(), 'Std': s.std(),
                 'IQR': s.quantile(0.75) - s.quantile(0.25), 'Skewness': s.skew(), 'Kurtosis': s.kurt()})
show('Table 2.5 Descriptive statistics (training set)', pd.DataFrame(rows), 'table_2_5_describe.csv')

# %%
# 2.3.3b Figure 2.4 TransactionAmt before and after the log transform
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
axes[0].hist(train['TransactionAmt'], bins=60, color=GREEN)
axes[0].set_title('Raw amount (skewness %.2f)' % train['TransactionAmt'].skew())
axes[0].set_xlabel('USD')
axes[1].hist(np.log1p(train['TransactionAmt']), bins=60, color=PINK)
axes[1].set_title('log1p(amount) (skewness %.2f)' % np.log1p(train['TransactionAmt']).skew())
axes[1].set_xlabel('log1p(USD)')
for ax in axes:
    ax.set_ylabel('Transactions')
fig.suptitle('Figure 2.4 Distribution of TransactionAmt (training set)', color=DARK_GREEN)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_4_amount.png', dpi=150)
plt.show()

# %% [markdown]
# Figure 2.4b shows the other main numerical columns. I use a log scale on the y axis so that the long tails stay visible.

# %%
# 2.3.3c Figure 2.4b Histograms of other numerical columns (training set)
cols = ['card1', 'addr1', 'dist1', 'C1', 'C13', 'C14', 'D1', 'D15']
fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
for ax, col in zip(axes.ravel(), cols):
    s = train[col].dropna()
    ax.hist(s, bins=50, color=GREEN)
    ax.set_yscale('log')
    ax.set_title(f'{col} (skew {s.skew():.1f})', fontsize=9)
    ax.tick_params(labelsize=7)
fig.suptitle('Figure 2.4b Distributions of other numerical columns, log y axis (training set)', color=DARK_GREEN)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_4b_histograms.png', dpi=150)
plt.show()

# %%
# 2.3.3d Table 2.5b Rare categories in the text columns
rows = []
for c in text:
    shares = train[c].value_counts(normalize=True)
    rows.append({'Column': c, 'Different values': len(shares), 'Values under 1%': int((shares < 0.01).sum()),
                 'Rows in rare values %': shares[shares < 0.01].sum() * 100})
rare = pd.DataFrame(rows).sort_values('Values under 1%', ascending=False)
show('Table 2.5b Rare categories per text column (training set)', rare.head(10), 'table_2_5b_rare.csv')

# %% [markdown]
# **Observation:** `TransactionAmt` has a skewness of 29.98, which falls to 0.49 after `log1p`. The count columns are also skewed (`C1` 22.90, `C14` 16.52). `DeviceInfo` has 894 values, and 888 of them each cover under 1% of rows.

# %% [markdown]
# #### <font color="#3E9B6E">2.3.4 Multivariate analysis</font>
# ##### Q3 Are fraud transactions different in amount?

# %%
# 2.3.4 Q3 Table 2.6 and Figure 2.5 Amount by class
rows = []
for label, name in [(0, 'Legitimate'), (1, 'Fraud')]:
    s = train.loc[train[TARGET] == label, 'TransactionAmt']
    rows.append({'Class': name, 'Transactions': len(s), 'Mean': s.mean(), 'Median': s.median(),
                 'Q1': s.quantile(0.25), 'Q3': s.quantile(0.75), 'Max': s.max()})
show('Table 2.6 TransactionAmt (USD) by class (training set)', pd.DataFrame(rows), 'table_2_6_amount_by_class.csv')

fig, ax = plt.subplots(figsize=(5, 3.8))
ax.boxplot([np.log1p(train.loc[train[TARGET] == k, 'TransactionAmt']) for k in [0, 1]])
ax.set_xticks([1, 2], ['Legitimate', 'Fraud'])
ax.set_ylabel('log1p(TransactionAmt)')
ax.set_title('Figure 2.5 Amount by class (log scale)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_5_amount_by_class.png', dpi=150)
plt.show()

# %% [markdown]
# **Observation:** The medians are close (73.95 USD for fraud, 68.95 for legitimate), so amount alone separates the classes poorly. Fraud has a wider middle range (33.65 to 158.50 against 43.54 to 121.95).
#
# ##### Q4 Does the fraud rate change with product and card type?
# `fraud_rate()` is a helper I use for every categorical column: for each value it gives the number of transactions and the share that is fraud. Missing values are shown as their own group, because a missing value may also carry information (Q6).

# %%
# 2.3.4 Q4 Helper: fraud rate for each value of a column
def fraud_rate(col, top=None):
    values = train[col].fillna('(missing)').astype(str)
    table = train.groupby(values)[TARGET].agg(['size', 'mean']).reset_index()
    table.columns = [col, 'Transactions', 'Fraud %']
    table['Fraud %'] = table['Fraud %'] * 100
    table = table.sort_values('Transactions', ascending=False)
    if top:
        table = table.head(top)
    return table

overall = train[TARGET].mean() * 100
print('Overall fraud rate in the training set:', round(overall, 2), '%')

# %%
# 2.3.4 Q4 Figure 2.6 Fraud rate by ProductCD, card4 and card6
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, col in zip(axes, ['ProductCD', 'card4', 'card6']):
    t = fraud_rate(col)
    t = t[t['Transactions'] >= 30]   # ignore tiny groups, their rate is not reliable
    bars = ax.bar(t[col], t['Fraud %'], color=[PINK if v > overall else GREEN for v in t['Fraud %']])
    ax.bar_label(bars, labels=[f'{v:.1f}%\nn={n}' for v, n in zip(t['Fraud %'], t['Transactions'])], fontsize=7)
    ax.axhline(overall, color=DARK_GREEN, linestyle='--', linewidth=1)
    ax.set_ylim(0, t['Fraud %'].max() * 1.35)
    ax.set_title(col)
    ax.tick_params(axis='x', labelsize=8, rotation=25)
axes[0].set_ylabel('Fraud rate (%)')
fig.suptitle('Figure 2.6 Fraud rate by product and card type (dashed line = overall rate, pink = above it)', color=DARK_GREEN)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_6_fraud_by_category.png', dpi=150)
plt.show()

# %%
# 2.3.4 Q4b How many different values do the numeric-coded categories have?
for col in ['card1', 'card2', 'card3', 'card5', 'addr1', 'addr2']:
    counts = train[col].value_counts()
    print(f'{col}: {train[col].nunique()} different values, {int((counts < 5).sum())} of them appear fewer than 5 times')

# %% [markdown]
# These columns are stored as numbers, but the host lists them as categorical (Data Description post), so their numbers are codes, not amounts.
#
# **Observation:** Product C (11.3% fraud) and credit cards (6.6%) are far riskier than product W (2.0%) and debit cards (2.4%). `card1` has 7,004 values and 5,164 of them appear fewer than 5 times, so one-hot encoding would not work for it.
#
# ##### Q5 Do the email domain and the device say something about fraud?

# %%
# 2.3.4 Q5 Table 2.7 Fraud rate by purchaser email domain (10 most common)
show('Table 2.7 Fraud rate by P_emaildomain, 10 most common values (training set)',
     fraud_rate('P_emaildomain', top=10), 'table_2_7_email.csv')

# %%
# 2.3.4 Q5 Table 2.8 Fraud rate by device type
show('Table 2.8 Fraud rate by DeviceType (training set)', fraud_rate('DeviceType'), 'table_2_8_device.csv')
print('DeviceInfo has', train['DeviceInfo'].nunique(), 'different values;',
      int((train['DeviceInfo'].value_counts() < 5).sum()), 'of them appear fewer than 5 times')

# %% [markdown]
# **Observation:** Outlook addresses have the highest fraud rate among common domains (9.18%, only 719 rows), against 4.38% for Gmail. Mobile devices (9.62%) are riskier than desktops (6.41%). Rows with no device data are the safest (2.12%), partly because all product W payments have none.
#
# ##### Q6 Is missing information itself a sign of fraud?
# For a few columns I compare the fraud rate of transactions where the value is missing with transactions where it is present. If the two rates are very different, the fact that a value is missing is useful information, and filling it in with the median would hide it.

# %%
# 2.3.4 Q6 Table 2.9 Fraud rate when a value is missing vs present
rows = [{'Column': 'identity table (has_identity)', 'Missing %': (~train['has_identity']).mean() * 100,
         'Fraud % when missing': train.loc[~train['has_identity'], TARGET].mean() * 100,
         'Fraud % when present': train.loc[train['has_identity'], TARGET].mean() * 100}]
for col in ['addr1', 'dist1', 'R_emaildomain', 'D2', 'M4', 'V1', 'id_01']:
    gone = train[col].isnull()
    rows.append({'Column': col, 'Missing %': gone.mean() * 100,
                 'Fraud % when missing': train.loc[gone, TARGET].mean() * 100,
                 'Fraud % when present': train.loc[~gone, TARGET].mean() * 100})
show('Table 2.9 Fraud rate when a value is missing or present (training set)', pd.DataFrame(rows), 'table_2_9_missing_signal.csv')

# %% [markdown]
# **Observation:** Missing values carry information. Fraud is 11.27% when `addr1` is missing and 2.50% when it is present. For identity data it is the other way round: 2.12% when missing and 7.53% when present.
#
# ##### Q7 How much do the V columns repeat each other?
# The 339 `V` columns were built by Vesta from counts and rankings. Many of them may carry almost the same information. I check two things: how many different patterns of missing values the V columns have (columns with the same pattern were probably built together), and how many pairs are very strongly correlated (|r| > 0.9, Pearson, Week 5, slides 43-45). Then I do the same for the 14 `C` counts with Spearman correlation, a rank-based measure (Week 5, slide 45).

# %%
# 2.3.4 Q7a Missing patterns and strong correlations among the V columns
v_cols = [c for c in features if c.startswith('V')]
patterns = train[v_cols].isnull().T.drop_duplicates()
print(len(v_cols), 'V columns share only', len(patterns), 'different missing-value patterns')

corr = train[v_cols].corr().abs()
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
strong = pairs > 0.9
print('Pairs of V columns with |r| > 0.9:', int(strong.sum().sum()))
print('V columns that have at least one partner with |r| > 0.9:', int((strong.any(axis=0) | strong.any(axis=1)).sum()))

# %%
# 2.3.4 Q7b Figure 2.7 Correlation heatmap of V1-V60
first = v_cols[:60]
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(train[first].corr(), cmap=GREEN_PINK, vmin=-1, vmax=1)
ax.set_xticks(range(0, 60, 5), first[::5], rotation=90, fontsize=7)
ax.set_yticks(range(0, 60, 5), first[::5], fontsize=7)
fig.colorbar(im, ax=ax, label='Pearson r')
ax.set_title('Figure 2.7 Correlation between V1 and V60 (training set)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_7_v_corr.png', dpi=150)
plt.show()

# %%
# 2.3.4 Q7c Figure 2.8 Spearman correlation of the C columns
# Spearman uses ranks, so it is less affected by the very skewed counts (Table 2.5)
c_cols = [c for c in features if re.match(r'^C\d+$', c)]
rho = train[c_cols].corr(method='spearman')
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(rho, cmap=GREEN_PINK, vmin=-1, vmax=1)
ax.set_xticks(range(len(c_cols)), c_cols, rotation=90, fontsize=8)
ax.set_yticks(range(len(c_cols)), c_cols, fontsize=8)
for i in range(len(c_cols)):
    for j in range(len(c_cols)):
        ax.text(j, i, f'{rho.iloc[i, j]:.1f}', ha='center', va='center', fontsize=6)
fig.colorbar(im, ax=ax, label='Spearman rho')
ax.set_title('Figure 2.8 Spearman correlation between C1 and C14 (training set)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_8_c_spearman.png', dpi=150)
plt.show()
high = (rho.abs().where(np.triu(np.ones(rho.shape, dtype=bool), k=1)) > 0.9).sum().sum()
print('Pairs of C columns with |rho| > 0.9:', int(high), 'out of', len(c_cols) * (len(c_cols) - 1) // 2)

# %% [markdown]
# **Observation:** The 339 V columns share only 14 missing-value patterns. 473 pairs have |r| > 0.9 and 240 columns have such a partner, so many V columns are redundant. Among the C columns only 2 of 91 pairs exceed 0.9.

# %% [markdown]
# ##### Q8 Which numerical columns carry the most information about fraud?
# Mutual information measures how much knowing a column reduces the uncertainty about `isFraud`. It is 0 when the column tells nothing and it also catches relationships that are not straight lines ([scikit-learn: mutual_info_classif](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html)). Mutual information cannot use empty cells, so for this check only I fill them with the median of the training set.

# %%
# 2.3.4 Q8 Figure 2.9 Mutual information with isFraud (training set)
from sklearn.feature_selection import mutual_info_classif
X_mi = train[numeric].fillna(train[numeric].median())
mi = pd.Series(mutual_info_classif(X_mi, train[TARGET], random_state=RANDOM_STATE), index=numeric).sort_values(ascending=False)
mi.reset_index().set_axis(['Column', 'Mutual information'], axis=1).to_csv(MET_DIR / 'mutual_information.csv', index=False)

top = mi.head(20)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.barh(top.index, top.values, color=[PINK if c.startswith('V') else GREEN for c in top.index])
ax.set_xlabel('Mutual information with isFraud')
ax.set_title('Figure 2.9 Top 20 numerical columns (pink = V columns)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_2_9_mutual_information.png', dpi=150)
plt.show()
print('Columns with mutual information of 0:', int((mi == 0).sum()), 'of', len(mi))
print('Groups in the top 20:', top.index.str.extract(r'^([A-Za-z_]+)')[0].value_counts().to_dict())

# %% [markdown]
# **Observation:** All top 20 columns by mutual information are V columns and no single one stands out. 18 of 401 numerical columns score 0, so feature selection is worth testing (D.7).

# %% [markdown]
# ### <font color="#3E9B6E">2.4 EDA conclusions</font>
# Table 2.10 links each finding from Section 2.3 to a decision for pre-processing and modelling, with the step that tests it. All numbers are from the training set (80,000 transactions). Every question in 2.1 (Q1-Q8) has at least one row.
#
# **Table 2.10 EDA findings and the decisions they lead to**
#
# | # | Finding | Evidence | Decision |
# |---|---|---|---|
# | 1 | 45.25% of all cells are missing and no row is complete. 217 columns are 50-90% empty and 12 are over 90% empty (nine `id` columns from `id_07` to `id_27`, `id_18`, `D7`, `dist2`). `id_15` hides 1,693 "unknown" values and `V305` is constant. | Tables 2.2, 2.2b, 2.2d, Figure 2.1 | Rows cannot be dropped. Compare dropping the emptiest columns, median, a constant with missing flags, and leaving the gaps for LightGBM (D.5). |
# | 2 | Missing values are not random. Identity data is missing for 100% of product W but only 0.4-10.2% of the other products, so it depends on `ProductCD` (MAR). Fraud is 7.53% when identity data exists and 2.12% when it does not; 11.27% when `addr1` is missing and 2.50% when present. Groups of columns go missing together (339 V columns in 14 patterns, 15 D columns in 14). | Tables 2.2c, 2.9 | Keep `has_identity` and `ProductCD`, and test missing flags (D.5). The values are not MCAR (Week 3 (2026), slide 42). Part of the `has_identity` effect is a product effect, so I keep both columns. |
# | 3 | The same thing is written in different ways: 39 Chrome labels in `id_31`, 103 Samsung labels in `DeviceInfo`, 7 Yahoo domains. | 2.3.1d, Table 2.3 | Group email domains by provider and test it (D.6). Browser and device labels stay as they are, which is a limitation. |
# | 4 | Some categories have very many values: `card1` 7,004 (5,164 seen fewer than 5 times), `DeviceInfo` 894, of which 888 are under 1% and together cover 23.1% of rows. | Q4b, Table 2.5b | Compare ordinal codes, one-hot with rare levels pooled, frequency encoding and LightGBM's own categories (D.6). |
# | 5 | Amounts and counts are very skewed: `TransactionAmt` skewness 29.98, kurtosis 3,187, 11.20% IQR outliers; `C1` skewness 22.90. | Tables 2.4, 2.5, Figure 2.4 | Test `log1p` and two scalers for the scale-sensitive models (D.4). Keep the outliers: large payments can be real and fraud has a wider spread (Q3 158.50 vs 121.95 USD). |
# | 6 | Fraud is rare: 3.51% in train (2,806 cases) and 3.46% in test (693). Predicting "legitimate" for everything gives 96.49% accuracy but 0% recall, and a random guess gives a PR-AUC of 0.0351. | Tables 1.2, 2.1, 2.3.2a | PR-AUC as the main metric, with recall, precision, F1 and F2. Compare class weights and four resampling methods inside an `imblearn` Pipeline (D.3). |
# | 7 | The fraud rate moves from week to week (2.05-4.61%) and changes within the day: it is highest at hour 9 (10.8%, 315 transactions) and lowest at hour 15 (2.2%). | Figures 2.2, 2.3 | Add an `hour` feature. Stratified cross-validation is the main check, as my lecturer advised, and `TimeSeriesSplit` shows how much the score drops on later transactions (D.1b, D.9). |
# | 8 | Product and card type matter: `ProductCD` C 11.3% and S 6.7% vs W 2.0%; credit 6.6% vs debit 2.4%; mobile 9.62% and desktop 6.41% vs no device data 2.12%. | Figure 2.6, Tables 2.7, 2.8 | Keep these features. |
# | 9 | Amount alone separates the classes poorly: median 73.95 USD for fraud vs 68.95 USD for legitimate. | Table 2.6, Figure 2.5 | Use many features together, not one rule. |
# | 10 | The V columns repeat each other: 339 columns share only 14 missing-value patterns, 473 pairs have abs(r) > 0.9 and 240 columns have such a partner. Only 2 of the 91 C pairs have abs(rho) > 0.9. | Q7, Figures 2.7, 2.8 | Compare keeping every column with keeping one V column per correlated pair (D.7). |
# | 11 | Believability: 10.8% of amounts have three decimals and 94.4% of those have no `addr1` (1.4% otherwise), which fits foreign-currency payments. Some fraud may never have been reported (1.2). | 2.3.1g, 1.2 | Add the cents part of the amount as a feature (B.1). Mention possible label noise as a limitation (3.4). |
# | 12 | Duplicates: no repeated `TransactionID`, 13 rows identical to another row apart from ID and time, no contradictions. | 2.3.1e | Nothing to remove: they are separate payments at different times. |
# | 13 | No sign of leakage: the strongest single columns (`D5` and `V258`) have a strength of 0.74, well below 0.95. | Table 2.4b | Keep all columns; check again if a model scores almost perfectly. |
# | 14 | The V columns carry the most information about fraud: all of the top 20 by mutual information are V columns, and 18 of 401 numerical columns have zero mutual information. | Figure 2.9 | Feature selection is worth testing (mutual information, chi2, model importance, L1, PCA, correlation), with and without (D.7). |
# | 15 | EDA ideas for new features: `hour` (Figure 2.3), the cents part of the amount (2.3.1g), how often a card, address or email appears, and averages per client. | 2.3 | Build them inside the pipeline (B.1, C.1) and keep them only if cross-validation improves (D.6). |

# %% [markdown]
# **Is the dataset suitable for this project?**
#
# - **Real and messy enough to study:** the data comes from a real payment company, not a generator. It has heavy and structured missing values, inconsistent text labels, very high cardinality, strong skew, class imbalance and changes over time (Table 2.10, rows 1-7). Each problem needs a pre-processing decision, which is what Section 3 is about.
# - **Big enough:** 100,000 transactions with 3,499 fraud cases, 2,806 in train and 693 in test, compared with the 3,000 to 5,000 rows suggested in Week 3 (2026), slide 3.
# - **Limits:** most column names are masked, so I can explain groups of columns but not every single feature. The competition rules (7A, 7B) allow academic use but not passing the data on, so the submission contains the download and sampling code instead of the files. Labels can miss unreported fraud.

# %% [markdown]
# ## <font color="#C2185B">Appendix A. Split strategy comparison (experiment)</font>
# My lecturer advised a stratified split, so the share of fraud is the same in the training and test sets. In section 2.2 I used a time-based split. Here I compare the two setups on the same 100,000 rows, with the same models and the same evaluation, to see how much the choice of split changes the scores.
#
# - **Setup A**: random 80/20 split, stratified on `isFraud` ([train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)).
# - **Setup B**: time-based 80/20 split (oldest 80% for training), as in 2.2.
# - Both: 5-fold [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html) cross-validation on the training part, then one score on the test part. No tuning, and the test scores are not used to pick a model.

# %%
# A.1 Rebuild the 100,000-row sample from the two files saved in 2.2
sample = pd.concat([pd.read_csv(DATA_DIR / 'train.csv'), pd.read_csv(DATA_DIR / 'test.csv')])
sample = sample.sort_values('TransactionDT').reset_index(drop=True)   # oldest first
y_all = sample[TARGET]
# the ID and the timestamp are not used as inputs
X_all = sample.drop(columns=[c for c in [TARGET, 'TransactionID', 'TransactionDT'] if c in sample.columns])
cat_cols = X_all.select_dtypes(include='object').columns.tolist()
num_cols = [c for c in X_all.columns if c not in cat_cols]
print(len(sample), 'rows |', int(y_all.sum()), 'fraud |', len(num_cols), 'numeric |', len(cat_cols), 'text columns')

# %%
# A.2 Two ways to split the same rows (80/20)
# Setup A: random split, stratified on isFraud
trA, teA = train_test_split(sample.index, test_size=0.2, stratify=y_all, random_state=RANDOM_STATE)
# Setup B: time-based split, oldest 80% train, newest 20% test
cut = int(len(sample) * 0.8)
trB, teB = sample.index[:cut], sample.index[cut:]
splits = {'A Stratified random': (trA, teA), 'B Time-based': (trB, teB)}

rows = []
for name, (tr, te) in splits.items():
    for part, idx in [('Train', tr), ('Test', te)]:
        rows.append({'Setup': name, 'Set': part, 'Rows': len(idx), 'Fraud': int(y_all[idx].sum()),
                     'Fraud %': y_all[idx].mean() * 100})
    # how many test cards (card1) were already seen in the training part
    seen = sample.loc[te, 'card1'].isin(sample.loc[tr, 'card1']).mean() * 100
    rows[-1]['Test card1 seen in train %'] = seen
show('Table A.1 Class balance in the two split setups', pd.DataFrame(rows), 'table_A_1_split_balance.csv')

# %%
# A.3 Two baseline pipelines; every preprocessing step is fitted inside the pipeline (no leakage)
# https://scikit-learn.org/stable/modules/compose.html#columntransformer-for-heterogeneous-data
import warnings
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

def make_lr():
    # median for numbers, 'missing' for text, scale numbers, one-hot text (rare labels grouped)
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                          ('oh', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20))]), cat_cols)])
    return Pipeline([('pre', pre), ('model', LogisticRegression(class_weight='balanced', C=0.1, max_iter=2000))])

def make_lgbm():
    # LightGBM handles missing numbers itself; text columns become integer codes
    pre = ColumnTransformer([
        ('num', 'passthrough', num_cols),
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, encoded_missing_value=-1), cat_cols)])
    return Pipeline([('pre', pre), ('model', LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                                            random_state=RANDOM_STATE, verbose=-1))])

models = {'Logistic Regression': make_lr, 'LightGBM': make_lgbm}

# %%
# A.4 Same evaluation in both setups: 5-fold StratifiedKFold CV on train, then the test part once
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import average_precision_score, roc_auc_score
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for setup, (tr, te) in splits.items():
    for mname, make in models.items():
        res = cross_validate(make(), X_all.loc[tr], y_all[tr], cv=cv, n_jobs=-1,
                             scoring={'pr': 'average_precision', 'roc': 'roc_auc'})
        p = make().fit(X_all.loc[tr], y_all[tr]).predict_proba(X_all.loc[te])[:, 1]
        rows.append({'Setup': setup, 'Model': mname,
                     'CV PR-AUC mean': res['test_pr'].mean(), 'CV PR-AUC std': res['test_pr'].std(),
                     'Test PR-AUC': average_precision_score(y_all[te], p),
                     'CV ROC-AUC mean': res['test_roc'].mean(), 'Test ROC-AUC': roc_auc_score(y_all[te], p)})
split_results = pd.DataFrame(rows)
show('Table A.2 Same models, two split setups (baseline, no tuning)', split_results.round(3), 'table_A_2_split_comparison.csv')

# %%
# A.5 How much does setup A move if I only change the random seed of the split?
rows = []
for seed in [0, 1, 2, 3, 42]:
    tr, te = train_test_split(sample.index, test_size=0.2, stratify=y_all, random_state=seed)
    for mname, make in models.items():
        p = make().fit(X_all.loc[tr], y_all[tr]).predict_proba(X_all.loc[te])[:, 1]
        rows.append({'Model': mname, 'Seed': seed, 'Test PR-AUC': average_precision_score(y_all[te], p)})
seed_spread = pd.DataFrame(rows).groupby('Model')['Test PR-AUC'].agg(['mean', 'std', 'min', 'max']).reset_index()
show('Table A.3 Setup A test PR-AUC over 5 split seeds', seed_spread.round(3), 'table_A_3_seed_spread.csv')

# %%
# A.4b Quick accuracy check on the test part (threshold 0.5)
# accuracy is reported only next to recall/precision/F1, because fraud is ~3.5% (2.3.2a)
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
rows = []
for setup, (tr, te) in splits.items():
    y_te = y_all[te]
    rows.append({'Setup': setup, 'Model': 'Always "legitimate"',
                 'Accuracy': (y_te == 0).mean(), 'Recall': 0.0, 'Precision': 0.0, 'F1': 0.0})
    for mname, make in models.items():
        pred = make().fit(X_all.loc[tr], y_all[tr]).predict(X_all.loc[te])
        rows.append({'Setup': setup, 'Model': mname,
                     'Accuracy': accuracy_score(y_te, pred),
                     'Recall': recall_score(y_te, pred),
                     'Precision': precision_score(y_te, pred, zero_division=0),
                     'F1': f1_score(y_te, pred)})
show('Table A.4 Accuracy next to recall, precision and F1 (test part, threshold 0.5)',
     pd.DataFrame(rows).round(3), 'table_A_4_accuracy.csv')

# %% [markdown]
# ## <font color="#C2185B">Appendix B. Raising PR-AUC with feature engineering (experiment)</font>
#
# My lecturer said the baseline PR-AUC is too low. In the Appendix A table, the stratified setup gives a CV PR-AUC of 0.62 for LightGBM and 0.41 for Logistic Regression. Here I try to improve LightGBM step by step on the same stratified 80/20 split and the same 5-fold stratified CV, so every number can be compared with the baseline:
#
# - B.1 and B.2 the new features against the baseline on the raw columns, and class weighting (scale_pos_weight): hour, day of week, log and cents of the amount, frequency encoding, and a user ID (UID = card1 + addr1 + account start day) with amount statistics per UID. The UID idea comes from the 1st place solution of the IEEE-CIS competition,
# - B.3 randomized hyperparameter search,
# - B.5 to B.8 other algorithms, class imbalance, feature selection and ensembles,
# - B.9 and B.10 a larger search, the final configuration and its threshold,
# - B.4 one final check on the hold-out test set (kept after Appendix C, because it was run last).
#
# All new features are built inside a scikit-learn transformer, so in every CV fold they are learned from the training part of that fold only (no leakage).

# %%
# B.0 Load the 100,000-row sample and make the stratified split (same as Appendix A)
import glob, time
import numpy as np, pandas as pd
from pathlib import Path
from google.colab import drive
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, classification_report
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')   # hide the repeated 'X does not have valid feature names' warnings

drive.mount('/content/drive')
matches = glob.glob('/content/drive/MyDrive/AI*ML*')
PROJ = Path(matches[0]) / 'project_ieee' if matches else Path('project_ieee').resolve()   # same rule as 0.3
df = pd.concat([pd.read_csv(PROJ / 'data/train.csv'),
                pd.read_csv(PROJ / 'data/test.csv')], ignore_index=True)
df = df.sort_values('TransactionDT').reset_index(drop=True)  # same row order as Appendix A
y = df['isFraud']
X = df.drop(columns=['isFraud'])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(X_tr.shape, X_te.shape, round(y_tr.mean(), 4), round(y_te.mean(), 4))
import os; print('CPU cores:', os.cpu_count())

# %%
# B.1 Feature engineering as a transformer, so it is fitted on the training folds only (no leakage)
class FraudFE(BaseEstimator, TransformerMixin):
    """Adds time, amount, frequency and UID aggregation features.
    Idea from the 1st place IEEE-CIS solution (UID = card1 + addr1 + account start day)."""
    def __init__(self, add_features=True,
                 freq_cols=('card1', 'card2', 'addr1', 'P_emaildomain')):
        self.add_features = add_features
        self.freq_cols = freq_cols

    def _base(self, X):
        X = X.copy()
        if self.add_features:
            day = X['TransactionDT'] // 86400
            X['hour'] = (X['TransactionDT'] // 3600) % 24
            X['dow'] = day % 7
            X['amt_log'] = np.log1p(X['TransactionAmt'])
            X['amt_cents'] = (X['TransactionAmt'] - np.floor(X['TransactionAmt'])).round(3)
            X['uid'] = (X['card1'].astype(str) + '_' + X['addr1'].astype(str) + '_'
                        + (day - X['D1']).astype(str))
        return X

    def fit(self, X, y=None):
        Xb = self._base(X)
        self.cat_cols_ = list(X.select_dtypes('object').columns)
        if self.add_features:
            self.freq_ = {c: Xb[c].value_counts() for c in list(self.freq_cols) + ['uid']}
            self.agg_ = Xb.groupby('uid')['TransactionAmt'].agg(['mean', 'std', 'count'])
        return self

    def transform(self, X):
        Xb = self._base(X)
        if self.add_features:
            for c, counts in self.freq_.items():
                Xb[c + '_freq'] = Xb[c].map(counts).fillna(0)
            Xb = Xb.join(self.agg_.add_prefix('uid_amt_'), on='uid')
            Xb['amt_div_uid_mean'] = Xb['TransactionAmt'] / Xb['uid_amt_mean']
            Xb = Xb.drop(columns=['uid'])
        Xb = Xb.drop(columns=['TransactionID', 'TransactionDT'], errors='ignore')
        for c in self.cat_cols_:
            Xb[c] = Xb[c].astype('category')
        return Xb

# quick check on the training part: how many columns before and after
print(FraudFE(add_features=False).fit(X_tr).transform(X_tr).shape, FraudFE().fit(X_tr).transform(X_tr).shape)

# %%
# B.2 Compare configurations with the same 5-fold stratified CV (PR-AUC is the main metric)
def run(name, fe, **lgb_params):
    params = dict(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
    params.update(lgb_params)
    pipe = Pipeline([('fe', fe), ('model', lgb.LGBMClassifier(**params))])
    t = time.time()
    s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=['average_precision', 'roc_auc'])
    print(name, 'done in', round(time.time() - t), 's')
    return {'config': name,
            'PR-AUC mean': s['test_average_precision'].mean().round(3),
            'PR-AUC std': s['test_average_precision'].std().round(3),
            'ROC-AUC mean': s['test_roc_auc'].mean().round(3),
            'seconds': round(time.time() - t)}

pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
rows = [run('B.1 baseline (raw columns)', FraudFE(add_features=False)),
        run('B.2 + feature engineering', FraudFE()),
        run('B.3 + FE + scale_pos_weight', FraudFE(), scale_pos_weight=pos_weight)]
table_b1 = pd.DataFrame(rows)
table_b1.to_csv(PROJ / 'outputs/metrics/table_B_1_fe_comparison.csv', index=False)
show('Table B.1 Feature engineering and class weights (5-fold CV, training part)', table_b1, precision=3)

# %%
# B.2b Why did the UID features not help? Count how often a UID / card repeats in the training part
Xb = FraudFE()._base(X_tr)
uid_counts = Xb['uid'].value_counts()
card_counts = X_tr['card1'].value_counts()
print('Different UIDs:', len(uid_counts), '| UIDs seen only once:', round((uid_counts == 1).mean() * 100, 1), '%')
print('Rows whose UID appears more than once:', round(Xb['uid'].map(uid_counts).gt(1).mean() * 100, 1), '%')
print('Rows whose card1 appears more than once:', round(X_tr['card1'].map(card_counts).gt(1).mean() * 100, 1), '%')

# %%
# B.3 Randomized hyperparameter search on the feature-engineered pipeline (training data only)
pipe = Pipeline([('fe', FraudFE()),
                 ('model', lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1))])
grid = {'model__n_estimators': [300, 600, 1000],
        'model__learning_rate': [0.02, 0.05, 0.1],
        'model__num_leaves': [31, 63, 127, 255],
        'model__min_child_samples': [10, 20, 50],
        'model__subsample': [0.7, 0.9, 1.0], 'model__subsample_freq': [1],
        'model__colsample_bytree': [0.3, 0.5, 0.7],
        'model__reg_lambda': [0, 1, 5],
        'model__scale_pos_weight': [1, 5, pos_weight]}
search = RandomizedSearchCV(pipe, grid, n_iter=20, scoring='average_precision',
                            cv=cv, random_state=42, n_jobs=1, verbose=1)
t = time.time()
search.fit(X_tr, y_tr)
best_row = search.cv_results_['rank_test_score'].argmin()
print('Search took', round(time.time() - t), 's')
print('Best CV PR-AUC:', round(search.best_score_, 3), '+/-', round(search.cv_results_['std_test_score'][best_row], 3))
print(search.best_params_)
pd.DataFrame(search.cv_results_).sort_values('rank_test_score').to_csv(
    PROJ / 'outputs/metrics/table_B_2_random_search.csv', index=False)

# %% [markdown]
# ### <font color="#3E9B6E">B.5 Many algorithms on the same CV</font>
#
# No algorithm is best for every dataset (No Free Lunch, Wolpert and Macready, 1997), so I compare eight algorithms from different families on the same 5-fold stratified CV and the same PR-AUC metric, before I touch the test set:
#
# - linear: Logistic Regression; probabilistic: Gaussian Naive Bayes; distance-based: KNN; kernel: SVM (RBF),
# - bagging: Random Forest, Extra Trees; boosting: HistGradientBoosting, XGBoost, and the tuned LightGBM from B.3.
#
# Linear, distance and kernel models get median imputation, scaling and one-hot encoding (they need numbers on the same scale). Tree models get median imputation and ordinal codes for text columns. Every step is inside a Pipeline, so it is fitted on the training folds only.

# %%
# B.5 Compare eight algorithms with the same 5-fold stratified CV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.base import clone

drop = ['TransactionID', 'TransactionDT']
Xm_tr = X_tr.drop(columns=drop).assign(has_identity=X_tr['has_identity'].astype(int))
cat_cols = Xm_tr.select_dtypes('object').columns.tolist()
num_cols = [c for c in Xm_tr.columns if c not in cat_cols]

def scaled_pre():   # for linear, distance and kernel models
    return ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                          ('oh', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20,
                                               sparse_output=False))]), cat_cols)])

def tree_pre():     # for tree models
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                          ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), cat_cols)])

from sklearn.base import ClassifierMixin
class CappedSVC(BaseEstimator, ClassifierMixin):
    """RBF SVM trained on at most max_rows rows of each training fold (stratified).
    SVC training time grows with roughly the square of the rows, so 80,000 rows would take hours."""
    def __init__(self, max_rows=20000, C=1.0):
        self.max_rows = max_rows
        self.C = C
    def fit(self, X, y):
        if len(y) > self.max_rows:
            X, _, y, _ = train_test_split(X, y, train_size=self.max_rows, stratify=y, random_state=42)
        self.svc_ = SVC(kernel='rbf', C=self.C, class_weight='balanced').fit(X, y)
        self.classes_ = self.svc_.classes_
        return self
    def decision_function(self, X):
        return self.svc_.decision_function(X)
    def predict(self, X):
        return self.svc_.predict(X)

models = {
    'Logistic Regression': (scaled_pre, LogisticRegression(class_weight='balanced', C=0.1, max_iter=2000)),
    'Gaussian Naive Bayes': (scaled_pre, GaussianNB()),
    'KNN (k=15)': (scaled_pre, KNeighborsClassifier(n_neighbors=15, weights='distance', n_jobs=-1)),
    'SVM (RBF, 20k rows per fold)': (scaled_pre, CappedSVC(max_rows=20000, C=1.0)),
    'Random Forest': (tree_pre, RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                        class_weight='balanced_subsample', n_jobs=-1, random_state=42)),
    'Extra Trees': (tree_pre, ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2,
                        class_weight='balanced_subsample', n_jobs=-1, random_state=42)),
    'HistGradientBoosting': (tree_pre, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                        random_state=42)),
    'XGBoost': (tree_pre, XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.9,
                        colsample_bytree=0.5, tree_method='hist', eval_metric='aucpr',
                        n_jobs=-1, random_state=42)),
}
rows = []
for name, (pre, model) in models.items():
    t = time.time()
    s = cross_validate(Pipeline([('pre', pre()), ('model', model)]), Xm_tr, y_tr, cv=cv,
                       scoring=['average_precision', 'roc_auc'], return_train_score=True)
    rows.append({'Model': name, 'CV PR-AUC mean': s['test_average_precision'].mean(),
                 'CV PR-AUC std': s['test_average_precision'].std(),
                 'Train PR-AUC': s['train_average_precision'].mean(),
                 'CV ROC-AUC': s['test_roc_auc'].mean(), 'Seconds': round(time.time() - t)})
    print(name, 'done in', rows[-1]['Seconds'], 's')

# the tuned LightGBM from B.3 on the same folds (its own FraudFE pipeline)
t = time.time()
s = cross_validate(clone(search.best_estimator_), X_tr, y_tr, cv=cv,
                   scoring=['average_precision', 'roc_auc'], return_train_score=True)
rows.append({'Model': 'LightGBM (tuned, B.3)', 'CV PR-AUC mean': s['test_average_precision'].mean(),
             'CV PR-AUC std': s['test_average_precision'].std(),
             'Train PR-AUC': s['train_average_precision'].mean(),
             'CV ROC-AUC': s['test_roc_auc'].mean(), 'Seconds': round(time.time() - t)})
table_b4 = pd.DataFrame(rows).sort_values('CV PR-AUC mean', ascending=False).round(3)
table_b4.to_csv(PROJ / 'outputs/metrics/table_B_4_algorithms.csv', index=False)
show('Table B.4 Eight algorithms on the same 5-fold CV', table_b4, precision=3)

# %% [markdown]
# ### <font color="#3E9B6E">B.6 Class imbalance: four settings</font>
#
# Fraud is only 3.5% of the rows. I test four ways to deal with this on the two best algorithms from B.5 (Week 3, 4 and 8): no treatment, class weights, SMOTE oversampling (Chawla et al., 2002) and random undersampling. SMOTE and undersampling are inside an imbalanced-learn Pipeline, so they only change the training folds; the validation fold keeps the real 3.5% fraud share. To compare the two algorithms fairly, both use the same imputation and ordinal encoding here (no FraudFE features, which did not help in B.2). I also report recall, precision and F1 at the default 0.5 threshold, because imbalance treatment mostly moves the threshold.

# %%
# B.6 None / class weights / SMOTE / random undersampling on the two best algorithms of B.5
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

lgb_best = {k.replace('model__', ''): v for k, v in search.best_params_.items()
            if k != 'model__scale_pos_weight'}

def make_model(name, weighted):
    """Same settings as B.5; weighted=True switches on the class weights."""
    w = pos_weight if weighted else 1
    if name.startswith('LightGBM'):
        return lgb.LGBMClassifier(**lgb_best, scale_pos_weight=w, random_state=42, verbose=-1, n_jobs=-1)
    if name == 'XGBoost':
        return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.9,
                             colsample_bytree=0.5, tree_method='hist', eval_metric='aucpr',
                             scale_pos_weight=w, n_jobs=-1, random_state=42)
    if name == 'HistGradientBoosting':
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42,
                                              class_weight='balanced' if weighted else None)
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=42,
                                      class_weight='balanced_subsample' if weighted else None)
    raise ValueError(name)

top2 = [m for m in table_b4['Model']
        if m.startswith(('LightGBM', 'XGBoost', 'HistGradientBoosting', 'Random Forest'))][:2]
settings = {'None': (False, None), 'Class weights': (True, None),
            'SMOTE': (False, SMOTE(random_state=42)),
            'Random undersampling': (False, RandomUnderSampler(random_state=42))}
rows = []
for name in top2:
    for setting, (weighted, sampler) in settings.items():
        steps = [('pre', tree_pre())] + ([('sampler', sampler)] if sampler is not None else [])
        pipe = ImbPipeline(steps + [('model', make_model(name, weighted))])
        t = time.time()
        s = cross_validate(pipe, Xm_tr, y_tr, cv=cv,
                           scoring=['average_precision', 'roc_auc', 'recall', 'precision', 'f1'])
        rows.append({'Model': name, 'Imbalance': setting,
                     'CV PR-AUC mean': s['test_average_precision'].mean(),
                     'CV PR-AUC std': s['test_average_precision'].std(),
                     'CV ROC-AUC': s['test_roc_auc'].mean(), 'Recall@0.5': s['test_recall'].mean(),
                     'Precision@0.5': s['test_precision'].mean(), 'F1@0.5': s['test_f1'].mean(),
                     'Seconds': round(time.time() - t)})
        print(name, '|', setting, 'done in', rows[-1]['Seconds'], 's')
table_b6 = pd.DataFrame(rows).round(3)
table_b6.to_csv(PROJ / 'outputs/metrics/table_B_6_imbalance.csv', index=False)
show('Table B.6 Ways to handle the class imbalance (5-fold CV)', table_b6, precision=3)

# %% [markdown]
# ### <font color="#3E9B6E">B.7 Feature selection: drop V columns that repeat each other</font>
#
# EDA (Q7, Figure 2.7) showed 473 pairs of V columns with |r| > 0.9. Here a small transformer looks at the V columns of the training folds, keeps the first column of every highly correlated pair and drops the other one. I compare the best setting from B.6 with and without this step.

# %%
# B.7 Best B.6 setting with and without dropping highly correlated V columns
from sklearn.compose import make_column_selector

class DropCorrelatedV(BaseEstimator, TransformerMixin):
    """Drops V columns whose |Pearson r| with an earlier V column is above the threshold (fitted on training folds)."""
    def __init__(self, threshold=0.9):
        self.threshold = threshold
    def fit(self, X, y=None):
        v = [c for c in X.columns if c.startswith('V')]
        corr = X[v].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        self.drop_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        return self
    def transform(self, X):
        return X.drop(columns=self.drop_)

def tree_pre_any():   # same as tree_pre, but finds the columns by type, so it works after columns are dropped
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), make_column_selector(dtype_exclude=object)),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                          ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]),
         make_column_selector(dtype_include=object))])

best6 = table_b6.sort_values('CV PR-AUC mean', ascending=False).iloc[0]
weighted, sampler = settings[best6['Imbalance']]
rows = []
for label, sel in [('All columns', []), ('Drop V with |r| > 0.9', [('select', DropCorrelatedV(0.9))])]:
    steps = sel + [('pre', tree_pre_any())] + ([('sampler', sampler)] if sampler is not None else [])
    pipe = ImbPipeline(steps + [('model', make_model(best6['Model'], weighted))])
    t = time.time()
    s = cross_validate(pipe, Xm_tr, y_tr, cv=cv, scoring=['average_precision', 'roc_auc'])
    rows.append({'Model': best6['Model'], 'Imbalance': best6['Imbalance'], 'Features': label,
                 'CV PR-AUC mean': s['test_average_precision'].mean(),
                 'CV PR-AUC std': s['test_average_precision'].std(),
                 'CV ROC-AUC': s['test_roc_auc'].mean(), 'Seconds': round(time.time() - t)})
n_drop = len(DropCorrelatedV(0.9).fit(Xm_tr).drop_)
print('V columns dropped on the full training part:', n_drop, 'of 339')
table_b7 = pd.DataFrame(rows).round(3)
table_b7.to_csv(PROJ / 'outputs/metrics/table_B_7_feature_selection.csv', index=False)
show('Table B.7 With and without the highly correlated V columns (5-fold CV)', table_b7, precision=3)

# %% [markdown]
# ### <font color="#3E9B6E">B.8 More model families: CatBoost, MLP and ensembles</font>
#
# Three more ideas, on the same CV:
#
# - CatBoost (Prokhorenkova et al., 2018) handles the 31 text columns (email domain, browser, device) natively, without one-hot or ordinal codes.
# - A small multilayer perceptron (MLP) adds a neural network to the comparison.
# - Soft voting and stacking combine the three best boosting models from B.5 (LightGBM, XGBoost, HistGradientBoosting). Voting averages their fraud probabilities; stacking trains a logistic regression on their predictions.

# %%
# B.8a Install CatBoost (Prokhorenkova et al., 2018; not pre-installed on Colab)
# %pip install -q catboost  (notebook command)

# %%
# B.8b CatBoost, MLP, soft voting and stacking with the same 5-fold stratified CV
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier

class FillText(BaseEstimator, TransformerMixin):
    """CatBoost needs text columns without NaN: write 'missing' instead."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X[cat_cols] = X[cat_cols].fillna('missing')
        return X

def boost_pipes():
    return [('lgbm', Pipeline([('pre', tree_pre()), ('m', make_model('LightGBM', False))])),
            ('xgb', Pipeline([('pre', tree_pre()), ('m', make_model('XGBoost', False))])),
            ('hgb', Pipeline([('pre', tree_pre()), ('m', make_model('HistGradientBoosting', False))]))]

extra = {
    'CatBoost': Pipeline([('fill', FillText()), ('m', CatBoostClassifier(
        iterations=500, learning_rate=0.05, depth=6,
        random_seed=42, verbose=0, thread_count=-1))]),
    'MLP (128, 64)': Pipeline([('pre', scaled_pre()), ('m', MLPClassifier(
        hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, max_iter=200, random_state=42))]),
    'Soft voting (LGBM + XGB + HGB)': VotingClassifier(boost_pipes(), voting='soft'),
    'Stacking (LGBM + XGB + HGB -> LR)': StackingClassifier(
        boost_pipes(), final_estimator=LogisticRegression(max_iter=1000),
        stack_method='predict_proba', cv=3),
}
# CatBoost changes cat_features when it is passed to the constructor, so sklearn cannot clone it
# for each CV fold. I pass cat_features at fit time instead (params= routes it to the 'm' step).
fit_params = {'CatBoost': {'m__cat_features': cat_cols}}
rows = []
for name, pipe in extra.items():
    t = time.time()
    s = cross_validate(pipe, Xm_tr, y_tr, cv=cv, scoring=['average_precision', 'roc_auc'],
                       return_train_score=True, params=fit_params.get(name))
    rows.append({'Model': name, 'CV PR-AUC mean': s['test_average_precision'].mean(),
                 'CV PR-AUC std': s['test_average_precision'].std(),
                 'Train PR-AUC': s['train_average_precision'].mean(),
                 'CV ROC-AUC': s['test_roc_auc'].mean(), 'Seconds': round(time.time() - t)})
    print(name, 'done in', rows[-1]['Seconds'], 's')
table_b8 = pd.concat([table_b4, pd.DataFrame(rows)]).sort_values('CV PR-AUC mean', ascending=False).round(3)
table_b8.to_csv(PROJ / 'outputs/metrics/table_B_8_all_algorithms.csv', index=False)
show('Table B.8 All algorithms and ensembles, sorted by CV PR-AUC', table_b8, precision=3)

# %%
# B.9 Larger search: Optuna (Bayesian TPE search) on the whole LightGBM pipeline
# B.3 tried 20 random settings. Here Optuna tries many more and learns from earlier trials which
# areas of the search space score well (Akiba et al., 2019). The search also decides whether the
# B.1 features and the B.7 V-column filter help. Same 5-fold stratified CV, training part only:
# the hold-out test set is still untouched.
# %pip install -q optuna  (notebook command)
import optuna, warnings
from sklearn.model_selection import cross_val_score
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

def make_b9(p):
    """FraudFE -> (optional) DropCorrelatedV -> LightGBM, built from one set of parameters."""
    p = dict(p)
    steps = [('fe', FraudFE(add_features=p.pop('add_features')))]
    drop_v = p.pop('drop_v')
    if drop_v != 'none':
        steps.append(('select', DropCorrelatedV(float(drop_v))))
    steps.append(('model', lgb.LGBMClassifier(**p, subsample_freq=1, random_state=42,
                                              verbose=-1, n_jobs=-1)))
    return Pipeline(steps)

def objective(trial):
    p = {'add_features': trial.suggest_categorical('add_features', [True, False]),
         'drop_v': trial.suggest_categorical('drop_v', ['none', '0.9', '0.95']),
         'n_estimators': trial.suggest_int('n_estimators', 300, 2000, step=100),
         'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
         'num_leaves': trial.suggest_int('num_leaves', 15, 255, log=True),
         'min_child_samples': trial.suggest_int('min_child_samples', 5, 100, log=True),
         'subsample': trial.suggest_float('subsample', 0.5, 1.0),
         'colsample_bytree': trial.suggest_float('colsample_bytree', 0.2, 0.8),
         'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 5.0),
         'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
         'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, pos_weight, log=True)}
    s = cross_val_score(make_b9(p), X_tr, y_tr, cv=cv, scoring='average_precision')
    trial.set_user_attr('std', s.std())
    return s.mean()

study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
# trial 0 = the B.3 winner with the B.7 filter, so the search starts from the current best
study.enqueue_trial({**{k: v for k, v in lgb_best.items() if k != 'subsample_freq'},
                     'add_features': True, 'drop_v': '0.9', 'reg_alpha': 0.0,
                     'scale_pos_weight': pos_weight})
t = time.time()
study.optimize(objective, n_trials=300, timeout=3600)   # stop after 60 minutes
print('Trials run:', len(study.trials), '| took', round(time.time() - t), 's')
print('Trial 0 (B.3 + B.7 setting) CV PR-AUC:', round(study.trials[0].value, 3))
print('Best CV PR-AUC:', round(study.best_value, 3), '+/-', round(study.best_trial.user_attrs['std'], 3))
print(study.best_params)
study.trials_dataframe().sort_values('value', ascending=False).to_csv(
    PROJ / 'outputs/metrics/table_B_9_optuna.csv', index=False)

# %%
# B.10 Final configuration: average over 5 seeds and pick the decision threshold on the training part
# The B.9 winner is used. Subsampling rows and columns makes LightGBM depend on its random seed,
# so averaging 5 seeds should give steadier probabilities. Everything below uses the training part
# only (out-of-fold predictions); the test set is still untouched until B.4.
from sklearn.base import ClassifierMixin
from sklearn.metrics import precision_recall_curve, f1_score

class SeedAveraged(BaseEstimator, ClassifierMixin):
    """Trains the same pipeline with several random seeds and averages the fraud probabilities."""
    def __init__(self, params, seeds=(0, 1, 2, 3, 4)):
        self.params = params
        self.seeds = seeds
    def fit(self, X, y):
        self.models_ = [make_b9(self.params).set_params(model__random_state=s).fit(X, y)
                        for s in self.seeds]
        self.classes_ = np.array([0, 1])
        return self
    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

best_params = study.best_params
print('B.9 setting:', best_params)

# out-of-fold probabilities: one seed vs the average of 5 seeds, on the same folds
oof_one, oof_avg, rows = np.zeros(len(y_tr)), np.zeros(len(y_tr)), []
t = time.time()
for k, (a, b) in enumerate(cv.split(X_tr, y_tr)):
    m = SeedAveraged(best_params).fit(X_tr.iloc[a], y_tr.iloc[a])
    oof_one[b] = m.models_[0].predict_proba(X_tr.iloc[b])[:, 1]
    oof_avg[b] = m.predict_proba(X_tr.iloc[b])[:, 1]
    rows.append({'Fold': k + 1, 'One seed': average_precision_score(y_tr.iloc[b], oof_one[b]),
                 '5 seeds averaged': average_precision_score(y_tr.iloc[b], oof_avg[b])})
print('took', round(time.time() - t), 's')
table_b10 = pd.DataFrame(rows)
table_b10.loc[len(table_b10)] = ['Mean', table_b10['One seed'].mean(), table_b10['5 seeds averaged'].mean()]
table_b10.loc[len(table_b10)] = ['Std', table_b10['One seed'][:5].std(), table_b10['5 seeds averaged'][:5].std()]
show('Table B.10 CV PR-AUC per fold: one seed vs 5 seeds averaged', table_b10,
     'table_B_10_seed_averaging.csv', precision=3)

# decision threshold: the one with the highest F1 on the out-of-fold predictions (training part only)
prec, rec, thr = precision_recall_curve(y_tr, oof_avg)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
threshold = float(thr[f1.argmax()])
print('Chosen threshold:', round(threshold, 3), '| OOF F1:', round(f1.max(), 3),
      '| precision:', round(prec[f1.argmax()], 3), '| recall:', round(rec[f1.argmax()], 3))

# Figure B.1 Precision-recall curve of the out-of-fold predictions
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(rec, prec, color=GREEN, lw=2, label='5 seeds averaged (PR-AUC %.3f)' % average_precision_score(y_tr, oof_avg))
ax.axhline(y_tr.mean(), color=PINK, ls='--', lw=1.5, label='Random guess (%.3f)' % y_tr.mean())
ax.scatter(rec[f1.argmax()], prec[f1.argmax()], s=90, color=DARK_PINK, zorder=3,
           label='Chosen threshold %.2f (best F1)' % threshold)
ax.fill_between(rec, prec, color=LIGHT_GREEN)
ax.set_xlabel('Recall (share of fraud caught)')
ax.set_ylabel('Precision (share of alerts that are fraud)')
ax.set_title('Figure B.1 Precision-recall curve, out-of-fold (training part)')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_B_1_pr_curve.png', dpi=150)
plt.show()

# final model: the B.9 setting averaged over 5 seeds, trained on the whole training part
final_model = SeedAveraged(best_params).fit(X_tr, y_tr)

# Figure B.2 Top 20 features by gain, averaged over the 5 seeds (pink = features I built in B.1)
boosters = [m.named_steps['model'].booster_ for m in final_model.models_]
gain = pd.concat([pd.Series(b.feature_importance('gain'), index=b.feature_name()) for b in boosters], axis=1).mean(axis=1)
gain = (gain / gain.sum() * 100).sort_values(ascending=False)
built = ('hour', 'dow', 'amt_log', 'amt_cents', 'amt_div_uid_mean')
is_built = lambda c: c in built or c.endswith('_freq') or c.startswith('uid_amt_')
top = gain.head(20)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.barh(top.index, top.values, color=[PINK if is_built(c) else GREEN for c in top.index])
ax.set_xlabel('Share of total gain (%)')
ax.set_title('Figure B.2 Top 20 features of the final model (pink = built in B.1)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_B_2_feature_importance.png', dpi=150)
plt.show()
print('Built features in the top 20:', sum(is_built(c) for c in top.index),
      '| their share of all gain:', round(gain[[c for c in gain.index if is_built(c)]].sum(), 1), '%')

# %% [markdown]
# ## <font color="#C2185B">Appendix C. Follow-up ideas (C.1 is tested in D.6)</font>
# Appendix B reached its limit with tuning (B.9), so I planned seven follow-up ideas on the training part. After the split was changed in Appendix D, only **C.1** (D columns turned into dates, more client aggregates) was carried on: its features are repeated and tested in D.6. The cells below (C.0-C.7) were **not run** in this version, so they have no output and no result from them is used anywhere. I keep the code as ideas for further work:
#
# - **C.2** Less overfitting: B's model scores 1.000 on its own training rows.
# - **C.3** More data: a learning curve up to the whole file.
# - **C.4** Freeze the model and its threshold (replaced by D.8-D.9).
# - **C.5** A threshold based on money (replaced by the cost rule in D.9).
# - **C.6** SHAP values, to see why the model decides what it does.
# - **C.7** Does the score hold on later rows? (replaced by the time checks in D.1b and D.9)
#
# **Rule I set for keeping a change:** the mean CV PR-AUC must rise by at least 0.01 **and** the change must win in at least 4 of the 5 folds.

# %%
# C.0 Helpers for Appendix C: the same 5 folds as B, and the rule to keep a change
def make_c(p, fe_cls=FraudFE):
    """Same pipeline as B.9 (make_b9), but the feature step can be FraudFE (v1) or FraudFE2 (v2)."""
    pipe = make_b9(p)
    pipe.steps[0] = ('fe', fe_cls(add_features=p['add_features']))
    return pipe

def fold_scores(make_pipe):
    """PR-AUC on each of the 5 folds of B (training part only) and the mean train PR-AUC."""
    s = cross_validate(make_pipe(), X_tr, y_tr, cv=cv, scoring='average_precision', return_train_score=True)
    return s['test_score'], s['train_score'].mean()

def keep_change(new, old, min_gain=0.01):
    """Keep a change only if the mean rises by >= 0.01 AND it wins in at least 4 of the 5 folds."""
    gain, wins = new.mean() - old.mean(), int((new > old).sum())
    return (gain >= min_gain and wins >= 4), gain, wins

def fold_table(cols):
    """Per-fold table with a Mean row, for show()."""
    t = pd.DataFrame({'Fold': [1, 2, 3, 4, 5]} | {k: v for k, v in cols.items()})
    t.loc[len(t)] = ['Mean'] + [v.mean() for v in cols.values()]
    return t

base_params = dict(best_params)   # the B.9 winner is the reference for C.1-C.3
t = time.time()
base_folds, base_train = fold_scores(lambda: make_c(base_params))
print('Reference (B.9 setting, one seed) CV PR-AUC per fold:', base_folds.round(3),
      '| mean', round(base_folds.mean(), 3), '| train PR-AUC', round(base_train, 3), '|', round(time.time() - t), 's')

# %%
# C.1 FraudFE v2: D columns turned into dates, and more client (UID) aggregates
# D1-D15 count days since an event (for example since the card was first used). day - D gives the date of
# that event, which stays the same across one client's transactions (1st place IEEE-CIS solution, McDonald and Deotte, 2021).
# Every aggregate is fitted on the training fold only; unseen clients get a missing value. No target encoding.
class FraudFE2(FraudFE):
    D_COLS = ('D1', 'D2', 'D3', 'D4', 'D10', 'D11', 'D15')

    def _base(self, X):
        Xb = super()._base(X)
        if self.add_features:
            day = X['TransactionDT'] // 86400
            for c in self.D_COLS:
                Xb[c + 'n'] = day - X[c]
        return Xb

    def fit(self, X, y=None):
        super().fit(X, y)
        if self.add_features:
            g = self._base(X).groupby('uid')
            self.agg2_ = pd.concat([g['D15n'].agg(['mean', 'std']).add_prefix('uid_D15n_'),
                                    g['C13'].agg(['mean', 'std']).add_prefix('uid_C13_'),
                                    g['P_emaildomain'].nunique().rename('uid_email_n')], axis=1)
        return self

    def transform(self, X):
        Xt = super().transform(X)
        if self.add_features:
            extra = self.agg2_.reindex(self._base(X)['uid'].values)
            extra.index = Xt.index
            Xt = pd.concat([Xt, extra], axis=1)
        return Xt

t = time.time()
fe2_folds, fe2_train = fold_scores(lambda: make_c(base_params, FraudFE2))
keep_fe2, gain, wins = keep_change(fe2_folds, base_folds)
show('Table C.1 FraudFE v1 (B.1) vs v2 on the same 5 folds (CV PR-AUC)',
     fold_table({'FraudFE v1': base_folds, 'FraudFE v2': fe2_folds}), 'table_C_1_fe_v2.csv', precision=3)
print('Gain', round(gain, 3), '| wins', wins, 'of 5 | keep v2:', keep_fe2, '|', round(time.time() - t), 's')
FE_CLS = FraudFE2 if keep_fe2 else FraudFE
ref_folds, ref_train = (fe2_folds, fe2_train) if keep_fe2 else (base_folds, base_train)

# %%
# C.2 Less overfitting: smaller trees, more rows per leaf, row and column subsampling
# No early stopping, so no validation rows are used to fit anything.
reg_sets = {
    'Reference (C.1 choice)': None,
    'Regularised A: 31 leaves, 100 rows per leaf': dict(num_leaves=31, min_child_samples=100, subsample=0.7,
                                                       colsample_bytree=0.5, learning_rate=0.03, n_estimators=1500),
    'Regularised B: 63 leaves, 200 rows per leaf': dict(num_leaves=63, min_child_samples=200, subsample=0.7,
                                                       colsample_bytree=0.5, learning_rate=0.03, n_estimators=1500),
    'Regularised C: 127 leaves, 100 rows per leaf, L2 = 10': dict(num_leaves=127, min_child_samples=100, reg_lambda=10.0,
                                                       subsample=0.8, colsample_bytree=0.5, learning_rate=0.03,
                                                       n_estimators=1200),
}
rows, folds_c2 = [], {}
for name, extra in reg_sets.items():
    t = time.time()
    if extra is None:
        f, tr = ref_folds, ref_train
    else:
        f, tr = fold_scores(lambda: make_c({**base_params, **extra}, FE_CLS))
    folds_c2[name] = f
    rows.append({'Setting': name, 'CV PR-AUC mean': f.mean(), 'CV PR-AUC std': f.std(),
                 'Train PR-AUC': tr, 'Train - CV gap': tr - f.mean(), 'Seconds': round(time.time() - t)})
    print(name, 'done in', rows[-1]['Seconds'], 's')
table_c2 = pd.DataFrame(rows)
show('Table C.2 Regularisation: CV score and the gap to the training score', table_c2,
     'table_C_2_regularisation.csv', precision=3)
best_reg = max([k for k, v in reg_sets.items() if v is not None], key=lambda k: folds_c2[k].mean())
keep_reg, gain, wins = keep_change(folds_c2[best_reg], ref_folds)
print('Best regularised:', best_reg, '| gain', round(gain, 3), '| wins', wins, 'of 5 | keep:', keep_reg)
final_params = {**base_params, **reg_sets[best_reg]} if keep_reg else dict(base_params)

# %%
# C.3 Does more data help? Learning curve with the C.1-C.2 setting (one seed)
# Validation rows: a fixed stratified 20% of the training part. The test part is never used.
# Extra rows: transactions of the full file that are not in the 100,000-row sample at all,
# so none of them is a test row.
fit_idx, val_idx = train_test_split(X_tr.index, test_size=0.2, stratify=y_tr, random_state=7)
X_fit, y_fit = X_tr.loc[fit_idx], y_tr.loc[fit_idx]
X_val, y_val = X_tr.loc[val_idx], y_tr.loc[val_idx]
extra = raw[~raw['TransactionID'].isin(df['TransactionID'])].sample(frac=1, random_state=42)
X_extra, y_extra = extra[X_tr.columns], extra[TARGET]
print('fit rows', len(X_fit), '| validation rows', len(X_val), '| extra rows', len(X_extra))

sizes = [16000, 32000, len(X_fit), 150000, 300000, len(X_fit) + len(X_extra)]
rows, val_scores = [], {}
for n in sizes:
    t = time.time()
    if n <= len(X_fit):
        idx = X_fit.index if n == len(X_fit) else train_test_split(
            X_fit.index, train_size=n, stratify=y_fit, random_state=42)[0]
        Xs, ys = X_fit.loc[idx], y_fit.loc[idx]
    else:
        k = n - len(X_fit)
        Xs, ys = pd.concat([X_fit, X_extra.iloc[:k]]), pd.concat([y_fit, y_extra.iloc[:k]])
    m = make_c(final_params, FE_CLS).fit(Xs, ys)
    val_scores[n] = average_precision_score(y_val, m.predict_proba(X_val)[:, 1])
    rows.append({'Training rows': n, 'Fraud cases': int(ys.sum()), 'Validation PR-AUC': val_scores[n],
                 'Seconds': round(time.time() - t)})
    print(n, 'rows: PR-AUC', round(val_scores[n], 3), '|', rows[-1]['Seconds'], 's')
table_c3 = pd.DataFrame(rows)
show('Table C.3 Learning curve: validation PR-AUC by number of training rows', table_c3,
     'table_C_3_learning_curve.csv', precision=3)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(table_c3['Training rows'], table_c3['Validation PR-AUC'], color=GREEN, lw=2, marker='o')
cur = len(X_fit)
ax.scatter([cur], [val_scores[cur]], s=120, color=PINK, zorder=3, label='100,000-row sample (this report)')
ax.set_xscale('log')
ax.set_xlabel('Training rows (log scale)')
ax.set_ylabel('PR-AUC on the validation rows')
ax.set_title('Figure C.1 Learning curve of the final LightGBM setting')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_C_1_learning_curve.png', dpi=150)
plt.show()

# use all rows only if that gains at least 0.03 PR-AUC over the sample (a bigger change of scope needs a bigger gain)
full_gain = val_scores[sizes[-1]] - val_scores[cur]
use_full = full_gain >= 0.03
print('Gain from all rows vs the sample:', round(full_gain, 3), '| train the final model on all rows:', use_full)

# %%
# C.4 Freeze the final model and its decision threshold (training data only)
class SeedAveragedC(SeedAveraged):
    """Like B.10, but with the feature step chosen in C.1."""
    def __init__(self, params, seeds=(0, 1, 2, 3, 4), fe_cls=FraudFE):
        self.params, self.seeds, self.fe_cls = params, seeds, fe_cls
    def fit(self, X, y):
        self.models_ = [make_c(self.params, self.fe_cls).set_params(model__random_state=s).fit(X, y)
                        for s in self.seeds]
        self.classes_ = np.array([0, 1])
        return self

def f1_threshold(y_true, p):
    prec, rec, thr = precision_recall_curve(y_true, p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    k = f1.argmax()
    return float(thr[k]), f1[k], prec[k], rec[k]

t = time.time()
if use_full:
    # trained on fit rows + all extra rows; the threshold comes from the validation rows it has not seen,
    # so the threshold is picked on the same model that is used on the test part
    final_model = SeedAveragedC(final_params, fe_cls=FE_CLS).fit(
        pd.concat([X_fit, X_extra]), pd.concat([y_fit, y_extra]))
    thr_X, thr_y = X_val, y_val
    thr_p = final_model.predict_proba(X_val)[:, 1]
    source = 'validation rows (C.3)'
elif FE_CLS is FraudFE and final_params == base_params:
    # nothing changed in C.1-C.2: keep the B.10 model and its out-of-fold threshold
    thr_X, thr_y, thr_p = X_tr, y_tr, oof_avg
    source = 'out-of-fold predictions (B.10)'
else:
    # new setting: out-of-fold predictions again (5 folds x 5 seeds), then refit on the whole training part
    thr_p = np.zeros(len(y_tr))
    for a, b in cv.split(X_tr, y_tr):
        m = SeedAveragedC(final_params, fe_cls=FE_CLS).fit(X_tr.iloc[a], y_tr.iloc[a])
        thr_p[b] = m.predict_proba(X_tr.iloc[b])[:, 1]
    thr_X, thr_y = X_tr, y_tr
    final_model = SeedAveragedC(final_params, fe_cls=FE_CLS).fit(X_tr, y_tr)
    source = 'out-of-fold predictions (C.4)'
threshold, f1_best, p_best, r_best = f1_threshold(thr_y, thr_p)
show('Table C.4 Final model chosen before the test set is used', pd.DataFrame([{
    'Features': FE_CLS.__name__, 'Regularised': keep_reg, 'Training rows': 'all rows except the test part' if use_full else 'training part of the sample',
    'Seeds averaged': 5, 'PR-AUC on ' + source: average_precision_score(thr_y, thr_p),
    'Threshold (best F1)': threshold, 'F1': f1_best, 'Precision': p_best, 'Recall': r_best}]),
    'table_C_4_final_model.csv', precision=3)
print('Final parameters:', final_params, '|', round(time.time() - t), 's')

# %%
# C.5 A threshold based on money (same predictions as C.4, training data only)
# Assumptions, stated because the dataset has no cost data: a missed fraud costs its TransactionAmt,
# and every alert (true or false) costs a fixed review cost. I try 1, 5 and 20 dollars per review.
amt = thr_X['TransactionAmt'].values
yv, pv = np.asarray(thr_y), np.asarray(thr_p)
grid = np.round(np.arange(0.02, 0.91, 0.01), 2)
rows, curves = [], {}
for r in [1, 5, 20]:
    cost = np.array([amt[(pv < t) & (yv == 1)].sum() + r * (pv >= t).sum() for t in grid])
    curves[r] = cost
    k = int(cost.argmin()); t = grid[k]
    caught = (pv >= t) & (yv == 1)
    rows.append({'Review cost per alert ($)': r, 'Best threshold': t,
                 'Fraud caught %': caught.sum() / yv.sum() * 100,
                 'Fraud $ caught %': amt[caught].sum() / amt[yv == 1].sum() * 100,
                 'Alerts': int((pv >= t).sum()), 'False alarms': int(((pv >= t) & (yv == 0)).sum()),
                 'Total cost ($)': cost[k]})
rows.append({'Review cost per alert ($)': 'F1 threshold (C.4)', 'Best threshold': threshold,
             'Fraud caught %': ((pv >= threshold) & (yv == 1)).sum() / yv.sum() * 100,
             'Fraud $ caught %': amt[(pv >= threshold) & (yv == 1)].sum() / amt[yv == 1].sum() * 100,
             'Alerts': int((pv >= threshold).sum()), 'False alarms': int(((pv >= threshold) & (yv == 0)).sum()),
             'Total cost ($)': np.nan})
show('Table C.5 Threshold that costs the least, for three review costs', pd.DataFrame(rows),
     'table_C_5_cost_threshold.csv', precision=2)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for r, col in zip([1, 5, 20], [GREEN, PINK, DARK_PINK]):
    ax.plot(grid, curves[r] / curves[r].max(), color=col, lw=2, label='review cost ${}'.format(r))
ax.axvline(threshold, color=DARK_GREEN, ls='--', lw=1, label='F1 threshold %.2f' % threshold)
ax.set_xlabel('Threshold')
ax.set_ylabel('Total cost (share of the highest)')
ax.set_title('Figure C.2 Cost of each threshold')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_C_2_cost_threshold.png', dpi=150)
plt.show()

# %%
# C.6 Why does the model decide what it does? SHAP values (Lundberg and Lee, 2017)
# LightGBM computes exact SHAP values itself (pred_contrib=True); the shap package is only used to draw them.
try:
    import shap
except ImportError:
#     %pip install -q shap  (notebook command)
    import shap
pipe = final_model.models_[0]
Xs = thr_X.sample(3000, random_state=42)
Xt = pipe[:-1].transform(Xs)                      # the features the model actually sees
contrib = pipe[-1].predict(Xt, pred_contrib=True)[:, :-1]   # last column is the base value
Xplot = Xt.copy()
for c in Xplot.columns:
    if str(Xplot[c].dtype) == 'category':
        Xplot[c] = Xplot[c].cat.codes.replace(-1, np.nan)  # text categories as numbers, only for the colours
mint_pink = LinearSegmentedColormap.from_list('mint_pink', [GREEN, '#F5F5F5', PINK])
shap.summary_plot(contrib, Xplot, max_display=15, cmap=mint_pink, show=False)
plt.title('Figure C.3 SHAP values of the 15 most important features')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_C_3_shap.png', dpi=150)
plt.show()
mean_abs = pd.Series(np.abs(contrib).mean(axis=0), index=Xt.columns).sort_values(ascending=False)
show('Table C.6 Mean |SHAP| of the top 10 features', mean_abs.head(10).rename('Mean |SHAP|').reset_index()
     .rename(columns={'index': 'Feature'}), 'table_C_6_shap.csv', precision=3)

# %%
# C.7 Does the score hold when the validation rows are later in time? (training part only)
# The lecturer advised a stratified split, which B uses. Fraud patterns change over time (Figure 2.2),
# so here I check how much lower the score is when the model only sees older transactions.
order = X_tr.sort_values('TransactionDT').index
cut = int(len(order) * 0.8)
splits = {'Random stratified 80/20 (as in B)': train_test_split(X_tr.index, test_size=0.2, stratify=y_tr, random_state=7),
          'Time-based 80/20 (oldest 80% to train)': (order[:cut], order[cut:])}
rows = []
for name, (a, b) in splits.items():
    t = time.time()
    m = make_c(final_params, FE_CLS).fit(X_tr.loc[a], y_tr.loc[a])
    p = m.predict_proba(X_tr.loc[b])[:, 1]
    rows.append({'Validation split': name, 'Validation fraud %': y_tr.loc[b].mean() * 100,
                 'PR-AUC': average_precision_score(y_tr.loc[b], p), 'ROC-AUC': roc_auc_score(y_tr.loc[b], p),
                 'Seconds': round(time.time() - t)})
show('Table C.7 Same model, random vs time-based validation rows', pd.DataFrame(rows),
     'table_C_7_time_check.csv', precision=3)

# %%
# B.4 Final check on the hold-out test set (run once, after choosing the configuration)
RUN_FINAL_TEST = False   # already run once: the output below is that run. This test part is no longer unseen, so Appendix D uses a new hold-out set
if not RUN_FINAL_TEST:
    print('Test set not used yet: finish Appendix C first, then set RUN_FINAL_TEST = True and run this cell once.')
else:
    # final_model and threshold were chosen in C.4 with training data only
    proba = final_model.predict_proba(X_te)[:, 1]
    test_pr, test_roc = average_precision_score(y_te, proba), roc_auc_score(y_te, proba)
    # 95% bootstrap interval: resample the test rows 1,000 times, so the score comes with its uncertainty
    rng = np.random.default_rng(42)
    yt, pt = np.asarray(y_te), np.asarray(proba)
    boot = [average_precision_score(yt[i], pt[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(1000))]
    print('Test PR-AUC %.3f, 95%% bootstrap interval %.3f to %.3f' % (test_pr, *np.percentile(boot, [2.5, 97.5])))
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_te, pred)
    show('Table B.11 Final model on the hold-out test set (run once)', pd.DataFrame([{
        'Test PR-AUC': test_pr, 'Test ROC-AUC': test_roc, 'Threshold': threshold,
        'Recall': cm[1, 1] / cm[1].sum(), 'Precision': cm[1, 1] / max(cm[:, 1].sum(), 1),
        'F1': f1_score(y_te, pred), 'Fraud caught': f'{cm[1, 1]} of {cm[1].sum()}',
        'False alarms': int(cm[0, 1])}]), 'table_B_3_test.csv', precision=3)

    # Figure B.3 Confusion matrix on the test set
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list('mint_pink', [LIGHT_GREEN, PINK]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13,
                    color='white' if cm[i, j] > cm.max() / 2 else DARK_GREEN)
    ax.set_xticks([0, 1], ['Predicted legit', 'Predicted fraud'])
    ax.set_yticks([0, 1], ['Actual legit', 'Actual fraud'])
    ax.set_title('Figure B.3 Confusion matrix (test set, threshold %.2f)' % threshold)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig_B_3_confusion_matrix.png', dpi=150)
    plt.show()
    print(classification_report(y_te, pred, digits=3))

# %% [markdown]
# ## <font color="#C2185B">Appendix D. Re-run with a clean hold-out (plan steps 0-10)</font>
#
# The old 20,000-row test part was already scored in Appendix A and B.4, so it is no longer unseen. This appendix repeats the experiments in the order of the plan, keeping the lecturer's advice of a **stratified** split:
#
# * **D.0** a new hold-out of 50,000 transactions that no cell has ever scored (stratified sample of the rows outside the 100,000-row sample), used **once** at the very end; the whole 100,000-row sample becomes the development set;
# * **D.1** `StratifiedKFold(n_splits=5)` on the development set as the main CV for every comparison, with one shared evaluation function; `TimeSeriesSplit` is kept as an extra check of how the score changes on later transactions (fraud patterns drift over time, Figure 2.2);
# * **D.2-D.8** every suitable method from the labs and slides, changing **one factor at a time**;
# * **D.9** the decision threshold picked on out-of-fold predictions; **D.10** one final run on the hold-out, plus the time check.

# %%
# D.0 New hold-out set and development set (plan step 0)
# The old test part was already scored (Appendix A, B.4), so it is no longer unseen.
# New hold-out: a stratified sample of 50,000 transactions of the FULL training file that are NOT in the
# 100,000-row sample, so no earlier cell has ever scored them (same fraud rate, as the lecturer advised).
# Development set: the whole 100,000-row sample (the old train + test parts together).
HOLDOUT_SIZE = 50000
FEATS = [c for c in df.columns if c != TARGET]
unseen = raw.loc[~raw['TransactionID'].isin(df['TransactionID']), FEATS + [TARGET]]
hold, _ = train_test_split(unseen, train_size=HOLDOUT_SIZE, stratify=unseen[TARGET], random_state=RANDOM_STATE)
hold = hold.sort_values('TransactionDT').reset_index(drop=True)
dev = df.sort_values('TransactionDT').reset_index(drop=True)
X_dev, y_dev = dev[FEATS], dev[TARGET]
X_ho, y_ho = hold[FEATS], hold[TARGET]

# keep only the IDs of the hold-out rows, so the same rows can be rebuilt later (no data is copied)
hold[['TransactionID']].to_csv(DATA_DIR / 'holdout_ids.csv', index=False)

def describe(name, X, y):
    day = X['TransactionDT'] // 86400
    return {'Set': name, 'Rows': len(y), 'Fraud cases': int(y.sum()), 'Fraud %': y.mean() * 100,
            'First day': int(day.min()), 'Last day': int(day.max())}
table_d0 = pd.DataFrame([describe('Development (100,000-row sample)', X_dev, y_dev),
                         describe('New hold-out (unseen rows, stratified)', X_ho, y_ho)])
show('Table D.0 Development set and new hold-out set', table_d0, 'table_D_0_split.csv', precision=2)
del raw, unseen   # the full table is no longer needed; this frees several GB of RAM

# %%
# D.1 Main CV: 5-fold stratified CV on the development set (plan step 1, lecturer's advice)
# Each fold keeps the 3.5% fraud rate. TimeSeriesSplit (train on older rows, validate on the next block)
# is set up too, but only as an extra check of drift over time (D.1b, D.10).
# https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, fbeta_score, precision_score, average_precision_score
from sklearn.base import clone

class DropCorrelatedV(BaseEstimator, TransformerMixin):
    """Same as B.7, repeated here so Appendix D runs without the B.7 experiment.
    Drops V columns whose |Pearson r| with an earlier V column is above the threshold (fitted on training folds)."""
    def __init__(self, threshold=0.9):
        self.threshold = threshold
    def fit(self, X, y=None):
        v = [c for c in X.columns if c.startswith('V')]
        corr = X[v].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        self.drop_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        return self
    def transform(self, X):
        return X.drop(columns=self.drop_)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)   # main CV
tscv = TimeSeriesSplit(n_splits=5)                                            # extra time check
SCORING = {'PR-AUC': 'average_precision', 'ROC-AUC': 'roc_auc', 'Recall': 'recall',
           'Precision': make_scorer(precision_score, zero_division=0), 'F1': 'f1',
           'F2': make_scorer(fbeta_score, beta=2), 'Accuracy': 'accuracy'}
RESULTS = []   # every configuration of Appendix D adds one row here

def evaluate(name, pipe, X=None, y=None, cv=skf, params=None, **info):
    """Cross-validates one pipeline and returns one table row (mean of the 5 folds, 0.5 threshold
    for Recall/Precision/F1/F2/Accuracy). Every comparison in Appendix D goes through this function."""
    X = X_dev if X is None else X
    y = y_dev if y is None else y
    t = time.time()
    s = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True, params=params)
    row = {'Config': name, **info,
           'CV PR-AUC': s['test_PR-AUC'].mean(), 'PR-AUC std': s['test_PR-AUC'].std(),
           'Train PR-AUC': s['train_PR-AUC'].mean()}
    row['Gap'] = row['Train PR-AUC'] - row['CV PR-AUC']
    for m in ['ROC-AUC', 'Recall', 'Precision', 'F1', 'F2', 'Accuracy']:
        row[m] = s['test_' + m].mean()
    row['Seconds'] = round(time.time() - t)
    RESULTS.append(row)
    print(name, '| CV PR-AUC %.3f +/- %.3f | %d s' % (row['CV PR-AUC'], row['PR-AUC std'], row['Seconds']))
    return row

def oof_predict(pipe, X=None, y=None, cv=skf):
    """Out-of-fold fraud probabilities: every development row is predicted by a model that did not see it
    (with TimeSeriesSplit the first block is never validated, so those rows stay NaN)."""
    X = X_dev if X is None else X
    y = y_dev if y is None else y
    oof = np.full(len(y), np.nan)
    for a, b in cv.split(X, y):
        oof[b] = clone(pipe).fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
    return oof

# Table D.1a What each fold contains, for both splitters
day = X_dev['TransactionDT'] // 86400
rows = []
for cvname, splitter in [('Stratified (main)', skf), ('TimeSeriesSplit (check)', tscv)]:
    for k, (a, b) in enumerate(splitter.split(X_dev, y_dev), 1):
        rows.append({'CV': cvname, 'Fold': k, 'Train rows': len(a), 'Train fraud': int(y_dev.iloc[a].sum()),
                     'Validation rows': len(b), 'Validation fraud': int(y_dev.iloc[b].sum()),
                     'Validation days': f'{int(day.iloc[b].min())}-{int(day.iloc[b].max())}'})
show('Table D.1a Folds of the main CV and of the time check', pd.DataFrame(rows), 'table_D_1a_folds.csv')

# %%
# D.1b The B.9 LightGBM setting under both CV schemes (same pipeline, same rows)
# The time check shows how much lower the score is when the model only sees older transactions.
B9_PARAMS = {'add_features': True, 'drop_v': '0.9', 'n_estimators': 1400, 'learning_rate': 0.0736,
             'num_leaves': 227, 'min_child_samples': 7, 'subsample': 0.861, 'colsample_bytree': 0.335,
             'reg_alpha': 0.066, 'reg_lambda': 0.700, 'scale_pos_weight': 24.56}   # printed by B.9

def make_lgb_pipe(p):
    """FraudFE -> (optional) DropCorrelatedV -> LightGBM, same structure as make_b9 in B.9."""
    p = dict(p)
    steps = [('fe', FraudFE(add_features=p.pop('add_features')))]
    drop_v = p.pop('drop_v')
    if drop_v != 'none':
        steps.append(('select', DropCorrelatedV(float(drop_v))))
    steps.append(('model', lgb.LGBMClassifier(**p, subsample_freq=1, random_state=42, verbose=-1, n_jobs=-1)))
    return Pipeline(steps)

evaluate('B.9 LightGBM, stratified 5-fold (main CV)', make_lgb_pipe(B9_PARAMS), Step='D.1')
evaluate('B.9 LightGBM, TimeSeriesSplit (time check)', make_lgb_pipe(B9_PARAMS), cv=tscv, Step='D.1')
show('Table D.1b Same pipeline, stratified CV vs time check', pd.DataFrame(RESULTS[-2:]),
     'table_D_1b_cv_scheme.csv', precision=3)

# %% [markdown]
# **Observation:** The same model scores 0.717 on stratified folds but 0.534 when it is trained on older rows and scored on later ones. Part of the drop comes from fraud changing over time, and part from the first time folds having far fewer training rows (16,670 in fold 1). So the stratified score is an optimistic estimate for future transactions.

# %%
# D.2 Baseline pre-processing and many algorithms on the same stratified 5-fold CV (plan step 2)
# One factor changes at a time: here only the algorithm. No class weights or resampling yet (that is D.3).
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.base import ClassifierMixin

class CappedSVC(ClassifierMixin, BaseEstimator):
    """RBF SVM trained on at most max_rows rows of each training fold (stratified), as in B.5.
    The mixin comes first so scikit-learn 1.6 tags it as a classifier (otherwise the PR-AUC scorer fails)."""
    def __init__(self, max_rows=20000, C=1.0):
        self.max_rows = max_rows
        self.C = C
    def fit(self, X, y):
        if len(y) > self.max_rows:
            X, _, y, _ = train_test_split(X, y, train_size=self.max_rows, stratify=y, random_state=42)
        self.svc_ = SVC(kernel='rbf', C=self.C).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self
    def decision_function(self, X):
        return self.svc_.decision_function(X)
    def predict(self, X):
        return self.svc_.predict(X)

def model_frame(X):
    """Row-wise only (nothing is learned from the data): drop the ID and raw time, booleans to 0/1."""
    return X.drop(columns=['TransactionID', 'TransactionDT']).assign(has_identity=X['has_identity'].astype(int))

Xm_dev = model_frame(X_dev)
CAT = Xm_dev.select_dtypes('object').columns.tolist()
NUM = [c for c in Xm_dev.columns if c not in CAT]
LOW_CAT = [c for c in CAT if Xm_dev[c].nunique() <= 10]    # few levels -> one-hot
HIGH_CAT = [c for c in CAT if c not in LOW_CAT]             # many levels (email domains, devices) -> ordinal
AMT = ['TransactionAmt']

def linear_pre(scaler=StandardScaler, log_amt=False, num_impute='median'):
    """For LR, KNN, SVM, NB, MLP: impute, (log1p amount), scale numbers; one-hot few-level, ordinal many-level text."""
    num_steps = [('imp', SimpleImputer(strategy=num_impute))]
    parts = []
    if log_amt:
        parts.append(('amt', Pipeline([('imp', SimpleImputer(strategy='median')),
                                       ('log', FunctionTransformer(np.log1p)), ('sc', scaler())]), AMT))
    parts += [('num', Pipeline(num_steps + [('sc', scaler())]), [c for c in NUM if not (log_amt and c in AMT)]),
              ('low', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                                ('oh', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), LOW_CAT),
              ('high', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                                 ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
                                 ('sc', scaler())]), HIGH_CAT)]
    return ColumnTransformer(parts)

def tree_pre2():
    """For tree models: median for numbers, most frequent + ordinal codes for text. No scaling needed."""
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUM),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), CAT)])

ALGOS = {   # every setting written out, including the defaults that matter
    'Logistic Regression': (linear_pre, LogisticRegression(C=0.1, max_iter=2000)),
    'Gaussian Naive Bayes': (linear_pre, GaussianNB()),
    'KNN (k=15)': (linear_pre, KNeighborsClassifier(n_neighbors=15, weights='distance', n_jobs=-1)),
    'SVM (RBF, 20k rows per fold)': (linear_pre, CappedSVC(max_rows=20000, C=1.0)),   # scored with decision_function
    'MLP (128, 64)': (linear_pre, MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                                                early_stopping=True, max_iter=200, random_state=42)),
    'Decision Tree (depth 10)': (tree_pre2, DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=42)),
    'Random Forest': (tree_pre2, RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=42)),
    'HistGradientBoosting': (tree_pre2, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42)),
    'XGBoost': (tree_pre2, XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.9,
                                         colsample_bytree=0.5, tree_method='hist', eval_metric='aucpr',
                                         n_jobs=-1, random_state=42)),
    'LightGBM (default-like)': (tree_pre2, lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                                              random_state=42, verbose=-1, n_jobs=-1)),
}
# the ten CV runs take about 45 minutes, so a finished table is reused after a runtime restart
# (set RERUN_D2 = True to run them again)
RERUN_D2 = False
D2_FILE = MET_DIR / 'table_D_2_algorithms.csv'
if D2_FILE.exists() and not RERUN_D2:
    table_d2 = pd.read_csv(D2_FILE)
    RESULTS += table_d2.to_dict('records')
    print('Loaded the saved D.2 results from', D2_FILE.name)
else:
    start = len(RESULTS)
    for name, (pre, model) in ALGOS.items():
        evaluate(name, Pipeline([('pre', pre()), ('model', model)]), X=Xm_dev, Step='D.2')
    table_d2 = pd.DataFrame(RESULTS[start:]).sort_values('CV PR-AUC', ascending=False)
show('Table D.2 Ten algorithms on the same stratified 5-fold CV (development set)', table_d2,
     'table_D_2_algorithms.csv', precision=3)

# %%
# Figure D.0 The ten algorithms of Table D.2: validation score, spread over the folds, and training score
t = table_d2.sort_values('CV PR-AUC')
pos = np.arange(len(t))
fig, ax = plt.subplots(figsize=(7.5, 4.3))
ax.barh(pos, t['CV PR-AUC'], xerr=t['PR-AUC std'], color=GREEN, ecolor=DARK_GREEN, capsize=3, label='Validation folds (mean and std)')
ax.scatter(t['Train PR-AUC'], pos, color=PINK, marker='D', s=34, zorder=3, label='Training folds')
ax.axvline(y_dev.mean(), color='grey', ls='--', lw=1, label='Random guess (%.3f)' % y_dev.mean())
ax.set_yticks(pos, t['Config'])
ax.set_xlabel('PR-AUC')
ax.set_title('Figure D.0 Ten algorithms on the same 5 folds')
ax.legend(frameon=False, fontsize=8, loc='lower right')
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_D_0_algorithms.png', dpi=150)
plt.show()

# %% [markdown]
# **Observation:** The boosted trees lead: XGBoost 0.667, LightGBM 0.635 and HistGradientBoosting 0.626, against 0.423 for Logistic Regression. Logistic Regression has almost no gap between training and validation (0.04), so it underfits. Random Forest (gap 0.41) and KNN (0.56) overfit. Gaussian Naive Bayes (0.047) is barely above a random guess (0.035); its assumptions of normal and independent columns do not fit such skewed and repeated columns.

# %%
# D.2b How optimistic is a random split? The same LightGBM on one 80/20 split of the development set
# (a second view of the time check in D.1b; every choice in Appendix D is made with the stratified CV)
lgb_base = Pipeline([('pre', tree_pre2()), ('model', ALGOS['LightGBM (default-like)'][1])])
cut = int(len(y_dev) * 0.8)
splits = {'Random stratified 80/20 (train_test_split)':
              train_test_split(np.arange(len(y_dev)), test_size=0.2, stratify=y_dev, random_state=42),
          'Time-based 80/20 (oldest 80% to train)': (np.arange(cut), np.arange(cut, len(y_dev)))}
rows = []
for name, (a, b) in splits.items():
    p = clone(lgb_base).fit(Xm_dev.iloc[a], y_dev.iloc[a]).predict_proba(Xm_dev.iloc[b])[:, 1]
    yb = y_dev.iloc[b]
    rows.append({'Split': name, 'Validation rows': len(b), 'PR-AUC': average_precision_score(yb, p),
                 'ROC-AUC': roc_auc_score(yb, p), 'Accuracy (reported only)': ((p >= 0.5) == yb).mean()})
show('Table D.2b Random vs time-based single split, same model', pd.DataFrame(rows),
     'table_D_2b_random_vs_time.csv', precision=3)

# %% [markdown]
# **Observation:** One random 80/20 split gives 0.614 and one time-based split gives 0.477 for the same model. This agrees with D.1b: random splits make the model look better than it would be on future data.

# %%
# D.3 Class imbalance on the three best algorithms of D.2 (plan step 3)
# Every sampler sits inside an imblearn Pipeline, so it only resamples the training block of each fold;
# the validation block keeps its real 3.5% fraud rate (Week 4: split before oversampling).
# SMOTE: Chawla et al. (2002). Samplers: https://imbalanced-learn.org/stable/
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler, TomekLinks

pos_w = (y_dev == 0).sum() / (y_dev == 1).sum()

def weighted(model):
    """Same model with class weights switched on, or None if the model has no such option."""
    m = clone(model)
    keys = m.get_params()
    if 'scale_pos_weight' in keys:          # XGBoost, LightGBM
        return m.set_params(scale_pos_weight=pos_w)
    if 'class_weight' in keys:              # LR, trees, Random Forest, HistGradientBoosting
        return m.set_params(class_weight='balanced')
    return None

SAMPLERS = {'Random oversampling': RandomOverSampler(random_state=42), 'SMOTE': SMOTE(random_state=42),
            'Random undersampling': RandomUnderSampler(random_state=42), 'Tomek links': TomekLinks(n_jobs=-1)}
top3 = table_d2['Config'].head(3).tolist()
print('Three best algorithms from D.2:', top3)
# the CV runs of this step take a long time, so after a runtime restart the saved table is reused
# (set RERUN_SAVED = True to run them again)
RERUN_SAVED = globals().get('RERUN_SAVED', False)
SAVED_FILE = MET_DIR / 'table_D_3_imbalance.csv'
if SAVED_FILE.exists() and not RERUN_SAVED:
    table_d3 = pd.read_csv(SAVED_FILE)
    print('Loaded the saved results from', SAVED_FILE.name)
else:
    start = len(RESULTS)
    for name in top3:
        pre, model = ALGOS[name]
        base = table_d2.set_index('Config').loc[name].to_dict()   # 'None' = the D.2 run, not repeated
        RESULTS.append({**base, 'Config': name + ' | None', 'Step': 'D.3', 'Model': name, 'Imbalance': 'None'})
        wm = weighted(model)
        if wm is not None:
            evaluate(name + ' | Class weights', Pipeline([('pre', pre()), ('model', wm)]), X=Xm_dev,
                     Step='D.3', Model=name, Imbalance='Class weights')
        for sname, sampler in SAMPLERS.items():
            pipe = ImbPipeline([('pre', pre()), ('sampler', clone(sampler)), ('model', clone(model))])
            evaluate(name + ' | ' + sname, pipe, X=Xm_dev, Step='D.3', Model=name, Imbalance=sname)
    table_d3 = pd.DataFrame(RESULTS[start:])[['Model', 'Imbalance', 'CV PR-AUC', 'PR-AUC std', 'ROC-AUC',
                                              'Recall', 'Precision', 'F1', 'F2', 'Gap', 'Seconds']]
show('Table D.3 Six ways to handle the class imbalance (stratified 5-fold CV, 0.5 threshold for Recall/Precision/F1/F2)',
     table_d3, 'table_D_3_imbalance.csv', precision=3)

# %% [markdown]
# **Observation:** Resampling does not improve the ranking. For XGBoost, no treatment (0.667) and Tomek links (0.667) are best, SMOTE gives 0.659 and random undersampling 0.557. Undersampling raises recall to 0.81 at the 0.5 threshold, but precision falls to 0.17. Class weights and resampling mostly move the threshold, so I choose the threshold separately in D.9.

# %%
# D.4 Scaling and distribution for the scale-sensitive models (plan step 4)
# StandardScaler vs MinMaxScaler, with and without log1p(TransactionAmt) (Week 3/5: skewed amount).
# Tree models split on order, so they are left out here. StandardScaler without log is the D.2 run.
d2 = table_d2.set_index('Config')
# the CV runs of this step take a long time, so after a runtime restart the saved table is reused
# (set RERUN_SAVED = True to run them again)
RERUN_SAVED = globals().get('RERUN_SAVED', False)
SAVED_FILE = MET_DIR / 'table_D_4_scaling.csv'
if SAVED_FILE.exists() and not RERUN_SAVED:
    table_d4 = pd.read_csv(SAVED_FILE)
    print('Loaded the saved results from', SAVED_FILE.name)
else:
    start = len(RESULTS)
    for name in ['Logistic Regression', 'MLP (128, 64)', 'KNN (k=15)', 'SVM (RBF, 20k rows per fold)']:
        model = ALGOS[name][1]
        RESULTS.append({**d2.loc[name].to_dict(), 'Config': name + ' | Standard', 'Step': 'D.4',
                        'Model': name, 'Scaler': 'Standard', 'log1p amount': 'No'})
        settings = [(MinMaxScaler, 'MinMax', False), (StandardScaler, 'Standard', True), (MinMaxScaler, 'MinMax', True)]
        if name.startswith(('KNN', 'SVM')):
            settings = settings[:1]    # slow models: scaler comparison only
        for scaler, sname, log_amt in settings:
            evaluate(f"{name} | {sname}{' + log1p' if log_amt else ''}",
                     Pipeline([('pre', linear_pre(scaler=scaler, log_amt=log_amt)), ('model', model)]),
                     X=Xm_dev, Step='D.4', Model=name, Scaler=sname, **{'log1p amount': 'Yes' if log_amt else 'No'})
    table_d4 = pd.DataFrame(RESULTS[start:])[['Model', 'Scaler', 'log1p amount', 'CV PR-AUC', 'PR-AUC std',
                                              'ROC-AUC', 'Gap', 'Seconds']]
show('Table D.4 Scaling and log transform for scale-sensitive models (stratified 5-fold CV)', table_d4,
     'table_D_4_scaling.csv', precision=3)

# %% [markdown]
# **Observation:** `StandardScaler` beats `MinMaxScaler` for Logistic Regression (0.423 against 0.344), MLP (0.502 against 0.475) and KNN (0.444 against 0.330). A few very large values squeeze the rest of a column into a narrow range under min-max scaling. `log1p` on the amount changes little: +0.004 for Logistic Regression and nothing useful for the MLP.

# %%
# D.5 Missing values (plan step 5), one model held fixed: the LightGBM of D.2
# 45% of cells are empty and the gaps depend on ProductCD (MAR, section 2.3.1), so I compare:
# dropping very empty columns (3 thresholds), median, a constant plus missing flags, and leaving NaN
# for LightGBM, which learns its own direction for missing values (Ke et al., 2017).
# Dropping rows is not tried: almost every row has an empty cell (section 2.3.1).
from sklearn.compose import make_column_selector
NUMSEL, CATSEL = make_column_selector(dtype_exclude=object), make_column_selector(dtype_include=object)

class DropMissingCols(BaseEstimator, TransformerMixin):
    """Drops columns whose missing share in the training fold is above the threshold."""
    def __init__(self, threshold=0.9):
        self.threshold = threshold
    def fit(self, X, y=None):
        self.drop_ = X.columns[X.isna().mean() > self.threshold].tolist()
        return self
    def transform(self, X):
        return X.drop(columns=self.drop_)

def ordinal_cat():
    return Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                     ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))])

MISSING = {
    'Drop columns > 90% empty + median': lambda: Pipeline([('drop', DropMissingCols(0.9)), ('ct', ColumnTransformer(
        [('num', SimpleImputer(strategy='median'), NUMSEL), ('cat', ordinal_cat(), CATSEL)]))]),
    'Drop columns > 75% empty + median': lambda: Pipeline([('drop', DropMissingCols(0.75)), ('ct', ColumnTransformer(
        [('num', SimpleImputer(strategy='median'), NUMSEL), ('cat', ordinal_cat(), CATSEL)]))]),
    'Drop columns > 50% empty + median': lambda: Pipeline([('drop', DropMissingCols(0.5)), ('ct', ColumnTransformer(
        [('num', SimpleImputer(strategy='median'), NUMSEL), ('cat', ordinal_cat(), CATSEL)]))]),
    'Constant -999 + missing flags': lambda: ColumnTransformer(
        [('num', SimpleImputer(strategy='constant', fill_value=-999, add_indicator=True), NUMSEL),
         ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                           ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), CATSEL)]),
    'Leave NaN (LightGBM handles it)': lambda: ColumnTransformer(
        [('num', 'passthrough', NUMSEL),
         ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), CATSEL)]),
}
lgb_model = ALGOS['LightGBM (default-like)'][1]
# the CV runs of this step take a long time, so after a runtime restart the saved table is reused
# (set RERUN_SAVED = True to run them again)
RERUN_SAVED = globals().get('RERUN_SAVED', False)
SAVED_FILE = MET_DIR / 'table_D_5_missing.csv'
if SAVED_FILE.exists() and not RERUN_SAVED:
    table_d5 = pd.read_csv(SAVED_FILE)
    print('Loaded the saved results from', SAVED_FILE.name)
else:
    start = len(RESULTS)
    RESULTS.append({**d2.loc['LightGBM (default-like)'].to_dict(), 'Config': 'Median (D.2)', 'Step': 'D.5',
                    'Missing': 'Median for numbers, most frequent for text (D.2)'})
    for mname, pre in MISSING.items():
        evaluate(mname, Pipeline([('pre', pre()), ('model', lgb_model)]), X=Xm_dev, Step='D.5', Missing=mname)
    table_d5 = pd.DataFrame(RESULTS[start:])[['Missing', 'CV PR-AUC', 'PR-AUC std', 'ROC-AUC', 'Gap', 'Seconds']]
show('Table D.5 Ways to handle missing values, LightGBM held fixed (stratified 5-fold CV)', table_d5,
     'table_D_5_missing.csv', precision=3)
best_missing = table_d5.sort_values('CV PR-AUC', ascending=False)['Missing'].iloc[0]
print('Best missing-value setting:', best_missing)

# %% [markdown]
# **Observation:** Median, a constant with missing flags, and leaving the gaps empty all score between 0.634 and 0.636, so the way of filling gaps hardly matters for LightGBM. Dropping columns that are more than 75% or 50% empty lowers the score to 0.615 and 0.612, so those columns still carry information.

# %%
# D.6 Encoding and feature engineering (plan step 6), LightGBM held fixed, NaN left in place
# a) how to turn the many-level text columns into numbers: ordinal codes, one-hot (rare levels pooled),
#    frequency encoding; b) email domains grouped into providers (concept hierarchy, Week 3);
# c) the B.1 features (hour, day of week, log amount, cents, frequency and client aggregates),
#    all fitted on the training block of each fold only.
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replaces each text value with its share of the training fold (unseen values get 0)."""
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = {c: X[c].value_counts(normalize=True) for c in X.columns}
        return self
    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X[c].map(m).astype(float).fillna(0).values for c, m in self.maps_.items()])

class GroupEmail(BaseEstimator, TransformerMixin):
    """Concept hierarchy: 'gmail.com' -> 'google', 'yahoo.co.uk' -> 'yahoo', and so on (row-wise rule)."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        for c in ['P_emaildomain', 'R_emaildomain']:
            X[c] = X[c].str.split('.').str[0]
        return X

# FraudFE2: same class as C.1 (C.1 itself was not run), repeated so this cell runs on its own
class FraudFE2(FraudFE):
    D_COLS = ('D1', 'D2', 'D3', 'D4', 'D10', 'D11', 'D15')

    def _base(self, X):
        Xb = super()._base(X)
        if self.add_features:
            day = X['TransactionDT'] // 86400
            for c in self.D_COLS:
                Xb[c + 'n'] = day - X[c]
        return Xb

    def fit(self, X, y=None):
        super().fit(X, y)
        if self.add_features:
            g = self._base(X).groupby('uid')
            self.agg2_ = pd.concat([g['D15n'].agg(['mean', 'std']).add_prefix('uid_D15n_'),
                                    g['C13'].agg(['mean', 'std']).add_prefix('uid_C13_'),
                                    g['P_emaildomain'].nunique().rename('uid_email_n')], axis=1)
        return self

    def transform(self, X):
        Xt = super().transform(X)
        if self.add_features:
            extra = self.agg2_.reindex(self._base(X)['uid'].values)
            extra.index = Xt.index
            Xt = pd.concat([Xt, extra], axis=1)
        return Xt

nan_num = ('num', 'passthrough', NUMSEL)
ENCODING = {
    'Ordinal codes (D.5)': None,
    'One-hot, levels with < 20 rows pooled': lambda: ColumnTransformer([nan_num, ('cat', Pipeline([
        ('imp', SimpleImputer(strategy='constant', fill_value='missing')),
        ('oh', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20, sparse_output=False))]), CATSEL)]),
    'Frequency encoding': lambda: ColumnTransformer([nan_num, ('cat', Pipeline([
        ('imp', SimpleImputer(strategy='constant', fill_value='missing')), ('freq', FrequencyEncoder())]), CATSEL)]),
    'Email domains grouped + ordinal': lambda: Pipeline([('grp', GroupEmail()), ('ct', MISSING['Leave NaN (LightGBM handles it)']())]),
}
# the CV runs of this step take a long time, so after a runtime restart the saved table is reused
# (set RERUN_SAVED = True to run them again)
RERUN_SAVED = globals().get('RERUN_SAVED', False)
SAVED_FILE = MET_DIR / 'table_D_6_encoding_fe.csv'
if SAVED_FILE.exists() and not RERUN_SAVED:
    table_d6 = pd.read_csv(SAVED_FILE)
    print('Loaded the saved results from', SAVED_FILE.name)
else:
    start = len(RESULTS)
    for ename, pre in ENCODING.items():
        if pre is None:
            RESULTS.append({**pd.DataFrame(RESULTS).set_index('Config').loc['Leave NaN (LightGBM handles it)'].to_dict(),
                            'Config': ename, 'Step': 'D.6', 'Setting': ename})
            continue
        evaluate(ename, Pipeline([('pre', pre()), ('model', lgb_model)]), X=Xm_dev, Step='D.6', Setting=ename)

    # feature engineering: FraudFE from B.1 keeps NaN and passes text as pandas categories to LightGBM
    evaluate('Native categories, no new features', Pipeline([('fe', FraudFE(add_features=False)), ('model', lgb_model)]),
             Step='D.6', Setting='Native categories, no new features')
    evaluate('Native categories + B.1 features', Pipeline([('fe', FraudFE(add_features=True)), ('model', lgb_model)]),
             Step='D.6', Setting='Native categories + B.1 features (time, amount, frequency, client aggregates)')
    evaluate('Native categories + FraudFE v2 features', Pipeline([('fe', FraudFE2(add_features=True)), ('model', lgb_model)]),
             Step='D.6', Setting='Native categories + C.1 features (v1 + D columns as dates, more client aggregates)')
    table_d6 = pd.DataFrame(RESULTS[start:])[['Setting', 'CV PR-AUC', 'PR-AUC std', 'ROC-AUC', 'Gap', 'Seconds']]
show('Table D.6 Encoding and feature engineering, LightGBM held fixed (stratified 5-fold CV)', table_d6,
     'table_D_6_encoding_fe.csv', precision=3)

# %% [markdown]
# **Observation:** The encodings differ by less than 0.01 (0.636 to 0.643), which is inside one standard deviation. The new features help more: the C.1 set (D columns as dates and client aggregates) reaches 0.659, against 0.643 without new features.

# %%
# D.7 Feature selection (plan step 7), LightGBM and the best feature set of D.6 held fixed
# Every selector is fitted inside the pipeline, so it only sees the training block of each fold.
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif, SelectFromModel

fe_rows = table_d6[table_d6['Setting'].str.startswith('Native')].sort_values('CV PR-AUC', ascending=False)
FE_CHOICE = {'Native categories, no new features': lambda: FraudFE(add_features=False),
             'Native categories + B.1 features': lambda: FraudFE(add_features=True),
             'Native categories + C.1 features': lambda: FraudFE2(add_features=True)}
fe_name = next(k for k in FE_CHOICE if fe_rows['Setting'].iloc[0].startswith(k))
make_fe = FE_CHOICE[fe_name]
print('Feature set from D.6:', fe_name)

CATS = make_column_selector(dtype_include='category')
V_COLS = make_column_selector(pattern=r'^V\d+$')
OTHER_NUM = make_column_selector(pattern=r'^(?!V\d+$)', dtype_exclude='category')
def float_median():
    """bool/int/float columns -> float, then median for the gaps."""
    return Pipeline([('float', FunctionTransformer(lambda X: X.astype('float32'))),
                     ('imp', SimpleImputer(strategy='median'))])

def to_numeric():
    """Median for numbers and ordinal codes for text, so every selector gets a full numeric table."""
    return ColumnTransformer([('num', float_median(), make_column_selector(dtype_exclude='category')),
                              ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,
                                                     encoded_missing_value=-1), CATS)])
def pca_v(n=30):
    """339 V columns -> 30 principal components (scaled first); other columns unchanged."""
    return ColumnTransformer([('v', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                                              ('pca', PCA(n_components=n, random_state=42))]), V_COLS),
                              ('num', float_median(), OTHER_NUM),
                              ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,
                                                     encoded_missing_value=-1), CATS)])
K = 150
SELECTION = {
    'No selection (all columns)': lambda: [('num', to_numeric())],
    'Drop V with |r| > 0.9': lambda: [('drop', DropCorrelatedV(0.9)), ('num', to_numeric())],
    'PCA: V columns -> 30 components': lambda: [('pca', pca_v(30))],
    f'chi2, best {K}': lambda: [('num', to_numeric()), ('mm', MinMaxScaler()), ('sel', SelectKBest(chi2, k=K))],
    f'Mutual information, best {K}': lambda: [('num', to_numeric()),
                                              ('sel', SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=42), k=K))],
    f'LightGBM importance, top {K}': lambda: [('num', to_numeric()), ('sel', SelectFromModel(
        lgb.LGBMClassifier(n_estimators=200, random_state=42, verbose=-1, n_jobs=-1), max_features=K, threshold=-np.inf))],
    'L1 logistic regression (Lasso idea, Week 9)': lambda: [('num', to_numeric()), ('sc', StandardScaler()),
        ('sel', SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', C=0.05)))],
}
# the CV runs of this step take a long time, so after a runtime restart the saved table is reused
# (set RERUN_SAVED = True to run them again)
RERUN_SAVED = globals().get('RERUN_SAVED', False)
SAVED_FILE = MET_DIR / 'table_D_7_selection.csv'
if SAVED_FILE.exists() and not RERUN_SAVED:
    table_d7 = pd.read_csv(SAVED_FILE)
    print('Loaded the saved results from', SAVED_FILE.name)
else:
    start = len(RESULTS)
    for sname, steps in SELECTION.items():
        evaluate(sname, Pipeline([('fe', make_fe())] + steps() + [('model', lgb_model)]), Step='D.7', Selection=sname)
    table_d7 = pd.DataFrame(RESULTS[start:])[['Selection', 'CV PR-AUC', 'PR-AUC std', 'ROC-AUC', 'Gap', 'Seconds']]
show('Table D.7 Feature selection, LightGBM held fixed (stratified 5-fold CV)', table_d7,
     'table_D_7_selection.csv', precision=3)

# %% [markdown]
# **Observation:** Dropping V columns that repeat each other gives the best score (0.652 against 0.645 with all columns), just above my 0.005 rule. Keeping only 150 columns by chi2 (0.569) or mutual information (0.552) loses a lot, because these tests look at one column at a time. These scores are lower than the 0.659 in D.6 because every selector here needs gaps filled with the median and text as ordinal codes.

# %%
# D.8 Hyperparameter tuning (plan step 8): RandomizedSearchCV, then GridSearchCV around the best point
# (Lab 10; https://scikit-learn.org/stable/modules/grid_search.html). cv = the same stratified 5-fold CV, scoring = PR-AUC, return_train_score to watch overfitting.
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from scipy.stats import loguniform, randint, uniform

# selection step from D.7: kept only if it beats 'no selection' by at least 0.005 PR-AUC
d7 = table_d7.set_index('Selection')['CV PR-AUC']
best_sel = d7.drop('No selection (all columns)').idxmax()
use_sel = d7[best_sel] - d7['No selection (all columns)'] >= 0.005
print('Selection kept:', best_sel if use_sel else 'none (native NaN and categories, all columns)')

def final_pipe(**lgb_params):
    steps = [('fe', make_fe())] + (SELECTION[best_sel]() if use_sel else [])
    params = dict(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
    params.update(lgb_params)
    return Pipeline(steps + [('model', lgb.LGBMClassifier(**params))])

before = evaluate('Before tuning (D.6/D.7 setting)', final_pipe(), Step='D.8')

space = {'model__n_estimators': randint(200, 1500), 'model__learning_rate': loguniform(0.01, 0.1),
         'model__num_leaves': randint(15, 256), 'model__min_child_samples': randint(10, 300),
         'model__subsample': uniform(0.5, 0.5), 'model__subsample_freq': [1],
         'model__colsample_bytree': uniform(0.2, 0.6), 'model__reg_lambda': loguniform(1e-3, 30),
         'model__scale_pos_weight': [1, 3, 10, pos_w]}   # 1 = no class weights, pos_w = fully balanced
# The randomized search (25 settings x 5 folds) takes hours, so its saved table is reused after a runtime restart.
# The grid below starts from the best saved row (CV PR-AUC 0.7348). Set RERUN_SEARCH = True to search again.
RERUN_SEARCH = False
if RERUN_SEARCH:
    t = time.time()
    rs = RandomizedSearchCV(final_pipe(), space, n_iter=25, cv=skf, scoring='average_precision',
                            return_train_score=True, random_state=42, n_jobs=1, verbose=1).fit(X_dev, y_dev)
    print('Randomized search: %.3f in %d s' % (rs.best_score_, time.time() - t), rs.best_params_)
    cvres = pd.DataFrame(rs.cv_results_).sort_values('rank_test_score')
    cvres[['mean_test_score', 'std_test_score', 'mean_train_score', 'params']].to_csv(MET_DIR / 'table_D_8_random_search.csv', index=False)
    bp = rs.best_params_
else:
    bp = {'model__colsample_bytree': 0.599553413970498, 'model__learning_rate': 0.03902094543855432,
          'model__min_child_samples': 223, 'model__n_estimators': 1160, 'model__num_leaves': 241,
          'model__reg_lambda': 0.0034311360623895345, 'model__scale_pos_weight': 3,
          'model__subsample': 0.9244569121330419, 'model__subsample_freq': 1}

# small grid around the best random point: learning rate and leaves x {0.7, 1, 1.4}
grid = {k: [v] for k, v in bp.items()}
grid['model__learning_rate'] = [bp['model__learning_rate'] * f for f in (0.7, 1, 1.4)]
grid['model__num_leaves'] = sorted({max(8, int(bp['model__num_leaves'] * f)) for f in (0.7, 1, 1.4)})
# One GridSearchCV per combination (same folds and scores as one big grid), saved to Drive after each one,
# so a lost connection does not lose the finished combinations.
from sklearn.model_selection import ParameterGrid
import json
GRID_FILE = MET_DIR / 'table_D_8_grid.csv'
grid_rows = pd.read_csv(GRID_FILE).to_dict('records') if GRID_FILE.exists() else []
combos = list(ParameterGrid(grid))
for params in combos[len(grid_rows):]:
    t = time.time()
    g1 = GridSearchCV(final_pipe(), {k: [v] for k, v in params.items()}, cv=skf, scoring='average_precision',
                      return_train_score=True, refit=False, n_jobs=1).fit(X_dev, y_dev)
    res = g1.cv_results_
    grid_rows.append({'learning_rate': params['model__learning_rate'], 'num_leaves': params['model__num_leaves'],
                      'CV PR-AUC': res['mean_test_score'][0], 'PR-AUC std': res['std_test_score'][0],
                      'Train PR-AUC': res['mean_train_score'][0], 'Seconds': round(time.time() - t)})
    pd.DataFrame(grid_rows).to_csv(GRID_FILE, index=False)
    print('%d of %d' % (len(grid_rows), len(combos)), grid_rows[-1])
best_i = int(np.argmax([r['CV PR-AUC'] for r in grid_rows]))
best_params = combos[best_i]
print('Grid search best: %.4f +/- %.4f' % (grid_rows[best_i]['CV PR-AUC'], grid_rows[best_i]['PR-AUC std']), best_params)
TUNED = {k.replace('model__', ''): v for k, v in best_params.items()}
(MET_DIR / 'best_params_D_8.json').write_text(json.dumps(
    {'best_params_': best_params, 'CV PR-AUC': grid_rows[best_i]['CV PR-AUC'],
     'PR-AUC std': grid_rows[best_i]['PR-AUC std']}, indent=2))
after = evaluate('After tuning (Randomized + Grid)', final_pipe(**TUNED), Step='D.8')

show('Table D.8 LightGBM before and after tuning (stratified 5-fold CV)', pd.DataFrame([before, after])[
     ['Config', 'CV PR-AUC', 'PR-AUC std', 'Train PR-AUC', 'Gap', 'ROC-AUC', 'Recall', 'Precision', 'F1', 'F2']],
     'table_D_8_tuning.csv', precision=3)

# Lab 10 style grid on the linear baseline as well: C of Logistic Regression
LR_FILE = MET_DIR / 'table_D_8b_lr_grid.csv'
if LR_FILE.exists() and not RERUN_SEARCH:
    table_d8b = pd.read_csv(LR_FILE)
else:
    lr_gs = GridSearchCV(Pipeline([('pre', linear_pre()), ('model', LogisticRegression(max_iter=2000))]),
                         {'model__C': [0.001, 0.01, 0.1, 1, 10], 'model__class_weight': [None, 'balanced']},
                         cv=skf, scoring='average_precision', return_train_score=True, n_jobs=1).fit(Xm_dev, y_dev)
    table_d8b = pd.DataFrame(lr_gs.cv_results_)[['param_model__C', 'param_model__class_weight', 'mean_test_score',
                                                 'std_test_score', 'mean_train_score']].sort_values('mean_test_score', ascending=False)
show('Table D.8b Grid search for Logistic Regression (stratified 5-fold CV)', table_d8b,
     'table_D_8b_lr_grid.csv', precision=3)

# %% [markdown]
# **Observation:** Tuning raises CV PR-AUC from 0.652 to 0.737. Most of the gain comes from the random search (0.735); the grid around it adds only 0.002, which is inside the noise. The best grid point is on the edge (highest learning rate, fewest leaves), so a wider grid might still find a little more. Training PR-AUC is 1.000, so the model overfits, and D.8d tests ways to reduce that.

# %%
# D.8c The same tuning for XGBoost, the best untuned model of D.2, so both boosters get a fair chance
# (added after D.8). Same features, same V-column filter, same 5 folds, same metric and seed as LightGBM.
# Development rows only: the hold-out is not used here.
from sklearn.model_selection import ParameterSampler, GridSearchCV
from scipy.stats import loguniform, randint, uniform
import json

def xgb_pipe(**xgb_params):
    steps = [('fe', make_fe())] + SELECTION[best_sel]()
    params = dict(tree_method='hist', eval_metric='aucpr', n_jobs=-1, random_state=42)
    params.update(xgb_params)
    return Pipeline(steps + [('model', XGBClassifier(**params))])

xgb_space = {'n_estimators': randint(200, 1500), 'learning_rate': loguniform(0.01, 0.1),
             'max_depth': randint(4, 13), 'min_child_weight': loguniform(1, 30),
             'subsample': uniform(0.5, 0.5), 'colsample_bytree': uniform(0.2, 0.6),
             'reg_lambda': loguniform(1e-3, 30), 'scale_pos_weight': [1, 3, 10, pos_w]}
# every finished setting is saved, so the search can stop and continue at any point
XGB_FILE = MET_DIR / 'table_D_8c_xgb_search.csv'
N_XGB = 25
xgb_rows = pd.read_csv(XGB_FILE).to_dict('records') if XGB_FILE.exists() else []
for p in list(ParameterSampler(xgb_space, n_iter=N_XGB, random_state=42))[len(xgb_rows):]:
    t = time.time()
    r = GridSearchCV(xgb_pipe(), {'model__' + k: [v] for k, v in p.items()}, cv=skf, scoring='average_precision',
                     return_train_score=True, refit=False, n_jobs=1).fit(X_dev, y_dev).cv_results_
    xgb_rows.append({'CV PR-AUC': r['mean_test_score'][0], 'PR-AUC std': r['std_test_score'][0],
                     'Train PR-AUC': r['mean_train_score'][0], 'Seconds': round(time.time() - t),
                     'params': json.dumps({k: (v.item() if hasattr(v, 'item') else v) for k, v in p.items()})})
    pd.DataFrame(xgb_rows).to_csv(XGB_FILE, index=False)
    print('%d of %d | CV PR-AUC %.4f +/- %.4f | %d s' % (len(xgb_rows), N_XGB, xgb_rows[-1]['CV PR-AUC'],
                                                       xgb_rows[-1]['PR-AUC std'], xgb_rows[-1]['Seconds']))
best_xgb = max(xgb_rows, key=lambda r: r['CV PR-AUC'])
print('Best XGBoost: %.4f +/- %.4f' % (best_xgb['CV PR-AUC'], best_xgb['PR-AUC std']), best_xgb['params'])

# %% [markdown]
# **Observation:** After a search over 25 settings, XGBoost reaches 0.723 (std 0.014), below the tuned LightGBM at 0.737 (std 0.012). XGBoost was better before tuning (Figure D.0), so tuning changes the order. The two searches were not the same size, because LightGBM also had a grid search.

# %%
# D.8d Do other versions of the tuned model do better? (same 5 folds, same metric, development rows only)
# a) empty cells and text columns left as they are for LightGBM, instead of median and ordinal codes;
# b) less overfitting (train PR-AUC is 1.000): fewer trees, smaller trees, stronger regularisation;
# c) the average of the two tuned boosters (soft voting).
from sklearn.ensemble import VotingClassifier

def lgb_native(steps=(), **changes):
    return Pipeline([('fe', make_fe()), *steps,
                     ('model', lgb.LGBMClassifier(**{**TUNED, **changes}, random_state=42, verbose=-1, n_jobs=-1))])

def average_of_two():
    lgb_part = lgb.LGBMClassifier(**TUNED, random_state=42, verbose=-1, n_jobs=-1)
    xgb_part = xgb_pipe(**json.loads(best_xgb['params'])).named_steps['model']
    return Pipeline([('fe', make_fe())] + SELECTION[best_sel]() +
                    [('model', VotingClassifier([('lgb', lgb_part), ('xgb', xgb_part)], voting='soft'))])

VARIANTS = {
    'Native NaN and categories, V filter': lambda: lgb_native([('drop', DropCorrelatedV(0.9))]),
    'Native NaN and categories, all columns': lambda: lgb_native(),
    'Fewer trees (400 instead of 1,160)': lambda: final_pipe(**{**TUNED, 'n_estimators': 400}),
    'Smaller trees (63 leaves)': lambda: final_pipe(**{**TUNED, 'num_leaves': 63}),
    'Stronger regularisation (L2 = 10, 30% of columns per tree)': lambda: final_pipe(
        **{**TUNED, 'reg_lambda': 10, 'colsample_bytree': 0.3}),
    'Average of tuned LightGBM and tuned XGBoost': average_of_two,
}
# each finished version is saved, so the cell can stop and continue at any point
ALT_FILE = MET_DIR / 'table_D_8d_variants.csv'
alt_rows = pd.read_csv(ALT_FILE).to_dict('records') if ALT_FILE.exists() else []
finished = {r['Config'] for r in alt_rows}
for name, build in VARIANTS.items():
    if name not in finished:
        alt_rows.append(evaluate(name, build(), Step='D.8d'))
        pd.DataFrame(alt_rows).to_csv(ALT_FILE, index=False)
table_d8d = pd.concat([pd.DataFrame([after]), pd.DataFrame(alt_rows)]).sort_values('CV PR-AUC', ascending=False)
show('Table D.8d Other versions of the tuned model (stratified 5-fold CV)', table_d8d[
     ['Config', 'CV PR-AUC', 'PR-AUC std', 'Train PR-AUC', 'Gap', 'ROC-AUC', 'Recall', 'Precision', 'F1', 'F2', 'Seconds']],
     precision=3)
# the TimeSeriesSplit check of D.9, kept as a file for the report
time_check = [r for r in RESULTS if r['Config'] == 'Final setting, TimeSeriesSplit (time check)']
if time_check:
    pd.DataFrame(time_check[-1:]).to_csv(MET_DIR / 'table_D_9_time_check.csv', index=False)

# %% [markdown]
# **Observation:** No variant is clearly better than the tuned model (0.737). Native handling of missing values and categories gives 0.738 with the V filter, a difference well inside the noise. Smaller trees, stronger regularisation and fewer trees reduce the score to between 0.718 and 0.722, so they do not help even though the training score is 1.000. Averaging LightGBM and XGBoost gives 0.731.

# %%
# D.8e Final choice, made on the development rows only
# 1) The tuned LightGBM (D.8) or the tuned XGBoost (D.8c): the higher CV PR-AUC wins.
# 2) A version from D.8d replaces it only if it is at least 0.005 better (the same rule as in D.7).
# 3) The average of 5 random seeds is kept only if it is at least 0.005 better and wins in 4 of 5 folds.
class SeedAverage(ClassifierMixin, BaseEstimator):
    """Fits the same model with several random seeds and averages the fraud probabilities."""
    def __init__(self, model=None, seeds=(42, 1, 2, 3, 4)):
        self.model = model
        self.seeds = seeds
    def fit(self, X, y):
        self.models_ = []
        for seed in self.seeds:
            m = clone(self.model)
            m.set_params(**{k: seed for k in m.get_params() if k.endswith('random_state')})
            self.models_.append(m.fit(X, y))
        self.classes_ = self.models_[0].classes_
        return self
    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

best_xgb_params = json.loads(best_xgb['params'])
BUILD = {'Tuned LightGBM': lambda: final_pipe(**TUNED), 'Tuned XGBoost': lambda: xgb_pipe(**best_xgb_params), **VARIANTS}
cv_score = {'Tuned LightGBM': after['CV PR-AUC'], 'Tuned XGBoost': best_xgb['CV PR-AUC'],
            **{r['Config']: r['CV PR-AUC'] for r in alt_rows}}
final_name = max(['Tuned LightGBM', 'Tuned XGBoost'], key=cv_score.get)
best_version = max(VARIANTS, key=cv_score.get)
if cv_score[best_version] - cv_score[final_name] >= 0.005:
    final_name = best_version
print('Best single setting:', final_name, '| CV PR-AUC %.4f' % cv_score[final_name])

# one seed against the average of five, fold by fold; the out-of-fold predictions are reused in D.9
t = time.time()
base_pipe = BUILD[final_name]()
seed_pipe = Pipeline(base_pipe.steps[:-1] + [('model', SeedAverage(base_pipe[-1]))])
SEEDS_FILE, OOF_FILE = MET_DIR / 'table_D_8e_seeds.csv', MET_DIR / 'oof_final.npy'
if SEEDS_FILE.exists() and OOF_FILE.exists():   # takes about 20 minutes, so a finished run is reused after a restart
    table_d8e, oof_one, oof_five = pd.read_csv(SEEDS_FILE), None, None
    print('Loaded the saved results from', SEEDS_FILE.name)
else:
    oof_one, oof_five, fold_rows = np.zeros(len(y_dev)), np.zeros(len(y_dev)), []
    for k, (a, b) in enumerate(skf.split(X_dev, y_dev), 1):
        fitted = clone(seed_pipe).fit(X_dev.iloc[a], y_dev.iloc[a])
        Xb = fitted[:-1].transform(X_dev.iloc[b])
        oof_one[b] = fitted[-1].models_[0].predict_proba(Xb)[:, 1]
        oof_five[b] = fitted[-1].predict_proba(Xb)[:, 1]
        fold_rows.append({'Fold': k, 'One seed': average_precision_score(y_dev.iloc[b], oof_one[b]),
                          'Average of 5 seeds': average_precision_score(y_dev.iloc[b], oof_five[b])})
        print(fold_rows[-1], '| %d s' % (time.time() - t))
    table_d8e = pd.DataFrame(fold_rows)
show('Table D.8e One seed against the average of 5 seeds (CV PR-AUC per fold)', table_d8e, 'table_D_8e_seeds.csv', precision=4)
gain5 = table_d8e['Average of 5 seeds'] - table_d8e['One seed']
use_seeds = gain5.mean() >= 0.005 and (gain5 > 0).sum() >= 4
FINAL = seed_pipe if use_seeds else base_pipe
OOF_FINAL = np.load(OOF_FILE) if oof_one is None else (oof_five if use_seeds else oof_one)
np.save(OOF_FILE, OOF_FINAL)
final_cv = table_d8e['Average of 5 seeds' if use_seeds else 'One seed']
FINAL_NAME = final_name + (', average of 5 seeds' if use_seeds else '')
print('Final model:', FINAL_NAME, '| CV PR-AUC %.4f +/- %.4f' % (final_cv.mean(), final_cv.std(ddof=0)))
(MET_DIR / 'final_model_D_8e.json').write_text(json.dumps(
    {'model': FINAL_NAME, 'CV PR-AUC': final_cv.mean(), 'PR-AUC std': final_cv.std(ddof=0),
     'parameters': {k: v for k, v in base_pipe[-1].get_params().items() if isinstance(v, (int, float, str))}}, indent=2))

# %% [markdown]
# **Observation:** The final model is the tuned LightGBM from D.8. Averaging five seeds adds 0.0028 to CV PR-AUC, which is below the 0.005 I required before accepting a more complex model, so I keep one seed.

# %%
# D.9 Decision threshold chosen on out-of-fold predictions (plan step 9)
# Each development row is scored by the model of the fold that did not train on it, so the threshold is
# picked without touching the hold-out. Three rules: best F1, best F2 (recall counts twice as much,
# missing fraud is worse than a false alarm), and lowest cost (assumption: a missed fraud costs its
# amount, every alert costs a $5 review; the dataset has no real cost data).
from sklearn.metrics import precision_recall_curve
oof = OOF_FINAL   # out-of-fold predictions of the final model from D.8e
print(FINAL_NAME, '| OOF PR-AUC %.3f' % average_precision_score(y_dev, oof))

prec, rec, thr = precision_recall_curve(y_dev, oof)
p, r = prec[:-1], rec[:-1]
f1 = 2 * p * r / (p + r + 1e-12)
f2 = 5 * p * r / (4 * p + r + 1e-12)
amt, yv = X_dev['TransactionAmt'].values, y_dev.values
REVIEW_COST = 5
grid = np.round(np.arange(0.01, 0.96, 0.01), 2)
cost = np.array([amt[(oof < g) & (yv == 1)].sum() + REVIEW_COST * (oof >= g).sum() for g in grid])
THRESHOLDS = {'Best F1': float(thr[f1.argmax()]), 'Best F2': float(thr[f2.argmax()]),
              f'Lowest cost (${REVIEW_COST} per review)': float(grid[cost.argmin()]), 'Default 0.5': 0.5}
rows = []
for name, th in THRESHOLDS.items():
    pred = oof >= th
    tp, fp, fn = (pred & (yv == 1)).sum(), (pred & (yv == 0)).sum(), (~pred & (yv == 1)).sum()
    rows.append({'Rule': name, 'Threshold': th, 'Recall': tp / (tp + fn), 'Precision': tp / max(tp + fp, 1),
                 'F1': 2 * tp / (2 * tp + fp + fn), 'F2': 5 * tp / (5 * tp + 4 * fn + fp),
                 'Alerts': int(pred.sum()), 'Fraud $ caught %': amt[pred & (yv == 1)].sum() / amt[yv == 1].sum() * 100})
table_d9 = pd.DataFrame(rows)
show('Table D.9 Decision thresholds chosen on out-of-fold predictions (development set only)', table_d9,
     'table_D_9_thresholds.csv', precision=3)
THRESHOLD = THRESHOLDS['Best F2']   # main rule: catching fraud matters more than a few extra reviews
print('Threshold used in D.10:', round(THRESHOLD, 4))

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(rec, prec, color=GREEN, lw=2, label='Out-of-fold (PR-AUC %.3f)' % average_precision_score(y_dev, oof))
ax.axhline(y_dev.mean(), color=PINK, ls='--', lw=1.5, label='Random guess (%.3f)' % y_dev.mean())
for (name, th), mk in zip(list(THRESHOLDS.items())[:3], ['o', 's', 'D']):
    k = np.abs(np.r_[thr, 1.0] - th).argmin()
    ax.scatter(rec[k], prec[k], s=80, marker=mk, color=DARK_PINK, zorder=3, label='%s (%.4f)' % (name, th))
ax.set_xlabel('Recall (share of fraud caught)')
ax.set_ylabel('Precision (share of alerts that are fraud)')
ax.set_title('Figure D.1 Precision-recall curve, out-of-fold (development set)')
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_D_1_pr_curve_oof.png', dpi=150)
plt.show()

# extra time check of the final setting (not used for any choice)
time_row = evaluate('Final setting, TimeSeriesSplit (time check)', FINAL, cv=tscv, Step='D.9')
pd.DataFrame([time_row]).to_csv(MET_DIR / 'table_D_9_time_check.csv', index=False)

# %% [markdown]
# **Observation:** The default threshold 0.5 misses almost half of the frauds (recall 0.521). I use the threshold with the best F2 (0.0018), because a missed fraud costs more than a review. It catches 72.3% of the frauds and 63.7% of the fraud value, but only 58.5% of the 4,326 alerts are real fraud. The threshold is very low because the scores are not calibrated probabilities. With time-ordered folds the same setting reaches only 0.549, so the random folds give an optimistic picture of future performance.

# %%
# D.10 Final evaluation on the new hold-out set, run ONCE (plan step 10)
# Every choice above was made on the development set only. Switch RUN_FINAL to True after D.9.
# Run once on 23 December 2026, then locked again. The output below is from that single run.
RUN_FINAL = False
if not RUN_FINAL:
    print('Hold-out not used yet. Set RUN_FINAL = True and run this cell once.')
else:
    from sklearn.metrics import confusion_matrix, classification_report, f1_score
    final_model = clone(FINAL).fit(X_dev, y_dev)
    proba = final_model.predict_proba(X_ho)[:, 1]
    yh = y_ho.values
    # saved at once, so every number and figure below can be rebuilt without scoring the hold-out again
    pd.DataFrame({'TransactionID': hold['TransactionID'].values, 'isFraud': yh, 'proba': proba}).to_csv(
        MET_DIR / 'table_D_10_predictions.csv', index=False)
    ho_pr, ho_roc = average_precision_score(yh, proba), roc_auc_score(yh, proba)
    # 95% bootstrap interval: resample the hold-out rows 1,000 times
    rng = np.random.default_rng(42)
    boot = [average_precision_score(yh[i], proba[i]) for i in (rng.integers(0, len(yh), len(yh)) for _ in range(1000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pred = (proba >= THRESHOLD).astype(int)
    cm = confusion_matrix(yh, pred)
    amt_ho = X_ho['TransactionAmt'].values
    show('Table D.10 Final model on the new hold-out set (50,000 unseen rows, run once)', pd.DataFrame([{
        'Hold-out PR-AUC': ho_pr, '95% CI low': lo, '95% CI high': hi, 'ROC-AUC': ho_roc,
        'CV PR-AUC (D.8e)': final_cv.mean(), 'Threshold (best F2 on OOF)': THRESHOLD,
        'Recall': cm[1, 1] / cm[1].sum(), 'Precision': cm[1, 1] / max(cm[:, 1].sum(), 1),
        'F1': f1_score(yh, pred), 'F2': fbeta_score(yh, pred, beta=2),
        'TP': int(cm[1, 1]), 'FP': int(cm[0, 1]), 'FN': int(cm[1, 0]), 'TN': int(cm[0, 0]),
        'Fraud $ caught %': amt_ho[(pred == 1) & (yh == 1)].sum() / amt_ho[yh == 1].sum() * 100, 'Fraud caught': f'{cm[1, 1]} of {cm[1].sum()}', 'False alarms': int(cm[0, 1]),
        'Accuracy (reported only)': (pred == yh).mean()}]), 'table_D_10_holdout.csv', precision=3)
    print(classification_report(yh, pred, digits=3))

    # Figure D.2 Confusion matrix
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list('mint_pink', [LIGHT_GREEN, PINK]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13,
                    color='white' if cm[i, j] > cm.max() / 2 else DARK_GREEN)
    ax.set_xticks([0, 1], ['Predicted legit', 'Predicted fraud'])
    ax.set_yticks([0, 1], ['Actual legit', 'Actual fraud'])
    ax.set_title('Figure D.2 Confusion matrix (hold-out, threshold %.4f)' % THRESHOLD)
    plt.tight_layout(); plt.savefig(FIG_DIR / 'fig_D_2_confusion_holdout.png', dpi=150); plt.show()

    # Figure D.3 ROC and PR curves on the hold-out
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(yh, proba)
    ph, rh, _ = precision_recall_curve(yh, proba)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color=GREEN, lw=2, label='ROC-AUC %.3f' % ho_roc)
    axes[0].plot([0, 1], [0, 1], color=PINK, ls='--')
    axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate'); axes[0].legend(frameon=False)
    axes[1].plot(rh, ph, color=GREEN, lw=2, label='PR-AUC %.3f' % ho_pr)
    axes[1].axhline(yh.mean(), color=PINK, ls='--', label='Random guess %.3f' % yh.mean())
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].legend(frameon=False)
    fig.suptitle('Figure D.3 ROC and precision-recall curves on the hold-out set', color=DARK_GREEN)
    plt.tight_layout(); plt.savefig(FIG_DIR / 'fig_D_3_roc_pr_holdout.png', dpi=150); plt.show()

    # Figure D.4 Permutation importance (Breiman, 2001): drop in PR-AUC when one column is shuffled,
    # on 10,000 hold-out rows, for the 20 columns with the highest gain in the trees
    def gain_of(model):
        """Share of the total gain per column, averaged over the parts of an ensemble."""
        parts = getattr(model, 'models_', None) or getattr(model, 'estimators_', None)
        if parts:
            return np.mean([gain_of(m) for m in parts], axis=0)
        g = model.booster_.feature_importance('gain') if hasattr(model, 'booster_') else model.feature_importances_
        return g / g.sum()
    Xs = X_ho.sample(10000, random_state=42); ys = y_ho.loc[Xs.index].values
    Xt = final_model[:-1].transform(Xs)
    is_table = isinstance(Xt, pd.DataFrame)
    if not is_table:   # the pre-processing step returns a plain array, so the column names are put back (numbers, then text)
        names = [c for _, _, group in final_model.named_steps['num'].transformers_[:2] for c in group]
        Xt = pd.DataFrame(Xt, columns=names)
    score = lambda T: average_precision_score(ys, final_model[-1].predict_proba(T if is_table else T.values)[:, 1])
    gain = pd.Series(gain_of(final_model[-1]), index=Xt.columns).sort_values(ascending=False)
    base = score(Xt)
    perm = {}
    cols = gain.index[:20]
    for c in cols:
        drops = []
        for rep in range(3):
            Xp = Xt.copy(); Xp[c] = Xp[c].sample(frac=1, random_state=rep).values
            drops.append(base - score(Xp))
        perm[c] = np.mean(drops)
    perm = pd.Series(perm).sort_values()
    perm[::-1].rename_axis('Feature').reset_index(name='Drop in PR-AUC').to_csv(MET_DIR / 'table_D_10_importance.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(perm.index, perm.values, color=GREEN)
    ax.set_xlabel('Drop in PR-AUC when the column is shuffled')
    ax.set_title('Figure D.4 Permutation importance (hold-out sample)')
    plt.tight_layout(); plt.savefig(FIG_DIR / 'fig_D_4_permutation_importance.png', dpi=150); plt.show()

    # extra time check, also run once: train on development rows before day 152,
    # score the hold-out rows after day 152 (later transactions the model has never seen)
    cut_dt = 152 * 86400
    m_old = clone(FINAL).fit(X_dev[X_dev['TransactionDT'] < cut_dt], y_dev[X_dev['TransactionDT'] < cut_dt])
    late = X_ho['TransactionDT'] >= cut_dt
    p_late = m_old.predict_proba(X_ho[late])[:, 1]
    print('Time check: trained on days 1-151, scored %d later hold-out rows: PR-AUC %.3f, ROC-AUC %.3f'
          % (late.sum(), average_precision_score(y_ho[late], p_late), roc_auc_score(y_ho[late], p_late)))
    pd.DataFrame([{'Train days': '1-151', 'Hold-out rows after day 151': int(late.sum()),
                   'PR-AUC': average_precision_score(y_ho[late], p_late),
                   'ROC-AUC': roc_auc_score(y_ho[late], p_late)}]).to_csv(MET_DIR / 'table_D_10_time_check.csv', index=False)

# %%
# D.10b Figures D.1 and D.2 again with clearer labels
# Uses the saved out-of-fold scores and the saved D.10 predictions; the hold-out set is not scored again.
from sklearn.metrics import confusion_matrix

prec, rec, thr = precision_recall_curve(y_dev, oof)
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(rec, prec, color=GREEN, lw=2, label='Out-of-fold (PR-AUC %.3f)' % average_precision_score(y_dev, oof))
ax.axhline(y_dev.mean(), color=PINK, ls='--', lw=1.5, label='Random guess (%.3f)' % y_dev.mean())
for (name, th), mk in zip(list(THRESHOLDS.items())[:3], ['o', 's', 'D']):
    k = np.abs(np.r_[thr, 1.0] - th).argmin()
    ax.scatter(rec[k], prec[k], s=80, marker=mk, color=DARK_PINK, zorder=3, label='%s (threshold %.4f)' % (name, th))
ax.set_xlabel('Recall (share of fraud caught)')
ax.set_ylabel('Precision (share of alerts that are fraud)')
ax.set_title('Figure D.1 Precision-recall curve, out-of-fold (development set)')
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_D_1_pr_curve_oof.png', dpi=150)
plt.show()

saved = pd.read_csv(MET_DIR / 'table_D_10_predictions.csv')
cm = confusion_matrix(saved['isFraud'], (saved['proba'] >= THRESHOLD).astype(int))
fig, ax = plt.subplots(figsize=(5, 4.2))
ax.imshow(cm, cmap=LinearSegmentedColormap.from_list('mint_pink', [LIGHT_GREEN, PINK]))
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13,
                color='white' if cm[i, j] > cm.max() / 2 else DARK_GREEN)
ax.set_xticks([0, 1], ['Predicted legit', 'Predicted fraud'])
ax.set_yticks([0, 1], ['Actual legit', 'Actual fraud'])
ax.set_title('Figure D.2 Confusion matrix\n(hold-out, threshold %.4f)' % THRESHOLD, fontsize=11)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_D_2_confusion_holdout.png', dpi=150)
plt.show()

# %% [markdown]
# **Observation:** On 50,000 transactions that were not used for any choice, the model reaches PR-AUC 0.765 (95% bootstrap interval 0.746 to 0.784) and ROC-AUC 0.936. At the threshold fixed in D.9 it catches 1,338 of 1,750 frauds (recall 0.765) and raises 1,107 false alarms (precision 0.547). The result is a little higher than in cross-validation (0.737). One possible reason is that the final model learns from all 100,000 development rows instead of 80,000 per fold; I did not test this. Shuffling C1, C13 or C14 lowers PR-AUC the most.
#
# The hold-out set is a random sample from the same period as the training data. When the model learns only from days 1 to 151 and scores the 7,511 later hold-out rows, PR-AUC falls to 0.569, so I expect lower results on future payments and the model would need regular retraining. Appendix E repeats the test with far more training rows and a second hold-out set.

# %% [markdown]
# ## <font color="#C2185B">Appendix E. The same task with far more training rows</font>
#
# Appendix D used 100,000 development rows. The full file has 590,540, so this appendix tests whether more data improves the model. D.10 has already used the first hold-out set, so its score (PR-AUC 0.765) stays as it is and is not used for any choice here.
#
# * **E.1** a second hold-out set: 50,000 stratified rows that no earlier cell has used. Its IDs were fixed before any model was trained. The other 540,540 rows are the development set, including the first hold-out set, because it has already been scored.
# * **E.2-E.4** features, the D.8 model with more rows, and larger models, all compared with the same five stratified folds. An option that adds complexity is kept only when it gains at least 0.005 PR-AUC (the rule from D.8e).
# * **E.5** a learning curve.
# * **E.6** the decision threshold, and two harder tests: later transactions and unseen clients.
# * **E.7** one single score on the second hold-out set.
#
# This appendix ran in its own session (T4 GPU, 55 GB RAM) because it needs more memory than the sections above.

# %%
# E.0 Setup and data
import os, sys, glob, time, json, gc
from pathlib import Path
from google.colab import drive, userdata
import psutil, subprocess
print('cpu', os.cpu_count(), 'ram GB', round(psutil.virtual_memory().total / 1e9), subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout)
try:
    drive.mount('/content/drive')
except Exception as e:
    print('Drive not mounted, results stay on the runtime disk:', type(e).__name__)
try:
    os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')
except Exception as e:
    print('secret:', type(e).__name__)
import kagglehub
RAW_DIR = Path(kagglehub.competition_download('ieee-fraud-detection'))
print(sorted(f.name for f in RAW_DIR.glob('*.csv')))
import psutil, xgboost, lightgbm
print('cpu', os.cpu_count(), 'ram GB', round(psutil.virtual_memory().total / 1e9), 'xgb', xgboost.__version__, 'lgb', lightgbm.__version__)

# %%
# E.1 Fixed split: a second hold-out set of rows that no earlier cell has used
import numpy as np, pandas as pd, warnings
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
warnings.filterwarnings('ignore')
SEED, TARGET = 42, 'isFraud'
drives = glob.glob('/content/drive/MyDrive/AI*ML*')
PROJ = (Path(drives[0]) if drives else Path('/content')) / 'project_ieee'      # runtime disk when Drive is not mounted
(PROJ / 'data').mkdir(parents=True, exist_ok=True)
OUT = PROJ / 'outputs' / 'experiment_E'
OUT.mkdir(parents=True, exist_ok=True)

def load(name):
    t = pd.read_csv(RAW_DIR / name)
    small = [c for c in t.select_dtypes('float64').columns if c != 'TransactionAmt']
    t[small] = t[small].astype('float32')
    return t
raw = load('train_transaction.csv')
identity = load('train_identity.csv')
raw = raw.merge(identity, on='TransactionID', how='left')
raw['has_identity'] = raw['TransactionID'].isin(identity['TransactionID']).astype('int8')

# rebuild the rows used before with the same sizes and seed as cells 2.2b and D.0
ids = raw[['TransactionID', TARGET]]
old_dev, rest = train_test_split(ids, train_size=100000, stratify=ids[TARGET], random_state=SEED)
rest = ids[~ids['TransactionID'].isin(old_dev['TransactionID'])]
old_hold, _ = train_test_split(rest, train_size=50000, stratify=rest[TARGET], random_state=SEED)
old_dev, old_hold = old_dev['TransactionID'], old_hold['TransactionID']
saved = PROJ / 'data' / 'holdout_ids.csv'
print('same old hold-out as the saved list:', set(pd.read_csv(saved)['TransactionID']) == set(old_hold) if saved.exists() else 'no saved list here')
used = raw['TransactionID'].isin(old_dev) | raw['TransactionID'].isin(old_hold)
unseen = raw.loc[~used, ['TransactionID', TARGET]]
hold_ids, _ = train_test_split(unseen, train_size=50000, stratify=unseen[TARGET], random_state=SEED)
IDS = PROJ / 'data' / 'holdout2_ids.csv'
if IDS.exists():
    assert set(pd.read_csv(IDS)['TransactionID']) == set(hold_ids['TransactionID'])
else:
    hold_ids[['TransactionID']].sort_values('TransactionID').to_csv(IDS, index=False)
is_hold = raw['TransactionID'].isin(hold_ids['TransactionID'])
hold2 = raw[is_hold].sort_values('TransactionDT').reset_index(drop=True)      # not looked at until E.7
dev = raw[~is_hold].sort_values('TransactionDT').reset_index(drop=True)
y = dev[TARGET].values
del raw; gc.collect()
print('old dev', len(old_dev), 'old hold-out', len(old_hold), 'overlap with new hold-out',
      hold2['TransactionID'].isin(old_dev).sum() + hold2['TransactionID'].isin(old_hold).sum())
print('development', len(dev), int(y.sum()), '| new hold-out', len(hold2), int(hold2[TARGET].sum()))
print('hold-out ID check sum', int(hold2['TransactionID'].sum()))

# %% [markdown]
# **Avoiding data leakage.** Category codes, frequencies, client averages and the list of correlated V columns are learned from the training rows of each fold only, and never from the target. The features are the ones from D.6 (v2) plus a wider set (v3) with more averages per client and more frequencies.

# %%
# E.2 Features (learned on the training rows of each fold only, never from the target) and helpers
import lightgbm as lgb, xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
XDEV = 'cuda'                                   # XGBoost runs on the GPU, LightGBM on the CPU
CATCOLS = [c for c in dev.columns if dev[c].dtype == object]
DCOLS = ['D1', 'D2', 'D3', 'D4', 'D10', 'D11', 'D15']

def base_features(X):
    """Row-wise features; nothing is learned here."""
    day = X['TransactionDT'] // 86400
    new = {'hour': (X['TransactionDT'] // 3600) % 24, 'dow': day % 7, 'amt_log': np.log1p(X['TransactionAmt']),
           'amt_cents': (X['TransactionAmt'] - np.floor(X['TransactionAmt'])).round(3)}
    for c in DCOLS:
        new[c + 'n'] = (day - X[c]).astype('float32')
    keys = pd.DataFrame({'uid': X['card1'].astype(str) + '_' + X['addr1'].astype(str) + '_' + (day - X['D1']).astype(str)})
    keys['card_addr'] = X['card1'].astype(str) + '_' + X['addr1'].astype(str)
    keys['uid_mail'] = keys['uid'] + '_' + X['P_emaildomain'].astype(str)
    return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1), keys

class Features(BaseEstimator, TransformerMixin):
    """v2 = the features of the first final model (FraudFE2); v3 adds more client aggregates and frequencies.
    A client (uid) = card1 + addr1 + account start day, the idea of the 1st place solution (McDonald and Deotte, 2021):
    https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution"""
    def __init__(self, version=2):
        self.version = version
    def fit(self, X, y=None):
        Xb, k = base_features(X)
        self.codes = {c: {v: i for i, v in enumerate(sorted(X[c].dropna().unique()))} for c in CATCOLS}
        freq = ['card1', 'card2', 'addr1', 'P_emaildomain']
        if self.version == 3:
            freq += ['card3', 'card5', 'dist1', 'R_emaildomain', 'id_30', 'id_31', 'id_33', 'DeviceInfo', 'id_19', 'id_20', 'D1n', 'D15n', 'D10n', 'C13']
        self.freq = {c: Xb[c].value_counts(normalize=True) for c in freq if c in Xb}
        self.kfreq = {c: k[c].value_counts(normalize=True) for c in (['uid'] if self.version == 2 else k.columns)}
        g = Xb.groupby(k['uid'].values)
        agg = [g['TransactionAmt'].agg(['mean', 'std']).add_prefix('uid_amt_'), g['D15n'].agg(['mean', 'std']).add_prefix('uid_D15n_'),
               g['C13'].agg(['mean', 'std']).add_prefix('uid_C13_'), g['P_emaildomain'].nunique().rename('uid_email_n')]
        self.aggs = [('uid', pd.concat(agg, axis=1).astype('float32'))]
        if self.version == 3:
            cols = [c for c in ['C1', 'C2', 'C5', 'C6', 'C9', 'C11', 'C14', 'D4n', 'D10n', 'D11n', 'hour', 'amt_cents', 'V258', 'V294', 'V306', 'V307', 'V310', 'V317'] if c in Xb]
            m = g[cols].mean().add_prefix('uid_').add_suffix('_mean')
            s = g[cols[:10]].std().add_prefix('uid_').add_suffix('_std')
            n = g[[c for c in ['R_emaildomain', 'DeviceInfo', 'id_31', 'ProductCD', 'dist1'] if c in Xb]].nunique().add_prefix('uid_').add_suffix('_n')
            self.aggs[0] = ('uid', pd.concat([self.aggs[0][1], m, s, n], axis=1).astype('float32'))
            gc1 = Xb.groupby(k['card_addr'].values)
            self.aggs.append(('card_addr', pd.concat([gc1['TransactionAmt'].agg(['mean', 'std']).add_prefix('ca_amt_'),
                              gc1['D15n'].mean().rename('ca_D15n_mean'), gc1['C13'].mean().rename('ca_C13_mean')], axis=1).astype('float32')))
        return self
    def transform(self, X):
        Xb, k = base_features(X)
        out = {c + '_freq': Xb[c].map(m).astype('float32').fillna(0) for c, m in self.freq.items()}
        out |= {c + '_freq': k[c].map(m).astype('float32').fillna(0) for c, m in self.kfreq.items()}
        parts = [Xb.drop(columns=['TransactionID', 'TransactionDT', TARGET] + CATCOLS, errors='ignore').astype('float32'),
                 pd.DataFrame({c: X[c].map(self.codes[c]).astype('float32').fillna(-1) for c in CATCOLS}, index=X.index), pd.DataFrame(out, index=X.index)]
        for key, a in self.aggs:
            e = a.reindex(k[key].values); e.index = X.index; parts.append(e)
        F = pd.concat(parts, axis=1)
        F['amt_div_uid_mean'] = F['TransactionAmt'] / F['uid_amt_mean']
        if self.version == 3:
            F['amt_div_ca_mean'] = F['TransactionAmt'] / F['ca_amt_mean']
            for c in ['C1', 'C14', 'D4n', 'D10n', 'D15n']:
                if f'uid_{c}_mean' in F: F[f'{c}_minus_uid'] = F[c] - F[f'uid_{c}_mean']
        return F.astype('float32')

def correlated_v(F, limit=0.9, rows=100000):
    """V columns whose |r| with an earlier V column is above the limit (training rows only; up to 100,000 of them)."""
    v = [c for c in F.columns if c[0] == 'V' and c[1:].isdigit()]
    corr = F[v].sample(min(rows, len(F)), random_state=SEED).corr().abs()
    up = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    return [c for c in v if (up[c] > limit).any()]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
FOLDS = list(skf.split(dev, y))
def make_xy(a, b, version):
    fe = Features(version).fit(dev.iloc[a]); A = fe.transform(dev.iloc[a]); drop = correlated_v(A)
    return A.drop(columns=drop), fe.transform(dev.iloc[b]).drop(columns=drop)
CACHE = Path('/content/cache'); CACHE.mkdir(exist_ok=True)
def fold_data(i, version):
    """Feature tables of one fold, kept on the runtime's disk so every model sees exactly the same numbers."""
    f = CACHE / f'v{version}_{i}'
    if not Path(f'{f}_b.parquet').exists():
        A, B = make_xy(*FOLDS[i], version); A.to_parquet(f'{f}_a.parquet'); B.to_parquet(f'{f}_b.parquet')
    return pd.read_parquet(f'{f}_a.parquet'), pd.read_parquet(f'{f}_b.parquet')

LGB1 = dict(n_estimators=1160, learning_rate=0.054629323613976044, num_leaves=168, min_child_samples=223, reg_lambda=0.0034311360623895345,
            colsample_bytree=0.599553413970498, subsample=0.9244569121330419, subsample_freq=1, scale_pos_weight=3, random_state=SEED, n_jobs=-1, verbose=-1)
KEPT = {}                                       # gain importance of the last LightGBM fit
def fit_predict(kind, params, A, ya, B):
    if kind == 'lgb':
        m = lgb.LGBMClassifier(**params).fit(A, ya)
        KEPT.update(cols=list(A.columns), gain=m.booster_.feature_importance('gain'))
        return m.predict_proba(B)[:, 1].astype('float32')
    m = xgb.XGBClassifier(tree_method='hist', device=XDEV, eval_metric='aucpr', random_state=SEED, **params).fit(A, ya)
    p = m.predict_proba(B)[:, 1].astype('float32'); del m; gc.collect(); return p

LOG = OUT / 'table_E_results.csv'
def run_cv(name, kind, params, version, folds=range(5)):
    """5-fold CV; one line per fold is written to Drive at once, so a finished fold is never repeated."""
    done = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=['Config', 'Fold'])
    f = OUT / f'oof_{name}.npy'
    oof = np.load(f) if f.exists() else np.full(len(y), np.nan, dtype='float32')
    for i in folds:
        if ((done['Config'] == name) & (done['Fold'] == i)).any(): continue
        t = time.time(); A, B = fold_data(i, version); a, b = FOLDS[i]
        oof[b] = fit_predict(kind, params, A, y[a], B); np.save(f, oof)
        row = {'Config': name, 'Fold': i, 'PR-AUC': average_precision_score(y[b], oof[b]), 'ROC-AUC': roc_auc_score(y[b], oof[b]),
               'Columns': A.shape[1], 'Seconds': round(time.time() - t), 'Params': json.dumps(params)}
        pd.DataFrame([row]).to_csv(LOG, mode='a', header=not LOG.exists(), index=False)
        print(name, i, '%.4f' % row['PR-AUC'], '%.4f' % row['ROC-AUC'], A.shape[1], row['Seconds'], 's', flush=True)
        del A, B; gc.collect()
    r = pd.read_csv(LOG); r = r[r['Config'] == name]['PR-AUC']
    print('==', name, 'folds', len(r), 'CV PR-AUC %.4f +/- %.4f' % (r.mean(), r.std(ddof=0)), flush=True)
    return r.mean()
print('ready', len(CATCOLS), 'text columns')

# %%
# E.3 The first final model (same settings and features) with more training rows, on the full development set
XGB1 = dict(n_estimators=1500, learning_rate=0.05, max_depth=10, min_child_weight=3, subsample=0.9, colsample_bytree=0.4, reg_lambda=1.0)
run_cv('LGB_D8_v2', 'lgb', LGB1, 2)
run_cv('XGB_a_v2', 'xgb', XGB1, 2)

# %%
# E.4 Candidates on the development rows; an option that adds complexity is kept only when it gains at least 0.005
MIN_GAIN = 0.005
def cv(name):
    r = pd.read_csv(LOG); return r[r['Config'] == name]['PR-AUC'].mean()
run_cv('LGB_D8_v3', 'lgb', LGB1, 3)
run_cv('XGB_a_v3', 'xgb', XGB1, 3)
VER = 3 if (cv('LGB_D8_v3') + cv('XGB_a_v3')) / 2 - (cv('LGB_D8_v2') + cv('XGB_a_v2')) / 2 >= MIN_GAIN else 2
print('feature set used from here: v', VER)
XGB2 = dict(XGB1, n_estimators=2500, learning_rate=0.02, max_depth=12, min_child_weight=1, subsample=0.8)
XGB3 = dict(XGB2, max_depth=15, n_estimators=2000)
LGB2 = dict(LGB1, n_estimators=2500, learning_rate=0.03, num_leaves=512, min_child_samples=60, colsample_bytree=0.3, scale_pos_weight=1)
run_cv(f'XGB_b_v{VER}', 'xgb', XGB2, VER)
run_cv(f'LGB_b_v{VER}', 'lgb', LGB2, VER)
run_cv(f'XGB_c_v{VER}', 'xgb', XGB3, VER)

# %% [markdown]
# **Observation:** With the settings from D.8 unchanged, 432,000 training rows per fold raise the cross-validation PR-AUC from 0.737 to 0.899. The wider features add 0.012 on average, so I keep them. Of the larger models, LightGBM with 512 leaves and 2,500 trees is best (0.919).

# %%
# E.5 Learning curve: the first final model (v2) trained on more and more rows, always scored on the same validation folds
LC = OUT / 'table_E_learning_curve.csv'
rows = pd.read_csv(LC).to_dict('records') if LC.exists() else []
for size in (80000, 160000, 320000):
    for i, (a, b) in enumerate(FOLDS):
        if any(r['Rows'] == size and r['Fold'] == i for r in rows): continue
        sub, _ = train_test_split(a, train_size=size, stratify=y[a], random_state=SEED)
        A, B = make_xy(np.sort(sub), b, 2)
        p = fit_predict('lgb', LGB1, A, y[np.sort(sub)], B)
        rows.append({'Rows': size, 'Fold': i, 'PR-AUC': average_precision_score(y[b], p), 'ROC-AUC': roc_auc_score(y[b], p)})
        pd.DataFrame(rows).to_csv(LC, index=False); print(rows[-1], flush=True)
        del A, B; gc.collect()
full = pd.read_csv(LOG); full = full[full['Config'] == 'LGB_D8_v2']
curve = pd.concat([pd.DataFrame(rows), full.assign(Rows=len(FOLDS[0][0]))[['Rows', 'Fold', 'PR-AUC', 'ROC-AUC']]])
print(curve.groupby('Rows')[['PR-AUC', 'ROC-AUC']].agg(['mean', 'std']).round(4))

# %% [markdown]
# **Observation:** At 80,000 rows the curve gives 0.735, which matches D.8 (0.737), so the difference comes from the number of rows and not from a changed procedure. The curve has not flattened yet.

# %%
# E.6 Choice by the preset rule, F2 threshold, and two leakage checks (development rows only)
from sklearn.metrics import confusion_matrix
res = pd.read_csv(LOG)
table = res.groupby('Config').agg(**{'CV PR-AUC': ('PR-AUC', 'mean'), 'SD': ('PR-AUC', lambda s: s.std(ddof=0)), 'CV ROC-AUC': ('ROC-AUC', 'mean'),
                                     'Columns': ('Columns', 'mean'), 'Seconds per fold': ('Seconds', 'mean'), 'Folds': ('Fold', 'count')})
SPEC = {'LGB_D8_v2': ('lgb', LGB1, 2), 'XGB_a_v2': ('xgb', XGB1, 2), 'LGB_D8_v3': ('lgb', LGB1, 3), 'XGB_a_v3': ('xgb', XGB1, 3),
        f'XGB_b_v{VER}': ('xgb', XGB2, VER), f'XGB_c_v{VER}': ('xgb', XGB3, VER), f'LGB_b_v{VER}': ('lgb', LGB2, VER)}
def mix(ps):
    """Average of the models on the log-odds scale, returned as a probability."""
    z = np.mean([np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))) for p in ps], axis=0)
    return 1 / (1 + np.exp(-z))
OOF = {n: np.load(OUT / f'oof_{n}.npy').astype('float64') for n in SPEC}
best = {k: table.loc[[n for n in SPEC if SPEC[n][0] == k], 'CV PR-AUC'].idxmax() for k in ('lgb', 'xgb')}
single = max(best.values(), key=lambda n: table.loc[n, 'CV PR-AUC'])
pair = mix([OOF[best['lgb']], OOF[best['xgb']]])
scores = [average_precision_score(y[b], pair[b]) for _, b in FOLDS]
table.loc['Average of ' + best['lgb'] + ' and ' + best['xgb'], ['CV PR-AUC', 'SD', 'CV ROC-AUC', 'Folds']] = [
    np.mean(scores), np.std(scores), np.mean([roc_auc_score(y[b], pair[b]) for _, b in FOLDS]), 5]
use_pair = np.mean(scores) - table.loc[single, 'CV PR-AUC'] >= MIN_GAIN
MEMBERS = [best['lgb'], best['xgb']] if use_pair else [single]
oof = pair if use_pair else OOF[single]
table.sort_values('CV PR-AUC', ascending=False).to_csv(OUT / 'table_E_comparison.csv')
print(table.sort_values('CV PR-AUC', ascending=False).round(4).to_string()); print('final model:', MEMBERS)

prec, rec, thr = precision_recall_curve(y, oof)
f2 = 5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)
THRESHOLD = float(thr[np.argmax(f2[:-1])])
print('F2 threshold %.7f recall %.3f precision %.3f alerts %d' % (THRESHOLD, rec[np.argmax(f2[:-1])], prec[np.argmax(f2[:-1])], (oof >= THRESHOLD).sum()))
json.dump({'members': MEMBERS, 'threshold': THRESHOLD, 'settings': {n: [SPEC[n][0], SPEC[n][1], SPEC[n][2]] for n in MEMBERS}}, open(OUT / 'final_E.json', 'w'), indent=1)

def predict_rows(train_df, ytr, new_df):
    """Fit features and the chosen model(s) on train_df only, then score new_df."""
    ps, made = [], {}
    for n in MEMBERS:
        kind, params, v = SPEC[n]
        if v not in made:
            fe = Features(v).fit(train_df); A = fe.transform(train_df); drop = correlated_v(A)
            made[v] = (A.drop(columns=drop), fe.transform(new_df).drop(columns=drop))
        ps.append(fit_predict(kind, params, made[v][0], ytr, made[v][1]).astype('float64'))
    return mix(ps) if len(ps) > 1 else ps[0]
checks, day = [], (dev['TransactionDT'] // 86400).values
def check(name, a, b):
    p = predict_rows(dev.iloc[a], y[a], dev.iloc[b])
    checks.append({'Check': name, 'Train rows': len(a), 'Test rows': len(b), 'Fraud': int(y[b].sum()), 'PR-AUC': average_precision_score(y[b], p), 'ROC-AUC': roc_auc_score(y[b], p)})
    pd.DataFrame(checks).to_csv(OUT / 'table_E_checks.csv', index=False); print(checks[-1], flush=True)
check('Later period: train on days 1-151, test on later days', np.where(day <= 151)[0], np.where(day > 151)[0])
client = base_features(dev)[1]['uid'].values
for i, (a, b) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(dev, y, client)):
    check(f'Unseen clients, fold {i}', a, b)
print('unseen clients, mean PR-AUC', round(np.mean([c['PR-AUC'] for c in checks[1:]]), 4))

# %% [markdown]
# **Observation:** Averaging LightGBM and XGBoost gains only 0.002, less than the 0.005 rule, so the final model is LightGBM alone.
#
# The two harder tests score much lower than the random folds (0.919): **0.679** on transactions after day 151 and **0.560** on clients that are not in the training rows. A client is estimated from card number, address and the date implied by D1 (days since the card was first seen, an assumption from public discussions), because the file has no client ID.

# %%
# E.7 Final score on the second hold-out set. Runs exactly once, after every choice above is fixed.
RUN_FINAL_E = False
DONE = OUT / 'table_E_final.csv'
if RUN_FINAL_E and not DONE.exists():
    yh = hold2[TARGET].values
    p = predict_rows(dev, y, hold2)
    pd.DataFrame({'TransactionID': hold2['TransactionID'], 'isFraud': yh, 'score': p}).to_csv(OUT / 'table_E_predictions.csv', index=False)
    pd.DataFrame({'Feature': KEPT['cols'], 'Gain': KEPT['gain']}).sort_values('Gain', ascending=False).to_csv(OUT / 'table_E_importance.csv', index=False)
    rng = np.random.default_rng(SEED); boot = []
    for _ in range(1000):
        k = rng.integers(0, len(yh), len(yh)); boot.append(average_precision_score(yh[k], p[k]))
    tn, fp, fn, tp = confusion_matrix(yh, p >= THRESHOLD).ravel()
    pr, rc = tp / (tp + fp), tp / (tp + fn); amt = hold2['TransactionAmt'].values
    final = {'PR-AUC': average_precision_score(yh, p), 'CI low': np.percentile(boot, 2.5), 'CI high': np.percentile(boot, 97.5), 'ROC-AUC': roc_auc_score(yh, p),
             'Threshold': THRESHOLD, 'Recall': rc, 'Precision': pr, 'F1': 2 * pr * rc / (pr + rc), 'F2': 5 * pr * rc / (4 * pr + rc), 'Accuracy': (tp + tn) / len(yh),
             'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn, 'Fraud value caught': amt[(yh == 1) & (p >= THRESHOLD)].sum() / amt[yh == 1].sum()}
    pd.DataFrame([final]).to_csv(DONE, index=False)
    # the same model trained on days 1-151 only and scored on the later hold-out rows
    early = (dev['TransactionDT'] // 86400 <= 151).values; late = (hold2['TransactionDT'] // 86400 > 151).values
    q = predict_rows(dev[early], y[early], hold2[late])
    pd.DataFrame([{'Rows': int(late.sum()), 'Fraud': int(yh[late].sum()), 'PR-AUC': average_precision_score(yh[late], q), 'ROC-AUC': roc_auc_score(yh[late], q)}]).to_csv(OUT / 'table_E_final_time_check.csv', index=False)
if DONE.exists():
    print(pd.read_csv(DONE).T.to_string()); print(pd.read_csv(OUT / 'table_E_final_time_check.csv').T.to_string())
else:
    print('locked')

# %%
# E.7b Who are the hold-out rows? Scores for clients that also appear in the development rows and for new clients (saved predictions only)
pred = pd.read_csv(OUT / 'table_E_predictions.csv')
uid_dev = base_features(dev)[1]['uid']; uid_hold = base_features(hold2)[1]['uid'].values
fraud_clients = set(uid_dev[y == 1])
group = np.where(pd.Series(uid_hold).isin(fraud_clients), 'Client with a known fraud', np.where(pd.Series(uid_hold).isin(set(uid_dev)), 'Known client, no known fraud', 'New client'))
parts = []
for name in ['Client with a known fraud', 'Known client, no known fraud', 'New client']:
    m = group == name; t, s = pred['isFraud'].values[m], pred['score'].values[m]
    parts.append({'Group': name, 'Rows': int(m.sum()), 'Fraud': int(t.sum()), 'Fraud %': 100 * t.mean(), 'PR-AUC': average_precision_score(t, s), 'Recall': ((s >= THRESHOLD) & (t == 1)).sum() / t.sum(), 'Precision': ((s >= THRESHOLD) & (t == 1)).sum() / (s >= THRESHOLD).sum()})
parts = pd.DataFrame(parts); parts.to_csv(OUT / 'table_E_client_groups.csv', index=False); print(parts.round(3).to_string(index=False))

# %%
# E.8 Results of E.3 to E.7 as tables (read from the saved files, nothing is trained or scored again)
from IPython.display import display, Markdown
def show_saved(title, table, precision=3):
    display(Markdown('**' + title + '**'))
    display(table.style.hide(axis='index').format(precision=precision, thousands=',', na_rep='').set_table_styles([
        {'selector': 'th', 'props': [('background-color', PINK), ('color', 'white'), ('text-align', 'center')]},
        {'selector': 'td', 'props': [('color', DARK_GREEN), ('border-bottom', '1px solid ' + LIGHT_PINK)]},
        {'selector': 'tbody tr:nth-child(odd)', 'props': [('background-color', 'white')]},
        {'selector': 'tbody tr:nth-child(even)', 'props': [('background-color', LIGHT_GREEN)]}]))
GREEN, PINK, DARK_GREEN, DARK_PINK = '#3E9B6E', '#E8779B', '#1F5E40', '#C2185B'       # the same colours as in 0.3
LIGHT_GREEN, LIGHT_PINK = '#E8F5EE', '#FCE4EC'

show_saved('Table E.1 Candidates, stratified 5-fold CV (v2 = features of D.8, v3 = wider set)',
           pd.read_csv(OUT / 'table_E_comparison.csv')[['Config', 'CV PR-AUC', 'SD', 'CV ROC-AUC']])
cv_rows = pd.read_csv(OUT / 'table_E_results.csv')
curve = pd.concat([pd.read_csv(OUT / 'table_E_learning_curve.csv'), cv_rows[cv_rows['Config'] == 'LGB_D8_v2'].assign(Rows=432432)])
curve = curve.groupby('Rows', as_index=False).agg(**{'CV PR-AUC': ('PR-AUC', 'mean'), 'SD': ('PR-AUC', lambda s: s.std(ddof=0)), 'CV ROC-AUC': ('ROC-AUC', 'mean')})
show_saved('Table E.2 Learning curve of the D.8 model', curve)
show_saved('Table E.3 Harder tests on the development rows', pd.read_csv(OUT / 'table_E_checks.csv'))
final = pd.read_csv(OUT / 'table_E_final.csv')
show_saved('Table E.4 Second hold-out set, scored once', final[['PR-AUC', 'CI low', 'CI high', 'ROC-AUC', 'Recall', 'Precision', 'F1', 'F2', 'Fraud value caught']])
show_saved('Table E.5 The same hold-out rows by type of client', pd.read_csv(OUT / 'table_E_client_groups.csv'))

# %%
# E.9 Figures from the saved files (green = main or original column, pink = highlight or built feature)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'axes.titlecolor': DARK_GREEN})
def save(name):
    plt.tight_layout(); plt.savefig(OUT / name, dpi=150, bbox_inches='tight'); plt.show()

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.errorbar(curve['Rows'] / 1000, curve['CV PR-AUC'], yerr=curve['SD'], color=GREEN, ecolor=DARK_GREEN, marker='o', lw=2, capsize=4)
ax.scatter(curve['Rows'].iloc[-1] / 1000, curve['CV PR-AUC'].iloc[-1], s=80, color=PINK, zorder=3)
for x, v in zip(curve['Rows'] / 1000, curve['CV PR-AUC']):
    ax.annotate(f'{v:.3f}', (x, v), textcoords='offset points', xytext=(9, -14), color=DARK_GREEN)
ax.set_xlim(40, 490); ax.set_xlabel('Training rows (thousands)'); ax.set_ylabel('PR-AUC on the same validation folds')
ax.set_title('Figure E.1 Learning curve of the D.8 model (pink = all training rows)'); save('fig_E_1_learning_curve.png')

if (OUT / 'table_E_predictions.csv').exists():      # keep only the points of the curve, not the transactions
    pred = pd.read_csv(OUT / 'table_E_predictions.csv')
    p_, r_, _ = precision_recall_curve(pred['isFraud'], pred['score'])
    pd.DataFrame({'Recall': r_, 'Precision': p_}).drop_duplicates('Recall', keep='last').round(5).to_csv(OUT / 'table_E_pr_curve.csv', index=False)
pr = pd.read_csv(OUT / 'table_E_pr_curve.csv'); f = final.iloc[0]
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(pr['Recall'], pr['Precision'], color=GREEN, lw=2, label='Final model (PR-AUC %.3f)' % f['PR-AUC'])
ax.fill_between(pr['Recall'], pr['Precision'], color=LIGHT_GREEN)
ax.axhline(0.035, color=PINK, ls='--', lw=1.5, label='Random guess (0.035)')
ax.scatter(f['Recall'], f['Precision'], s=80, color=DARK_PINK, zorder=3, label='F2 threshold (%.5f)' % f['Threshold'])
ax.set_xlabel('Recall (share of fraud caught)'); ax.set_ylabel('Precision (share of alerts that are fraud)')
ax.legend(frameon=False, fontsize=8); ax.set_title('Figure E.2 Precision-recall curve, second hold-out set'); save('fig_E_2_pr_curve.png')

cm = np.array([[f['TN'], f['FP']], [f['FN'], f['TP']]]).astype(int)
fig, ax = plt.subplots(figsize=(5, 4.2))
ax.imshow(cm, cmap=LinearSegmentedColormap.from_list('mint_pink', [LIGHT_GREEN, PINK]))
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13, color='white' if cm[i, j] > cm.max() / 2 else DARK_GREEN)
ax.set_xticks([0, 1], ['Predicted legit', 'Predicted fraud']); ax.set_yticks([0, 1], ['Actual legit', 'Actual fraud'])
ax.set_title('Figure E.3 Confusion matrix\n(second hold-out, F2 threshold)', fontsize=11); save('fig_E_3_confusion.png')

imp = pd.read_csv(OUT / 'table_E_importance.csv')
if 'Share %' not in imp: imp['Share %'] = 100 * imp['Gain'] / imp['Gain'].sum()
imp = imp.head(15)[::-1]
built = imp['Feature'].str.contains('uid|ca_|_freq|_minus|_div|D\\d+n')
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.barh(imp['Feature'], imp['Share %'], color=np.where(built, PINK, GREEN))
ax.set_xlabel('Share of total gain (%)'); ax.set_title('Figure E.4 Fifteen most used features (pink = built in E.2)'); save('fig_E_4_importance.png')

# %% [markdown]
# **Observation:** On the second hold-out set the model reaches PR-AUC **0.943** (95% bootstrap interval 0.934 to 0.952). At the threshold fixed in E.6 it catches 1,597 of 1,749 frauds (recall 0.913) with 268 false alarms (precision 0.856). Accuracy is 0.992, but predicting "legitimate" every time would already give 0.965, so I do not use it to judge the model.
#
# **This score must be read with care.** The hold-out rows were never trained on, but many belong to clients that were: 1,345 of the 1,749 frauds come from clients who already have a known fraud in the development rows, and there PR-AUC is 0.993. For clients who are new to the model it is 0.768, and 0.560 in the stricter test of E.6 where whole clients are left out. When the model learns from days 1 to 151 only and scores later hold-out rows, PR-AUC is 0.697 (0.569 in D.10). The new model is therefore better in every test that can be compared, but a large part of the 0.943 comes from recognising clients seen before. For future payments I expect a result nearer 0.70 than 0.94.

# %% [markdown]
# ## <font color="#3E9B6E">References</font>
#
# Sources named in this notebook. Links to library documentation are next to the code that uses them.
#
# Akiba, T., Sano, S., Yanase, T., Ohta, T. and Koyama, M. (2019) Optuna: a next-generation hyperparameter optimization framework. In: *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*. doi: 10.1145/3292500.3330701.
#
# Breiman, L. (2001) Random forests. *Machine Learning*, 45(1), pp. 5-32. doi: 10.1023/A:1010933404324.
#
# Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P. (2002) SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, pp. 321-357. doi: 10.1613/jair.953.
#
# IEEE Computational Intelligence Society and Vesta Corporation (2019) IEEE-CIS Fraud Detection. [dataset] Available at: https://www.kaggle.com/competitions/ieee-fraud-detection [Accessed 2 December 2026].
#
# Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017) LightGBM: a highly efficient gradient boosting decision tree. In: *Advances in Neural Information Processing Systems 30*. Long Beach, 4-9 December, pp. 3146-3154.
#
# Lundberg, S.M. and Lee, S.-I. (2017) A unified approach to interpreting model predictions. In: *Advances in Neural Information Processing Systems 30*. Long Beach, 4-9 December. Available at: https://arxiv.org/abs/1705.07874.
#
# McDonald, C. and Deotte, C. (2021) Leveraging machine learning to detect fraud: tips to developing a winning Kaggle solution. Available at: https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution [Accessed 23 December 2026].
#
# Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A.V. and Gulin, A. (2018) CatBoost: unbiased boosting with categorical features. In: *Advances in Neural Information Processing Systems 31*. Available at: https://arxiv.org/abs/1706.09516.
#
# Vesta (2019) Data description (details and discussion). Available at: https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203 [Accessed 23 December 2026].
#
# Wolpert, D.H. and Macready, W.G. (1997) No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation*, 1(1), pp. 67-82. doi: 10.1109/4235.585893.
