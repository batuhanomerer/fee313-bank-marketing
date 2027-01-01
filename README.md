# Predicting term deposit subscriptions before a marketing call

FEE313 Machine Learning, İstanbul Topkapı University  
Student Batuhan Ömer ER 23040202014

Can a bank identify likely term deposit subscribers before dialing? The majority rule correctly classified 89.08% of the test records but missed all 90 subscribers. At the 0.50 cutoff, the primary multilayer perceptron (MLP) found 20 subscribers among 30 proposed calls. Logistic regression found 23 among 39.

## Why these models and metrics?

The majority rule shows how much accuracy the class imbalance explains. Logistic regression models the log odds of subscribing as a weighted sum of the inputs. The PyTorch MLP tests whether nonlinear effects and interactions, such as a different response to repeat calls depending on prior campaign outcomes, improve the ranking.

| Question | Measure | How it affects the decision |
|---|---|---|
| Which network puts subscribers near the top? | Validation average precision (AP) | AP weights precision by each gain in recall across cutoffs. It is the selection criterion when the number of available calls may vary. |
| How many people on the list subscribed? | Precision at 0.50 | A false positive uses a call slot. Each model produces a list of its own length. |
| How many subscribers did the list include? | Recall at 0.50 | A short, precise list can still miss a large share of subscribers. |
| How often was the label correct? | Accuracy at 0.50 | Only 10.97% of training records were positive. Predicting the majority label alone therefore gives high accuracy. |

## Reproduce the experiment

1. Download the repository and open PowerShell in a writable copy of its root folder. A full run replaces `experiment_results.csv` and writes files under `audit/`. The saved notebook already contains the original outputs.
2. Use Python 3.12.10 on Windows to match the recorded CPU run. These commands create an isolated environment, install the recorded package versions and register a kernel within that environment. JupyterLab provides the interactive interface.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch==2.8.0 numpy==2.2.6 scipy==1.18.1 pandas==2.3.2 scikit-learn==1.7.2 matplotlib==3.10.6 threadpoolctl==3.6.0
   .\.venv\Scripts\python.exe -m pip install ipython==9.19.1 ipykernel==6.30.1 nbformat==5.10.4 nbclient==0.10.2 jupyterlab
   .\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name fee313 --display-name "FEE313 Python"
   .\.venv\Scripts\python.exe -m jupyterlab
   ```

3. Open `23040202014_Final_Project.ipynb`, select **FEE313 Python** and choose **Restart Kernel and Run All Cells**. Keep the cells in order. The notebook downloads the [UCI archive](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip) over the internet and reads only `bank-additional/bank-additional.csv` inside `bank-additional.zip`.
4. Check for three zero overlap counts, 12 candidate histories and 19 rows in the exported CSV. The run uses deterministic PyTorch operations and one PyTorch CPU thread. Wall times vary with machine load. Hardware and library differences can also affect numerical results.

## Experimental design

- **Split.** All 4,119 records were distinct across the 21 original columns. The last five student-number digits give `S1 = int("02014") + 2026 = 4040`. Both stratified splits use S1. The first reserves 20% for testing, and the second reserves 25% of the remainder for validation. Training, validation and test contain 2,471, 824 and 824 rows respectively.
- **Leakage prevention.** The 19 predictors exclude the target, call duration and original row numbers. Exploration, imputation, scaling and one-hot vocabulary fitting use training rows only during selection. The literal category `unknown` is retained. The code `pdays = 999` becomes −1 to keep it separate from genuine delays. Because 265 training rows with this code also have a positive earlier contact count, the notebook preserves both fields.
- **Selection.** Six controlled candidates (M1–M6) and six distinct random draws (R1–R6) each start with seed 4040. The notebook saves the configurations before fitting. Training stops after 10 epochs without a lower validation loss or at epoch 100. Each candidate restores the first minimum-loss checkpoint. The highest unrounded validation AP wins, with ties resolved in M1–M6 then R1–R6 order.
- **Final assessment.** Preprocessing and both baselines are refitted on 3,295 training and validation rows. The selected MLP trains from scratch for 16 epochs with seeds 4040, 4041 and 4042. These three refits bring the MLP total to 15. The notebook saves all five final prediction vectors before scoring the test set once. S1 is the prespecified primary model.

## Findings

M4 achieved the highest validation AP (**0.455284**) using min-max scaling, one 32-unit ReLU layer, Adam at 0.001, batches of 64, zero dropout and weight decay 0.0001. R4 reached 0.454123. M6 had slightly higher validation accuracy than M4 (90.29% versus 90.17%), but M4 ranked subscribers better by the prespecified AP criterion. Six trials per search on one split give limited evidence about which method generally works better.

| Test model | AP | ROC-AUC | Precision | Recall | F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.1092 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | 90 |
| Logistic regression | 0.4429 | 0.7765 | 0.5897 | 0.2556 | 0.3566 | 16 | 67 |
| MLP S1 | 0.4424 | 0.7775 | 0.6667 | 0.2222 | 0.3333 | 10 | 70 |

At 0.50, S1 had **20/30 = 66.67% precision** and **20/90 = 22.22% recall**. It missed 70 subscribers. Logistic regression identified three more subscribers and produced six additional false positives in total. The lists had different lengths, so a fixed call budget would require comparing equal-sized lists on separate validation data.

S1 scored **0.4424 AP** across thresholds, about four times the constant baseline (0.1092) and close to logistic regression (0.4429). The neural network showed no clear advantage in ranking. Across the three MLP seeds, mean AP was 0.4445 with sample SD 0.0080. This spread reflects training randomness on a fixed split. Missing customer identifiers and the random split limit conclusions about unseen customers and future campaigns.

## Output guide

`experiment_results.csv` contains 14 validation rows and five test rows. The pair `subset` and `run` identifies each row.

| Columns | Meaning |
|---|---|
| `run`, `model`, `configuration`, `seed` | Run ID, model family, source configuration and random seed |
| `fitted_on`, `subset`, `input_width` | Fitting rows, scoring rows and encoded feature count |
| `scaler`, `optimizer`, `momentum`, `weight_decay`, `hidden`, `activation`, `lr`, `batch`, `dropout` | Preprocessing and training settings. `lr` is the learning rate. `N/A` marks inapplicable fields. |
| `best_epoch`, `stop_epoch`, `seconds` | Selected checkpoint, last epoch and elapsed fitting time. Both epoch fields are 16 for the fixed refits. Candidate times include monitoring and checkpoint copies. Timing excludes preprocessing and final scoring. |
| `threshold`, `accuracy`, `precision`, `recall`, `specificity`, `f1`, `tn`, `fp`, `fn`, `tp` | Decision rule, classification metrics and confusion counts. A probability of at least 0.50 predicts subscription. Precision is recorded as zero when no positives are predicted. |
| `roc_auc`, `ap` | Area under the ROC curve and average precision from positive-class probabilities |
| `selected_candidate`, `primary_test_model` | Flags for M4 on validation and S1 on test |

## Checks in the notebook

1. The split check covers all 4,119 original row positions. Each belongs to exactly one subset.
2. The history check finds each candidate’s first minimum validation loss and compares it with the saved best and stopping epochs.
3. The fitted encoder grows from 61 to 62 inputs after selection. One additional education category appears in the combined data. The notebook checks the resulting parameter counts of 2,017 and 2,049 against PyTorch.
4. The saved prediction file has 824 rows and ten output columns. At the fixed threshold, 29 records appear on both proposed call lists. The overlap calculation uses only saved decisions.

The notebook generates the following evidence in `audit/`.

- `split.csv`, `feature_inventory.csv` and `numerical_summary.csv` contain original row assignments and training summaries.
- `planned_candidates.csv`, `learning_curves.csv` and `validation.csv` record settings, epoch histories and validation scores.
- `test_predictions.csv` contains row numbers and five pairs of probabilities and predictions. `stability.csv` contains three MLP scores per metric, their mean and sample SD (`ddof=1`).
- PNG figures show the training data, architecture, search comparisons, learning curves and test results.

## Sources and assistance

- S. Moro, P. Rita and P. Cortez (2014), [Bank Marketing](https://doi.org/10.24432/C5K306), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- FEE313 final project instructions, sections 2–14, for the experimental protocol.
- scikit-learn documentation on [data leakage](https://scikit-learn.org/stable/common_pitfalls.html) and [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- PyTorch documentation for [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).

OpenAI Codex was utilized during the process of checking and retrieving the results.
