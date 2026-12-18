<p align="center">
  <img src="assets/ReviewSense.png" width="138" alt="ReviewSense AI logo">
</p>

<h1 align="center">ReviewSense AI</h1>

<p align="center">
  <strong>Arabic book reviews, from reader sentiment to star ratings</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#explore-the-app">Explore the app</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#reproduce-the-experiments">Reproduce the experiments</a>
</p>

---

A reader gives a novel five stars, praises the writing, then spends two paragraphs criticizing the ending. **What does the review actually say about the book?**

ReviewSense AI reads Arabic book reviews, classifies sentiment, and estimates a rating from one to five stars. It shows which words influenced the classification and flags cases where the text and the reader’s rating disagree. You can inspect one review or analyze a whole collection from a spreadsheet export.

We built ReviewSense as an **Applied AI project** to investigate a specific challenge in Arabic NLP. Can classical machine learning recognize more neutral reviews while preserving overall accuracy? The app lets you compare two answers to that question on the same test set.

## Quick start

The trained models are included. On the first run, the launcher downloads LABR directly from its authors, checks the SHA-256 digest and prepares the dataset locally. After setup the app works offline without an API key.

**[Read the test report](TESTING.md)** for browser checks, six real review excerpts and a second evaluation on 2,000 BRAD reviews. Neutral focus achieved 68.70% accuracy and 60.05% macro F1 on those additional rows.

**Windows** — Install Python 3.12, extract the full project folder, and double-click **Start ReviewSense.cmd**. The launcher sets up dependencies on first use. Keep the terminal open while using the app and press **Ctrl+C** to stop it.

<details>
<summary><strong>Manual setup with PowerShell</strong></summary>

Run these commands from the folder containing `app.py`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the download is unavailable, place the original [reviews.tsv](https://github.com/mohamedadaly/LABR/blob/master/data/reviews.tsv) in data/raw and rerun prepare_data.py. For a text-only demo, you can skip data preparation and run Streamlit directly. Overview, Dataset Explorer and ML Playground require the prepared data.

Open the local URL printed by Streamlit if the browser does not open automatically.

</details>

### A one-minute demo

1. Open **Review Analyzer**, choose **Check rating**, and select **Analyze review**. The sample pairs a strongly negative review with five stars.
2. Change only the reader rating to one star and analyze again. The prediction stays the same, but the discrepancy warning clears. The models see only the review text.
3. Try **Negation**, then expand **Text used for sentiment scoring** to inspect how the app processed the phrase.
4. Choose **Possible sarcasm** to see why a positive literal reading can still deserve a second look.

## Explore the app

The English interface supports right-to-left Arabic text. Choose **Navy & Teal** or **Indigo & Violet** in the sidebar.

| Workspace | What you can do |
| --- | --- |
| **Overview** | Explore the distribution of reader ratings and sentiment across the cleaned LABR dataset. |
| **Review Analyzer** | Predict sentiment and stars, inspect language cues, and compare the estimate with an optional reader rating. |
| **Bulk Analysis** | Import reviews, filter by sentiment, and download the selected predictions as CSV. |
| **Model Comparison** | Compare the deployed models, inspect the confusion matrix, and review classroom experiments. |
| **Explainable AI** | See which words support the top prediction and which favor the runner-up. |
| **ML Playground** | Train a decision tree, random forest, or linear SVM and see how settings affect the training–validation gap. |
| **Dataset Explorer** | Search Arabic reviews, compare raw and normalized text, and inspect the data splits. |
| **About Project** | Review the method, sources, and limits of the predictions. |

### Analyze a file

In **Bulk Analysis**, download the example CSV or upload a UTF-8 CSV or TSV with a header. Select the column containing Arabic text and, optionally, the column containing reader ratings from 1 to 5. The app also recognizes the original five-column LABR TSV without a header.

The preview displays up to 500 rows. **Export selected rows** downloads every matching row, including the original text, sentiment, estimated stars, rating check, and separate language signals. Reviews with no recognized features receive an **Unknown** label and a blank rating.

## How it works

| Stage | What we built |
| --- | --- |
| **Prepare the text** | Normalize Arabic spelling, remove diacritics and repeated characters, and preserve negation. Handwritten rules map selected Egyptian expressions to phrases the models recognize. |
| **Represent the review** | TF-IDF captures individual words, word pairs, and character sequences of three or four letters. Character features help with spelling variations. |
| **Classify sentiment** | Two linear support vector machines combine their decision scores to predict **Negative**, **Neutral**, or **Positive**. |
| **Estimate stars** | Two linear support vector regressors independently estimate the rating. The app limits the result to the 1–5 range. |
| **Inspect the prediction** | The explanation ranks word contributions to the difference between the two highest class scores. Character features and model intercepts also affect the decision. |
| **Flag uncertainty** | A gap of at least two stars prompts a rating check. Wording and emoji cues can trigger a sarcasm warning. A separate SVM provides an experimental second opinion. |

### What changed across versions

- **V1 · Baseline** — We trained a word-based linear SVM and SVR on LABR. Only 522 of the 1,744 three-star reviews in the test set were classified as neutral.
- **V2 · More data and character features** — We added 90,000 BRAD reviews, introduced character features, and tuned the decision thresholds. The neutral count rose to 692.
- **V3 · Two operating modes** — We added a second model trained with 250,000 BRAD reviews, combined the models with different weights, and introduced Egyptian phrase handling and a separate sarcasm check. The default mode identified 760 three-star reviews.

The 90,000-review subset is included in the larger BRAD sample. The largest training set contains **291,712 reviews** across LABR and BRAD.

## Results

We evaluated each version on the same **8,939 LABR book reviews**. Reader ratings provide the labels. One or two stars count as negative, three as neutral, and four or five as positive.

| Metric | [V2](reports/v2.json) | [V3 Balanced](reports/metrics.json) | [V3 Neutral focus](reports/neutral.json) |
| --- | ---: | ---: | ---: |
| Accuracy | 72.94% | **72.97%** | 72.93% |
| Macro F1 | 60.93% | 60.11% | **61.21%** |
| Neutral recall | 39.68% | 35.95% | **43.58%** |
| Neutral precision | 42.12% | **42.48%** | 42.29% |
| Neutral F1 | 40.86% | 38.94% | **42.93%** |
| Mean absolute error in stars ↓ | 0.689 | **0.686** | **0.686** |

**Neutral focus** is the default. It identified 68 more three-star reviews than V2, with nearly unchanged overall accuracy. It also missed more negative reviews. **Balanced** achieved the highest overall accuracy by a small margin. Both modes use the same rating model.

![ReviewSense AI showing the comparison of sentiment modes and held-out test results](assets/model-comparison.png)

### Reading the results responsibly

Three stars can represent indifference, mixed feelings, or a reader’s personal rating habits. Even the best mode misses more than half of three-star reviews. We reused the same test split across releases, so small differences are exploratory. The split separates reviews, and the same books or reviewers may appear in multiple partitions.

**Egyptian Arabic.** Both V3 modes matched 17 of 20 expected labels in our [handwritten examples](reports/egyptian_examples.csv), compared with 13 for V2. These examples check specific phrases and negations. They cannot establish accuracy across the dialect.

**Sarcasm.** The separate SVM achieved 46.80% F1 on 1,933 deduplicated Arabic tweets and 57.79% F1 on the 446 tweets labeled Egypt/Sudan. Those figures apply to tweets only. The app displays the SVM signal separately because it can flag ordinary speech. Neither the SVM nor the wording cues reverse the predicted sentiment or rating. [View the sarcasm evaluation](reports/sarcasm.json).

## Reproduce the experiments

Use the supplied models for a normal demo. To run the automated checks from the project root after setup, use the following command.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

<details>
<summary><strong>Rebuild the models and inspect the training design</strong></summary>

Stop the app first. A full rebuild downloads BRAD and ArSarcasm, requires several GB of available memory and disk space, and replaces the trained models and reports. Only load model files from trusted sources.

```powershell
.\.venv\Scripts\python.exe rebuild.py
```

1. **Split LABR.** From 63,257 raw reviews, we retained 59,589 after removing short texts and normalized duplicates. We stratified by star rating with seed 42, producing 41,712 training, 8,938 validation, and 8,939 test reviews.
2. **Control overlap.** We excluded BRAD reviews with matching LABR review IDs or matching 90-character normalized prefixes. This reduces overlap but cannot eliminate every paraphrase. We fitted the shared TF-IDF vocabulary on LABR training text only.
3. **Combine models.** The larger word-only classifier contributes 70% of the decision score in Balanced and 25% in Neutral focus. The larger regressor contributes 55% in both modes. The [selection script](select_v3.py) verifies that merging the linear coefficients preserves the weighted scores.
4. **Compare algorithms.** The [classification](reports/label.csv) and [regression](reports/rating.csv) experiments use 4,000 training and 1,000 validation reviews with 1,500 unigram features. They include SVM kernels, decision trees, bagging, pasting, voting, random forests, Extra Trees, and boosting. These smaller experiments are separate from the test results above.

</details>

## Test coverage

[TESTING.md](TESTING.md) documents the measured results, failure cases and repeatable checks. Use [verify_models.py](verify_models.py) to repeat the labeled evaluations without retraining.

## Project map

| Path | Purpose |
| --- | --- |
| [app.py](app.py) · [assets/](assets/) | Streamlit interface, logo, styles, and application preview |
| [src/](src/) | Arabic processing, inference, model explanations, and interactive experiments |
| [data/](data/) | Source notices and local files that setup generates |
| [models/](models/) | Trained Balanced, Neutral focus, and sarcasm models |
| [reports/](reports/) | Evaluation metrics, validation searches, and comparison tables |
| [tests/](tests/) | Automated checks and Egyptian Arabic examples |
| [rebuild.py](rebuild.py) · [requirements.txt](requirements.txt) | Training workflow and pinned dependencies |

## Data and acknowledgments

| Dataset | Role in ReviewSense |
| --- | --- |
| [LABR](https://github.com/mohamedadaly/LABR) · Mohamed Aly and Amir Atiya | Arabic book reviews for the baseline, vocabulary, validation, and evaluation. See the [original documentation](data/raw/README.md) and [license](data/raw/LICENSE). |
| [BRAD](https://github.com/elnagara/BRAD-Arabic-Dataset) · [Parquet mirror](https://huggingface.co/datasets/asas-ai/BRAD) | Additional book reviews for training. We used the unbalanced split because it includes three-star reviews. |
| [ArSarcasm](https://github.com/iabufarha/ArSarcasm) · Ibrahim Abu Farha and Walid Magdy | Annotated Arabic tweets for the separate sarcasm classifier. See the [license](data/raw/ArSarcasm-LICENSE.txt). |

The original reviews belong to their respective authors. The public package excludes the raw review and tweet datasets and the generated review table. The setup scripts keep these files local. Check the source terms before redistributing data or publishing a copy of the project.
