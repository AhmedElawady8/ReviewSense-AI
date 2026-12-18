# ReviewSense AI verification report

## Scope

The downloaded Windows project matched the source files used for the review. We tested its trained models and browser workflows, then checked the GitHub edition with a fresh LABR download and reconstructed data splits. The release changes setup and documentation. It uses the same trained models. We did not retrain every estimator or test other operating systems.

## Results on labeled reviews

| Evaluation set | Mode | Accuracy | Macro F1 | Correct three-star classifications | MAE in stars |
| --- | --- | ---: | ---: | ---: | ---: |
| LABR test, 8,939 | Balanced | 72.97% | 60.11% | 627 / 1,744 | 0.686 |
| LABR test, 8,939 | Neutral focus | 72.93% | 61.21% | 760 / 1,744 | 0.686 |
| Additional BRAD, 2,000 | Balanced | 68.80% | 58.84% | 145 / 464 | 0.719 |
| Additional BRAD, 2,000 | Neutral focus | 68.70% | 60.05% | 181 / 464 | 0.719 |

Both modes classified all examples. MAE uses the exported two-decimal estimates. Three stars serve as the neutral label. Neutral focus caught 36 more three-star reviews on the additional sample, with two fewer correct classifications overall.

The BRAD check uses new rows from a known source. It cannot establish performance on a new platform. We reconstructed the training order with seed 42, skipped all 300,000 BRAD candidates considered during training, and excluded normalized prefixes of 90 characters matching LABR or those candidates. We took the first 2,000 eligible rows from the next 10,000 candidates after removing short reviews and normalized duplicates. Books and authors may recur. [Machine-readable results](reports/verification.json)

## Independent text examples

We uploaded six short excerpts from public Abjjad reviews as a CSV with no ratings. These are qualitative examples selected by wording. We did not treat our reading of them as verified labels. The links lead to the source pages. The descriptions below paraphrase the excerpts.

| Reader's point | Neutral focus | Stars |
| --- | --- | ---: |
| [Engaging events and fluent narration](https://www.abjjad.com/book/1034046406659/الجريمة-الكاملة/1033745760259/reviews) | Positive | 3.93 |
| [Praise for the writing style](https://www.abjjad.com/book/1034079502341/مدن-الحليب-والثلج/1033778855941/reviews/2) | Positive | 4.36 |
| [Average plot and dialogue](https://www.abjjad.com/book/2805530625/قناع-بلون-السماء/2806579201/reviews/4) | Neutral | 2.45 |
| [Mixed feelings without regretting the read](https://www.abjjad.com/book/2821226736/عهود-الهلاك/2822275312/reviews) | Negative | 1.43 |
| [A recommendation against reading the book](https://www.abjjad.com/book/2777678006/شيخوخة-الامير-الصغير/2778726582/reviews) | Negative | 1.00 |
| [A waste of time](https://www.abjjad.com/book/2801532948/سبيل/2802581524/reviews) | Negative | 1.66 |

The fourth excerpt is a useful failure case. The classifier lost the positive part of a mixed Egyptian opinion. The separate sarcasm SVM also flagged it. Neither output should substitute for reading the original.

## Functional checks

- Four automated tests passed on the downloaded project and again after preparing the GitHub edition. They cover data splits, prediction behavior, language cues and Streamlit navigation.
- Chromium opened all eight pages without a Streamlit exception. The run switched color palettes, viewed regression comparisons, trained a decision tree and checked the error message for invalid UTF-8.
- Browser imports and downloads covered a seven-row example CSV, six outside excerpts, a three-row TSV with a header, a two-row headerless LABR file and the complete LABR TSV.
- We compared all 63,257 exported rows against the original text and ratings, allowing the protective apostrophe for spreadsheet formulas. Six rows returned Unknown with no rating. Every numeric prediction fell between 1 and 5. The complete upload includes training data and measures file handling only.

## Repeat the checks

After setup, run the following commands from the project root in the activated environment.

```powershell
python -m unittest discover -s tests -v
python verify_models.py
```

The second command downloads the pinned BRAD source if missing, checks its hash and writes a local audit to work/verification.json. It does not modify the models. The manual browser checks are separate from these commands.
