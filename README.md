# Predicting Rating Sentiment from Goodreads Fantasy Reviews

Code and results for my data mining final project.

**Research question:** Can the text of a Goodreads fantasy review predict whether its rating is negative (1–2 stars), neutral (3 stars) or positive (4–5 stars), and which words separate liked books from disliked ones?

The project compares three classical models trained in Weka on TF-IDF features (logistic regression, a J48 decision tree and a random forest) with a fine-tuned DistilBERT model. All four use the same 30,000 reviews and the same training and test split.

**Contents:** [Results](#results) · [Repository structure](#repository-structure) · [Data](#data) · [Setup](#setup) · [How to reproduce](#how-to-reproduce) · [Where to find each result in the paper](#where-to-find-each-result-in-the-paper) · [Limitations](#limitations) · [References](#references)

## Results

Final scores on the 6,000 test reviews. Macro-F1 is the main metric because 69.4% of the reviews are positive, so a model can reach a high accuracy without finding any negative or neutral reviews.

| Model | Final setting | Macro-F1 | Accuracy | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|---|
| **DistilBERT** | learning rate 2e-5, epoch 1 | **0.651** | 72.8% | 0.615 | 0.503 | 0.836 |
| Random forest | 500 trees, minimum leaf size 40 | 0.595 | 71.2% | 0.497 | 0.460 | 0.827 |
| Logistic regression | ridge 10 | 0.552 | 65.8% | 0.446 | 0.419 | 0.791 |
| J48 decision tree | minimum leaf size 20 | 0.449 | 53.6% | 0.340 | 0.324 | 0.684 |
| *Always predict positive* | | *0.273* | *69.4%* | *0* | *0* | *0.819* |

- **Review text predicts the rating, but only partly.** Every model is far above the baseline on macro-F1, and neutral is the hardest class for all of them.
- **Positive reviews are marked by anticipation and emotion** ("can't wait", "loved it", "cry").
- **Negative reviews are marked by giving up and disappointment** ("dnf", "waste", "disappointed").
- **Neutral reviews have few words of their own.** They share their vocabulary with both other classes.

## Repository structure

```
├── handling_data/     Python scripts: data preparation, word analysis, figures
├── unmasked/          Weka results before written ratings were removed from the text
├── masked/            Weka results after removing them, before tuning
├── tuning_results/    Weka tuning runs, scored on the validation set
├── final results/     Weka results of the tuned models on the test set
├── deeplearning/      DistilBERT notebooks and results
└── error_analysis/    Predictions of all four models and the analysis of their mistakes
```

The Weka result files are plain text, including the ones without a file extension. The `Scheme:` line in a Weka output shows the exact settings of that run.

### `handling_data/`

| File | What it does |
|---|---|
| `clean_goodreads.py` | Cleans the original reviews, draws the 30,000-review sample and makes the 80/20 split |
| `mask_ratings.py` | Removes ratings that reviewers wrote in their own text, such as "3.5 stars" or "4/5" |
| `make_val_split.py` | Sets aside 10% of the training data as the validation set for the Weka models |
| `logistic_top_words.py` | Ranks the logistic regression words shown in Figure 2 |
| `top_words_chart.py` | Draws Figure 2 |
| `confusion_figure_two_models.py` | Draws Figure 1 (DistilBERT and random forest) |
| `confusion_figure.py` | Draws the same figure for all four models (not used in the paper) |
| `word_usage_counts.py` | Counts how the top words are used, for example how often "finish" is part of "didn't finish" |
| `word_usage_output.txt` | Output of `word_usage_counts.py` |
| `best_logistic_filterstop.py`, `best_j48.py`, `best_rf_filterstop.py` | First look at the top words of each Weka model |

`best_logistic_filterstop.py` and `logistic_top_words.py` give different lists. The first ranks negative and neutral words only against the positive class. The second made the final list: it scores each word by how far its coefficient for one class is above the next closest class, then removes terms made up only of function words and terms that are not most frequent in the class they point to.

### `unmasked/` and `masked/`

Both folders hold the test results of the three Weka models before tuning, with their word lists. Some reviewers write their rating in the review, which gives the answer away, so these phrases were removed and the models were trained again. All other results in this repository use the masked text.

| Macro-F1 before tuning | `unmasked/` | `masked/` |
|---|---|---|
| Logistic regression | 0.558 | 0.548 |
| J48 | 0.481 | 0.464 |
| Random forest | 0.498 | 0.495 |

### `tuning_results/`

Each file is one Weka run, trained on 21,600 reviews and scored on the 2,400 validation reviews. The setting with the highest validation macro-F1 was chosen for each model.

| File | Setting | Validation macro-F1 |
|---|---|---|
| `rf_tuning/rf-1_val` | 100 trees, minimum leaf size 1 (default) | 0.524 |
| `rf_tuning/rf-2_val` | 500 trees, minimum leaf size 1 | 0.519 |
| `rf_tuning/rf-3_val` | 500 trees, minimum leaf size 5 | 0.576 |
| `rf_tuning/rf-4_val` | 500 trees, minimum leaf size 10 | 0.604 |
| `rf_tuning/rf-5_val` | 500 trees, minimum leaf size 20 | 0.619 |
| **`rf_tuning/rf-6_val`** | **500 trees, minimum leaf size 40** | **0.623** |
| `rf_tuning/rf-7_val` | 500 trees, minimum leaf size 80 | 0.619 |
| `rf_tuning/rf-8_val` | 500 trees, minimum leaf size 40, 50 words per split instead of 12 | 0.616 |
| `j48_tuning/j48-1_val` | minimum leaf size 2 (default) | 0.470 |
| `j48_tuning/j48-2_val` | minimum leaf size 10 | 0.469 |
| **`j48_tuning/j48-3_val`** | **minimum leaf size 20** | **0.473** |
| `logreg_tuning/logreg-1_val` | ridge 1 | 0.561 |
| **`logreg_tuning/logreg-2_val`** | **ridge 10** | **0.583** |

### `final results/`

| File | What it is |
|---|---|
| `rf-6_test`, `logreg-2_test`, `j48-3_test` | Test results of the tuned models. The numbers match the winning runs in `tuning_results/`. |
| `rf_confusion`, `logreg_confusion`, `j48_confusion` | Confusion matrices on the test set |
| `rf_M40_test_with_importance.txt` | The same random forest as `rf-6_test`, run again with word importance turned on |
| `rf_words_final.txt`, `logreg_words_final.txt`, `j48_words_final.txt` | The word information from each model's Weka output |

### `deeplearning/`

| File or folder | What it is |
|---|---|
| `ipynb_files/distilbert_goodreads.ipynb` | Trains and tests DistilBERT with a learning rate of 2e-5 |
| `ipynb_files/distilbert_lr_comparison.ipynb` | Compares learning rates 1e-5, 2e-5 and 3e-5 on the validation set |
| `ipynb_files/*_outputs.ipynb` | The same two notebooks with their outputs saved |
| `run_full/` | Training history and test results of the final model (2e-5) |
| `run_lr1e-5/`, `run_lr3e-5/` | Training history and summary for the other two learning rates |
| `lr_comparison/` | Comparison of the three learning rates, and the test results of the winner |

The trained model is not included because of its size. Run the notebook to train it again.

### `error_analysis/`

| File | What it is |
|---|---|
| `error_analysis.py` | Matches every model's predictions to the test reviews and summarizes the mistakes |
| `test_predictions.csv` | DistilBERT predictions |
| `pred_rf.csv`, `pred_logistic.csv`, `pred_j48.csv` | Weka predictions, in the same order as the test set |
| `noj48_error_summary.txt` | Summary for the three strongest models. The paper uses this one for counts across models, such as the 839 reviews that all three got wrong. |
| `error_summary.txt` | The same summary with J48 included |
| `mcnemar_test.py` | Runs McNemar's test on every pair of models, using the counts in `error_summary.txt`; saves `mcnemar_results.txt` |

## Data

The reviews come from the [UCSD Goodreads dataset](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/UCSD%20Book%20Graph.html) (Wan & McAuley, 2018; Wan et al., 2019), Fantasy & Paranormal genre.

**The review data is not included here.** The dataset is for academic use only, and its authors ask people not to redistribute it. The scripts rebuild the exact files used in this project from the original download.

`clean_goodreads.py` starts from 3,424,641 reviews and:

1. removes 113,762 reviews with a rating of 0, which means the book was not rated
2. removes 242,939 reviews of works with fewer than 100 ratings, counted over all editions of a book
3. keeps a random 10% of the rest (307,350)
4. removes HTML tags, links and spoiler markers from the text
5. removes 35,175 reviews that are empty or under 10 words, 16,240 that are not in English and 340 duplicates
6. draws 30,000 of the remaining 255,595 reviews at random and splits them 80/20, stratified by class (seed 42)

`mask_ratings.py` then removes written ratings from the text. About 17% of the reviews had at least one.

| Class | Stars | Training | Test | Share |
|---|---|---|---|---|
| Negative | 1–2 | 2,476 | 619 | 10.3% |
| Neutral | 3 | 4,874 | 1,218 | 20.3% |
| Positive | 4–5 | 16,650 | 4,163 | 69.4% |
| Total | | 24,000 | 6,000 | 100% |

## Setup

- **Python 3** with three packages:
  ```
  pip install pandas scikit-learn matplotlib
  ```
- **[Weka](https://ml.cms.waikato.ac.nz/weka/) 3.8** for the classical models.
- **Google Colab** with a T4 GPU for DistilBERT.

## How to reproduce

Run all commands from the main folder of the repository.

### 1. Rebuild the data

Download these two files from the [dataset's genre folder](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/) (about 1.5 GB together) and put them in a new folder called `data`:

- `goodreads_reviews_fantasy_paranormal.json.gz`
- `goodreads_books_fantasy_paranormal.json.gz`

Then run the three scripts in this order.

```
python handling_data/clean_goodreads.py data/goodreads_reviews_fantasy_paranormal.json.gz data/goodreads_books_fantasy_paranormal.json.gz data
python handling_data/mask_ratings.py data
python handling_data/make_val_split.py data data
```

| Files created in `data/` | Reviews | Used for |
|---|---|---|
| `train.csv`, `test.csv`, `train.arff`, `test.arff` | 24,000 / 6,000 | Results in `unmasked/` |
| `train_masked.arff`, `test_masked.arff` | 24,000 / 6,000 | Weka |
| `train_masked.csv`, `test_masked.csv` | 24,000 / 6,000 | DistilBERT, word counts, error analysis |
| `train90_masked.arff`, `val10_masked.arff` | 21,600 / 2,400 | Tuning in Weka |

### 2. Train the classical models in Weka

1. In the **Preprocess** tab, open the training file: `train90_masked.arff` for tuning or `train_masked.arff` for the final models.
2. In the **Classify** tab, choose **Supplied test set** and open `val10_masked.arff` for tuning or `test_masked.arff` for the final models. Set the class to `rating_class`.
3. Right-click the classifier box, choose **Enter configuration...**, and paste the line below. It turns the text into TF-IDF weights for single words and two-word phrases, balances the class weights, and trains the final random forest.

```
weka.classifiers.meta.FilteredClassifier -F "weka.filters.MultiFilter -F \"weka.filters.unsupervised.attribute.StringToWordVector -R first-last -W 2000 -prune-rate -1.0 -C -T -I -N 0 -L -stemmer weka.core.stemmers.NullStemmer -stopwords-handler weka.core.stopwords.Null -M 1 -tokenizer \\\"weka.core.tokenizers.NGramTokenizer -max 2 -min 1 -delimiters \\\\\\\" \\\\\\\\r\\\\\\\\n\\\\\\\\t.,;:\\\\\\\\\\\\\\\'\\\\\\\\\\\\\\\"()?!\\\\\\\"\\\"\" -F \"weka.filters.supervised.instance.ClassBalancer -num-intervals 10\" -S 1" -S 1 -W weka.classifiers.trees.RandomForest -- -P 100 -I 500 -num-slots 4 -K 0 -M 40.0 -V 0.001 -S 1
```

For the other models, replace everything from `weka.classifiers.trees.RandomForest` to the end:

| Model | Final configuration |
|---|---|
| Random forest | `weka.classifiers.trees.RandomForest -- -P 100 -I 500 -num-slots 4 -K 0 -M 40.0 -V 0.001 -S 1` |
| Logistic regression | `weka.classifiers.functions.Logistic -- -R 10.0 -M -1 -num-decimal-places 4` |
| J48 | `weka.classifiers.trees.J48 -- -C 0.25 -M 20` |

For tuning, change the number of trees (`-I`), minimum leaf size (`-M` for random forest and J48), words per split (`-K`) or ridge (`-R`) to the values in the [tuning table](#tuning_results).

On my computer, the final models took 137 seconds (random forest), 460 seconds (logistic regression) and 1,498 seconds (J48) to train.

### 3. Train DistilBERT on Colab

1. In Google Drive, make a folder called `distilbert_goodreads` in My Drive and upload `train_masked.csv` and `test_masked.csv`.
2. Open `distilbert_goodreads.ipynb` in Colab, choose a T4 GPU as the runtime, and run all cells. Training took about 8 minutes.
3. Run `distilbert_lr_comparison.ipynb` the same way to repeat the learning-rate comparison. It reuses the first notebook's 2e-5 run.

Both notebooks save their results in the same Drive folder. If Colab disconnects, run all cells again and training continues from the last finished epoch.

### 4. Word analysis and figures

```
python handling_data/logistic_top_words.py "final results/logreg-2_test" data/train_masked.csv data/top_words.csv
python handling_data/top_words_chart.py data/top_words.csv figure2_top_words.png
python handling_data/confusion_figure_two_models.py figure1_confusion_matrices.png
python handling_data/word_usage_counts.py data/train_masked.csv > handling_data/word_usage_output.txt
```

Weka splits words at apostrophes, so "can't wait" appears as "t wait" and "didn't finish" as "t finish" in the word lists.

### 5. Error analysis

Copy `data/test_masked.csv` into `error_analysis/`, then run:

```
python error_analysis/error_analysis.py
```

This replaces `error_summary.txt`. To repeat the version without J48, move `pred_j48.csv` out of the folder first.

The script also writes `error_all_reviews.csv`, `error_all_wrong.csv` and `error_examples.csv`. These contain review text, as does `test_masked.csv`, so they should not be uploaded or shared.

To make new Weka prediction files, open **More options...** in the Classify tab before the final run, set **Output predictions** to **CSV**, and set its `outputFile` to `pred_rf.csv`, `pred_logistic.csv` or `pred_j48.csv`.

## Where to find each result in the paper

| In the paper | Files |
|---|---|
| Table 1, class distribution | `handling_data/clean_goodreads.py` |
| Section 3.4, effect of removing written ratings | `unmasked/`, `masked/` |
| Table 2, tuning | `tuning_results/`, `deeplearning/lr_comparison/` |
| Table 3, final results | `final results/`, `deeplearning/run_full/` |
| Figure 1, confusion matrices | `handling_data/confusion_figure_two_models.py` |
| Figure 2, top words per class | `handling_data/logistic_top_words.py`, `handling_data/top_words_chart.py` |
| Table 4, share of reviews that contain each term | `handling_data/logistic_top_words.py` (all terms except "meh"), `handling_data/word_usage_output.txt` ("meh") |
| Section 5.3, how the words are used | `handling_data/word_usage_counts.py`, `handling_data/word_usage_output.txt` |
| Table 5 and Section 5.4, errors | `error_analysis/` |

## Limitations

- The results come from 30,000 English reviews in one genre, collected no later than 2017.
- There is one training and test split and one training run per model.
- Star ratings are personal, so some reviews cannot be matched to their rating from the text alone.
- Retraining DistilBERT may give slightly different scores, since GPU training is not fully repeatable.

## References

- Wan, M., & McAuley, J. (2018). Item recommendation on monotonic behavior chains. *RecSys 2018*. https://doi.org/10.1145/3240323.3240369
- Wan, M., Misra, R., Nakashole, N., & McAuley, J. (2019). Fine-grained spoiler detection from large-scale review corpora. *ACL 2019*. https://doi.org/10.18653/v1/P19-1248
- Hall, M., Frank, E., Holmes, G., Pfahringer, B., Reutemann, P., & Witten, I. H. (2009). The WEKA data mining software: An update. *ACM SIGKDD Explorations Newsletter, 11*(1), 10–18. https://doi.org/10.1145/1656274.1656278
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. https://arxiv.org/abs/1910.01108
