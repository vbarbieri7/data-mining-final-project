"""
Error analysis for the Goodreads rating-class models (negative / neutral / positive).

What it does
  1. Reads the 6,000 test reviews (test_masked.csv).
  2. Reads every model prediction file it can find (DistilBERT + Weka models).
     Missing files are skipped, so it works with any mix of models.
  3. Lines each prediction up with its review:
       - DistilBERT: by review_id (the file has that column).
       - Weka: by row order. Weka's inst# 1 is the first review in test_masked.arff,
         which is the same order as test_masked.csv. As a safety check, Weka's
         "actual" label must equal the true label on EVERY row, or the script stops.
  4. Writes:
       error_all_reviews.csv   every test review, true label, each model's prediction, text
       error_all_wrong.csv     reviews that EVERY model got wrong
       error_examples.csv      shortlist of readable examples for the paper/slides
       error_summary.txt       errors per model, confusion patterns, star-level and
                               length breakdowns, agreement between models

How to run
  Put this script, test_masked.csv and the prediction files in one folder, then:
      python error_analysis.py
  Needs pandas (pip install pandas).
"""

import os
import re
import sys

import pandas as pd

# ---------------- change file names here ----------------
TEST_FILE = "test_masked.csv"            # review_id, book_id, rating, label, text
PRED_FILES = {                           # model name: prediction file
    "DistilBERT":   "test_predictions.csv",   # from Colab run_full/
    "Logistic":     "pred_logistic.csv",      # Weka, Output predictions > CSV
    "RandomForest": "pred_rf.csv",
    "J48":          "pred_j48.csv",
}
OUT_PREFIX = "error_"                    # output files start with this
N_EXAMPLES_PER_GROUP = 5                 # examples per group in error_examples.csv
EXAMPLE_MIN_WORDS = 25                   # keep examples short enough to quote
EXAMPLE_MAX_WORDS = 120
# ---------------------------------------------------------

LABELS = ["negative", "neutral", "positive"]
HERE = os.path.dirname(os.path.abspath(__file__))


def find_file(name):
    """Look next to the script first, then in the folder you run it from."""
    for folder in (HERE, os.getcwd()):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def clean_label(value):
    """Weka writes labels like '3:positive'. Keep only 'positive'."""
    value = str(value).strip().strip("'\"")
    return value.split(":", 1)[1] if ":" in value else value


def read_weka_predictions(path):
    """
    Reads Weka prediction output. Works with:
      - the CSV file Weka writes (Output predictions > CSV, outputFile set), and
      - Weka output text pasted into a file (CSV or PlainText format), as long as
        the '=== Predictions on test set ===' block with the inst# header is in it.
    Returns a DataFrame: inst, actual, predicted, prob_negative/neutral/positive (if present).
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\r\n") for ln in f]

    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith("inst#")), None)
    if start is None:
        sys.exit(f"ERROR: no 'inst#' header line in {path}. Is this a Weka predictions file?")

    is_csv = "," in lines[start]   # CSV header: inst#,actual,...   PlainText header: inst#  actual ...
    rows = []
    for ln in lines[start + 1:]:
        if not ln.strip():
            if rows:
                break          # blank line after the block = end of predictions
            continue
        if is_csv:
            parts = [p.strip() for p in ln.split(",")]
        else:                  # PlainText format: columns separated by spaces,
            parts = []         # probabilities joined by commas (0.1,0.3,*0.6)
            for tok in ln.split():
                parts.extend(tok.split(","))
        if not parts[0].isdigit():
            break
        inst, actual, predicted = int(parts[0]), clean_label(parts[1]), clean_label(parts[2])
        rest = parts[3:]
        if rest and rest[0] in ("+", ""):        # error column: '+' when wrong, empty when right
            rest = rest[1:]
        probs = []
        for p in rest:
            p = p.replace("*", "")                # Weka marks the predicted class with *
            if re.fullmatch(r"\d*\.?\d+(e-?\d+)?", p):
                probs.append(float(p))
        row = {"inst": inst, "actual": actual, "predicted": predicted}
        if len(probs) >= 3:                        # outputDistribution = True: all 3 probabilities
            for lab, p in zip(LABELS, probs[-3:]):
                row["prob_" + lab] = p
        elif len(probs) == 1:                      # outputDistribution = False: only the
            row["confidence"] = probs[0]           # probability of the predicted class
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"ERROR: found the inst# header in {path} but no prediction rows under it.")
    return df


def read_distilbert_predictions(path):
    df = pd.read_csv(path)
    needed = {"review_id", "actual", "predicted"}
    if not needed.issubset(df.columns):
        sys.exit(f"ERROR: {path} needs columns {sorted(needed)}, found {list(df.columns)}")
    return df


def attach_model(test, name, path):
    """Adds pred_<name> (and conf_<name>) columns to test. Stops on any mismatch."""
    first_line = open(path, encoding="utf-8", errors="replace").readline()
    if "review_id" in first_line:                       # DistilBERT-style file
        pred = read_distilbert_predictions(path)
        if len(pred) != len(test) or set(pred["review_id"]) != set(test["review_id"]):
            sys.exit(f"ERROR: {path} does not cover the same {len(test)} test reviews.")
        pred = pred.set_index("review_id").loc[test["review_id"]].reset_index()
        how = "matched by review_id"
    else:                                               # Weka file
        pred = read_weka_predictions(path)
        if len(pred) != len(test):
            sys.exit(f"ERROR: {path} has {len(pred)} predictions, test file has {len(test)} reviews. "
                     "Was Weka given test_masked.arff as the supplied test set?")
        pred = pred.sort_values("inst").reset_index(drop=True)
        if list(pred["inst"]) != list(range(1, len(test) + 1)):
            sys.exit(f"ERROR: inst# in {path} is not 1..{len(test)} in order.")
        how = "matched by row order (inst# = row in test_masked)"

    mismatch = (pred["actual"].values != test["label"].values).sum()
    if mismatch:
        sys.exit(f"ERROR: in {path}, the true label differs from test_masked.csv on {mismatch} rows. "
                 "The rows are not lined up, so nothing was written.")

    test["pred_" + name] = pred["predicted"].values
    if {"prob_" + l for l in LABELS}.issubset(pred.columns):
        probs = pred[["prob_" + l for l in LABELS]].values
        test["conf_" + name] = probs.max(axis=1).round(3)           # confidence in its own answer
        true_idx = test["label"].map(LABELS.index).values
        test["prob_true_" + name] = probs[range(len(test)), true_idx].round(3)
    elif "confidence" in pred.columns:                               # no distribution: confidence only
        test["conf_" + name] = pred["confidence"].round(3).values
    print(f"  {name:<13} {os.path.basename(path)}  ({how}; all {len(test)} true labels agree)")


def confusion(true, pred):
    return pd.crosstab(pd.Categorical(true, LABELS), pd.Categorical(pred, LABELS),
                       rownames=["actual"], colnames=["predicted"], dropna=False)


def scores(cm):
    out = {}
    for lab in LABELS:
        tp = cm.loc[lab, lab]
        prec = tp / cm[lab].sum() if cm[lab].sum() else 0.0
        rec = tp / cm.loc[lab].sum() if cm.loc[lab].sum() else 0.0
        out[lab] = (prec, rec, 2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return out


def main():
    test_path = find_file(TEST_FILE)
    if not test_path:
        sys.exit(f"ERROR: cannot find {TEST_FILE} next to the script or in the current folder.")
    test = pd.read_csv(test_path)
    test["words"] = test["text"].astype(str).str.split().str.len()
    print(f"Test reviews: {len(test)}  ({test['label'].value_counts().to_dict()})")

    print("Prediction files:")
    models = []
    for name, fname in PRED_FILES.items():
        path = find_file(fname)
        if path is None:
            print(f"  {name:<13} {fname} not found, skipped")
            continue
        attach_model(test, name, path)
        models.append(name)
    if not models:
        sys.exit("ERROR: no prediction files found. Check the names in PRED_FILES at the top.")

    for m in models:
        test["wrong_" + m] = test["pred_" + m] != test["label"]
    wrong_cols = ["wrong_" + m for m in models]
    test["n_models_wrong"] = test[wrong_cols].sum(axis=1)
    test["all_wrong"] = test["n_models_wrong"] == len(models)

    # ---------- summary text ----------
    S = []
    S.append("ERROR ANALYSIS SUMMARY")
    S.append(f"Test set: {len(test)} reviews  " +
             "  ".join(f"{l} {int((test['label'] == l).sum())}" for l in LABELS))
    S.append("Models included: " + ", ".join(models))
    S.append("")

    S.append("1. ERRORS PER MODEL  (check: these should match the scores you reported)")
    S.append(f"{'model':<13} {'wrong':>6} {'accuracy':>9} {'macro-F1':>9}   F1 neg / neu / pos     recall neg / neu / pos")
    for m in models:
        cm = confusion(test["label"], test["pred_" + m])
        sc = scores(cm)
        acc = (test["pred_" + m] == test["label"]).mean()
        mf1 = sum(v[2] for v in sc.values()) / 3
        S.append(f"{m:<13} {int(test['wrong_' + m].sum()):>6} {acc:>9.3f} {mf1:>9.3f}   "
                 + " / ".join(f"{sc[l][2]:.3f}" for l in LABELS) + "    "
                 + " / ".join(f"{sc[l][1]:.3f}" for l in LABELS))
    S.append("")

    S.append("2. CONFUSION MATRICES  (rows = true class, columns = predicted)")
    for m in models:
        S.append(f"-- {m}")
        S.append(confusion(test["label"], test["pred_" + m]).to_string())
        S.append("")

    S.append("3. WHERE EACH TRUE CLASS GOES WHEN A MODEL IS WRONG  (share of that class's reviews)")
    for lab in LABELS:
        sub = test[test["label"] == lab]
        S.append(f"-- true {lab} ({len(sub)} reviews)")
        for m in models:
            parts = [f"-> {p} {(sub['pred_' + m] == p).mean():5.1%}" for p in LABELS if p != lab]
            S.append(f"   {m:<13} wrong {sub['wrong_' + m].mean():5.1%}   " + "   ".join(parts))
    S.append("")

    S.append("4. ERROR RATE BY STAR RATING  (is 2 harder than 1? is 4 harder than 5?)")
    by_star = test.groupby("rating")[wrong_cols].mean()
    by_star.columns = models
    by_star.insert(0, "reviews", test.groupby("rating").size())
    S.append(by_star.to_string(float_format=lambda x: f"{x:.1%}"))
    S.append("")

    S.append("5. ERROR RATE BY REVIEW LENGTH  (words, after masking)")
    bins = [0, 30, 60, 120, 250, 100000]
    names = ["<30", "30-59", "60-119", "120-249", "250+"]
    test["length_group"] = pd.cut(test["words"], bins=bins, labels=names, right=False)
    by_len = test.groupby("length_group", observed=False)[wrong_cols].mean()
    by_len.columns = models
    by_len.insert(0, "reviews", test.groupby("length_group", observed=False).size())
    S.append(by_len.to_string(float_format=lambda x: f"{x:.1%}"))
    S.append("")

    S.append("6. HOW MANY MODELS GOT EACH REVIEW WRONG")
    agree = pd.crosstab(test["label"], test["n_models_wrong"], margins=True, margins_name="total")
    S.append(agree.to_string())
    S.append(f"Reviews every model got wrong: {int(test['all_wrong'].sum())}")
    if test["all_wrong"].any():
        aw = test[test["all_wrong"]]
        S.append("  by true class: " + ", ".join(f"{l} {int((aw['label'] == l).sum())}" for l in LABELS))
        S.append("  by star: " + ", ".join(f"{r}* {n}" for r, n in aw["rating"].value_counts().sort_index().items()))
    S.append("")

    if len(models) > 1:
        S.append("7. PAIRS OF MODELS: how often both are wrong, and how often only one is")
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                wa, wb = test["wrong_" + a], test["wrong_" + b]
                S.append(f"   {a} vs {b}: both wrong {int((wa & wb).sum())}, only {a} wrong {int((wa & ~wb).sum())}, "
                         f"only {b} wrong {int((~wa & wb).sum())}")
        S.append("")

    # ---------- example shortlist ----------
    conf_cols = [c for c in test.columns if c.startswith("conf_")]
    readable = test[(test["words"] >= EXAMPLE_MIN_WORDS) & (test["words"] <= EXAMPLE_MAX_WORDS)].copy()
    readable["avg_conf"] = readable[conf_cols].mean(axis=1) if conf_cols else 0.0
    groups = [
        ("true neutral, all models said positive", (readable["label"] == "neutral") & readable["all_wrong"]
         & (readable[["pred_" + m for m in models]] == "positive").all(axis=1)),
        ("true neutral, all models said negative", (readable["label"] == "neutral") & readable["all_wrong"]
         & (readable[["pred_" + m for m in models]] == "negative").all(axis=1)),
        ("true negative, all models said positive", (readable["label"] == "negative")
         & (readable[["pred_" + m for m in models]] == "positive").all(axis=1)),
        ("true positive, all models said negative", (readable["label"] == "positive")
         & (readable[["pred_" + m for m in models]] == "negative").all(axis=1)),
    ]
    if "DistilBERT" in models and len(models) > 1:
        classical = [m for m in models if m != "DistilBERT"]
        groups.append(("DistilBERT right, every classical model wrong",
                       ~readable["wrong_DistilBERT"] & readable[["wrong_" + m for m in classical]].all(axis=1)))
    picks = []
    S.append("8. EXAMPLE GROUPS  (review counts; the shortlist takes the most confident mistakes first)")
    for title, mask in groups:
        sub = readable[mask].sort_values(["avg_conf", "review_id"], ascending=[False, True])
        S.append(f"   {title}: {int(mask.sum())} readable reviews ({EXAMPLE_MIN_WORDS}-{EXAMPLE_MAX_WORDS} words)")
        sub = sub.head(N_EXAMPLES_PER_GROUP).copy()
        sub.insert(0, "group", title)
        picks.append(sub)
    S.append("")

    # ---------- write files ----------
    keep = (["review_id", "book_id", "rating", "label"] + ["pred_" + m for m in models]
            + [c for c in test.columns if c.startswith(("conf_", "prob_true_"))]
            + ["n_models_wrong", "all_wrong", "words", "text"])
    out_dir = HERE
    files = {
        "all_reviews.csv": test[keep],
        "all_wrong.csv": test.loc[test["all_wrong"], keep],
        "examples.csv": pd.concat(picks)[["group"] + keep] if picks else pd.DataFrame(),
    }
    for suffix, df in files.items():
        df.to_csv(os.path.join(out_dir, OUT_PREFIX + suffix), index=False, encoding="utf-8-sig")
    summary_path = os.path.join(out_dir, OUT_PREFIX + "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(S) + "\n")

    print()
    print("\n".join(S[:4 + 2 + len(models)]))   # header + section 1 on screen
    print("Wrote (in " + out_dir + "):")
    for suffix in list(files) + ["summary.txt"]:
        print("  " + OUT_PREFIX + suffix)


if __name__ == "__main__":
    main()