"""
Clean the UCSD Goodreads Fantasy & Paranormal reviews and make one fixed
train/test split for the rating-class prediction task.

Labels: 1-2 stars = negative, 3 stars = neutral, 4-5 stars = positive.

Steps
  1. Read the gzipped JSON-lines file one review at a time.
  2. Drop reviews with 0 stars (0 means "no rating given").
     Drop reviews of books whose work (all editions of the book together,
     using work_id from the book metadata) has fewer than 100 ratings.
  3. Keep a random 10% of the remaining reviews (fixed seed) so the
     data fits in memory on a laptop.
  4. Clean the text: decode HTML entities, remove HTML tags, Goodreads
     spoiler markers and links, collapse whitespace.
  5. Drop reviews that are too short (< 10 words), not English, or exact
     duplicates of an earlier review text.
  6. Draw the final sample (30,000 reviews by default):
       natural  - keep the real class proportions (default; use class
                  weights when training), or
       balanced - the same number of reviews per class (--balanced).
  7. Split 80/20, stratified by class, with a fixed seed.
  8. Write train/test as CSV (for Colab / DistilBERT) and ARFF (for Weka).

Only the Python standard library is used.

Usage
  python clean_goodreads.py goodreads_reviews_fantasy_paranormal.json.gz goodreads_books_fantasy_paranormal.json.gz out_dir
  python clean_goodreads.py <reviews> <books> <out_dir> --n 20000 --balanced
"""
import argparse
import csv
import gzip
import html
import json
import os
import random
import re
import statistics
from collections import Counter

LABELS = ["negative", "neutral", "positive"]

# Common English function words, and common function words of the other
# languages that appear most in this dataset (Spanish, Portuguese, Dutch,
# Italian, German, Indonesian, Czech/Slovak/Bulgarian transliterated).
# A review counts as English when at least 15% of its words are English
# function words AND it has more English than non-English function words.
# (English reviews are usually 40-50%; other languages mostly score below 10%.)
ENGLISH_WORDS = set("""
the a an and or but if of to in on at for with from by about as into than
is are was were be been being am do does did have has had will would can
could should may might must shall i me my you your he him his she her it its
we us our they them their this that these those there here what which who
not no so very just too all some any more most much many really also only
""".split())
OTHER_WORDS = set("""
que de la el los las y es una por para con muy pero se lo del su como
um uma nao livro os em do da mais e o
het een van ik dat niet boek en is
di che non il sono questo
und der das ich nicht ist ein
yang ini itu saya dengan
je na se jsem ale si za
""".split()) - ENGLISH_WORDS

SPOILER_MARKERS = re.compile(r"\((view|hide) spoiler\)[\[\]]?|\*\* spoiler alert \*\*", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
LINK = re.compile(r"(https?://\S+|\bwww\.\S+)", re.IGNORECASE)
WORD = re.compile(r"[a-z']+")


def rating_to_label(stars):
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


def clean_text(text):
    text = html.unescape(text)
    text = SPOILER_MARKERS.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    text = LINK.sub(" ", text)
    return " ".join(text.split())  # collapse spaces, tabs and newlines


def is_english(words):
    english = sum(1 for w in words if w in ENGLISH_WORDS)
    other = sum(1 for w in words if w in OTHER_WORDS)
    return english / len(words) >= 0.15 and english > other


def popular_books(books_path, min_ratings):
    """Return the set of book_ids whose work has at least min_ratings ratings.

    Each edition of a book has its own book_id and ratings_count; editions
    of the same book share a work_id, so we add up ratings_count per work_id.
    """
    work_of_book = {}
    work_ratings = Counter()
    with gzip.open(books_path, "rt", encoding="utf-8") as f:
        for line in f:
            book = json.loads(line)
            work_of_book[book["book_id"]] = book["work_id"]
            work_ratings[book["work_id"]] += int(book["ratings_count"] or 0)
    return {b for b, w in work_of_book.items() if work_ratings[w] >= min_ratings}


def arff_quote(text):
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "book_id", "rating", "label", "text"])
        for r in rows:
            w.writerow([r["review_id"], r["book_id"], r["rating"], r["label"], r["text"]])


def write_arff(rows, path, relation):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"@relation {relation}\n\n")
        f.write("@attribute review_text string\n")
        f.write("@attribute rating_class {" + ",".join(LABELS) + "}\n\n@data\n")
        for r in rows:
            f.write(arff_quote(r["text"]) + "," + r["label"] + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", help="goodreads_reviews_fantasy_paranormal.json.gz")
    p.add_argument("books", help="goodreads_books_fantasy_paranormal.json.gz (book metadata)")
    p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=30000, help="final sample size")
    p.add_argument("--balanced", action="store_true", help="equal reviews per class")
    p.add_argument("--keep", type=float, default=0.10, help="share of reviews read into memory")
    p.add_argument("--min-words", type=int, default=10)
    p.add_argument("--min-work-ratings", type=int, default=100)
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    counts = Counter()
    books_ok = popular_books(args.books, args.min_work_ratings)
    counts["books with enough ratings"] = len(books_ok)
    for key in ["total reviews in file", "dropped: 0 stars (whole file)",
                "dropped: work has < %d ratings (whole file)" % args.min_work_ratings,
                "randomly kept for cleaning",
                "dropped: empty or < %d words" % args.min_words, "dropped: not English", "dropped: duplicate text"]:
        counts[key] = 0  # fixes the order of the report
    pool = []
    seen_texts = set()

    # Steps 1-5: read, filter and clean
    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        for line in f:
            counts["total reviews in file"] += 1
            review = json.loads(line)
            stars = int(review["rating"])
            if stars == 0:
                counts["dropped: 0 stars (whole file)"] += 1
                continue
            if review["book_id"] not in books_ok:
                counts["dropped: work has < %d ratings (whole file)" % args.min_work_ratings] += 1
                continue
            if rng.random() >= args.keep:
                continue
            counts["randomly kept for cleaning"] += 1
            text = clean_text(review.get("review_text") or "")
            words = WORD.findall(text.lower())
            if len(words) < args.min_words:
                counts["dropped: empty or < %d words" % args.min_words] += 1
                continue
            if not is_english(words):
                counts["dropped: not English"] += 1
                continue
            if text in seen_texts:
                counts["dropped: duplicate text"] += 1
                continue
            seen_texts.add(text)
            pool.append({
                "review_id": review["review_id"],
                "book_id": review["book_id"],
                "rating": stars,
                "label": rating_to_label(stars),
                "text": text,
                "n_words": len(words),
            })

    by_class = {c: [r for r in pool if r["label"] == c] for c in LABELS}

    # Step 6: final sample
    if args.balanced:
        per_class = args.n // len(LABELS)
        sample = []
        for c in LABELS:
            if len(by_class[c]) < per_class:
                raise SystemExit(f"Only {len(by_class[c])} {c} reviews; raise --keep or lower --n")
            sample += rng.sample(by_class[c], per_class)
    else:
        sample = rng.sample(pool, min(args.n, len(pool)))

    # Step 7: stratified 80/20 split (split each class separately)
    train, test = [], []
    for c in LABELS:
        rows = [r for r in sample if r["label"] == c]
        rng.shuffle(rows)
        n_test = round(len(rows) * args.test_size)
        test += rows[:n_test]
        train += rows[n_test:]
    rng.shuffle(train)
    rng.shuffle(test)

    # Step 8: write files
    write_csv(train, os.path.join(args.out_dir, "train.csv"))
    write_csv(test, os.path.join(args.out_dir, "test.csv"))
    write_arff(train, os.path.join(args.out_dir, "train.arff"), "goodreads_fantasy_train")
    write_arff(test, os.path.join(args.out_dir, "test.arff"), "goodreads_fantasy_test")

    # Report
    lines = ["Settings: " + ", ".join(f"{k}={v}" for k, v in vars(args).items()), ""]
    lines += [f"{k}: {v:,}" for k, v in counts.items()]
    lines.append(f"clean reviews available: {len(pool):,}")
    lines.append("")
    lines.append(f"{'':10}{'clean pool':>12}{'sample':>9}{'train':>8}{'test':>7}{'share':>8}{'median words':>14}{'mean words':>12}")
    for c in LABELS:
        s = [r for r in sample if r["label"] == c]
        nw = [r["n_words"] for r in s]
        lines.append(
            f"{c:10}{len(by_class[c]):>12,}{len(s):>9,}"
            f"{sum(r['label'] == c for r in train):>8,}{sum(r['label'] == c for r in test):>7,}"
            f"{len(s) / len(sample):>8.1%}{statistics.median(nw):>14.0f}{statistics.mean(nw):>12.0f}"
        )
    lines.append(f"{'total':10}{len(pool):>12,}{len(sample):>9,}{len(train):>8,}{len(test):>7,}")
    lines.append("")
    lines.append("Star ratings in sample: " + ", ".join(
        f"{k}*={v:,}" for k, v in sorted(Counter(r['rating'] for r in sample).items())))
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.out_dir, "stats.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
