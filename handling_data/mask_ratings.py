"""
Remove self-reported star ratings from the review text of the existing
train/test split, so a model cannot read the label straight out of phrases
like "3.5 stars", "4/5", "two out of five" or "*****".

The rows, their order and the labels stay exactly as in train.csv/test.csv
(same split, seed 42); only the text column changes. Writes
  train_masked.csv / test_masked.csv   (Colab, DistilBERT)
  train_masked.arff / test_masked.arff (Weka)
next to the originals, which are kept.

What is removed (case-insensitive; the matched phrase is deleted, not
replaced by a placeholder word, so no new token is added to the vocabulary):
  1. A number followed by star/stars, with up to three describing words in
     between: "5 stars", "3.5-star", "four and a half stars",
     "2 1/2 stars", "4 to 4+ stars", "3.5 fangtastic stars",
     "5 shiny golden stars", "ten stars", "a million stars".
  2. Scores out of 5 or 10: "4/5", "4.5 / 5", "3,75/5", "9/10",
     "4 out of 5", "three out of five stars".
  3. A number right after a rating word: "rating: 3.5", "rated it 4",
     "my rating 4.65", and "gave it a 4" / "giving this 3.5".
  4. A number with an asterisk: "4*", "4.5*".
     Bare scores: half/quarter points ("3.5 I debated...", "the 4.5 rating";
     not series numbers like "Book #3.5"), "a 4." / "a solid 3.5" / "more like
     a 2.5" (the word is kept, the number dropped), and "3 for me".
  5. Star symbols (★ ☆ ⭐ etc.) and runs of asterisks ("*****",
     "***HIGHLY"), which Weka's tokenizer would keep as (part of) words.
     Asterisks inside a word ("b***h") are kept.
The bare words "star"/"stars" without a number are kept ("all the stars",
"lost a star", "Star Wars"), because they do not say which rating was given.

Usage
  python mask_ratings.py data-split
"""
import csv
import os
import re
import statistics
import sys
from collections import Counter

from clean_goodreads import LABELS, WORD, write_arff

NUM_WORD = (r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
            r"twenty|fifty|hundred|thousand|million|billion|infinite|infinity|half|a\s+half|a\s+million|"
            r"a\s+hundred|a\s+thousand|a\s+billion|all\s+five|all\s+ten")
# Start of a number: not inside a word or another number ("2015", "13.5"), but
# allowed right after sentence dots ("series..2 stars").
START = r"(?<!\w)(?<!\d[.,])"
# One number: digits with decimals ("3.5", "3,75", ".5"), fractions ("1/2", "½"),
# trailing pluses ("5+", "5+++++"), "-ish" ("3.5ish", "3.5...ish"), or a number
# word; optionally "and a half". Four-digit numbers (years) are not matched.
ONE_NUM = (r"(?:\(?(?:(?:\d{1,3}|\d{5,})(?:[.,]\d+)?|[.,]\d+)(?:\s*(?:½|1/2))?\)?|½|" + NUM_WORD + r")"
           r"(?:\s*\++|\s+(?:and\s+(?:a\s+)?(?:half|quarter|three\s+quarters?)|plus))?(?:\.{0,3}\s*-?ish)?")
# a range: "3-4", "3.5 to 4", "4 or 5", "4/4.5"
NUM = ONE_NUM + r"(?:\s*(?:-|–|to|or|/)\s*" + ONE_NUM + r")?"
# Up to four describing words between the number and "stars" ("shiny golden",
# "'oh wick'", "Jalal and Despina", "Bloodwarm, Alluring, Honourable").
# Function words other than "and" are not allowed, so "one of the stars" is kept.
STOP = (r"of|the|a|an|in|on|at|or|to|from|for|with|by|is|was|are|were|be|"
        r"my|his|her|their|our|your|its|this|that|these|those|i|you|he|she|it|we|they|"
        r"who|which|what|out|than|then|but|so|as|into|over|under|among|all")
GAP = r"""(?:[\s,~=&"'-]+(?!(?:""" + STOP + r""")\b)[a-z][a-z'-]*){0,4}"""
DECIMAL_END = r"(?![\w%]|[.,]\d)"  # do not stop in the middle of "3.0" or "4.5"

PATTERNS = [
    # "4.5 out of 5 (stars)", "three out of five", "9 out of 10"
    ("out of", re.compile(START + NUM + r"\s+out\s+of\s+(?:5|five|10|ten)\b(?:\s+stars?\b)?", re.I)),
    # "4/5", "4.5 / 5.0", "3,75/5", "9/10" (optionally followed by "stars"); not dates like "4/5/2016"
    ("x/5 or x/10", re.compile(r"(?<![\w./])\d+(?:[.,]\d+)?\s*/\s*(?:5|10)(?:\.0+)?(?![\w/]|[.,]\d)(?:\s+stars?\b)?", re.I)),
    # "3.5 stars", "five-star", "4 to 4+ stars", "5 shiny golden stars", "6~ Ilona Andrews stars"
    ("number + star(s)", re.compile(START + NUM + GAP + r"""["'\s~=-]*\*?\s*stars?\b""", re.I)),
    # "half a star", ".5 of a star", "1/2 a star"
    ("part of a star", re.compile(START + NUM + r"\s+(?:of\s+)?a\s+star\b", re.I)),
    # "rating: 3.5", "rated it a 4", "my rating 4.65"
    ("rating + number", re.compile(r"\b(?:rating|rated|rate|score|grade|verdict)\s*[:=-]?\s*(?:it\s+|this(?:\s+book|\s+one)?\s+)?"
                                   r"(?:an?\s+)?\d+(?:[.,]\d+)?(?:\s*\++)?" + DECIMAL_END, re.I)),
    # "gave it a 4", "giving this 3.5", "I'd give it 2"
    ("give it + number", re.compile(r"\bg(?:ive|ave|iving)\s+(?:it|this(?:\s+book|\s+one)?|the\s+book)\s+(?:an?\s+)?"
                                    r"\d+(?:[.,]\d+)?(?:\s*\++)?(?![\w%/]|[.,]\d)", re.I)),
    # "5 out 5", "it from 4 to 3 for me" style leftovers: "N for me", "N from me", "N rounded"
    ("number for me", re.compile(START + r"(?:[0-9]|10)(?:[.,]\d+)?(?![.,]?\d)(?:\s*\++|-?ish)?\s+(?:out\s+5\b|(?=for\s+me\b|from\s+me\b|rounded\b))", re.I)),
    # "a 3.5", "a solid 4.", "more like a 2.5", "give the book a 5": keep the word, drop the number
    ("a + number", re.compile(r"\b(an?|solid|strong|low|high|generous|weak|easy|maybe|probably|like)\s+"
                              r"(?:[0-9]|10)(?:[.,]\d+)?(?![.,]?\d)(?:\s*\++|-?ish)?"
                              r"(?=\s*(?:[.!,;:)]|$|for\s+me\b|from\s+me\b|overall\b|rounded\b|in\s+my\b|if\s+i\b|because\b|but\b|versus\b|vs\b|that\s+to\b))", re.I), r"\1"),
    # bare half/quarter-point scores ("3.5 I debated...", "Hence the 4.5 rating"), but not
    # series numbers ("Book #3.5", "book 2.5", "volume 1.5", "novella 2.5", "(#2.5)")
    ("x.5 score", re.compile(r"(?<![\w.,/#])(?<!book )(?<!books )(?<!volume )(?<!vol\. )(?<!vol )(?<!novella )(?<!part )"
                             r"(?<!episode )(?<!season )(?<!chapter )(?<!series )(?<!version )(?<!edition )(?<!level )(?<!number )(?<!no\. )"
                             r"[0-5][.,](?:25|5|75)(?:\s*\++|-?ish)?(?![\w/%]|[.,]\d)"
                             r"(?!\s*(?:hours?|hrs?|minutes?|mins?|seconds?|days?|weeks?|months?|years?|pages?|percent|"
                             r"million|billion|thousand|times|miles?|km|inches|feet|ft|kg|lbs?|pounds|cm|mm|m|gb|mb)\b)", re.I)),
    # "4*", "4.5*", "5 *"
    ("number + *", re.compile(START + r"\d(?:[.,]\d+)?\s?\*+(?!\w)")),
    # star symbols
    ("star symbol", re.compile(r"[★☆⭐✩✪✫✬✭✮✯✰🌟]+")),
    # runs of asterisks, e.g. "*****", "***HIGHLY", "STARS*****" (but not "b***h")
    ("asterisk run", re.compile(r"(?<![\w*])\*+|\*+(?![\w*])")),
]


def mask(text, hits):
    for name, pattern, *repl in PATTERNS:
        text, n = pattern.subn((repl[0] + " ") if repl else " ", text)
        if n:
            hits[name] += n
    return " ".join(text.split())


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "book_id", "rating", "label", "text"])
        for r in rows:
            w.writerow([r["review_id"], r["book_id"], r["rating"], r["label"], r["text"]])


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    lines = ["Rating-phrase masking (mask_ratings.py), applied to the same rows as train/test", ""]
    lines.append(f"{'':10}{'reviews':>9}{'changed':>9}{'share':>8}{'<10 words after':>17}")
    pattern_hits = Counter()
    for part in ["train", "test"]:
        rows = read_csv(os.path.join(d, f"{part}.csv"))
        changed = Counter()
        short = Counter()
        for r in rows:
            new = mask(r["text"], pattern_hits)
            if new != r["text"]:
                changed[r["label"]] += 1
            if len(WORD.findall(new.lower())) < 10:
                short[r["label"]] += 1
            r["text"] = new
        write_csv(rows, os.path.join(d, f"{part}_masked.csv"))
        write_arff(rows, os.path.join(d, f"{part}_masked.arff"), f"goodreads_fantasy_{part}_masked")
        lines.append(part)
        for c in LABELS:
            n = sum(r["label"] == c for r in rows)
            lines.append(f"  {c:8}{n:>9,}{changed[c]:>9,}{changed[c] / n:>8.1%}{short[c]:>17,}")
        n = len(rows)
        lines.append(f"  {'total':8}{n:>9,}{sum(changed.values()):>9,}{sum(changed.values()) / n:>8.1%}{sum(short.values()):>17,}")
        lines.append(f"  median words after masking: {statistics.median(len(WORD.findall(r['text'].lower())) for r in rows):.0f}")
    lines.append("")
    lines.append("Phrases removed by pattern (train + test): " +
                 ", ".join(f"{k} {v:,}" for k, v in pattern_hits.most_common()))
    report = "\n".join(lines)
    print(report)
    return report


if __name__ == "__main__":
    main()
