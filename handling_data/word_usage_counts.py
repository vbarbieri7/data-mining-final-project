"""Count how the words discussed in the essay (Sections 5.3 and 6.5) are actually used.

Reads the 24,000 training reviews (train_masked.csv) and, for each word, reports
  1. how many times it appears and in how many reviews,
  2. the share of negative / neutral / positive reviews that contain it,
  3. how often each phrase pattern of interest matches, as a share of all uses of the word,
  4. the most common words directly before and after it.

Method: text is lowercased and curly apostrophes are made straight. Words are matched whole
(\\b...\\b), so "cry" does not match "crying". Each use of a word is counted for at most one
pattern: the first one in the list that matches at that spot.

Usage: python word_usage_counts.py train_masked.csv > word_usage_output.txt
"""
import csv
import re
import sys
from collections import Counter

csv.field_size_limit(10**9)
CLASSES = ["negative", "neutral", "positive"]

# word -> (regex for the word, [(pattern name, regex that must cover the word), ...])
NEG = r"(?:did not|didn't|didnt|could not|couldn't|couldnt|can't|cant|cannot|can not|don't|dont|do not|won't|wont|will not|wasn't able to|unable to|never|not)"
WORDS = {
    "missing": (r"\bmissing\b", [
        ("missing the mark / missed-target idiom", r"\bmissing the (?:mark|point|boat)\b"),
        ("goes/went/gone/go/going missing", r"\b(?:goes|went|gone|go|going) missing\b"),
        ("missing out", r"\bmissing out\b"),
        ("something/anything (was/is/felt) missing", r"\b(?:something|anything|somethings)(?: \w+| \w+'s|'s|'re)?(?: \w+)? missing\b"),
        ("was/is/are/were/felt/be/been missing (other)", r"\b(?:was|is|are|were|felt|be|been|it's|that's|i'm|i am|seemed)(?: just| really| still| also)? missing\b"),
        ("missing person/girl/sister/... (adjective before noun)", r"\b(?:a|an|the|her|his|their|some|any|of|for|these|those|other) missing\b"),
    ]),
    "finish": (r"\bfinish\b", [
        ("negated: didn't/couldn't/can't/not ... finish", NEG + r"(?: \w+){0,2} finish\b"),
        ("start/beginning to finish", r"\b(?:start|beginning) to finish\b"),
        ("to finish (other)", r"\bto finish\b"),
            ]),
    "care": (r"\bcare\b", [
        ("negated: didn't/don't/couldn't ... care", NEG + r"(?: \w+){0,2} care\b"),
        ("take/takes/took/taking care", r"\b(?:take|takes|took|taking|taken) (?:\w+ )?care\b"),
    ]),
    "wait": (r"\bwait\b", [
        ("can't/cannot wait", r"\b(?:can't|cant|cannot|can not|couldn't|could not)(?: \w+)? wait\b"),
        ("have/had to wait", r"\b(?:have|had|having|has) to wait\b"),
    ]),
    "can't wait, with 'next' or 'sequel' soon after": (r"\b(?:can't|cant|cannot|can not) wait\b", [
        ("next / sequel / book N / rest / more / series within 12 words", r"\bwait\b(?=(?:\W+[\w']+){0,11}\W+(?:next|sequel|sequels|rest|more|second|third|book|books|series|2|3)\b)"),
    ]),
    "can't wait": (r"\b(?:can't|cant|cannot|can not) wait\b", [
        ("... to read/see/start/find out/get/continue", r"\bwait to (?:\w+ )?(?:read|see|start|find|get|continue|dive|know|pick|finish|hear|check|begin|go|jump|move|delve)\b"),
        ("... for (book two, the next one, more ...)", r"\bwait for\b"),
        ("... until/till", r"\bwait (?:until|till|til)\b"),
        ("... to (other verb)", r"\bwait to\b"),
    ]),
    "oh my": (r"\boh my\b", [
        ("oh my god/gosh/goodness/gods/goddess/word/lord/heavens", r"\boh my (?:\w+ )?(?:god|gosh|goodness|gods|goddess|word|lord|heavens|gawd|glob|stars)\b"),
    ]),
    "cry": (r"\bcry\b", [
        ("made/make/makes me/you ... cry", r"\b(?:made|make|makes|making) (?:me|you|us|one|my \w+)(?: \w+){0,3} cry\b"),
        ("I ... cry / want(ed) to cry", r"\bi(?:'m|'ll|'d)?(?: \w+| \w+'t){0,4} cry\b"),
        ("laugh ... cry / cry ... laugh", r"\blaugh\w*\W+(?:\w+\W+){0,4}cry\b"),
        ("negated: didn't/don't cry", NEG + r"(?: \w+){0,2} cry\b"),
        ("far/battle/war/rallying cry", r"\b(?:far|battle|war|rallying) cry\b"),
        ("cry out / cry for", r"\bcry (?:out|for)\b"),
    ]),
    "meh": (r"\bmeh\b", []),
    "netgalley": (r"\bnetgalley\b", [
        ("exchange / honest / review within 12 words", r"\bnetgalley\b(?=(?:\W+\w+){0,12}\W+(?:exchange|honest|review)\b)"),
        ("thanks/thank you/received/provided/courtesy before", r"\b(?:thanks|thank|received|provided|courtesy|arc|copy)\b(?:\W+\w+){0,14}\W+netgalley\b"),
    ]),
    "premise": (r"\bpremise\b", [
        ("good/great/interesting/... premise", r"\b(?:good|great|interesting|intriguing|cool|fun|unique|promising|fascinating|excellent|awesome|original|neat|solid|decent|amazing|fantastic|strong|nice|clever|creative|novel)(?: \w+)? premise\b"),
        ("premise is/was/sounded/seemed (so/really/very) good/interesting/...", r"\bpremise(?: \w+){0,5} (?:good|great|interesting|intriguing|cool|fun|unique|promising|fascinating|excellent|awesome|original|neat|intrigued|potential)\b"),
        ("loved/liked/enjoyed/like/love the premise", r"\b(?:loved|liked|enjoyed|like|love)(?: \w+){0,2} premise\b"),
    ]),
    "dnf": (r"\bdnf(?:'d|ed|ing)?\b", []),
    "but": (r"\bbut\b", []),
    "love triangle": (r"\blove triangles?\b", []),
    "loved this": (r"\bloved this\b", []),
}

# phrases quoted in the essay with a share of reviews: phrase -> regex
PHRASES = {
    "missing the mark": r"\bmissing the mark\b",
    "was missing": r"\bwas missing\b",
    "something (was/is/...) missing": r"\bsomething(?: \w+)?(?: \w+)? missing\b",
}


def main(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
    texts = [(r["label"], r["text"].lower().replace("\u2019", "'").replace("\u2018", "'")) for r in rows]
    n = Counter(label for label, _ in texts)
    print(f"{len(rows):,} training reviews:", ", ".join(f"{c} {n[c]:,}" for c in CLASSES))
    for word, (rx, patterns) in WORDS.items():
        rx = re.compile(rx)
        pats = [(name, re.compile(p)) for name, p in patterns]
        uses, uses_by, reviews, hits = 0, Counter(), Counter(), Counter()
        before, after = Counter(), Counter()
        by_class = {name: Counter() for name, _ in pats}
        for label, t in texts:
            spots = [m.span() for m in rx.finditer(t)]
            if not spots:
                continue
            reviews[label] += 1
            uses += len(spots)
            uses_by[label] += len(spots)
            covers = [(name, [m.span() for m in p.finditer(t)]) for name, p in pats]
            for s, e in spots:
                b = re.findall(r"[\w']+", t[max(0, s - 40):s])
                a = re.findall(r"[\w']+", t[e:e + 40])
                before[b[-1] if b else "(start)"] += 1
                after[a[0] if a else "(end)"] += 1
                for name, spans in covers:
                    if any(x < e and s < y for x, y in spans):
                        hits[name] += 1
                        by_class[name][label] += 1
                        break
        total = sum(reviews.values())
        print(f"\n=== {word}: {uses:,} uses in {total:,} reviews")
        print("  share of reviews: " + ", ".join(f"{c} {100 * reviews[c] / n[c]:.2f}% ({reviews[c]})" for c in CLASSES))
        print("  uses per class: " + ", ".join(f"{c} {uses_by[c]}" for c in CLASSES))
        if pats:
            print("  pattern counts, % of all uses, and % of the uses inside each class:")
        for name, _ in pats:
            c = by_class[name]
            share = {k: f"{c[k]} = {100 * c[k] / max(1, uses_by[k]):.0f}%" for k in CLASSES}
            print(f"  {hits[name]:5d}  {100 * hits[name] / uses:5.1f}%  {name}   [neg {share['negative']}, neu {share['neutral']}, pos {share['positive']}]")
        if pats:
            rest = uses - sum(hits.values())
            print(f"  {rest:5d}  {100 * rest / uses:5.1f}%  none of the above")
        print("  before:", ", ".join(f"{w} {k}" for w, k in before.most_common(12)))
        print("  after: ", ", ".join(f"{w} {k}" for w, k in after.most_common(12)))

    print("\n=== exact phrases: total uses, then share of reviews in each class")
    for name, p in PHRASES.items():
        p = re.compile(p)
        uses = sum(len(p.findall(t)) for _, t in texts)
        c = Counter(label for label, t in texts if p.search(t))
        print(f"  {name}: {uses} uses; " + ", ".join(f"{k} {100 * c[k] / n[k]:.2f}% ({c[k]})" for k in CLASSES))


if __name__ == "__main__":
    main(sys.argv[1])
