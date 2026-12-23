import re
SW = {"the","a","an","and","or","i","it","of","to","this","that","was","in","for","is","on","with","as","my","me","you","he","she","they","be","have","had","so","at","are","just","her","his","its","from","all","one","we","by","if","about","what","would","there","were","their","been","more","very","will","which","s","t","book","books","read"}
rows = []
#change out file
for line in open("logreg_words_final.txt", encoding="utf-8"):
    m = re.match(r"(.+?)\s+(-?[\d.]+(?:E-?\d+)?)\s+(-?[\d.]+(?:E-?\d+)?)\s*$", line.strip())
    if not m:
        continue
    term = m.group(1).lower().strip()
    toks = re.findall(r"[a-z']+", term)
    if not toks or all(t in SW for t in toks) or term == "intercept":
        continue
    rows.append((term, float(m.group(2)), float(m.group(3))))

def show(title, key, rev=True):
    print("\n" + title)
    for t, n, u in sorted(rows, key=key, reverse=rev)[:15]:
        print(f"  {t:20s} neg {n:7.3f}  neu {u:7.3f}")

show("NEGATIVE words (vs positive)", lambda r: r[1])
show("NEUTRAL words (vs positive)", lambda r: r[2])
show("POSITIVE words (low on both)", lambda r: r[1] + r[2], rev=False)