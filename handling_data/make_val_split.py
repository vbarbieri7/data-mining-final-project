"""Make the 90/10 train/validation split used by DistilBERT as Weka ARFF files.

Same split as distilbert_goodreads.ipynb: sklearn train_test_split on train_masked.csv,
test_size=0.1, stratified by label, random_state=42. The ARFF rows are copied verbatim
from train_masked.arff (same row order as train_masked.csv), so Weka sees exactly the text
it saw before. Rows keep their original file order inside each output file.
Usage: python make_val_split.py <data-split folder> <output folder>
"""
import sys, os
import pandas as pd
from sklearn.model_selection import train_test_split

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
LABELS = ["negative", "neutral", "positive"]

df = pd.read_csv(os.path.join(src, "train_masked.csv"))
y = df["label"].map({l: i for i, l in enumerate(LABELS)})
tr, va = train_test_split(df, test_size=0.1, stratify=y, random_state=42)
val_idx = set(va.index)

with open(os.path.join(src, "train_masked.arff"), encoding="utf-8") as f:
    lines = f.read().split("\n")
d = next(i for i, l in enumerate(lines) if l.strip().lower() == "@data")
header, data = lines[:d + 1], [l for l in lines[d + 1:] if l.strip()]
assert len(data) == len(df), (len(data), len(df))
for i, row in enumerate(data):   # every ARFF row must carry the same label as the CSV row
    assert row.rsplit(",", 1)[1].strip() == df["label"].iat[i], i

def write(name, rel, keep):
    h = [f"@relation {rel}" if l.lower().startswith("@relation") else l for l in header]
    with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(h + [r for i, r in enumerate(data) if keep(i)]) + "\n")

write("train90_masked.arff", "goodreads_fantasy_train90_masked", lambda i: i not in val_idx)
write("val10_masked.arff", "goodreads_fantasy_val10_masked", lambda i: i in val_idx)
pd.Series(sorted(df.loc[sorted(val_idx), "review_id"])).to_csv(os.path.join(out, "val10_review_ids.csv"), index=False, header=["review_id"])
print("train90:", len(tr), tr["label"].value_counts().to_dict())
print("val10:  ", len(va), va["label"].value_counts().to_dict())
