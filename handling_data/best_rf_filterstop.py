# import re
# SW = {"the","a","an","and","or","i","it","of","to","this","that","was","in","for","is","on","with","as","my","me","you","he","she","they","be","have","had","so","at","are","just","her","his","its","from","all","one","we","by","an","if","about","what","would","there","were","their","been","more","very","will","which"}
# keep = {"not", "no", "but", "never", "nothing"}
# stop = (set(SW) - keep) | {"s", "t", "book", "read"}

# rows = []
# for line in open("rf_words.txt"):
#     m = re.match(r"\s*([\d.]+)\s*\(\s*(\d+)\)\s*(\S+)", line)
#     if m and m.group(3) not in stop:
#         rows.append((float(m.group(1)), m.group(3)))
# for score, w in rows[:20]:
#     print(f"{score:.2f}  {w}")

# import re
# SW = {"the","a","an","and","or","i","it","of","to","this","that","was","in","for","is","on","with","as","my","me","you","he","she","they","be","have","had","so","at","are","just","her","his","its","from","all","one","we","by","if","about","what","would","there","were","their","been","more","very","will","which","s","t","book","books","read","some","can","know","because","first"}
# best = {}
# #change out file
# for line in open("rf_words_final.txt", encoding="utf-8"):
#     m = re.match(r"\s*([\d.]+)\s*\(\s*(\d+)\)\s*(\S+)", line)
#     if not m:
#         continue
#     w = re.sub(r"[^a-z']", "", m.group(3).lower())
#     if w and w not in SW:
#         best[w] = max(best.get(w, 0), float(m.group(1)))
# for w, s in sorted(best.items(), key=lambda x: -x[1])[:20]:
#     print(f"{s:.2f}  {w}")

import os, re, sys

SW = {"the","a","an","and","or","i","it","of","to","this","that","was","in","for","is","on","with","as","my","me","you","he","she","they","be","have","had","so","at","are","just","her","his","its","from","all","one","we","by","if","about","what","would","there","were","their","been","more","very","will","which","s","t","book","books","read","some","can","know","because","first"}

#change out file
FILE = "rf_words_final.txt"
N_TOP = 20

path = sys.argv[1] if len(sys.argv) > 1 else FILE
# look next to this script first, so it works from any folder
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
if not os.path.isabs(path) and os.path.exists(here):
    path = here
n_top = int(sys.argv[2]) if len(sys.argv) > 2 else N_TOP

# Matches Weka lines like "      0.05 (   824)  t wait" anywhere in the file
# (works on the full Weka output or on just the pasted importance list).
line_re = re.compile(r"^\s*([\d.]+)\s*\(\s*(\d+)\s*\)\s*(.+?)\s*$")

rank, rows = 0, []
with open(path, encoding="utf-8-sig", errors="replace") as f:
    for line in f:
        m = line_re.match(line)
        if not m:
            continue
        rank += 1
        term = m.group(3).strip("'\"")
        if all(w in SW for w in term.lower().split()):
            continue
        rows.append((rank, float(m.group(1)), int(m.group(2)), term))

if rank == 0:
    print(f"WARNING: no importance lines found in {path}")
    print("Expected lines like:   0.05 (  824)  t wait")
    print("Check that RandomForest was run with attribute importance on.")
    sys.exit(1)

print(f"{rank} importance lines read from {os.path.basename(path)}")
print(f"{'rank':>4}  {'value':>5}  {'nodes':>5}  term   (rank = position in Weka's list)")
for r, v, nodes, term in rows[:n_top]:
    print(f"{r:4d}  {v:5.2f}  {nodes:5d}  {term}")