import re
from collections import defaultdict
seen, count = {}, defaultdict(int)
#change out file
for line in open("j48_words_final.txt", encoding="utf-8"):
    m = re.match(r"^((?:\|\s+)*)(.+?)\s+(<=|>)\s+(-?[\d.E-]+)", line.rstrip())
    if not m or m.group(3) != "<=":
        continue
    depth = m.group(1).count("|")
    word = m.group(2).strip()
    count[word] += 1
    seen[word] = min(seen.get(word, 99), depth)
print("Shallowest splits (depth 0 = root):")
for w, d in sorted(seen.items(), key=lambda x: (x[1], -count[x[0]]))[:20]:
    print(f"  depth {d}  splits {count[w]:3d}  {w}")