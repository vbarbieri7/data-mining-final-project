import re,sys,csv
from collections import Counter
lrfile,train,outcsv=sys.argv[1:4]; N=15
lines=open(lrfile,encoding="utf-8").read().split("\n")
s=lines.index("Coefficients...")+4; co={}
for l in lines[s:]:
    if not l.strip() or l.startswith("Intercept"): break
    m=re.match(r"^(.*?)\s+(-?[\d.]+(?:E-?\d+)?)\s+(-?[\d.]+(?:E-?\d+)?)$",l)
    co[m.group(1).strip()]=(float(m.group(2)),float(m.group(3)))
STOP=set("""a an the and or but if of to in on at for with from by as is was are were be been being am it its this that these those i me my we our you your he she him her his they them their there here what which who whom when where why how all any both each few more most other some such no nor not only own same so than too very s t can will just don should now do does did doing have has had having would could up down out over under again further then once about into through during before after above below off yet also ve ll d m re""".split())
def content(w): return any(t not in STOP and not t.isdigit() for t in w.split())
C=["negative","neutral","positive"]
rx=re.compile("["+re.escape(" \r\n\t.,;:'\"()?!")+"]+")
cnt={c:Counter() for c in C}; n=Counter(); T=set(co)
for r in csv.DictReader(open(train,encoding="utf-8")):
    c=r["label"]; n[c]+=1
    toks=[t for t in rx.split(r["text"].lower()) if t]
    g=set(toks)|{a+" "+b for a,b in zip(toks,toks[1:])}
    for t in T&g: cnt[c][t]+=1
pct=lambda w,c:100*cnt[c][w]/n[c]
def margin(w,c):
    a,b=co[w]; z={"negative":a,"neutral":b,"positive":0.0}
    return z[c]-max(v for k,v in z.items() if k!=c)
rows=[];stats={}
for c in C:
    ranked=[w for w in sorted(co,key=lambda w:-margin(w,c)) if margin(w,c)>0 and content(w)]
    keep=[w for w in ranked if all(pct(w,c)>pct(w,o) for o in C if o!=c)]
    stats[c]=(len(ranked[:ranked.index(keep[N-1])+1]),N)
    for i,w in enumerate(keep[:N],1):
        rows.append([c,i,w,round(margin(w,c),3),co[w][0],co[w][1]]+[round(pct(w,k),1) for k in C])
    print(c,"needed",stats[c][0],"ranked content terms to get",N,"consistent; dropped:",[w for w in ranked[:stats[c][0]] if w not in keep])
with open(outcsv,"w",newline="") as f:
    wr=csv.writer(f); wr.writerow(["class","rank","term","lr_margin","coef_neg_vs_pos","coef_neu_vs_pos","pct_neg_reviews","pct_neu_reviews","pct_pos_reviews"]); wr.writerows(rows)
for r in rows: print(r)
