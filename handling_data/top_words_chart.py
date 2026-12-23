import csv,sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open(sys.argv[1]))); K=10
C=[("negative","Negative (1-2 stars)","#257de0"),("neutral","Neutral (3 stars)","#f47230"),("positive","Positive (4-5 stars)","#00b894")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
fig,axes=plt.subplots(1,3,figsize=(12,4.8),sharex=True)
xmax=max(float(r["lr_margin"]) for r in rows)*1.18
for ax,(c,title,col) in zip(axes,C):
    rs=[r for r in rows if r["class"]==c][:K][::-1]
    y=range(len(rs)); v=[float(r["lr_margin"]) for r in rs]
    ax.barh(y,v,color=col,height=0.62)
    for yi,vi in zip(y,v): ax.text(vi+xmax*0.015,yi,f"{vi:.2f}",va="center",fontsize=8.5,color="#666666")
    ax.set_yticks(list(y)); ax.set_yticklabels([r["term"] for r in rs],color="#191919")
    ax.set_title(title,loc="left",fontsize=11.5,color="#191919",fontweight="bold")
    ax.set_xlim(0,xmax); ax.grid(axis="x",color="#e7e7e7",lw=0.8); ax.set_axisbelow(True)
    for s in ["top","right","left"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2"); ax.tick_params(axis="y",length=0); ax.tick_params(axis="x",colors="#666666")
fig.supxlabel("Logistic regression: coefficient lead over the next-highest class (higher = stronger cue)",fontsize=9.5,color="#666666")
fig.suptitle("Words and phrases that separate Goodreads fantasy reviews by rating",x=0.01,ha="left",fontsize=13,fontweight="bold",color="#191919")
fig.text(0.01,0.905,"Top 10 per class, Weka Logistic (ridge 10) on TF-IDF unigrams and bigrams, rating phrases masked. Function-word-only terms and terms\nnot most frequent in their class removed. \"t wait\" = can't wait, \"t put\" = can't put down, \"isn\" = isn't (Weka splits on apostrophes).",fontsize=8.5,color="#666666",ha="left",va="top")
fig.tight_layout(rect=(0,0.02,1,0.86))
fig.savefig(sys.argv[2],dpi=200,facecolor="white")
