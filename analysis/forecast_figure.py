"""Draw fixed-width risk strata and predictive intervals for the annual count."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "empirical_dec/risk_checks"
joint = json.loads((D/"joint_summary.json").read_text())
checks = json.loads((D/"forecast_checks.json").read_text())
temporal = json.loads((D/"bridge_results.json").read_text())
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":9})
navy, teal, grey, pale, rust = "#183A58","#007674","#697C90","#E2E9ED","#B34A2E"
unit=72
width,height=468,550
fig=plt.figure(figsize=(width/unit,height/unit))
def text(x,y,label,c=navy,size=9.3,bold=False,align="left"):
    fig.text(x/width,1-y/height,label,ha=align,va="center",color=c,
             weight="bold" if bold else "normal",fontsize=size)
def make(top, ht, limits, ticks, left=132, span=272):
    a=fig.add_axes([left/width,1-(top+ht)/height,span/width,ht/height])
    a.set_xlim(*limits)
    a.set_xticks(ticks)
    a.set_yticks([])
    a.tick_params(axis='x',length=0,colors=grey,pad=6)
    a.spines[:].set_visible(False)
    a.grid(axis='x',color=pale,lw=.65)
    a.set_axisbelow(True)
    return a

text(0,9,"A    How did crash history change the risk forecast?",size=10.6,bold=True)
text(0,31,"Initial risk",bold=True)
text(65,31,"Prior year",bold=True)
text(431,31,"Cases",bold=True,align="center")
a=make(45,185,(0,1),np.linspace(0,1,6))
a.set_ylim(185,0)
a.xaxis.set_major_formatter(PercentFormatter(1))
for x,c,marker,label in [(143,grey,"o","Initial"),(218,teal,"D","Updated"),(308,rust,"|","Observed frequency")]:
    a.plot([x/width],[1-31/height],marker=marker,color=c,ms=9 if marker=="|" else 5.4,
           markeredgewidth=2 if marker=="|" else .9,mfc="white" if marker=="o" else c,
           transform=fig.transFigure,clip_on=False)
    text(x+8,31,label,c,size=8.7)
for j,b in enumerate(checks["bands"]):
    row=j//2
    pos=37*row+(26 if b["previous"] else 10)
    if not b["previous"]:
        text(0,45+pos+8,f"{b['lo']:.0%}–{b['hi']:.0%}",bold=True)
    text(65,45+pos,"At least one" if b["previous"] else "None",size=8.8)
    text(431,45+pos,str(b["positive"])+"/"+str(b["n"]),size=8.9,align="center")
    a.plot([b["reset"],b["history"]],[pos,pos],lw=1.6,color=grey,solid_capstyle="round")
    a.plot(b["reset"],pos,"o",color=grey,ms=5.1,mec=grey,mfc="white")
    a.plot(b["history"],pos,"D",color=teal,ms=4.7)
    a.plot(b["observed"],pos,"|",ms=11,mew=2.15,color=rust)
    if row<4 and b["previous"]:
        a.axhline(37*(row+1),color=pale,lw=.7,xmin=-132/272,xmax=1.22,clip_on=False)
text(267,258,"Probability of at least one casualty crash",bold=True,align="center")
text(0,282,"B    How well did the model rank roads and predict totals?",size=10.6,bold=True)
text(0,304,"Year",bold=True)
text(50,304,"Roads",bold=True,align="center")
text(287,304,"Actual",c=rust,bold=True,align="center")
text(358,304,"AUC",bold=True,align="center")
text(438,304,"Brier gain",bold=True,align="center")
b=make(316,100,(195,265),[200,210,220,230,240,250,260],left=79,span=181)
b.set_ylim(100,0)
text(170,304,"Updated mean and 95% interval",size=8.7,c=teal,bold=True,align="center")
for j,(year,r) in enumerate(temporal["annual"].items()):
    y=(j+.5)*20
    text(0,316+y,year,bold=True)
    text(50,316+y,str(r["rows"]),align="center")
    text(287,316+y,str(r["affected"]),c=rust,align="center",bold=True)
    year_fit=joint["years"][year]
    ends=year_fit["history"]["interval"]
    text(358,316+y,f"{year_fit['reset']['auc']:.3f} → {year_fit['history']['auc']:.3f}",size=9.0,align="center")
    text(438,316+y,f"{r['brier_reduction']:.4f}",size=9.0,c=teal,align="center")
    b.plot(ends,[y,y],color=teal,marker="|",ms=7,lw=1.35)
    b.plot(r["history_expected"],y,"D",color=teal,ms=5)
    b.plot(r["affected"],y,"|",mew=2.25,color=rust,ms=11)
    if year=="2020":
        b.plot(checks["traffic"]["observed_traffic_only"],y,"^",mec=navy,mew=1.1,mfc="white",ms=6)
# This is a conditional check. Select the observed C=1 rows before
# aggregating the probability of multiple casualties in those rows.
single=json.loads((D/"single_crash.json").read_text())
years=list(temporal['annual'])
cols=[single["annual"][y] for y in years]+[single["total"]]
text(0,460,"C    How often did a single casualty crash harm more than one person?",size=10.6,bold=True)
header=[*years,"All years"]
for j,label in enumerate(header):
    text(191+j*49,479,label,bold=True,align="center")
lines=[("One casualty crash, predicted","predicted_one",teal),("One casualty crash, observed","one",rust),
       ("Multiple casualties, expected","predicted_given_one",teal),
       ("Multiple casualties, observed","observed",rust)]
for row,(label,key,color) in enumerate(lines):
    assert abs(sum(t[key] for t in cols[:-1])-cols[-1][key])<1e-8
    y=495+row*15+(3 if row>1 else 0)
    text(0,y,label,c=color,size=9.0)
    for j,values in enumerate(cols):
        v=values[key]
        text(191+j*49,y,str(v) if isinstance(v,int) else f"{v:.2f}",c=color,bold=j==5,align="center",size=9.1)
for y in [486,519]:
    fig.add_artist(plt.Line2D([0,1],[1-y/height]*2,transform=fig.transFigure,color=pale,lw=.9))
fig.savefig(ROOT/"figures/forecast.pdf",metadata={"CreationDate":None})
