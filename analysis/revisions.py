"""Summarize the five model revisions and a descriptive check of road histories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT/'empirical_dec/risk_checks/forecast_checks.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
navy, teal, ink, rule, clay = '#183A58', '#006D70', '#1D2D37', '#B6CCD2', '#B34A2E'
width, height = 468, 316
fig = plt.figure(figsize=(width/72,height/72))
ax = fig.add_axes([0,0,1,1], xlim=(0,width),ylim=(height,0))
ax.set_axis_off()
labels = []
def label(x,y,s,sz=9.35,c=ink,b=False,align='left',end=468):
    t = ax.text(x,y,s,fontsize=sz,color=c,fontweight='bold' if b else 'normal',
                ha=align,va='center',linespacing=1.24)
    labels.append((t,end))
def line(y,c=rule,x=0,x2=468,lw=.6):
    ax.plot([x,x2],[y,y],lw=lw,color=c,solid_capstyle='butt')

label(0,9,'A    What did the model miss?',10.6,navy,True)
label(239,9,'How did the model change?',10.6,navy,True)
line(20,navy,lw=1.05)
items=[
    ('Independent fits predicted 37 roads with\ntwo zeros. We observed 74.',
     'Share risk across the two counts','Give each road its own risk factor.'),
    ('Shared risk predicted 52 double zeros.\nOne crash can enter both counts.',
     'Let the counts share events','Scale the baseline by exposure and fit\nthe fraction shared.'),
    ('Full sharing assigned 24.38% probability\nto pairs the counting rule excludes.',
     'Generate casualties per crash','Keep the crash forecast. Assign one or\nmore casualties to each casualty crash.'),
    ('In 2021, SG-222 recorded two casualty\ncrashes and only one casualty.',
     'Allow exceptions in published records','Use full sharing as a fallback.'),
    ('Two groups had the same mean risk\nbut different observed rates (panel B).',
     'Update the road factor','Estimate road risk from earlier crashes.')]
for i,(finding,change,action) in enumerate(items):
    y=39+39*i
    ax.add_patch(Circle((10,y),8.1,color=navy,lw=0))
    label(10,y-.15,str(i+1),9,'white',True,'center')
    label(26,y,finding,9.2,end=233)
    label(239,y-(11 if '\n' in action else 6.5),change,9.35,teal,True)
    label(239,y+6.5,action,9.1)
    line(y+19.5)
label(0,232,'B    At similar predicted risks, what did last year’s records reveal?',10.45,navy,True)
for x,txt in [(0,'Prior-year casualty crashes'),(192,'Road-years'),(279,'Initial'),(356,'Updated'),(437,'Observed')]:
    label(x,254,txt,9.25,navy,True,'left' if x==0 else 'center')
line(265,navy,lw=.8)
rows=[b for b in data['bands'] if b['lo']==.4]
assert len(rows)==2
for j,row in enumerate(rows):
    y=277+j*24
    label(0,y,'At least one' if row['previous'] else 'None',9.4,ink,True)
    label(192,y,str(row['n']),9.45,ink,False,'center')
    for x,k,c in [(279,'reset',ink),(356,'history',teal),(437,'observed',clay)]:
        label(x,y,format(row[k],'.1%'),9.55,c,k!='reset','center')
    line(y+12)
fig.canvas.draw()
for t,end in labels:
    box=t.get_window_extent().transformed(ax.transData.inverted())
    assert box.x0 >= -.1 and box.x1 <= end, (t.get_text(),box.x1,end)
fig.savefig(ROOT/'figures/revisions.pdf', metadata={'CreationDate':None})
