"""Render audit figures from verification/summary.json."""
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(root/"build/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out=root/"verification"
s=json.loads((out/"summary.json").read_text())
cases=[("2/1","Mamba-2"),("3/1","Mamba-3 SISO"),("3/4","Mamba-3 MIMO-4")]
colors=["#697c78","#168377","#a6552b"]
fig,ax=plt.subplots(figsize=(7.1,3.05))
for i,(key,label) in enumerate(cases):
    values=[s["audit"][f"{l}/{key}/1"] for l in (1,64)]
    avg=np.array([r["mean"] for r in values])
    err=[avg-np.array([r["low"] for r in values]),np.array([r["high"] for r in values])-avg]
    ax.bar(np.arange(2)+(i-1)*.24,avg,.23,color=colors[i],label=label,yerr=err,capsize=3)
ax.set_xticks([0,1],["One layer","64 layers"])
ax.set_ylabel("Microseconds / layer step")
ax.legend(ncol=3,fontsize=8,loc="upper left")
ax.set_ylim(0,max(r["high"] for k,r in s["audit"].items() if k.endswith("/1"))*1.23)
fig.text(.98,.012,"Siddharth Kumar (2023522) | Individual Project 1 bonus",ha="right",fontsize=7,color="#4e615b")
fig.tight_layout(rect=(0,.07,1,1)); fig.savefig(out/"latency.png",dpi=180);plt.close(fig)
fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.35),gridspec_kw={"width_ratios":[1,1.1]})
for j,rank in enumerate(("1","4")):
    pct=s["phase_percent"][rank]
    channel=pct["channel_update_readout_gate"]
    prep=pct["copy_rotate_coefficients"]
    left=0
    for val,col,lab in [(channel,colors[1],"Channel loop"),(prep,colors[0],"Preparation"),(100-channel-prep,"#c0c9c5","Other / timers")]:
        a.barh(j,val,left=left,color=col,label=lab if j==0 else None);left+=val
    a.text(channel/2,j,f"{channel:.0f}%",ha="center",va="center",color="white",weight="bold")
a.set_yticks([0,1],["SISO","MIMO-4"]);a.invert_yaxis();a.set_xlim(0,100);a.set_xlabel("% of instrumented step")
a.legend(loc="lower center",bbox_to_anchor=(.5,-.51),fontsize=7,ncol=2)
a.set_title("One-layer phase profile",fontsize=11)
ix=np.arange(3);values=[s["audit"][f"64/{key}/1"] for key,_ in cases]
b.bar(ix-.18,[s["stream_Bps"]/r["bytes"]/1000 for r in values],.36,label="Bandwidth estimate",color=colors[0])
b.bar(ix+.18,[1000/r["mean"] for r in values],.36,label="Measured",color=colors[1])
b.set_xticks(ix,["Mamba-2","SISO","MIMO-4"]);b.set_ylabel("Thousand layer steps/s");b.set_title("64-layer working set",fontsize=11)
b.legend(loc="lower center",bbox_to_anchor=(.5,-.51),fontsize=7,ncol=2)
fig.subplots_adjust(left=.11,right=.99,bottom=.32,top=.88,wspace=.45)
fig.text(.98,.012,"Siddharth Kumar (2023522) | Individual Project 1 bonus",ha="right",fontsize=7,color="#4e615b")
fig.savefig(out/"profile-roofline.png",dpi=180);plt.close(fig)

