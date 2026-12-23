"""Generate descriptive development tables and plots, without refitting."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/flusight_pilot"
DATA=ROOT/"data/flusight_pilot"
LABELS={"persistence":"Persistence","log_trend":"Log trend","strict_ode":"Strict ODE",
        "weak_ode":"Weak ODE","dinn":"DINN"}
COLORS=["#526b80","#aaa39a","#397e76","#bf8847","#8b456e"]
rows=list(csv.DictReader((OUT/"metrics.csv").open()))
models=list(LABELS)
truth={(r["reference_date"],int(r["horizon"])):float(r["count"])
       for r in csv.DictReader((DATA/"truth_dev.csv").open())}
forecasts=list(csv.DictReader((OUT/"predictions.csv").open()))
diagnostics=json.loads((OUT/"fit_diagnostics.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(10.4,4.5),sharey=True)
for ax,scenario,title in zip(axes,["observed","mask_two"],["12 available weeks","10 available weeks"]):
    values=[next(float(r["mae"]) for r in rows if r["model"]==m and
                 r["scenario"]==scenario and r["horizon"]=="all") for m in models]
    bars=ax.barh(list(LABELS.values()),values,color=COLORS)
    ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
    ax.set_title(title)
    ax.set_xlim(0,max(float(r["mae"]) for r in rows if r["horizon"]=="all")*1.25)
    ax.set_xlabel("Mean absolute error (admissions)")
    ax.spines[["top","right"]].set_visible(False)
axes[0].invert_yaxis()
fig.suptitle("Nevada development pilot: 7 origins × 3 horizons",fontweight="bold")
fig.text(.5,.02,"Retrospective 2023–24; descriptive only. Identical dates and masks across models.",
         ha="center",fontsize=9)
fig.tight_layout(rect=[0,.065,1,.94])
fig.savefig(OUT/"development_mae.png",dpi=180)
plt.close(fig)

# All origins, not just selected successes.
origins=sorted({r["reference_date"] for r in forecasts})
fig,axes=plt.subplots(2,4,figsize=(13,6),sharex=True)
for ax,origin in zip(axes.ravel(),origins):
    ax.plot([1,2,3],[truth[(origin,h)] for h in [1,2,3]],"ko-",label="Observed")
    for m,color in zip(models,COLORS):
        p=sorted([r for r in forecasts if r["reference_date"]==origin and
                  r["scenario"]=="observed" and r["model"]==m],key=lambda r:int(r["horizon"]))
        ax.plot([int(r["horizon"]) for r in p],[float(r["prediction"]) for r in p],
                marker=".",color=color,label=LABELS[m],alpha=.85)
    ax.set_title(origin)
    ax.set_xticks([1,2,3])
    ax.set_ylim(bottom=0)
    ax.spines[["top","right"]].set_visible(False)
axes.ravel()[-1].axis("off")
handles,labels=axes[0,0].get_legend_handles_labels()
axes.ravel()[-1].legend(handles,labels,loc="center",frameon=False)
fig.suptitle("All seven development origins — full input windows")
fig.supxlabel("Horizon relative to CDC reference Saturday")
fig.supylabel("Weekly hospital admissions")
fig.tight_layout()
fig.savefig(OUT/"origin_forecasts.png",dpi=180)
plt.close(fig)

report=[]
for scenario in ("observed","mask_two"):
    report.append({"scenario":scenario,"models":[
        {"model":m,**{k:float(next(r[k] for r in rows if r["model"]==m and
               r["scenario"]==scenario and r["horizon"]=="all")) for k in ("mae","rmse")}}
        for m in models],
        "fallback_runs":sum(bool(r["failure"]) for r in diagnostics if r["scenario"]==scenario)})
(OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
