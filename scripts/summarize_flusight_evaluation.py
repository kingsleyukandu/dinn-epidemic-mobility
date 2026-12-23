"""Descriptive, reproducible summaries of the frozen scored point forecasts."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/flusight_evaluation"
STATES={"32":"Nevada","06":"California","04":"Arizona","49":"Utah","48":"Texas","12":"Florida","36":"New York"}
MODELS=("persistence","log_trend","strict_ode","weak_ode","dinn","mlp")
LABELS={"persistence":"Persistence","log_trend":"Log trend","strict_ode":"Strict ODE","weak_ode":"Weak ODE","dinn":"FF-DINN","mlp":"Lagged MLP"}
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def category(s):
    if s.startswith("random_"):return "_".join(s.split("_")[:2])
    return s

def run(season):
    metrics=[r for r in read(OUT/f"{season}_metrics.csv") if r["horizon"]=="all"]
    scored=read(OUT/f"{season}_scored.csv")
    states=list(dict.fromkeys(r["location"] for r in scored))
    umbrella=[]
    for loc in states:
        for m in MODELS:
            group=[r for r in metrics if r["location"]==loc and r["model"]==m]
            c=next(r for r in group if r["scenario"]=="complete")
            umbrella.append({"state":STATES[loc],"location":loc,"model":m,"complete_mae":float(c["mae"]),
                             "condition_mae":float(np.mean([float(r["mae"]) for r in group])),
                             "complete_per100k":float(c["mae_per100k"]),
                             "condition_per100k":float(np.mean([float(r["mae_per100k"]) for r in group])),
                             "n_conditions":len(group),"fallback_fraction":float(np.mean([float(r["fallback_fraction"]) for r in group]))})
    write(OUT/f"{season}_summary_by_state.csv",umbrella)
    group=defaultdict(list)
    for r in metrics:
        group[(r["location"],category(r["scenario"]),r["model"])].append(r)
    category_rows=[]
    for (loc,c,m),rows in group.items():
        category_rows.append({"state":STATES[loc],"condition":c,"model":m,
                              "mae":float(np.mean([float(r["mae"]) for r in rows])),
                              "mae_per100k":float(np.mean([float(r["mae_per100k"]) for r in rows]))})
    write(OUT/f"{season}_summary_by_condition.csv",category_rows)
    # Official CDC baselines scored on exactly the same available keys.
    other=read(OUT/f"{season}_cdc_medians.csv")
    ours={(r["reference_date"],r["location"],r["horizon"],r["model"]):float(r["absolute_error"]) for r in scored if r["scenario"]=="complete"}
    matched=[]
    for loc in states:
        for m in ("FluSight-baseline","FluSight-ensemble"):
            d=[r for r in other if r["location"]==loc and r["model"]==m]
            if not d:continue
            keys=[(r["reference_date"],r["location"],r["horizon"]) for r in d]
            res={"state":STATES[loc],"external_model":m,"n":len(keys),"external_mae":float(np.mean([float(r["absolute_error"]) for r in d]))}
            for local in MODELS:res[local+"_mae"]=float(np.mean([ours[k+(local,)] for k in keys]))
            matched.append(res)
    if matched:write(OUT/f"{season}_matched_cdc.csv",matched)
    # Descriptive paired errors aggregated by date across each state's 29
    # conditions and horizons. These dates overlap; no significance test.
    paired=defaultdict(list)
    pop=json.loads((ROOT/"data/flusight_evaluation"/f"{season}_inputs.json").read_text())["population"]
    for r in read(OUT/f"{season}_paired.csv"):
        for contrast in ("dinn_minus_strict_ode","dinn_minus_persistence"):
            paired[(r["reference_date"],contrast)].append(float(r[contrast])*1e5/pop[r["location"]])
    date_summary=[{"reference_date":k[0],"contrast":k[1],"mean_error_difference_per100k":float(np.mean(v))} for k,v in sorted(paired.items())]
    write(OUT/f"{season}_paired_by_date.csv",date_summary)
    if len(states)>1:
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
        comparison=("persistence","strict_ode","weak_ode","dinn","mlp")
        palette=["#7f8c8d","#3a6ea5","#73a9c2","#be6b33","#8d77ad"]
        for ax,field,title in zip(axes,("complete_per100k","condition_per100k"),("Complete available input","All 29 conditions (equal weight)")):
            for j,m in enumerate(comparison):
                vals=[next(r[field] for r in umbrella if r["location"]==loc and r["model"]==m) for loc in states]
                ax.barh(np.arange(len(states))+(j-2)*.14,vals,height=.13,color=palette[j],label=LABELS[m])
            ax.set_title(title);ax.set_xlabel("Mean absolute error per 100,000")
            ax.grid(axis="x",alpha=.2)
        axes[0].set_yticks(np.arange(len(states)),[STATES[s] for s in states]);axes[0].invert_yaxis()
        axes[1].legend(loc="lower right",fontsize=8)
        fig.suptitle("2025–26 retrospective holdout: seven states, fixed forecasting method")
        fig.tight_layout();fig.savefig(OUT/"holdout_mae_by_state.png",dpi=180,bbox_inches="tight");plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(13,4.6),sharey=True)
        panels=[(["complete","random_10","random_20","random_30","random_50"],[0,10,20,30,50],"Random omissions","Percent omitted"),
                (["complete","late_1","late_2","late_3"],[0,1,2,3],"Simulated reporting gap","Weeks removed"),
                (["complete","actual_delay_1","actual_delay_2","actual_delay_3"],[0,1,2,3],"Older verified snapshots","Weeks earlier")]
        for ax,(cats,x,title,xlabel) in zip(axes,panels):
            for model,color in zip(comparison,palette):
                ys=[np.mean([r["mae_per100k"] for r in category_rows if r["condition"]==c and r["model"]==model]) for c in cats]
                ax.plot(x,ys,"o-",label=LABELS[model],color=color,linewidth=1.5)
            ax.set_xticks(x);ax.set_title(title);ax.set_xlabel(xlabel);ax.grid(alpha=.2)
        axes[0].set_ylabel("State-average MAE per 100,000")
        axes[-1].legend(fontsize=8)
        fig.suptitle("Holdout performance under incomplete or delayed inputs")
        fig.tight_layout();fig.savefig(OUT/"holdout_mae_conditions.png",dpi=180,bbox_inches="tight");plt.close(fig)
    return umbrella

if __name__=="__main__":
    for season in ("validation","holdout"):run(season)
