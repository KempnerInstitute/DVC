"""Summarize the registered comparisons with replicates or animals as the independent units."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from binary import CONDITIONS, estimate, write

def read(p):
    return json.loads(p.read_text())

def load_parts(p,pattern,n,key):
    paths=sorted(p.glob(pattern))
    if len(paths)!=4:
        raise ValueError(f"Missing simulation shards {pattern}")
    rows=sum((read(s) for s in paths),[])
    keys=[tuple(row[k] for k in key) for row in rows]
    if len(set(keys))!=n or len(rows)!=n:
        raise ValueError(f"Incomplete or duplicate replicates {pattern}")
    return rows

def rate(count,n):
    ci=binomtest(int(count),n).proportion_ci(method="wilson")
    return dict(count=int(count),total=n,lo=float(ci.low),hi=float(ci.high))

def bootstrap(vals):
    v=np.asarray(vals,float)
    index=np.random.default_rng(905121).integers(0,len(v),size=(50000,len(v)))
    lo,hi=np.quantile(v[index].mean(axis=1),[.025,.975])
    return dict(mean=float(v.mean()),lo=float(lo),hi=float(hi),n=len(v),pos=int((v>0).sum()))

def summary(data,out):
    out.mkdir(exist_ok=True,parents=True)
    real=read(data/"binary_real.json")
    assert len({r["target"] for r in real})==len(real)==16
    sim=load_parts(data,"binary_sim_*.json",640,("condition","template","replicate"))
    diagnostic=load_parts(data,"profile_*.json",640,("condition","template","replicate"))
    assert not {r["seed"] for r in sim}&{r["seed"] for r in diagnostic}
    answer=dict(binary={},binary_real={})
    for name,rows in (("fixed_margins",sim),("profile",diagnostic),("oracle",diagnostic)):
        answer["binary"][name]={}
        for kind in CONDITIONS:
            group=[r for r in rows if r["condition"]==kind]
            assert len(group)==160
            flags=[]
            for r in group:
                v=r if name=="fixed_margins" else r[name]
                match=(r["chosen"] if name=="fixed_margins" else v["pair"])==r["plant"]
                supported=v["positive"];distance=abs(v["boundary"]-r["cut"])
                flags.append((supported,r["in_pool"],match,match and distance<=1,
                              match and distance<=1 and supported,match and distance==0 and supported))
            answer["binary"][name][kind]={k:rate(sum(v),len(v)) for k,v in zip(
                ("any","in_pool","identity","identity_timing","supported_timing","supported_exact"),zip(*flags))}
    ix=sorted(range(16),key=lambda j:max(real[j]["against_additive"]["p"],real[j]["against_persistent"]["p"]))
    retained=[]
    for rank,j in enumerate(ix):
        if max(real[j]["against_additive"]["p"],real[j]["against_persistent"]["p"])>.05/(16-rank):
            break
        if real[j]["positive"]:
            retained.append(real[j]["target"])
    answer["binary_real"].update(tested=len(real),supported=sum(r["positive"] for r in real),holm=retained)
    for name in ("blocks_additive","blocks_persistent","weighted_blocks","blocks_static_to_dynamic"):
        answer["binary_real"][name]=estimate(np.mean([r[name] for r in real],axis=0))
    inf=read(data/"binary_information.json");assert len(inf)==40
    answer["information"]={}
    for jump in (1.5,3.):
        rs=[r for r in inf if r["jump"]==jump]
        answer["information"][str(jump)]={k:np.quantile([v[k] for v in rs],[0,.5,1]).tolist() for k in
             ("coactive","test_n","expected_total_bits","expected_bits_1000","after_failures")}
    cont=load_parts(data,"continuous_controls_*.json",80,("case","replicate"))
    answer["continuous"]={}
    for case in sorted({r["case"] for r in cont}):
        r=[row for row in cont if row["case"]==case];assert len(r)==20
        flags=[(v["supported"],v["correct"],v["correct"] and v["true_cut"]==v["boundary"],
                v["correct"] and v["true_cut"]==v["boundary"] and v["supported"],
                v["correct"] and abs(v["true_cut"]-v["boundary"])<=1 and v["supported"]) for v in r]
        answer["continuous"][case]={k:rate(sum(v),len(v)) for k,v in zip(
            ("any_supported","identity","exact_identity_timing","supported_exact","supported_close"),zip(*flags))}
    r=read(data/"reward_labels.json");fields=read(data/"field_baseline.json")
    mice=sorted(set(v["mouse"] for v in r));assert len(r)==22 and len(mice)==11 and len(fields)==22
    by_id={animal:{v["label"]:v for v in r if v["mouse"]==animal} for animal in mice}
    if not all(set(x)=={"switch","stable"} for x in by_id.values()) or not all(v["eligible"] for v in r):
        raise ValueError("Paired analysis requires two resolvable recordings per included animal")
    animal_rows=[]
    for m in mice:
        switch,stable=by_id[m]["switch"],by_id[m]["stable"]
        pct=switch["true_ordinal"]/switch["usable_laps"]
        schedule=float(np.median([by_id[o]["switch"]["true_ordinal"]/by_id[o]["switch"]["usable_laps"] for o in mice if o!=m]))
        sf,nf=fields[switch["name"]],fields[stable["name"]]
        a=dict(mouse=m,true_lap=switch["actual_lap"],switch_laps=switch["usable_laps"],stable_laps=stable["usable_laps"],
               vine_lap=switch["selected_lap"],stable_vine_lap=stable["selected_lap"],rank=switch["rank"],grid_floor=switch["grid_floor"],
               switch_add=switch["gain_add"],switch_p=switch["gain_p"],stable_add=stable["gain_add"],stable_p=stable["gain_p"],
               switch_err=switch["distance"],schedule_err=abs(pct-schedule)*switch["usable_laps"],
               stable_equiv_err=abs(stable["ordinal"]/stable["usable_laps"]-pct)*switch["usable_laps"],
               field_lap=sf["lap"],field_stable_lap=nf["lap"],field_switch_err=abs(sf["ordinal"]-switch["true_ordinal"]),
               field_stable_err=abs(nf["ordinal"]/stable["usable_laps"]-pct)*switch["usable_laps"],
               field_gain=sf["gain"],field_stable_gain=nf["gain"])
        a.update(timing_over_stable=a["stable_equiv_err"]-a["switch_err"],timing_over_schedule=a["schedule_err"]-a["switch_err"],
                 field_timing_over_vine=a["switch_err"]-a["field_switch_err"])
        animal_rows.append(a)
    with (out/"mice.tsv").open("w") as f:
        writer=csv.DictWriter(f,list(animal_rows[0]),delimiter="\t",lineterminator="\n");writer.writeheader();writer.writerows(animal_rows)
    answer["reward"]={k:bootstrap([v[k] for v in animal_rows]) for k in
        ("switch_add","switch_p","stable_add","stable_p","switch_err","schedule_err","stable_equiv_err",
         "timing_over_stable","timing_over_schedule","field_gain","field_stable_gain","field_switch_err","field_timing_over_vine")}
    answer["reward"]["nwb_position_duplicates"]=sum(by_id[m]["switch"]["nwb_pos_sha"]==by_id[m]["stable"]["nwb_pos_sha"] for m in mice)
    answer["reward"]["original_duplicates"]=sum(by_id[m]["switch"]["original_pos_sha"]==by_id[m]["stable"]["original_pos_sha"] for m in mice)
    answer["reward"]["median_entry_error_cm_range"]=[min(v["entry_median_error_cm"] for v in r),max(v["entry_median_error_cm"] for v in r)]
    write(out/"summary.json",answer)

if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__);parser.add_argument("results",type=Path);parser.add_argument("output",type=Path);a=parser.parse_args()
    summary(a.results,a.output)
