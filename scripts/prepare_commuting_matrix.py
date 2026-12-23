"""Aggregate pre-2023 Census residence/work county flows to states.

This is an input preparation step, not an influenza forecast or a fitted
mobility matrix. Destination and residence codes have different padding.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"data/mobility_preparation"
FILE=DATA/"commuting_2011_2015_table1.xlsx"
URL="https://www2.census.gov/programs-surveys/demo/tables/metro-micro/2015/commuting-flows-2015/table1.xlsx"
def code(v):
    try:return str(int(v)).zfill(2)
    except (ValueError,TypeError):return None
sh=load_workbook(FILE,read_only=True,data_only=True).active
flow=defaultdict(int);n=0;excluded=0;names={}
for row in sh.iter_rows(min_row=8,max_col=10,values_only=True):
    a,b=code(row[0]),code(row[4]);value=row[8]
    if a is None or b is None or not isinstance(value,(int,float)):
        excluded+=1;continue
    assert value>=0
    flow[a,b]+=int(value);names[a]=str(row[2]);names[b]=str(row[6]);n+=1
states=("32","06","04","49","48","12","36")
total=defaultdict(int)
for (a,b),v in flow.items():total[a]+=v
rows=[{"residence_fips":a,"residence":names[a],"workplace_fips":b,"workplace":names[b],
       "workers":v,"fraction_of_all_resident_workers":v/total[a]} for (a,b),v in sorted(flow.items())]
def save(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
save(DATA/"state_commuting_flows.csv",rows)
seven=[]
for a in states:
    for b in states:
        seven.append({"residence_fips":a,"workplace_fips":b,"workers":flow[a,b],
                      "fraction_of_all_resident_workers":flow[a,b]/total[a]})
    omitted=sum(flow[a,b] for b in names if b not in states)
    seven.append({"residence_fips":a,"workplace_fips":"other","workers":omitted,
                  "fraction_of_all_resident_workers":omitted/total[a]})
assert all(abs(sum(r["fraction_of_all_resident_workers"] for r in seven if r["residence_fips"]==a)-1)<1e-10 for a in states)
save(DATA/"seven_state_commuting_flows.csv",seven)
(DATA/"manifest.json").write_text(json.dumps({"source_url":URL,"sha256":hashlib.sha256(FILE.read_bytes()).hexdigest(),
       "data_period":"2011–2015 ACS","universe":"workers aged 16 and over","valid_county_rows":n,"nondata_rows":excluded,
       "state_pairs":len(rows),"total_workers":sum(flow.values()),"codes":names,
       "scope":"input preparation only; estimates of usual place of work, not observed infectious movements"},indent=2)+"\n")
print(n,"county rows",len(rows),"state pairs",sum(flow.values()),"workers")
