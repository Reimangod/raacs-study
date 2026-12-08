"""Check the 560-trial report against source JSON, and isolate interpretable contrasts."""
import json,csv,hashlib,statistics
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parents[2]
b=root/"outputs/raacs-validation-2026-12-01/score-search-v2"
report=b/"analysis"; audit=json.loads((b/"main-audit.json").read_text())
assert audit["status"]=="PASSED" and audit["trials"]==560
table=json.loads((report/"summary.json").read_text());trials=list(csv.DictReader((report/"trials.csv").open()))
source_ids={(s["case"],s["scope"],s["criterion"],s["seed"]):s["result_sha256"] for s in audit["sources"]}
ref=json.loads((b.parent/"qualification/summary.json").read_text())
refs={r["case"]:r["reference_energy_Ha"] for r in ref["cases"]}
groups=defaultdict(list);gates=defaultdict(list);events=0
for t in trials:
    case,scope,rule,seed=t["case"],t["scope"],t["criterion"],int(t["seed"])
    p=b/"runs"/scope/rule/case/str(seed)/"result.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==source_ids.pop((case,scope,rule,seed))
    r=json.loads(p.read_text());x=(r["primary"]["energy_Ha"]-refs[case])*1000
    assert abs(x-float(t["error_mHa"]))<1e-10
    groups[case,scope,rule].append(x);gates[case,scope,rule].append(r["costs"]["all_model_CNOT_applications"])
    events+=r["total_model_shots"]
assert len(groups)==28 and all(len(x)==20 for x in groups.values()) and not source_ids and events==56000000
for t in table["groups"]:
    key=t["case"],t["scope"],t["criterion"];assert abs(statistics.mean(groups[key])-t["mean_error_mHa"])<1e-9
    assert abs(statistics.mean(gates[key])-t["mean_CNOT_applications"])<1e-6
contrasts=table["contrasts"];assert len(contrasts)==38
adj=0.
for i,t in enumerate(sorted(contrasts,key=lambda c:c["permutation_p"])):
    case,scope,rule=t["case"],t["scope"],t["criterion"]
    if t["kind"]=="full_score_minus_alternative":a,bkey=(case,scope,"full"),(case,scope,rule)
    else:a,bkey=(case,"full",rule),(case,"bounded",rule)
    assert abs(statistics.mean(groups[a])-statistics.mean(groups[bkey])-t["mean_difference_mHa"])<1e-9
    adj=max(adj,min(1,(38-i)*t["permutation_p"]));assert abs(adj-t["Holm_p"])<1e-12
with (report/"report-verification.json").open("w") as f:json.dump(dict(trials=560,model_shots=events,source_hashes=560,group_means=28,contrasts=38,holm_adjustments=38,status="PASSED",scope="Independent aggregation of archived energies and gate applications. Raw scores and sampling replay checked separately by main-audit.json."),f,indent=2)
print("Passed source-to-report check.")
