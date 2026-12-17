"""Historical injury availability audit and conservative OUT-only challenger.
No verified point-in-time vendor snapshots: timestamps are reported, not proof.
Candidate forecasts from Phase22 are unchanged except explicit pregame OUTs.
"""
from pathlib import Path
import json,time,hashlib,unittest
import numpy as np
import pandas as pd
import nflreadpy as nfl
from chronology_audit import kickoff_utc
from data_contract import normalize_teams

KEY=["game_id","team","metric"]
USAGE={"attempts":"last_game","carries":"recent_blend","targets":"boost"}
def parse_explicit(s):
    # Do not infer timezone or time of day for historical records.
    t=s.astype("string").str.strip()
    ok=t.str.contains(r"[T ]\d{2}:\d{2}",regex=True,na=False)&t.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$",regex=True,na=False)
    return pd.to_datetime(t.where(ok),format="mixed",errors="coerce",utc=True)
def load_reports(years,out):
    frames=[];audit=[]
    for year in years:
        try:
            raw=nfl.load_injuries(seasons=[int(year)]).to_pandas()
            raw.to_parquet(out/f"injuries_{year}.parquet",index=False)
            need={"gsis_id","team","season","week","report_status","date_modified"}
            if not need<=set(raw):
                audit.append(dict(season=int(year),status="missing_schema",rows=len(raw),missing=sorted(need-set(raw))));continue
            a=normalize_teams(raw[list(need)].copy()).rename(columns={"gsis_id":"player_id"})
            a["timestamp"]=parse_explicit(a.date_modified)
            a["season"]=pd.to_numeric(a.season,errors="coerce");a["week"]=pd.to_numeric(a.week,errors="coerce")
            a["status"]=a.report_status.astype("string").str.strip().str.upper()
            valid=a[["player_id","team","season","week","timestamp","status"]].notna().all(axis=1)
            audit.append(dict(season=int(year),status="retrieved",rows=len(a),valid_timestamp=int(a.timestamp.notna().sum()),valid_keys=int(valid.sum()),statuses={str(k):int(v) for k,v in a.status.value_counts().items()}))
            a=a.loc[valid].copy();a["player_id"]=a.player_id.astype(str)
            frames.append(a[["player_id","team","season","week","timestamp","status"]].drop_duplicates())
        except Exception as e:
            audit.append(dict(season=int(year),status="unavailable",error=str(e)[:300]))
    cols=["player_id","team","season","week","timestamp","status"]
    if not frames:return pd.DataFrame({k:pd.Series(dtype="datetime64[ns, UTC]" if k=="timestamp" else "object") for k in cols}),audit
    return pd.concat(frames,ignore_index=True),audit

def attach(p,inj,s):
    p=p.merge(s[["game_id","kickoff"]],on="game_id",validate="many_to_one")
    keys=["player_id","team","season","week"]
    candidates=p.loc[p.unseen.eq(0),keys+["game_id","kickoff"]].drop_duplicates()
    if inj.empty:
        p["pregame_status"]="UNKNOWN";return p
    j=candidates.merge(inj,on=keys,how="inner")
    # At least one hour before kickoff; no report after cutoff. Later
    # revisions do not establish what was known at the earlier time.
    j=j.loc[j.timestamp.le(j.kickoff-pd.Timedelta(hours=1))]
    if not j.empty:
        k=keys+["game_id"]
        j=j.loc[j.timestamp.eq(j.groupby(k).timestamp.transform("max"))]
        conflict=j.groupby(k).status.transform("nunique").gt(1)
        j.loc[conflict,"status"]="CONFLICT"
        j=j.drop_duplicates(k)
        p=p.merge(j[k+["status"]].rename(columns={"status":"pregame_status"}),on=k,how="left",validate="many_to_one")
    else:p["pregame_status"]="UNKNOWN"
    p["pregame_status"]=p.pregame_status.fillna("UNKNOWN")
    return p

def forecast(p):
    p=p.copy();out=p.pregame_status.eq("OUT")&p.unseen.eq(0)
    p["out_flag"]=out
    p["kept"]=p.share.where(~out,0.)
    p["removed"]=p.share.where(out,0.)
    mass=p.groupby(KEY).kept.transform("sum")
    removed=p.groupby(KEY).removed.transform("sum")
    # redistribute proportionally (including residual) or move all removed
    # mass to the unknown bucket; explicit no-op when no OUT report.
    p["redistribute"]=np.where(mass>0,p.kept/mass,p.unseen.astype(float))
    p["reserve"]=p.kept+p.unseen*removed
    for k in ["share","redistribute","reserve"]:
        np.testing.assert_allclose(p.groupby(KEY)[k].sum(),1.,atol=1e-8)
    return p

def summarize(p):
    rows=[]
    for (yr,m),g in p.groupby(["season","metric"]):
        named=g.loc[g.unseen.eq(0)]
        status=named.pregame_status.ne("UNKNOWN")
        outs=named.out_flag
        touched=g.groupby(KEY).out_flag.transform("any")
        for segment,a in (("all",g),("out_affected",g.loc[touched])):
            if a.empty:continue
            for model in ("share","redistribute","reserve"):
                err=(a[model]*a.team_total_pred-a.actual).abs()
                b=a.assign(loss=err).groupby(KEY).loss.sum()
                rows.append(dict(season=int(yr),metric=m,segment=segment,model=model,team_games=len(b),team_l1=float(b.mean()),named_candidates=len(named),
                    reports_matched=int(status.sum()),out_candidates=int(outs.sum()),out_with_usage=int((outs&named.actual.gt(0)).sum()),
                    out_actual_usage=float(named.loc[outs,"actual"].sum())))
    return rows

class Tests(unittest.TestCase):
    def test_timestamp(self):
        a=parse_explicit(pd.Series(["2025-10-01","2025-10-01 12:00","2025-10-01T12:00:00Z","2025-10-01T12:00:00-04:00"]))
        self.assertEqual(a.notna().tolist(),[False,False,True,True])
    def test_redistribute(self):
        p=pd.DataFrame(dict(game_id=["g"]*3,team=["X"]*3,metric=["targets"]*3,share=[.4,.5,.1],unseen=[0,0,1],pregame_status=["OUT","UNKNOWN","UNKNOWN"]))
        q=forecast(p);np.testing.assert_allclose(q.redistribute,[0,5/6,1/6]);np.testing.assert_allclose(q.reserve,[0,.5,.5])

def main():
    root=Path("reports");out=root/"availability_audit";out.mkdir(parents=True,exist_ok=True)
    src=root/"adaptive_player_usage/adaptive_predictions.parquet";sched=root/"feature_family_ablation/retrieved_schedule.parquet"
    p=pd.read_parquet(src);p=pd.concat([p.loc[p.metric.eq(k)&p.model.eq(v)] for k,v in USAGE.items()],ignore_index=True)
    if p.duplicated(KEY+["player_id"]).any():raise ValueError("Duplicate candidates")
    s=pd.read_parquet(sched);s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    tick=time.perf_counter();inj,audit=load_reports(sorted(p.season.unique()),out)
    print("AVAILABILITY_SOURCE",json.dumps(audit),flush=True)
    x=forecast(attach(p,inj,s));rows=summarize(x)
    x.to_parquet(out/"availability_predictions.parquet",index=False);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=audit,results=rows,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (src,sched)},
        limitations=["Historical retrieved injury records are not proven point-in-time snapshots. Explicit timezone and time required; date-only/naive timestamps rejected. Latest observed status at or before kickoff minus 1h, conflicts unknown.",
        "Missing reports mean UNKNOWN, not healthy. No inactive or depth-chart feed. Zero opportunities are not proof of injury or nonparticipation. Explicit OUT only; actual outcome is used solely for scoring.",
        "Archived Phase22 selected forecasts, 2019–26 retrospective. Conditional availability overlay uses a later cutoff than original weekly predictions; not a pure model-only ablation. No guessed replacement player, no changed team total, no production changes.",
        "Coverage gaps and source failures reported explicitly. No effect if no usable reports. No prospective validity claim."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("AVAILABILITY_RESULTS",json.dumps(rows),flush=True)
    print("AVAILABILITY_RUNTIME",json.dumps({"seconds":report["seconds"],"games":int(p.game_id.nunique())}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
