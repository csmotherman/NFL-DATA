"""Drive-level empirical bootstrap simulator (research only).
All features and sampling pools are frozen before the target NFL week.
Source plays are never served to the website. No closing odds used as inputs.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from data_contract import before_week,normalize_teams,upcoming_games
from nfl_edge import normalize_schedule,configure_cache,infer_target_week
from schedule_loader import load_nflverse_schedules

REQUIRED="""game_id play_id season week season_type home_team away_team posteam defteam fixed_drive qtr game_seconds_remaining half_seconds_remaining yardline_100 down ydstogo play_type posteam_score defteam_score total_home_score total_away_score qb_scramble qb_kneel qb_spike passer_player_id rusher_player_id receiver_player_id epa yards_gained air_yards yards_after_catch pass_location run_location run_gap complete_pass interception fumble_lost sack qb_hit shotgun no_huddle pass_oe cp cpoe third_down_converted fourth_down_converted field_goal_result""".split()

def extract_drives(raw,schedule):
    missing=set(REQUIRED)-set(raw)
    if missing: raise ValueError(f"Missing PBP schema: {sorted(missing)}")
    p=raw[REQUIRED].copy()
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.season_type.eq("REG")&p.qtr.between(1,4)].sort_values(["game_id","play_id"])
    if p.duplicated(["game_id","play_id"]).any(): raise ValueError("Duplicate play IDs")
    p["half"]=np.where(p.qtr.le(2),1,2)
    p["scrimmage"]=p.play_type.isin(["pass","run"])&~p.qb_kneel.eq(1)&~p.qb_spike.eq(1)
    p["dropback"]=p.scrimmage&(p.play_type.eq("pass")|p.qb_scramble.eq(1))
    p["rush"]=p.scrimmage&~p.dropback
    p["neutral"]=p.posteam_score.sub(p.defteam_score).abs().le(7)&p.half_seconds_remaining.gt(120)
    p["valid_epa"]=p.scrimmage&p.epa.notna()
    p["success"]=p.valid_epa&p.epa.gt(0)
    p["explosive"]=p.scrimmage&np.where(p.dropback,p.yards_gained.ge(20),p.yards_gained.ge(10))
    p["redzone"]=p.scrimmage&p.yardline_100.le(20)
    p["short_target"]=p.dropback&p.air_yards.between(0,9)
    p["medium_target"]=p.dropback&p.air_yards.between(10,19)
    p["deep_target"]=p.dropback&p.air_yards.ge(20)
    p["third_long"]=p.scrimmage&p.down.eq(3)&p.ydstogo.ge(7)
    p["third_short"]=p.scrimmage&p.down.eq(3)&p.ydstogo.le(3)
    p["neutral_pass"]=p.neutral&p.dropback
    p["neutral_play"]=p.neutral&p.scrimmage
    # First legal scrimmage/special-teams snap of each possession.
    eligible=p.loc[p.team.notna()&p.fixed_drive.notna()&p.down.notna()&p.yardline_100.notna()
                   &p.play_type.isin(["pass","run","punt","field_goal","qb_kneel","qb_spike"])]
    keys=["game_id","half","fixed_drive","team"]
    starts=eligible.groupby(keys,sort=False).head(1).copy()
    starts=starts.sort_values(["game_id","half","play_id"])
    starts["home_pre"]=np.where(starts.team.eq(starts.home_team),starts.posteam_score,starts.defteam_score)
    starts["away_pre"]=np.where(starts.team.eq(starts.away_team),starts.posteam_score,starts.defteam_score)
    group=starts.groupby(["game_id","half"],sort=False)
    for c in ["home_pre","away_pre","half_seconds_remaining","yardline_100","team"]:
        starts["next_"+c]=group[c].shift(-1)
    ends=p.groupby(["game_id","half"])[["total_home_score","total_away_score"]].max().reset_index()
    starts=starts.merge(ends,on=["game_id","half"],suffixes=("","_end"),validate="many_to_one")
    starts["home_pts"]=starts.next_home_pre.fillna(starts.total_home_score_end)-starts.home_pre
    starts["away_pts"]=starts.next_away_pre.fillna(starts.total_away_score_end)-starts.away_pre
    home=starts.team.eq(starts.home_team)
    starts["points"]=np.where(home,starts.home_pts,starts.away_pts)
    starts["opp_points"]=np.where(home,starts.away_pts,starts.home_pts)
    starts["duration"]=(starts.half_seconds_remaining-starts.next_half_seconds_remaining.fillna(0)).clip(lower=1)
    starts["next_field"]=starts.next_yardline_100.fillna(75)
    starts["same_team"]=starts.next_team.eq(starts.team).fillna(False)
    starts["end_half"]=starts.next_team.isna()
    starts["start_field"]=starts.yardline_100
    starts["lead"]=starts.posteam_score-starts.defteam_score
    starts["remaining"]=starts.half_seconds_remaining
    valid=p.loc[p.scrimmage&p.team.notna()&p.fixed_drive.notna()].copy()
    for c in ["short_target","medium_target","deep_target","third_long","third_short"]:
        valid[c+"_epa"]=valid.epa.where(valid[c])
    agg=valid.groupby(keys,sort=False).agg(
        plays=("scrimmage","size"),dropbacks=("dropback","sum"),rushes=("rush","sum"),
        yards=("yards_gained","sum"),epa=("epa","sum"),epa_n=("valid_epa","sum"),successes=("success","sum"),
        explosives=("explosive","sum"),redzone=("redzone","max"),
        neutral_passes=("neutral_pass","sum"),neutral_plays=("neutral_play","sum"),
        sacks=("sack","sum"),hits=("qb_hit","sum"),interceptions=("interception","sum"),
        fumbles=("fumble_lost","sum"),shotgun=("shotgun","sum"),no_huddle=("no_huddle","sum"),
        pass_oe=("pass_oe","mean"),cpoe=("cpoe","mean"),
        short_targets=("short_target","sum"),medium_targets=("medium_target","sum"),deep_targets=("deep_target","sum"),
        short_epa=("short_target_epa","sum"),medium_epa=("medium_target_epa","sum"),deep_epa=("deep_target_epa","sum"),
        third_long=("third_long","sum"),third_short=("third_short","sum"),
        third_long_epa=("third_long_epa","sum"),third_short_epa=("third_short_epa","sum"))
    starts=starts.merge(agg.reset_index(),on=keys,how="left",validate="one_to_one")
    counts=[c for c in agg.columns if c not in ("pass_oe","cpoe")]
    starts[counts]=starts[counts].fillna(0)
    qb=valid.loc[valid.dropback&valid.passer_player_id.notna()].groupby(keys+["passer_player_id"]).size().rename("n").reset_index()
    qb=qb.sort_values("n",ascending=False).drop_duplicates(keys)
    starts=starts.merge(qb[keys+["passer_player_id"]].rename(columns={"passer_player_id":"qb_id"}),on=keys,how="left",validate="one_to_one")
    # Only finalized games; verify regulation totals against official score for non-OT.
    final=schedule.loc[schedule.home_score.notna()&schedule.away_score.notna()].copy()
    starts=starts.loc[starts.game_id.isin(final.game_id)]
    sums=starts.groupby("game_id")[["home_pts","away_pts"]].sum()
    official=final.set_index("game_id")[["home_score","away_score"]].join(sums)
    nonot=~official.index.isin(raw.loc[raw.qtr.gt(4),"game_id"])
    ok=official.home_score.eq(official.home_pts)&official.away_score.eq(official.away_pts)
    invalid=starts.loc[starts[["points","opp_points","duration","start_field","lead","remaining"]].isna().any(axis=1)|starts.points.lt(0)|starts.opp_points.lt(0)|starts.points.gt(8)|starts.opp_points.gt(8),"game_id"]
    allowed=set(official.index[nonot&ok])-set(invalid)
    # Exclude OT and unassignable scoring games explicitly; never repair labels.
    report={"completed":len(official),"overtime_excluded":int((~nonot).sum()),
            "score_reconciled":int((nonot&ok).sum()),"eligible_games":len(allowed),
            "excluded_non_overtime":int(nonot.sum()-len(allowed))}
    if len(allowed)<.90*max(1,int(nonot.sum())): raise ValueError(f"Drive extraction coverage below 90%: {report}")
    cols=["game_id","season","week","team","opponent_team","half","fixed_drive","qb_id",
          "points","opp_points","duration","next_field","same_team","end_half","start_field","lead","remaining"]+list(agg.columns)
    return starts.loc[starts.game_id.isin(allowed),cols].reset_index(drop=True),report

def history_for(drives,season,week):
    return before_week(drives,season,week).loc[lambda x:x.season.ge(season-2)].copy()

def summary_profile(d):
    if d.empty:return {}
    def ratio(a,b):
        den=d[b].sum()
        return round(float(d[a].sum()/den),3) if den>0 else None
    return {"drives":len(d),"points_per_drive":round(float(d.points.mean()),3),
            "plays_per_drive":round(float(d.plays.mean()),2),"seconds_per_drive":round(float(d.duration.mean()),1),
            "epa_per_play":ratio("epa","epa_n"),"success_rate":ratio("successes","epa_n"),
            "explosive_rate":ratio("explosives","plays"),"neutral_pass_rate":ratio("neutral_passes","neutral_plays"),
            "sack_rate":ratio("sacks","dropbacks"),"short_target_epa":ratio("short_epa","short_targets"),
            "medium_target_epa":ratio("medium_epa","medium_targets"),"deep_target_epa":ratio("deep_epa","deep_targets"),
            "third_long_epa":ratio("third_long_epa","third_long"),"third_short_epa":ratio("third_short_epa","third_short")}

def simulate(drives,home,away,season,week,n=3000,seed=42,home_qb=None,away_qb=None):
    h=history_for(drives,season,week)
    if h.empty: raise ValueError("No prior drive history")
    rng=np.random.default_rng(seed)
    # Whole-drive resampling preserves joint outcome/tempo/volume correlations.
    # Mixture of league, offensive, defensive and known QB observations; recency
    # weighted. Hyperparameters frozen for first holdout; not claimed optimal.
    age=(season-h.season)*18+week-h.week
    recent=np.exp(-np.maximum(age,1)/10.)
    field=h.start_field.to_numpy();lead=h.lead.to_numpy();remain=h.remaining.to_numpy()
    cols=["points","opp_points","duration","plays","dropbacks","rushes","yards","redzone","next_field","same_team"]
    arr=h[cols].to_numpy(dtype=float)
    pools={}
    for side,team,opp,qb in [(0,home,away,home_qb),(1,away,home,away_qb)]:
        base=recent.to_numpy()*0+1
        for mask,mass in [(h.team.eq(team),.40),(h.opponent_team.eq(opp),.30),(h.qb_id.eq(qb) if qb else pd.Series(False,index=h.index),.30)]:
            w=(recent*mask).to_numpy()
            if w.sum()>0:base+=mass*len(h)*w/w.sum()
        for f in (25,55,80):
            for l in (-14,0,14):
                for t in (75,600,1400):
                    context=np.exp(-abs(field-f)/22-abs(lead-l)/10-abs(remain-t)/650)
                    w=base*context
                    cdf=np.cumsum(w/w.sum());cdf[-1]=1.
                    pools[side,f,l,t]=cdf
    score=np.zeros((n,2));metrics=np.zeros((n,2,5));quarter=np.zeros((n,4,2))
    first=rng.integers(0,2,n); maxlead=np.zeros((n,2))
    for half in range(2):
        possession=first.copy() if half==0 else 1-first
        clock=np.full(n,1800.);yard=np.full(n,75.)
        for _ in range(160):
            active=np.flatnonzero(clock>0)
            if not len(active):break
            side=possession[active];difference=score[active,side]-score[active,1-side]
            f=np.where(yard[active]<40,25,np.where(yard[active]<68,55,80))
            l=np.where(difference<-7,-14,np.where(difference>7,14,0))
            t=np.where(clock[active]<180,75,np.where(clock[active]<1000,600,1400))
            sampled=np.empty(len(active),dtype=int)
            keys=np.column_stack([side,f,l,t])
            for key in np.unique(keys,axis=0):
                m=(keys==key).all(axis=1)
                sampled[m]=np.searchsorted(pools[tuple(key)],rng.random(int(m.sum())),side='right')
            d=arr[sampled];duration=np.maximum(d[:,2],1)
            fraction=np.minimum(1,clock[active]/duration)
            finished=fraction>=1
            end=np.maximum(0,clock[active]-duration)
            # Possession points recorded at possession end, not after the half.
            score[active,side]+=d[:,0]*finished
            score[active,1-side]+=d[:,1]*finished
            metrics[active,side,0]+=1
            # Preserve dropback + rush = plays, including truncated final drives.
            drop=np.floor(d[:,4]*fraction);rush=np.floor(d[:,5]*fraction)
            metrics[active,side,1]+=drop+rush
            metrics[active,side,2]+=drop
            metrics[active,side,3]+=rush
            metrics[active,side,4]+=np.minimum(clock[active],duration)
            # Assign scoring at the terminal quarter (approximation).
            q=half*2+(end<900).astype(int)
            np.add.at(quarter,(active,q,side),d[:,0]*finished)
            np.add.at(quarter,(active,q,1-side),d[:,1]*finished)
            maxlead=np.maximum(maxlead,np.column_stack([score[:,0]-score[:,1],score[:,1]-score[:,0]]))
            clock[active]=end;yard[active]=d[:,8]
            possession[active]=np.where(d[:,9]>0,side,1-side)
        if np.any(clock>0):raise RuntimeError("Simulation failed to consume half clock")
    margin=score[:,0]-score[:,1];total=score.sum(axis=1)
    def mean(x):return round(float(np.mean(x)),3)
    def qtls(x):return [round(float(v),1) for v in np.quantile(x,[.1,.5,.9])]
    # Mutually exclusive game scripts; no artificial probabilities assigned.
    shoot=(total>=60);low=(total<=30)
    scripts={"shootout":mean(shoot),"low_scoring":mean(low),
             "home_control":mean(~shoot&~low&(margin>=10)),
             "away_control":mean(~shoot&~low&(margin<=-10)),
             "competitive":mean(~shoot&~low&(abs(margin)<10))}
    return {"home_score":mean(score[:,0]),"away_score":mean(score[:,1]),"total":mean(total),"margin":mean(margin),
            "home_win_regulation":mean(margin>0),"away_win_regulation":mean(margin<0),"tie_regulation":mean(margin==0),
            "home_win_proxy":mean((margin>0)+.5*(margin==0)),
            "total_p10_p50_p90":qtls(total),"margin_p10_p50_p90":qtls(margin),
            "quarter_scores":quarter.mean(axis=0).round(2).tolist(),"scripts":scripts,
            "home_volume":dict(zip(["possessions","plays","dropbacks","rushes","seconds"],[mean(x) for x in metrics[:,0,:].T])),
            "away_volume":dict(zip(["possessions","plays","dropbacks","rushes","seconds"],[mean(x) for x in metrics[:,1,:].T])),
            "home_offense":summary_profile(h.loc[h.team.eq(home)&age.le(9)]),
            "away_defense":summary_profile(h.loc[h.opponent_team.eq(away)&age.le(9)]),
            "away_offense":summary_profile(h.loc[h.team.eq(away)&age.le(9)]),
            "home_defense":summary_profile(h.loc[h.opponent_team.eq(home)&age.le(9)]),
            "simulations":n,"qb_conditioned":bool(home_qb or away_qb)}

def main():
    import nflreadpy as nfl
    p=argparse.ArgumentParser()
    p.add_argument("--season",type=int,required=True);p.add_argument("--week",type=int)
    p.add_argument("--start-season",type=int,default=2022);p.add_argument("--simulations",type=int,default=3000)
    p.add_argument("--holdout",type=int,default=2025);p.add_argument("--backtest-sims",type=int,default=250)
    p.add_argument("--cache-dir",default=".drive_cache");p.add_argument("--output-dir",default="outputs")
    p.add_argument("--qb-file",default="outputs/qb_matchups.json");p.add_argument("--skip-backtest",action="store_true")
    a=p.parse_args();configure_cache(Path(".nfl_cache"))
    cache=Path(a.cache_dir);cache.mkdir(parents=True,exist_ok=True)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    schedule=normalize_schedule(load_nflverse_schedules(list(range(a.start_season,a.season+1))).to_pandas())
    schedule=schedule.loc[schedule.game_type.eq("REG")]
    week=infer_target_week(schedule,a.season,a.week)
    frames=[];audit={}
    for year in range(a.start_season,a.season+1):
        path=cache/f"drives_{year}.parquet";meta=cache/f"audit_{year}.json"
        if year<a.season and path.exists() and meta.exists():
            d=pd.read_parquet(path);r=json.loads(meta.read_text())
        else:
            raw=nfl.load_pbp([year]).select(REQUIRED).to_pandas()
            d,r=extract_drives(raw,schedule.loc[schedule.season.eq(year)])
            d.to_parquet(path,index=False);meta.write_text(json.dumps(r))
        frames.append(d);audit[str(year)]=r
        print(year,r,flush=True)
    drives=pd.concat(frames,ignore_index=True)
    qbs={}
    qpath=Path(a.qb_file)
    if qpath.exists():
        q=json.loads(qpath.read_text())
        if q.get("season")==a.season and q.get("week")==week:qbs={g["game_id"]:g for g in q.get("games",[])}
    live=upcoming_games(schedule.loc[schedule.season.eq(a.season)&schedule.week.eq(week)])
    games=[]
    for g in live.itertuples():
        q=qbs.get(g.game_id,{})
        home=q.get("home",[]);away=q.get("away",[])
        h=home[0] if home else {};v=away[0] if away else {}
        pred=simulate(drives,g.home_team,g.away_team,a.season,week,a.simulations,home_qb=h.get("id"),away_qb=v.get("id"))
        pred.update(game_id=g.game_id,home_team=g.home_team,away_team=g.away_team,home_qb=h.get("name"),away_qb=v.get("name"))
        pred["qb_scenarios"]=[]
        for hh,vv in [(x,v) for x in home[1:2]]+[(h,x) for x in away[1:2]]:
            alt=simulate(drives,g.home_team,g.away_team,a.season,week,a.simulations,home_qb=hh.get("id"),away_qb=vv.get("id"))
            pred["qb_scenarios"].append({"home_qb":hh.get("name"),"away_qb":vv.get("name"),**{k:alt[k] for k in ["home_score","away_score","total","margin","home_win_proxy","home_volume","away_volume"]}})
        games.append(pred)
    validation=None
    if not a.skip_backtest:
        rows=[]
        test=schedule.loc[schedule.season.eq(a.holdout)&schedule.home_score.notna()&schedule.away_score.notna()]
        for g in test.itertuples():
            r=simulate(drives,g.home_team,g.away_team,g.season,g.week,a.backtest_sims)
            # Final scores include OT; simulator predicts regulation only.
            rows.append({"game_id":g.game_id,"week":g.week,"actual_margin":g.home_score-g.away_score,"actual_total":g.home_score+g.away_score,
                         "market_margin":g.spread_line,"market_total":g.total_line,"sim_margin":r["margin"],"sim_total":r["total"],"home_win_proxy":r["home_win_proxy"]})
        x=pd.DataFrame(rows);x.to_csv(out/"drive_simulator_backtest.csv",index=False)
        if len(x):
            validation={"season":a.holdout,"games":len(x)}
            for target in ("margin","total"):
                z=x.dropna(subset=[f"market_{target}"])
                validation[target]={"sim_mae":float((z[f"sim_{target}"]-z[f"actual_{target}"]).abs().mean()),
                                    "market_mae":float((z[f"market_{target}"]-z[f"actual_{target}"]).abs().mean()),"games":len(z)}
            validation["winner_brier"]=float(((x.home_win_proxy-np.where(x.actual_margin>0,1,np.where(x.actual_margin<0,0,.5)))**2).mean())
        print("HOLDOUT",validation,flush=True)
    payload={"season":a.season,"week":week,"generated_at":pd.Timestamp.now(tz="UTC").isoformat(),"audit":audit,"games":games,"validation":validation,
             "status":"RESEARCH_ONLY","limitations":["Regulation simulation; ties split for winner proxy, no overtime rules.","Drive bootstrap, not play-by-play transitions; quarter scoring assigned at drive end.","Historical drive sampling excludes OT and unreconciled games; special teams and field position modeled implicitly.","QB scenarios are depth-chart conditional, not confirmed starters; no injury/forecast archive.","Fixed mixture weights are heuristic; no demonstrated market superiority."]}
    (out/"drive_simulator.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print("LIVE GAMES",len(games),"DRIVES",len(drives),flush=True)
if __name__=="__main__":main()
