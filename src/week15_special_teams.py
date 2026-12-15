"""Week 15 kicker and D/ST research forecast, standard scoring proxy.
Uses our existing PBP role masks, schedule normalization and prior-only
team matchup features. Forecast team kicking points, not confirmed starter.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from data_contract import normalize_teams
from data_join_audit import play_masks
from football_facts import CORE
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

Y=2026;W=15
def pa_points(v):
    return np.select([v==0,v<=6,v<=13,v<=20,v<=27,v<=34],[10,7,4,1,0,-1],default=-4)
def facts(raw,s):
    p=normalize_teams(raw.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.game_id.isin(s.game_id)&p.season_type.eq("REG")].copy()
    m=play_masks(p)
    p["scrim"]=m["scrimmage"].fillna(False).astype(int)
    p["db"]=m["dropback"].fillna(False).astype(int)
    p["epa_sum"]=p.epa.fillna(0).where(p.scrim.eq(1),0.)
    p["sacks"]=p.sack.eq(1).fillna(False).astype(int)
    p["ints"]=p.interception.eq(1).fillna(False).astype(int)
    p["fum"]=p.fumble_lost.eq(1).fillna(False).astype(int)
    p["rz"]=p.yardline_100.le(20).fillna(False).astype(int)*p.scrim
    p["fga"]=p.field_goal_attempt.eq(1).fillna(False).astype(int)
    p["fgm"]=p.field_goal_result.eq("made").fillna(False).astype(int)*p.fga
    p["xpm"]=p.extra_point_result.eq("good").fillna(False).astype(int)*p.extra_point_attempt.eq(1).fillna(False).astype(int)
    p["kpts"]=p.fgm*np.select([p.kick_distance.ge(50).fillna(False),p.kick_distance.ge(40).fillna(False)],[5,4],default=3)+p.xpm
    # credit non-offensive TDs to scoring team; punt/kickoff returns included.
    t=p.loc[p.touchdown.eq(1)&p.td_team.notna()&(p.td_team.ne(p.team)|p.return_touchdown.eq(1))&~(p.extra_point_attempt.eq(1)|p.two_point_attempt.eq(1))].copy()
    t["td_team"]=normalize_teams(t.rename(columns={"td_team":"team","team":"old_team"})).team
    td=t.groupby(["game_id","td_team"]).size()
    sf=p.loc[p.safety.eq(1)&p.opponent_team.notna()].groupby(["game_id","opponent_team"]).size()
    cols=["scrim","db","epa_sum","sacks","ints","fum","rz","fga","fgm","xpm","kpts"]
    a=p.loc[p.team.notna()].groupby(["game_id","team"])[cols].sum()
    rows=[]
    for r in s.itertuples(index=False):
        for team,opp,home,pf,pa in [(r.home_team,r.away_team,1,r.home_score,r.away_score),(r.away_team,r.home_team,0,r.away_score,r.home_score)]:
            if pd.isna(pf) or pd.isna(pa):continue
            if (r.game_id,team) not in a.index or (r.game_id,opp) not in a.index:continue
            x=a.loc[(r.game_id,team)];o=a.loc[(r.game_id,opp)]
            d={k:float(x[k]) for k in cols};d.update({"opp_"+k:float(o[k]) for k in cols})
            d.update(game_id=r.game_id,season=int(r.season),week=int(r.week),gameday=pd.Timestamp(r.gameday),team=team,opponent=opp,home=home,pf=float(pf),pa=float(pa),
                dst_td=float(td.get((r.game_id,team),0)),safety=float(sf.get((r.game_id,team),0)))
            d["dst"]=d["opp_sacks"]+2*(d["opp_ints"]+d["opp_fum"])+6*d["dst_td"]+2*d["safety"]+float(pa_points(np.array([pa]))[0])
            rows.append(d)
    k=p.loc[(p.fga.eq(1)|p.extra_point_attempt.eq(1))&p.kicker_player_id.notna(),["game_id","team","kicker_player_id","kicker_player_name","fga","xpm"]].copy()
    k["attempts"]=1
    return pd.DataFrame(rows),k
KEY=["game_id","team"]
BASE=["pf","pa","scrim","db","epa_sum","sacks","ints","fum","rz","fga","fgm","xpm","kpts","opp_scrim","opp_db","opp_epa_sum","opp_sacks","opp_ints","opp_fum","opp_rz","opp_fga","opp_fgm","opp_xpm","dst_td","safety","dst"]
def history(h,team,opp):
    result={}
    for label,t in (("own",team),("opp",opp)):
        g=h.loc[h.team.eq(t)].sort_values(["gameday","game_id"])
        for n in (5,8):
            z=g.tail(n)
            for k in BASE:result[f"{label}_{k}_{n}"]=float(z[k].mean()) if len(z)>=3 else np.nan
    return result
def panel(f,s):
    rows=[]
    for (year,week),g in s.groupby(["season","week"]):
        cut=pd.to_datetime(g.gameday).min()
        h=f.loc[f.gameday.lt(cut)&f.season.ge(year-1)&((f.season.lt(year))|(f.season.eq(year)&f.week.lt(week)))]
        for r in g.itertuples(index=False):
            for t,o,home in ((r.home_team,r.away_team,1),(r.away_team,r.home_team,0)):
                rows.append(dict(game_id=r.game_id,season=int(year),week=int(week),team=t,opponent=o,home=home,**history(h,t,o)))
    return pd.DataFrame(rows).merge(f[KEY+["kpts","dst","fga","xpm","opp_sacks","opp_ints","opp_fum","pa"]],on=KEY,how="left",validate="one_to_one")
K=["pf","scrim","epa_sum","rz","fga","fgm","xpm","kpts"]
D=["pa","opp_db","opp_sacks","opp_ints","opp_fum","opp_epa_sum","dst_td","safety","dst"]
KO=["pa","opp_scrim","opp_epa_sum","opp_rz","opp_fga","opp_fgm","opp_xpm"]
DO=["pf","db","sacks","ints","fum","epa_sum"]
def features(target,mode):
    a,b=(K,KO) if target=="kpts" else (D,DO)
    return ["home"]+[f"own_{k}_{n}" for k in a for n in (5,8)]+([f"opp_{k}_{n}" for k in b for n in (5,8)] if mode=="matchup" else [])
def fit(tr,te,target,mode):
    cols=features(target,mode)
    tr=tr.loc[tr[target].notna()]
    mod=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.))
    mod.fit(tr[cols],tr[target])
    return mod.predict(te[cols])
def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/week15_special_teams");out.mkdir(parents=True,exist_ok=True)
    fs=[];ss=[];ks=[]
    for year in range(2023,2027):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")].copy()
        s["gameday"]=pd.to_datetime(s.gameday)
        if year==Y:s=s.loc[s.week.le(W)]
        completed=s.loc[s.home_score.notna()&s.away_score.notna()&((s.season.lt(Y))|s.week.lt(W))]
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(CORE+["touchdown","td_team","return_touchdown","safety","extra_point_result","kicker_player_id","kicker_player_name"]))).to_pandas()
        f,k=facts(raw,completed);fs.append(f);ss.append(s);ks.append(k)
        print("SPECIAL_COVERAGE",year,len(completed),len(f),flush=True)
    f=pd.concat(fs,ignore_index=True);s=pd.concat(ss,ignore_index=True)
    p=panel(f,s);p=p.loc[p.season.ge(2024)].copy()
    summary=[];output=[]
    for target in ("kpts","dst"):
        for year in (2025,2026):
            tr=p.loc[p.season.lt(year)];te=p.loc[p.season.eq(year)&p[target].notna()].copy()
            for mode in ("history","matchup"):
                pred=fit(tr,te,target,mode)
                summary.append(dict(target=target,season=year,variant=mode,n=len(te),mae=float(abs(pred-te[target]).mean())))
        test=p.loc[p.season.eq(Y)&p.week.eq(W)].copy()
        tr=p.loc[p.season.lt(Y)|(p.season.eq(Y)&p.week.lt(W))]
        test["projection"]=fit(tr,test,target,"matchup")
        test["history_projection"]=fit(tr,test,target,"history")
        test["matchup_delta"]=test.projection-test.history_projection
        test["target"]=target;output.append(test)
    x=pd.concat(output,ignore_index=True)
    # Determine latest observed kicker, not a guarantee of availability.
    k=pd.concat(ks,ignore_index=True).merge(f[KEY+["gameday","season","week"]],on=KEY,validate="many_to_one")
    k=k.loc[k.season.eq(Y)&k.week.lt(W)]
    k=k.groupby(["team","gameday","kicker_player_id","kicker_player_name"],as_index=False).attempts.sum()
    k=k.sort_values(["team","gameday","attempts","kicker_player_id"]).drop_duplicates("team",keep="last")
    x=x.merge(k[["team","kicker_player_name"]],on="team",how="left",validate="many_to_one")
    x=x.sort_values(["target","projection"],ascending=[True,False])
    for target,g in x.groupby("target"):
        cols=["team","opponent","home","kicker_player_name","projection","history_projection","matchup_delta","own_pf_5","own_pa_5","own_fga_5","own_kpts_5","opp_opp_fga_5","own_opp_sacks_5","opp_sacks_5","own_opp_ints_5","opp_ints_5","own_opp_fum_5","opp_fum_5","opp_pf_5"]
        print("SPECIAL_"+target.upper(),g[cols].round(3).to_json(orient="records"),flush=True)
    print("SPECIAL_BACKTEST",json.dumps(summary),flush=True)
    x.to_csv(out/"projections.csv",index=False);pd.DataFrame(summary).to_csv(out/"backtest.csv",index=False)
    (out/"method.json").write_text(json.dumps({"limitations":["K: 3/4/5 FG distance scoring plus XP; no missed kick penalties. D/ST: sack 1, takeaway 2, TD 6, safety 2, conventional PA buckets using total opponent scoreboard points proxy; not exact platform DST charges, blocked kicks omitted. Team kicking production assigned to latest observed kicker for reference; verify starter.","Prior 5/8 games through Week 14 from repository data pipeline; annual frozen backtests 2025/26, week15 model fit through Week14. No weather, injuries, market, confirmed starter adjustments; prototype not production.","Ridge direct fantasy score forecasts, not coherent possession simulation."]},indent=2))
if __name__=="__main__":main()
