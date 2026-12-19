"""Same-possession, next-down EPA and false-start sensitivity test."""
import pandas as pd,numpy as np
import statsmodels.formula.api as smf
from pathlib import Path
from sklearn.metrics import mean_squared_error
import json
COLS='game_id play_id season season_type location home_team posteam fixed_drive play_type epa wp game_seconds_remaining half_seconds_remaining score_differential yardline_100 spread_line total_line down ydstogo goal_to_go penalty_type penalty_team'.split()
def build(f):
    p=pd.read_parquet(f,columns=COLS)
    p=p[(p.season_type=='REG')&(p.location=='Home')&p.fixed_drive.notna()&p.posteam.notna()&p.down.notna()&p.play_type.isin(['pass','run','no_play'])].sort_values(['game_id','play_id']).copy()
    g=p.groupby(['game_id','fixed_drive','posteam'],sort=False)
    p['lag']=g.epa.shift(1)
    p['lag2']=g.epa.shift(2)
    p['lag_type']=g.play_type.shift(1)
    p['home']=(p.posteam==p.home_team).astype(int)
    p['fav']=p.spread_line*(2*p.home-1)
    p['field']=p.yardline_100
    p['time']=p.game_seconds_remaining/60
    p['htime']=p.half_seconds_remaining/60
    p['diff']=p.score_differential
    p['dist']=np.log1p(p.ydstogo.clip(0,50))
    p['era']=p.season-2010
    p['false_start']=(p.penalty_type.eq('False Start')&p.penalty_team.eq(p.posteam)).astype(int)
    p=p[p.lag_type.isin(['pass','run'])&p.wp.between(.05,.95)&p.half_seconds_remaining.ge(90)].dropna(subset=['lag','epa','fav','field','time','diff','dist','total_line','down','goal_to_go'])
    return p[['game_id','season','home','fav','total_line','field','time','htime','diff','dist','era','down','goal_to_go','lag','lag2','epa','false_start']]
def main():
    d=pd.concat([build(f) for f in sorted(Path('data').glob('pbp_*.parquet'))],ignore_index=True)
    tr=d[d.season<=2019].copy(); te=d[d.season>=2021].copy()
    s=tr.lag.std();m=tr.lag.mean()
    for i in [tr,te]:i['mom']=(i.lag-m)/s
    base='home+fav+total_line+era+field+I(field**2)+time+htime+diff+I(diff**2)+diff:time+C(down)*dist+goal_to_go'
    out={'n':len(d),'train':len(tr),'test':len(te),'games':d.game_id.nunique(),'epa_sd':s,'false_start_rate':float(te.false_start.mean())}
    for y in ['epa','false_start']:
        f0=y+'~'+base; f1=f0+'+mom+home:mom'
        a=smf.ols(f0,tr).fit();b=smf.ols(f1,tr).fit()
        r=smf.ols(f1,te).fit(cov_type='cluster',cov_kwds={'groups':te.game_id})
        v=r.cov_params(); av=r.params['mom']; hv=av+r.params['home:mom']
        ase=np.sqrt(v.loc['mom','mom']);hse=np.sqrt(v.loc['mom','mom']+v.loc['home:mom','home:mom']+2*v.loc['mom','home:mom'])
        out[y]={'away_effect':av,'away_ci':[av-1.96*ase,av+1.96*ase],'home_effect':hv,'home_ci':[hv-1.96*hse,hv+1.96*hse],'interaction_p':r.pvalues['home:mom'],'holdout_mse_base':mean_squared_error(te[y],a.predict(te)),'holdout_mse_mom':mean_squared_error(te[y],b.predict(te))}
        print(y,out[y],flush=True)
    print(out,flush=True)
    with open('play_momentum_results.json','w') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
