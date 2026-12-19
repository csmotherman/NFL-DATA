"""Supplemental home-edge, scoring-volume, and honest pregame model sensitivity."""
import json
from pathlib import Path
import numpy as np,pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import log_loss,brier_score_loss
from weather_analysis import BASE,WEATHER,metrics,boot,contrast,contrasts

g=pd.read_parquet('weather_game_sample.parquet')
g['abs_prior_margin']=g.prior_margin.abs()
a=g[g.season!=2020].copy()
out={}
for y in ['snaps','dropbacks','rushes','attempts','deep_attempts','reg_margin']:
    base=BASE if y!='reg_margin' else 'C(season)+C(month)+C(stadium_id)+prior_total+prior_margin+spread_line'
    model=smf.ols(y+'~'+base+'+'+WEATHER,data=a).fit(cov_type='HC3')
    out[y]=contrasts(model)
    print(y,out[y],flush=True)
# Separate strict no-market scoring model and the additive wind/rain scenario.
base=BASE.replace('abs_spread','abs_prior_margin')
mod=smf.ols('reg_total~'+base+'+'+WEATHER,data=a).fit(cov_type='HC3')
out['strict_no_market_total']=contrasts(mod)
out['combined_wind_rain']=contrast(mod,{'wind10':1.5,'wind_hi':.5,'rain':1.})
print('strict no market',out['strict_no_market_total'],'combined',out['combined_wind_rain'],flush=True)
cats=['stadium_id','home_team','away_team','month']
w=['wind10','wind_hi','cold','heat','rain','snow','unknown']
base=['era','prior_total','prior_margin','abs_prior_margin']
train=g[g.season<=2019];test=g[g.season>=2021]
for y in ['reg_total','completion_pct']:
    p=[]
    for extra in [[],w]:
        prep=ColumnTransformer([('n',StandardScaler(),base+extra),('c',OneHotEncoder(handle_unknown='ignore'),cats)])
        fit=make_pipeline(prep,Ridge(alpha=15));fit.fit(train,train[y]);p.append(fit.predict(test))
    out['strict_no_market_'+y+'_forecast']={'baseline':metrics(test[y],p[0]),'weather':metrics(test[y],p[1]),'rmse_gain_ci':boot(test[y],p[0],p[1]),'by_season':{}}
    for season in sorted(test.season.unique()):
        mask=test.season==season
        out['strict_no_market_'+y+'_forecast']['by_season'][str(season)]={'n':int(mask.sum()),'baseline':metrics(test.loc[mask,y],p[0][mask]),'weather':metrics(test.loc[mask,y],p[1][mask])}
    print(y,'strict forecast',out['strict_no_market_'+y+'_forecast'],flush=True)
# Actual game-level observed weather forecast sensitivity for kicks: distance-adjusted.
f=[]
for file in sorted(Path('data').glob('pbp_*.parquet')):
    p=pd.read_parquet(file,columns=['game_id','qtr','season_type','play_type','field_goal_result','kick_distance','kicker_player_id','posteam'])
    p=p[p.season_type.eq('REG')&p.qtr.between(1,4)&p.play_type.eq('field_goal')&p.field_goal_result.isin(['made','missed','blocked'])&p.kick_distance.between(18,70)].copy()
    p['made']=p.field_goal_result.eq('made').astype(int);f.append(p)
f=pd.concat(f).merge(g,on='game_id',validate='many_to_one');f['kick10']=(f.kick_distance-40)/10;f['kick_sq']=f.kick10**2
f['kicker_player_id']=f.kicker_player_id.fillna('unknown')
f['posteam']=f.posteam.fillna('unknown')
ft=f[f.season<=2019];fe=f[f.season>=2021]
num=['kick10','kick_sq','era'];cat=['stadium_id','posteam','kicker_player_id','month'];ps=[]
for ext in [[],w]:
    prep=ColumnTransformer([('n',StandardScaler(),num+ext),('c',OneHotEncoder(handle_unknown='ignore'),cat)])
    fit=make_pipeline(prep,LogisticRegression(C=.1,max_iter=500));fit.fit(ft,ft.made);ps.append(fit.predict_proba(fe)[:,1])
def losses(y,p):return -(y*np.log(np.clip(p,1e-9,1-1e-9))+(1-y)*np.log(np.clip(1-p,1e-9,1-1e-9)))
delta=losses(fe.made.to_numpy(),ps[0])-losses(fe.made.to_numpy(),ps[1])
t=pd.DataFrame({'game_id':fe.game_id.to_numpy(),'delta':delta}).groupby('game_id').delta.agg(['sum','size'])
ix=np.random.default_rng(12).integers(0,len(t),size=(1500,len(t)))
r=t['sum'].to_numpy()[ix].sum(1)/t['size'].to_numpy()[ix].sum(1)
out['fg_forecast']={'train':len(ft),'test':len(fe),'baseline':{'logloss':float(log_loss(fe.made,ps[0])),'brier':float(brier_score_loss(fe.made,ps[0]))},'weather':{'logloss':float(log_loss(fe.made,ps[1])),'brier':float(brier_score_loss(fe.made,ps[1]))},'logloss_gain_ci':np.quantile(r,[.025,.975]).tolist()}
print('FG forecast',out['fg_forecast'],flush=True)
# Sensitivity to kicker fixed effects (distance, stadium and season already controlled).
f=f[f.season!=2020].copy();f['made_pct']=100*f.made;f['kick10']=(f.kick_distance-40)/10
m=smf.ols('made_pct~kick10+I(kick10**2)+C(kicker_player_id)+'+BASE+'+'+WEATHER,data=f).fit(cov_type='cluster',cov_kwds={'groups':f.game_id})
out['fg_kicker_controls']=contrasts(m)
print('kicker fixed effects',out['fg_kicker_controls'],flush=True)
Path('weather_sensitivity_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
