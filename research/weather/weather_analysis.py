"""NFL weather research: observed historical weather, regular season 2010–2025.
No postgame weather is used as a pregame forecast in production."""
from pathlib import Path
import re,json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,mean_squared_error
from scipy.stats import norm

COLS='game_id season season_type week game_date roof temp wind weather stadium_id home_team away_team spread_line total_line qtr play_id total_home_score total_away_score posteam defteam play_type epa qb_dropback qb_scramble pass_attempt sack complete_pass air_yards score_differential down ydstogo yardline_100 fumble_lost field_goal_result kick_distance kicker_player_id'.split()
def condition(s):
    if not isinstance(s,str):return 'unknown'
    s=re.split(r'\btemp\s*:',s.lower())[0].strip()
    if re.search(r'\b(chance|possible|potential|forecast)\b',s):return 'unknown'
    if re.search(r'\b(snow\w*|flurr\w*|sleet|ice pellets|freezing rain|wintry)\b',s):return 'snow_ice'
    if re.search(r'\b(rain\w*|drizzl\w*|showers?|thunderstorm\w*)\b',s):return 'rain'
    if re.search(r'\b(clear|sunny|sunshine|cloud\w*|overcast|fair|bright)\b',s):return 'no_reported_precip'
    return 'unknown'

def build(folder):
    games=[];teamgames=[];fgs=[];plays=0
    for file in sorted(Path(folder).glob('pbp_*.parquet')):
        p=pd.read_parquet(file,columns=COLS)
        p=p[(p.season_type=='REG')&p.qtr.between(1,4)].sort_values(['game_id','play_id']).copy()
        plays+=len(p)
        g=p.groupby('game_id',sort=False)
        meta=g[['season','week','game_date','roof','temp','wind','weather','stadium_id','home_team','away_team','spread_line','total_line']].first()
        # Use regulation score from cumulative scoreboard rather than final result (potential OT).
        scores=g[['total_home_score','total_away_score']].last().rename(columns={'total_home_score':'home_points','total_away_score':'away_points'})
        meta=meta.join(scores)
        scr=p[p.play_type.isin(['pass','run']) & p.posteam.notna()].copy()
        scr=scr[scr.epa.notna()&np.isfinite(scr.epa)]
        scr['dropback']=scr.play_type.eq('pass')|scr.qb_scramble.eq(1)|scr.qb_dropback.eq(1)
        scr['rush']=~scr.dropback
        scr['neutral']=scr.qtr.le(3)&scr.score_differential.abs().le(8)
        scr['neutral_drop']=scr.neutral&scr.dropback
        scr['pass_attempt_clean']=scr.play_type.eq('pass')&scr.pass_attempt.eq(1)&~scr.sack.eq(1)
        scr['completion']=scr.pass_attempt_clean&scr.complete_pass.eq(1)
        scr['deep']=scr.pass_attempt_clean&scr.air_yards.ge(20)
        scr['deep_caught']=scr.deep&scr.complete_pass.eq(1)
        scr['air_valid']=scr.pass_attempt_clean&scr.air_yards.notna()
        scr['air_sum']=scr.air_yards.where(scr.air_valid,0)
        scr['pass_epa_sum']=scr.epa.where(scr.dropback,0)
        scr['rush_epa_sum']=scr.epa.where(scr.rush,0)
        scr['fumble']=scr.fumble_lost.eq(1)
        a=scr.groupby('game_id').agg(snaps=('epa','size'),dropbacks=('dropback','sum'),rushes=('rush','sum'),pass_epa_sum=('pass_epa_sum','sum'),rush_epa_sum=('rush_epa_sum','sum'),
           attempts=('pass_attempt_clean','sum'),completions=('completion','sum'),deep_attempts=('deep','sum'),deep_completions=('deep_caught','sum'),air_valid=('air_valid','sum'),air_sum=('air_sum','sum'),neutral_snaps=('neutral','sum'),neutral_dropbacks=('neutral_drop','sum'),fumbles=('fumble','sum'))
        meta=meta.join(a)
        f=p[p.play_type.eq('field_goal')&p.field_goal_result.isin(['made','missed','blocked'])&p.kick_distance.between(18,70)].copy()
        f['made']=f.field_goal_result.eq('made').astype(int);f['long']=f.kick_distance.ge(50)
        fgs.append(f[['game_id','posteam','kicker_player_id','kick_distance','made','long']])
        ag=f.groupby('game_id').agg(fg_attempts=('made','size'),fg_made=('made','sum'))
        fl=f[f.long].groupby('game_id').agg(fg50_attempts=('made','size'),fg50_made=('made','sum'))
        meta=meta.join(ag).join(fl)
        for c in ['fg_attempts','fg_made','fg50_attempts','fg50_made']:meta[c]=meta[c].fillna(0)
        games.append(meta.reset_index());print(file.stem,len(meta),len(scr),flush=True)
    g=pd.concat(games,ignore_index=True);f=pd.concat(fgs,ignore_index=True)
    assert not g.game_id.duplicated().any()
    g['reg_total']=g.home_points+g.away_points;g['reg_margin']=g.home_points-g.away_points
    g['month']=pd.to_datetime(g.game_date).dt.month.astype(str);g['era']=g.season-2010
    g['outdoor']=g.roof.isin(['outdoors','open'])
    g['condition']=g.weather.map(condition)
    # Prior eight completed team games, including indoor games; shrink four games toward 22.
    # Date sorting uses no current-game data; teams play at most once per date.
    h=g[['game_id','game_date','home_team','home_points','away_points']].rename(columns={'home_team':'team','home_points':'pf','away_points':'pa'}).assign(side='home')
    a=g[['game_id','game_date','away_team','away_points','home_points']].rename(columns={'away_team':'team','away_points':'pf','home_points':'pa'}).assign(side='away')
    long=pd.concat([h,a],ignore_index=True).sort_values(['team','game_date','game_id'])
    for c in ['pf','pa']:
        prior=long.groupby('team')[c].transform(lambda s:s.shift().rolling(8,min_periods=1).sum()).fillna(0)
        n=long.groupby('team')[c].transform(lambda s:s.shift().rolling(8,min_periods=1).count()).fillna(0)
        long['prior_'+c]=(prior+88)/(n+4)
    for side in ['home','away']:
        x=long[long.side==side][['game_id','prior_pf','prior_pa']].rename(columns={'prior_pf':side+'_pf','prior_pa':side+'_pa'})
        g=g.merge(x,on='game_id',validate='one_to_one')
    g['prior_total']=(g.home_pf+g.away_pf+g.home_pa+g.away_pa)/2
    g['prior_margin']=(g.home_pf+g.away_pa-g.away_pf-g.home_pa)/2
    g['abs_spread']=g.spread_line.abs()
    g['pass_epa']=g.pass_epa_sum/g.dropbacks;g['rush_epa']=g.rush_epa_sum/g.rushes
    g['drop_rate']=100*g.dropbacks/g.snaps;g['neutral_drop_rate']=100*g.neutral_dropbacks/g.neutral_snaps
    g['completion_pct']=100*g.completions/g.attempts;g['deep_pct']=100*g.deep_completions/g.deep_attempts
    g['air_yards_mean']=g.air_sum/g.air_valid;g['fumble_pct']=100*g.fumbles/g.snaps
    g['wind10']=g.wind/10;g['wind_hi']=(g.wind-15).clip(lower=0)/10
    g['cold']=(50-g.temp).clip(lower=0)/10;g['heat']=(g.temp-80).clip(lower=0)/10
    g['rain']=(g.condition=='rain').astype(int);g['snow']=(g.condition=='snow_ice').astype(int);g['unknown']=(g.condition=='unknown').astype(int)
    g['wind_band']=pd.cut(g.wind,[-.01,5,10,15,20,np.inf],right=False,labels=['0–4','5–9','10–14','15–19','20+'])
    g['temp_band']=pd.cut(g.temp,[-np.inf,32,50,70,np.inf],right=False,labels=['<32','32–49','50–69','70+'])
    return g,f,plays

def raw_table(g,key):
    out=[]
    for label,x in g.groupby(key,observed=True):
        div=lambda num,den:float(x[num].sum()/x[den].sum()) if x[den].sum() else None
        out.append(dict(group=str(label),games=len(x),points=x.reg_total.mean(),pass_epa=div('pass_epa_sum','dropbacks'),rush_epa=div('rush_epa_sum','rushes'),dropback_rate=div('dropbacks','snaps')*100,neutral_dropback=div('neutral_dropbacks','neutral_snaps')*100,completion=div('completions','attempts')*100,deep_completion=div('deep_completions','deep_attempts')*100,fg=div('fg_made','fg_attempts')*100,fg50=div('fg50_made','fg50_attempts')*100 if div('fg50_made','fg50_attempts') is not None else None,fg50_n=int(x.fg50_attempts.sum()),fumble_pct=div('fumbles','snaps')*100))
    return out

WEATHER='wind10+wind_hi+cold+heat+rain+snow+unknown'
BASE='C(season)+C(month)+C(stadium_id)+prior_total+prior_margin+abs_spread'
def contrast(model,terms):
    v=np.zeros(len(model.params))
    for k,w in terms.items():v[model.params.index.get_loc(k)]=w
    eff=float(v@model.params);se=float(np.sqrt(max(0,v@model.cov_params()@v)))
    return dict(effect=eff,ci=[eff-1.96*se,eff+1.96*se],p=float(2*norm.sf(abs(eff)/se)) if se else None)
def contrasts(model):
    return {k:contrast(model,v) for k,v in {
       'wind_5_to_15':{'wind10':1},'wind_5_to_20':{'wind10':1.5,'wind_hi':.5},
       'temp_65_to_25':{'cold':2.5},'temp_65_to_90':{'heat':1},
       'rain_vs_no_reported':{'rain':1},'snow_vs_no_reported':{'snow':1}}.items()}
def assoc(g,f):
    out={}
    for y,w in [('reg_total',None),('pass_epa','dropbacks'),('rush_epa','rushes'),('neutral_drop_rate','neutral_snaps'),('completion_pct','attempts'),('deep_pct','deep_attempts'),('air_yards_mean','air_valid'),('fumble_pct','snaps')]:
        data=g.dropna(subset=[y]+([w] if w else []))
        if w:data=data[data[w]>0]
        m=smf.wls(y+'~'+BASE+'+'+WEATHER,data=data,weights=data[w] if w else np.ones(len(data))).fit(cov_type='HC3')
        r={'n':len(data),'contrasts':contrasts(m)}
        # Market-adjusted sensitivity (closing total may already embed weather).
        m2=smf.wls(y+'~'+BASE+'+total_line+'+WEATHER,data=data,weights=data[w] if w else np.ones(len(data))).fit(cov_type='HC3')
        r['market_contrasts']=contrasts(m2);out[y]=r
        print('ASSOC',y,r['contrasts'],flush=True)
    f=f.merge(g,on='game_id',validate='many_to_one')
    f['made_pct']=100*f.made;f['kick10']=(f.kick_distance-40)/10
    # Distance-adjusted false-start/FG effect estimated on each distinct kick; cluster by game.
    for name,sample in [('fg_pct',f),('fg50_pct',f[f.long])]:
        m=smf.ols('made_pct~kick10+I(kick10**2)+'+BASE+'+'+WEATHER,data=sample).fit(cov_type='cluster',cov_kwds={'groups':sample.game_id})
        out[name]={'n':len(sample),'contrasts':contrasts(m)}
        print('ASSOC',name,out[name],flush=True)
    return out

def metrics(y,p):return dict(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),bias=float(np.mean(p-y)))
def boot(y,p0,p1):
    # Paired bootstraps at game level (one row per game).
    rng=np.random.default_rng(891);y=np.asarray(y);a=(y-p0)**2;b=(y-p1)**2
    ix=rng.integers(0,len(y),(2000,len(y)))
    delta=np.sqrt(a[ix].mean(1))-np.sqrt(b[ix].mean(1))
    return [float(x) for x in np.quantile(delta,[.025,.975])]
def predict(g):
    tr=g[g.season<=2019];te=g[g.season>=2021]
    out={'train':len(tr),'test':len(te)}
    cat=['stadium_id','home_team','away_team','month']
    base=['era','prior_total','prior_margin','abs_spread']
    w=['wind10','wind_hi','cold','heat','rain','snow','unknown']
    for y,op in [('reg_total',None),('pass_epa','dropbacks'),('rush_epa','rushes'),('neutral_drop_rate','neutral_snaps'),('completion_pct','attempts'),('deep_pct','deep_attempts')]:
        a=tr.dropna(subset=[y]);b=te.dropna(subset=[y]);ny=a[y];sy=b[y]
        for label,extra in [('prior',[]),('market',['total_line'])]:
            ps=[]
            for include in [[],w]:
                nums=base+extra+include
                prep=ColumnTransformer([('n',StandardScaler(),nums),('c',OneHotEncoder(handle_unknown='ignore'),cat)])
                pipe=make_pipeline(prep,Ridge(alpha=15))
                kwargs={'ridge__sample_weight':a[op].to_numpy()/a[op].mean()} if op else {}
                pipe.fit(a,ny,**kwargs);ps.append(pipe.predict(b))
            name=y+'_'+label
            out[name]={'baseline':metrics(sy,ps[0]),'weather':metrics(sy,ps[1]),'rmse_gain_ci':boot(sy,ps[0],ps[1]),'n':len(b)}
            print('PRED',name,out[name],flush=True)
    return out
def main():
    g,f,plays=build('data')
    eligible=g[g.outdoor & g.temp.notna() & g.wind.notna() & g.spread_line.notna() & g.total_line.notna()].copy()
    # Exclude anomalous metadata values only if physically implausible.
    eligible=eligible[eligible.temp.between(-30,120)&eligible.wind.between(0,80)]
    analysis=eligible[eligible.season!=2020].copy()
    print('COUNTS',len(g),len(eligible),len(analysis),plays,eligible.condition.value_counts().to_dict(),flush=True)
    out={'counts':{'games_all':len(g),'outdoor':int(g.outdoor.sum()),'eligible':len(eligible),'association_games':len(analysis),'reg_pbp_rows':plays,'scrimmage_eligible':int(eligible.snaps.sum()),'fg_eligible':int(eligible.fg_attempts.sum()),'conditions':eligible.condition.value_counts().to_dict(),'wind_bands':eligible.wind_band.value_counts(sort=False).to_dict()},'raw_wind':raw_table(analysis,'wind_band'),'raw_temperature':raw_table(analysis,'temp_band'),'raw_precip':raw_table(analysis,'condition'),'association':assoc(analysis,f),'forecast':predict(eligible)}
    Path('weather_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    eligible.to_parquet('weather_game_sample.parquet',index=False)
if __name__=='__main__':main()
