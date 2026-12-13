"""Study field distributions where coverage alone is misleading."""
import argparse,json
from pathlib import Path
import pandas as pd
import nflreadpy as nfl
from data_join_audit import play_masks
from nfl_edge import configure_cache

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/football_comparisons");a=ap.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"));rows=[]
    for y in range(2022,a.end+1):
        p=nfl.load_pbp([y]).to_pandas();p=p.loc[p.season_type.eq("REG")].copy();m=play_masks(p)
        runs=p.loc[m["designed_rush"]]
        for direction,g in runs.groupby("run_location",dropna=False):
            rows.append({"season":y,"check":"run_gap_by_direction","category":str(direction),"eligible":len(g),"known":int(g.run_gap.notna().sum()),"coverage":float(g.run_gap.notna().mean())})
        f=nfl.load_ftn_charting([y]).to_pandas().rename(columns={"nflverse_game_id":"game_id","nflverse_play_id":"play_id"})
        for frame in (p,f):
            frame["game_id"]=frame.game_id.astype("string")
            frame["play_id"]=frame.play_id.astype("string").str.replace(r"\.0$","",regex=True)
        f=f.loc[f[["game_id","play_id"]].notna().all(axis=1)]
        f=f.loc[~f.duplicated(["game_id","play_id"],keep=False)]
        z=p.loc[m["pass_attempt"],["game_id","play_id"]].merge(f[["game_id","play_id","read_thrown"]],on=["game_id","play_id"],how="left",validate="one_to_one")
        for value,n in z.read_thrown.fillna("<missing>").value_counts().items():
            rows.append({"season":y,"check":"ftn_read_thrown_distribution","category":str(value),"eligible":len(z),"known":int(n),"coverage":float(n/len(z))})
        # Distinguish known zero values from unavailable values for core charting.
        z=p.loc[m["dropback"],["game_id","play_id"]].merge(f[["game_id","play_id","n_blitzers","n_pass_rushers","is_play_action"]],on=["game_id","play_id"],how="left",validate="one_to_one")
        for col in ("n_blitzers","n_pass_rushers","is_play_action"):
            for value,n in z[col].astype("string").fillna("<missing>").value_counts().items():
                rows.append({"season":y,"check":col+"_distribution","category":str(value),"eligible":len(z),"known":int(n),"coverage":float(n/len(z))})
    pd.DataFrame(rows).to_csv(out/"field_semantics.csv",index=False)
    for row in rows:
        if row["season"] in (2022,a.end):print("SEMANTICS",json.dumps(row),flush=True)
if __name__=="__main__":main()
