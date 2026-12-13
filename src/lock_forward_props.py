#!/usr/bin/env python3
"""Lock current player-prop market edges before target-week games settle.

Player projections may be refreshed repeatedly. A trustworthy forward betting
record needs an immutable copy of the quoted sportsbook lines and the model's
decision before results are known. This script creates that copy exactly once.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import nflreadpy as nfl


def target_week_is_clean(season: int, week: int) -> bool:
    schedules = nfl.load_schedules([season]).to_pandas()
    if "game_type" in schedules.columns:
        schedules = schedules[schedules["game_type"].eq("REG")].copy()

    games = schedules[
        schedules["season"].eq(season)
        & schedules["week"].eq(week)
    ].copy()

    if games.empty:
        return False

    home_final = pd.to_numeric(
        games.get("home_score"), errors="coerce"
    ).notna()
    away_final = pd.to_numeric(
        games.get("away_score"), errors="coerce"
    ).notna()
    return not bool((home_final | away_final).any())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--edges",
        default="outputs/latest_player_prop_edges.csv",
    )
    parser.add_argument(
        "--archive-dir",
        default="outputs/player_edges_locked",
    )
    args = parser.parse_args()

    edge_path = Path(args.edges)
    archive_dir = Path(args.archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)

    if not edge_path.exists() or edge_path.stat().st_size <= 1:
        print("No live player-prop edges to lock.")
        return

    edges = pd.read_csv(edge_path)
    if edges.empty:
        print("No live player-prop edges to lock.")
        return

    from data_contract import kickoff_utc
    from schedule_loader import load_nflverse_schedules
    required={"season","week","game_id","player_id","market","book","line","last_update","commence_time"}
    if not required.issubset(edges):
        print("Unverified quote identity/timestamps; refusing forward lock")
        return
    now=pd.Timestamp.now(tz="UTC")
    seasons=sorted(edges.season.dropna().astype(int).unique().tolist())
    schedule=load_nflverse_schedules(seasons).to_pandas()
    schedule["kickoff"]=kickoff_utc(schedule)
    eligible=schedule.loc[schedule.kickoff.gt(now)&schedule.home_score.isna()&schedule.away_score.isna(),["game_id","kickoff"]]
    edges=edges.merge(eligible,on="game_id",how="inner",validate="many_to_one")
    stamp=pd.to_datetime(edges.last_update,errors="coerce",utc=True)
    quote_kick=pd.to_datetime(edges.commence_time,errors="coerce",utc=True)
    edges=edges.loc[stamp.le(now)&stamp.ge(now-pd.Timedelta(hours=6))&quote_kick.sub(edges.kickoff).abs().le(pd.Timedelta(minutes=15))]
    for (season,week), rows in edges.groupby(["season","week"]):
        output=archive_dir/f"{int(season)}_week_{int(week):02d}_player_prop_edges.csv"
        prior=pd.read_csv(output) if output.exists() else pd.DataFrame()
        if not prior.empty:
            if "game_id" not in prior:
                print("Legacy archive lacks game IDs; leaving unchanged")
                continue
            rows=rows.loc[~rows.game_id.isin(prior.game_id)].copy()
        if rows.empty: continue
        rows["locked_at_utc"]=now.isoformat()
        locked=pd.concat([prior,rows],ignore_index=True)
        temp=output.with_suffix(".tmp")
        locked.to_csv(temp,index=False)
        temp.replace(output)
        print(f"Locked {len(rows)} verified player quote rows: {output}")


if __name__ == "__main__":
    main()
