"""Run-scoped immutable source snapshots shared by all model subprocesses.
Set NFL_SNAPSHOT_DIR to a fresh private directory per workflow run.
Without it, use nflreadpy directly. Historical partitions can be persisted by
the caller only after source revision checks; never silently reuse old live data.
"""
from __future__ import annotations
import os
from pathlib import Path
import nflreadpy as nfl
import polars as pl

def _load(kind,seasons,loader):
    years=sorted({int(x) for x in ([seasons] if isinstance(seasons,int) else seasons)})
    directory=os.getenv("NFL_SNAPSHOT_DIR")
    if not directory:
        return loader(years)
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    paths={year:root/f"{kind}_{year}.parquet" for year in years}
    missing=[year for year,path in paths.items() if not path.exists()]
    if missing:
        raw=loader(missing)
        for year in missing:
            part=raw.filter(pl.col("season")==year)
            if part.is_empty():
                raise ValueError(f"Empty source partition: {kind} {year}")
            path=paths[year]
            temp=path.with_suffix(".tmp")
            part.write_parquet(temp)
            temp.replace(path)
    return pl.concat([pl.read_parquet(paths[y]) for y in years],how="diagonal_relaxed")

def team_stats(seasons):
    return _load("team",seasons,lambda years:nfl.load_team_stats(seasons=years))

def player_stats(seasons,summary_level="week"):
    if summary_level!="week":
        return nfl.load_player_stats(seasons=seasons,summary_level=summary_level)
    return _load("player_week",seasons,lambda years:nfl.load_player_stats(seasons=years,summary_level="week"))

def schedules(seasons):
    return _load("schedule",seasons,lambda years:nfl.load_schedules(years))
