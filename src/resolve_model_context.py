"""Export the freshly generated NFL model's validated season/week to GitHub Actions."""
import argparse
import json
from pathlib import Path


def resolve_context(report_path: Path, expected_season: str = "", expected_week: str = "") -> tuple[int, int]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Model report must be a JSON object")
    season, week = report.get("current_season"), report.get("target_week")
    if type(season) is not int or not 1920 <= season <= 9999:
        raise ValueError("Model report has invalid current_season")
    if type(week) is not int or not 1 <= week <= 22:
        raise ValueError("Model report has invalid target_week")
    for name, requested, actual in (("season", expected_season, season), ("week", expected_week, week)):
        if requested and int(requested) != actual:
            raise ValueError(f"Model report {name} disagrees with requested override: {requested} != {actual}")
    return season, week


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--expected-season", default="")
    parser.add_argument("--expected-week", default="")
    args = parser.parse_args()
    try:
        season, week = resolve_context(args.report, args.expected_season, args.expected_week)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"NFL_MODEL_SEASON={season}\nNFL_MODEL_WEEK={week}")


if __name__ == "__main__":
    main()
