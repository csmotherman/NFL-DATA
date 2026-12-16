# Verified cross-source audit — 2026-12-13

Evidence: GitHub Actions run 49071967207, job 150947382712 (success). Initial inventory: run 49071687843. These are observed results from downloaded data, not assumed documentation coverage.

## Regular-season PBP
2014–2026: 588,360 records; 3,345 games; 372 columns per season; all 372 matched official definitions; zero duplicate game_id/play_id keys per season. The 2026 sample contains 33,773 records and 194 completed games. Administrative records and special teams are included in raw counts.

## Cross-source reconciliation

| Season | Completed games | Final score discrepancies | FTN all-record match | Participation all-record match |
|---|---:|---:|---:|---:|
| 2022 | 271 | 0 | 84.276% | 100% |
| 2023 | 272 | 0 | 97.101% | 92.949% |
| 2024 | 272 | 0 | 97.051% | 92.791% |
| 2025 | 272 | 0 | 97.012% | 92.674% |
| 2026 | 194 | 0 | 97.078% | unavailable |

All 1,281 completed games matched PBP and schedules. Zero duplicate play keys in supplemental joins. Supplemental right-only keys are not silently imported into PBP; some are outside the regular-season sample. Reconcile those categories before attributing every mismatch to bad data. Score reconciliation checks source agreement, not independent verification of every play event.

## 2026 applicable-play coverage

| Source / field | Eligible | Observed | Coverage |
|---|---:|---:|---:|
| PBP EPA / scrimmage | 23,767 | 23,767 | 100% |
| PBP QB EPA / dropback | 14,265 | 14,265 | 100% |
| PBP air yards / identified target | 12,127 | 12,062 | 99.46% |
| PBP CPOE / pass attempt | 12,636 | 12,060 | 95.44% |
| PBP run gap / designed rush | 9,502 | 6,594 | 69.40% |
| PBP play clock / scrimmage | 23,767 | 23,767 | 100% |
| FTN motion / scrimmage | 23,767 | 23,767 | 100% |
| FTN play action / dropback | 14,265 | 14,265 | 100% |
| FTN blitzers / dropback | 14,265 | 14,265 | 100% |
| FTN pass rushers / dropback | 14,265 | 14,265 | 100% |
| FTN read thrown / pass attempt | 12,636 | 12,636 | 100% |

2025 participation: pressure 19,830/19,830 dropbacks; time to throw 17,394/17,454 attempts; coverage type 19,813/19,830 dropbacks. These fields have no 2026 participation release. Do not substitute zero or use actual future participation as pregame information.

## Implications
- Core EPA and FTN fields are suitable for constructing candidate descriptive features subject to semantic validation.
- Run-gap missingness warrants an explicit structural-null study by run direction before classifying inside/outside runs.
- 100% non-null coverage does not imply meaningful variance or accurate charting; verify distributions, units, false/zero rates and era changes (e.g. 2022 FTN primary read coding).
- A game score match is not proof that every play is accurate.
- No model performance claim follows from these coverage results.
