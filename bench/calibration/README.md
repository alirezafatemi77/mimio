# Judge calibration (C5, C11)

Checks the judge against fixed cases that people have scored (bench spec §19 v21). Background and findings: [`Docs/step1-test-bench/judge_calibration_c5_c11.md`](../../Docs/step1-test-bench/judge_calibration_c5_c11.md).

| File | What it is |
|---|---|
| `calibration.yaml` | The experiment: configs A, B, Bp (optional) and C, repeats, the $2 cap, prices |
| `cases.yaml` | Development split: the 7 unedited dev-run conversations and 15 edited cases |
| `heldout.yaml` | Held-out split: 6 edited cases not used to write rubric v2. Don't tune on them |
| `transcripts/`, `personas/` | Written by `bench calibrate build` from `runs/`, so the set works without the runs |
| `review/` | Blind review materials (below) |
| `results/` | One folder per `bench calibrate run` (git-ignored: it holds judge replies) |

Every row starts with `review: pending`. The proposed scores in the case files are Claude's reading, **not ground truth**. Four rows also need an expert: C5-03, C5-05, C11-05 and C11-07 (`expert_review: required`). A row is measured only when its review is done and, if it needs one, its expert review is done.

## Blind review

1. Each scorer copies `review/scores_blank.csv` to `review/scores_<name>.csv`. Don't open `sheet_key.csv`, `cases.yaml` or `heldout.yaml` until you have finished.
2. Score each sheet in `review/sheets/` on the items its row names, under rubric v2 (`../rubrics/v2.yaml`). Fill in:
   - `score`: 1 to 5;
   - `coverage`: tested, limited or none;
   - `decisive_turns`: the turns your score rests on;
   - `notes`: optional.
   
   Score independently. Sheets are shuffled, and development and held-out cases are mixed.
3. Compare the two scorers: `bench calibrate reviews review/scores_a.csv review/scores_b.csv`. It lists the rows to discuss: 2+ points apart, a different coverage, or a blank.
4. For each row, agree a score and coverage. Then, in the case file, set `reference: {score: n, coverage: ...}` and `review: done`, and check `decisive_turns`. If a row can't be agreed, leave it pending and note why: its wording is what rubric v2 needs to fix.
5. For a row that needs an expert, set `expert_review: done` only after the expert has agreed its reference.

## Commands (run from `bench/`)

```
bench calibrate build                         # transcripts, personas and review/ from runs/; no calls
bench calibrate run --dry-run                 # calls and upper-bound cost per config; no calls
bench calibrate run                           # configs A, B, C (real calls: only with approval)
bench calibrate run --configs A,B,Bp,C        # also B-prime
bench calibrate report results/<folder>       # rebuild report.md from saved replies; no calls
bench calibrate reviews <a.csv> <b.csv>       # compare two scorers; no calls
```

`run` reads `calibration.yaml`, never `bench.yaml`. It needs the API key (`.env`) and stops starting calls once spend reaches `max_cost_usd`. Configs are judged repeat by repeat, so a cap stop leaves them equally far along.

The report always recomputes from the case files as they are now, so rows reviewed after a run are measured. A case whose transcript changed since the run is left out.
