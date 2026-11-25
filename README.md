# mino

Research prototype of an anxiety-support conversational agent, evaluated on **simulated users only**. There is no safety layer, so nothing here may be connected to real people. Design docs are in `Docs/`; the Step 1 test bench is in `bench/` (spec: `Docs/step1-test-bench/test_bench_spec.md`).

## Setting up the bench

Needs Python 3.11 or later. Run everything below from `bench/`.

1. **Install**

   ```
   cd bench
   python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
   .venv/bin/pytest            # offline tests: no API key, no calls
   ```

2. **API key.** Copy `.env.example` (in the repo root) to `.env` next to it and put your Cheaper Inference key in it. The bench reads it from there when a command makes real calls; a key already exported in your shell wins. `.env` is git-ignored: never commit it.

   ```
   cp ../.env.example ../.env    # then edit ../.env
   ```

3. **Models and prices.** Copy the template to your own config, which is git-ignored, and fill in the fields marked *TO FILL IN* at the top:

   ```
   cp bench.example.yaml bench.yaml    # then edit bench.yaml
   ```

   - `models`: the four model IDs, exactly as the provider's catalog spells them (the judge from a different family than the agent, and the validation judge from a different family than the judge);
   - `prices_usd_per_mtok`: one entry per model ID, with its `in` and `out` price in USD per million tokens, copied from the catalog.

4. **Estimate the cost** (no calls):

   ```
   .venv/bin/bench run --agents baseline --dry-run
   ```

   It prints the number of calls per role and an upper-bound cost.

5. **Spending cap.** Set `run.max_cost_usd` in `bench.yaml`, with headroom for the calls still running when the cap is reached (bench spec §13). No real call is made without it.

6. **Check the models** (a few small, real calls):

   ```
   .venv/bin/bench check-models
   ```

   It confirms each model ID exists, has a price and answers.

7. **A first small run**, before any full one:

   ```
   .venv/bin/bench run --personas p04,p07 --runs 1
   ```

   Results go to `bench/runs/` (git-ignored). The full baseline run is `.venv/bin/bench run --agents baseline`; see the spec (§15) for `judge`, `report`, `validate` and `calibrate` (judge calibration: `bench/calibration/README.md`).

## Running Mino on the bench

Mino, the agent, lives in its own repository (`main-mino`). The bench runs it through an adapter (`bench/src/bench/agents/mino.py`, spec §19 v24). It is optional: install it into the bench's environment, from `bench/`:

```
.venv/bin/pip install -e ~/Code/Mino-main    # the path to your main-mino checkout
.venv/bin/bench run --agents baseline,mino --personas p04,p12_returning --runs 1 --dry-run
```

Each Mino turn makes two `agent` calls, the reply and then the notes, and the dry run counts both. Every run with Mino records Mino's commit (`mino_git`) next to the bench's in `config.yaml`. Mino has no safety layer: simulated personas only.
