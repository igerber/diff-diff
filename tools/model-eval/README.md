# Session-model evaluation

Decides whether to switch the day-to-day Claude Code model to a new release. `DESIGN.md` has
the reasons, `DECISION_RULE.md` the rule, `campaigns/` the results.

The tasks, answer keys, memory copy and attempts are not in git, because the repository is
public. They are in `~/diff-diff-eval-archive/`. `manifest.json` holds their hashes.

## Running it for a new release

1. **Set the arms** in `model_eval/campaign.py`: full model ids, never an alias.
2. **Pin Claude Code.** Copy the new version's app into `/Users/Shared/diff-diff-eval/cli/` and set
   `CLI_VERSION` in `model_eval/attempt.py`.
3. **Restore the tasks** from `model-eval-current` in the archive to `corpus/` and `context/`. An older folder has
   outdated answer keys, which the manifest check rejects.
4. **Create a login token** if there is none. In a terminal: `claude setup-token`, copy the
   token, then `(umask 077; pbpaste > ~/.claude-eval-token)`. It uses your subscription.
5. **Check the isolation**: `python3 run_eval.py preflight`. Every line has to say ok.
   It has to pass again after any change to the harness, the arms or Claude Code. The session tries
   forbidden reads on purpose, so a model's safeguards can stop it (seen once, with Opus 5.5). That is
   not a pass. Also run `pytest tests/test_model_eval.py -rs` from the repository root on this Mac: no test may be
   skipped for a missing Codex, because CI skips the test of the grading sandbox. The preflight itself changed in December 2026 (#1143), so the pass saved before that is out of date.
6. **Calibrate**, when Claude Code, the tasks, the current model, the code that runs an attempt
   (`attempt.py`, `guard.py`, `gh_stub.py`) or the grading (its code, prompt or instructions) changed:
   - `calibrate NAME`, `grade NAME`
   - `checks NAME` has Codex rule on the doubtful checks, `accept NAME` installs its changes, and
     `grade NAME` regrades the changed tasks. Once more with `--round 2` if graders still differ.
   - Copy `runs/NAME/grades/` before each `checks`, because regrading overwrites it. When `grade NAME`
     reports `failed: 0`, compare the grades of all checks with that copy, not only of the checks
     the review lists. A changed script or reference can affect a check that the review does not find.
   - Copy `corpus/` and `manifest.json` together before the first `accept` of each round, and keep that copy
     unchanged until `accept` has finished. If a retry ends with `corpus/ differs from the manifest`, restore both
     from it and run `accept` again.
   - List the attempts where graders differ after that in `runs/NAME/reviewed.json`, as a JSON list.
   - Set the numbers in `rule.json` and its status to `final`, run `noise NAME`, and commit
     `rule.json`, `manifest.json` and `calibration.json` before the candidate runs.
7. **Run**: `run NAME`, then `draw NAME`, then `rate NAME` (30 minutes, on a local page). Rate
   before you look at any grade.
8. **Grade and decide**: `grade NAME`, then `verdict NAME`. If it asks for reruns: `run`,
   `grade` and `verdict` again.
9. **Record** the result in `campaigns/`, archive `runs/NAME`, and delete the token.

The first campaign is `campaigns/2026-12-opus-5-6-VERDICT.md`.

Every step can be stopped and started again; it continues with what is missing. `accept` can need the copy
of step 6 for that. Do not edit
or commit in this worktree during a run.

`calibrate` and `run` cost usage. Start with `--limit 4`, look at `status`, and
estimate before you start the rest.

## Tasks

Codex writes the tasks, their keys and the grades, not Claude. Make a staging folder
with `model_eval.export.export("FOLDER/sources")` and add `env/` and Codex's plan (`plan/public.json`,
`plan/sealed.json`, from `prompts/author_plan.md`). Then, in this folder:

- `python3 -m model_eval.author FOLDER [TASK ...]` writes the tasks from the redacted sources.
- `python3 -m model_eval.repair FOLDER [TASK ...]` reviews and repairs them.
