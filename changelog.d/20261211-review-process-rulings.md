### Internal
- **AI review: a ruling per finding replaces the overall verdict as the merge
  gate.** `CONTRIBUTING.md` gains "AI review: what blocks a merge": every P0/P1
  finding is verified and then either fixed in the PR (caused, worsened, relied
  on, taught or pinned by it) or ruled non-blocking and tracked (input the
  contract does not guarantee, a small discrepancy that needs a constructed
  input, or pre-existing). The reviewer prompt states the same boundary as
  general principles and lists pre-existing defects under their own heading,
  outside the assessment.
- **One home per kind of statement.** `docs/input-contract.md` is cut to the
  input boundary; numerical conventions that hold across estimators move to a
  new section of `docs/methodology/REGISTRY.md`; every known defect on main is
  a `TODO.md` row, with the new priority `High` for a wrong result on ordinary
  data (8 rows, each with its reproduction).
- **Local review.** Findings under a "Pre-existing defects" heading are marked
  in the review state and carried forward open across rounds. The script
  exempts nothing: which findings are pre-existing is judged from the review
  text at the ruling step.
