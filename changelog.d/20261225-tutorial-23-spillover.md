### Documentation
- **Tutorial 23 (Spillover DiD) rebuilt around 20 treated areas.** It now ships executed, on a
  panel where neighboring towns share shocks. A small simulation shows when Conley standard errors
  help (many separate treated areas), that clustering by area is an alternative, and that no option
  can be relied on with one treated area. The previous version recommended Conley standard errors on
  a one-area panel, where they were too small.
- **Removed the citation "Hlávka & Hušková (2020)"** from the references, the Methodology Registry,
  the AI guide and the `StuteJointResult` docstring: no paper with that title could be found, and its
  DOI belongs to a different paper. The refit in each bootstrap draw now cites de Chaisemartin et al.
  (2026; arXiv v6, Appendix D), and the joint test cites Appendix B of arXiv v8, which sums the
  per-period statistics and shares the draws across periods as the library does. The code is
  unchanged. The AI guide now shows all four required
  `stute_joint_pretest` arguments.
- The references page and the survey roadmap no longer say that the joint Stute tests have no size
  study; the Methodology Registry reports one.
- The real-data survey benchmark instructions no longer point to download scripts that do not exist.
  The NHANES and RECS extracts ship with the repository.
