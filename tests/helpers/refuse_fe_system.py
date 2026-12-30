"""Makes the solver behind the alternating projections give up, so that their warning shows."""

import diff_diff.utils


def refuse_fe_system(monkeypatch):
    system = diff_diff.utils._FixedEffectSystem
    monkeypatch.setattr(system, "remove", lambda self, column: None)
    monkeypatch.setattr(system, "effects", lambda self, column: None)
