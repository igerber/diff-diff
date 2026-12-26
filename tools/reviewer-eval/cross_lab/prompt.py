"""The local review prompt, as ``openai_review.py`` builds it for the control.

The criteria come from this checkout, because a switch would start from them. The registry
sections come from the case, because production reads them from the checkout under review.
"""

import functools
import importlib.util
import os

from cross_lab import contain, identity

SCRIPT = os.path.join(identity.REPO, ".claude", "scripts", "openai_review.py")
CRITERIA = os.path.join(identity.REPO, ".github", "codex", "prompts", "pr_review.md")
REGISTRY = os.path.join("docs", "methodology", "REGISTRY.md")
BRANCH = "change"


@functools.cache
def production():
    spec = importlib.util.spec_from_file_location("openai_review_for_cross_lab", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def criteria():
    """``pr_review.md``; refused when a wording that the local prompt replaces is not in it."""
    with open(CRITERIA, encoding="utf-8") as fh:
        text = fh.read()
    gone = [old for old, _ in production()._SUBSTITUTIONS if old not in text]
    if gone:
        raise contain.Refused(f"the criteria no longer contain {gone[0][:60]!r}")
    return text


def build(clone):
    """The same text for every arm: a first review, without a list of backlog issues."""
    script = production()
    try:
        registry = script.read_registry(os.path.join(clone.path, REGISTRY), clone.path)
    except SystemExit:  # it is written for a command line; here only this case is refused
        raise contain.Refused(f"{REGISTRY} of this case is missing or a link") from None
    return script.compile_prompt(
        criteria_text=criteria(),
        registry_content=script.select_registry(registry, clone.names),
        diff_text=clone.diff,
        changed_files_text=clone.names,
        branch_info=BRANCH,
        previous_review=None,
        shell_access=True,
    )
