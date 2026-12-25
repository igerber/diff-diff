### Internal
- **Tooling changes run one small test job instead of the test matrix**: pull requests that
  change only the repository's tooling (`.claude/`, `tools/`, `.github/`, `CLAUDE.md` and the
  tests listed in the new `.github/tooling-tests.txt`) run `tooling-tests.yml`, a single Linux
  job, and no longer the 17 or more jobs of `rust-test.yml`. Changes to the library, its tests
  or anything not on the list are tested as before. The macOS-only tests of the session-model
  evaluation have their own workflow, `model-eval-tests.yml`.
- **A brief outage of a linked project's site no longer fails the documentation build**: the
  Sphinx job downloads the link inventories first, with retries, and builds from those copies.
