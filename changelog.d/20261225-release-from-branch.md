### Internal
- **Releases are cut on a branch**: `/bump-version` now does the whole release from a branch
  `release-X.Y.Z`, and pull requests keep merging to main meanwhile. The full tests, the wheel
  builds, the documentation tests and the notebooks run on the exact commit that is tagged. After
  the maintainer's go-ahead the command creates the tag and the GitHub release, compares the files
  on PyPI with the expected ones, and merges the branch back. `docs-tests.yml` and `notebooks.yml`
  can be started by hand for this.
