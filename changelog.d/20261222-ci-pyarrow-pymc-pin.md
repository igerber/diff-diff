### Internal

- One Linux CI job (Python 3.15) installs pyarrow, so the Arrow dtype tests of the input contract run in CI.
- The PyMC-Marketing interop job drops its `arviz-stats<1.4` pin and requires `pymc-marketing>=1.6.1`, which no longer imports the function `arviz-stats` 1.4.0 removed.
