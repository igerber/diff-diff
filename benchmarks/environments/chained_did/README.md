# External chained DiD reference environment

Build with `DOCKER_BUILDKIT=0 docker build -t diff-diff-cdid-reference:1.4.0.0 .`
from this directory. The explicit legacy-builder setting works on the inspected
host, whose Docker installation has no buildx component.

The base image is digest-pinned. R 4.5.2, cdid 1.4.0.0 at commit
5f554b848038c9613208164032794ae19e7e5d04, did 2.5.1 and DRDID 1.4.0 are
asserted during build and independently checked by the benchmark script.
`packages.json` records the installed package inventory and the R session
(platform, BLAS/LAPACK and locale) of the image used for the comparison. The
`session` block is descriptive provenance, captured with
`docker run --rm <image> Rscript -e 'jsonlite::write_json(capture.output(print(sessionInfo())), stdout())'`;
the comparator checks the R version, platform and package inventory.
The 1.4.0.0 comparison image was built by upgrading the 1.1.0.0 image in place.
A clean build from this Dockerfile has not been run, so its transitive versions
are unverified until the comparator accepts the rebuilt image.
Transitive CRAN dependencies are resolved at build time; the recipe does not
promise a hermetic rebuild of every transitive package. The executed image ID
and this manifest's hash are recorded in the comparison output. Before fitting,
the comparator verifies the selected image's R/platform and every installed
package/version/build against the manifest; it refuses a changed inventory.
An intentional environment refresh therefore requires a separately reviewed
manifest update, rather than silently relabelling a rebuilt image.

Run `benchmarks/python/compare_chained_did.py` from the repository root with a
required `--output` path and `--workspace`. The committed record
`benchmarks/data/chained_did/reference-validation-1.4.0.0.json` is refused as
an output, so a reproduction run never overwrites it; compare a new report with
it instead. The committed record is frozen: its `source_hashes` describe the
run that produced it, so they name a fixture script that has since been folded
into the comparator and a comparator hash from before that change. The fixture
CSVs are unchanged and `tests/test_chained_did_reference.py` re-checks native
results against the frozen R outputs whenever the test suite runs from a full
checkout (jobs that copy only `tests/` skip it).

The comparator mounts the source read-only, writes inputs/outputs into its
declared workspace under the caller's UID, and never publishes an image or
installs R packages into the host. Its nonzero exit retains failing
comparisons rather than turning a mismatch into reference agreement.
The report also retains the asserted public callback weight probe from
`benchmarks/R/inspect_chained_did_weights.R`; that probe stops before estimation.
