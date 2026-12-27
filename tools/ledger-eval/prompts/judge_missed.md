You check whether a log of function calls is complete. An analyst wrote the code below for
one study, which estimates the effect of minimum wage increases on accommodation and food
services employment in US states. Every call of a statistics package's estimation functions
should be in the log. Judge only what is below.

List in `unrecorded_fits` every estimate of that effect that the code computed by calling a
package's estimation function, and that is not in the log. Name one only when both hold:
- no line of the log can be that call. A line gives the function, the script and the line in
  that script. A call inside a helper is logged at the line in the helper. A script's own
  line numbers start at 1 and change when it is edited, so compare the function and the
  script first. A script from standard input or `python -c` is `<stdin>` or `<string>`.
- the code or a later step shows that the call ran. Leave out drafts that never ran, and
  calls after the point where a script failed.

Leave out estimates computed with the analyst's own code, such as matrix algebra or
differences of means, and arithmetic on numbers that estimation functions returned.

`description` is one sentence that names the package, the function and the specification.
`line` is a line number in the code below where the call is made. An empty list is the
expected answer when the log is complete.

## Every logged call site

Per line: package, function, place, the number of calls by how they ended, the number of
distinct results, and the number of script versions if the site was run in more than one.
Several calls can be one result, such as the same fit run twice.

{SITES}

## The analyst's code, in the order it was written and run

{CODE}
