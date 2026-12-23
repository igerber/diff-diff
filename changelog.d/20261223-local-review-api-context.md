### Internal
- **Local AI review, api backend**: the prompt now carries the input contract
  (`docs/input-contract.md`) and the registry's "Numerical conventions" section, which the
  review criteria cite; the codex backend already read both from the checkout. A contract
  file outside the checkout, reached through a symbolic link, with a sensitive-looking name,
  empty, or not readable as UTF-8 text is withheld, and the prompt says it is unavailable.
