# Research Project Instructions

## Project context
This repository implements gravitational-wave parameter
estimation and studies waveform tail effects.

Scientific correctness takes precedence over code brevity
or computational performance.

## Scientific conventions
- Preserve existing Fourier-transform conventions.
- Preserve PSD normalization and sidedness.
- Preserve likelihood and prior definitions.
- Preserve parameter units and conventions.
- Do not change waveform approximants without approval.
- Do not introduce implicit changes to scientific assumptions.

## Development practices
- Inspect existing implementations before modifying them.
- Prefer minimal, modular changes.
- Avoid unrelated refactoring.
- Never overwrite research results or data.
- Never modify the main branch directly.
- Explain scientifically meaningful changes.

## Validation
- Run relevant existing tests after modifications.
- Add tests for new numerical functionality.
- Compare numerical changes against an independent
  reference implementation when possible.
- Record random seeds for stochastic tests.
- Distinguish software correctness from scientific validity.

## Reporting
For every task, report:
1. Files inspected.
2. Files modified.
3. Mathematical or computational changes.
4. Tests performed and their results.
5. Remaining uncertainties and limitations.
