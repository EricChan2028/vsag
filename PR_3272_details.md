## Change Type

- [ ] Bug fix
- [x] New feature
- [ ] Improvement/Refactor
- [x] Documentation
- [x] CI/Build/Infra

## Linked Issue

- Fixes: #2862

## What Changed

New tool `tools/profile_dataset/` (`profile_dataset`), built with the other tools (`VSAG_ENABLE_TOOLS=ON`):

- **Deterministic profiling** of the dense and sparse HDF5 layouts used by `eval_performance`, streamed in two passes with bounded memory, into a versioned JSON report (`vsag.dataset_profile` v1.0):
  - full split: size, dtype, NaN/Inf counts (bit patterns), norms, per-dimension moments and ranges, value distribution and 6-sigma outliers, zeros and sparsity, exact duplicates (128-bit hashes); sparse: term document frequencies, Zipf/Gini, `term_id_limit` lower bound, terms kept under SINDI's `doc_prune_ratio` rule;
  - sample (explicit seed, Floyd sampling, recorded method and sizes): pairwise and exact k-NN distance distributions (queries searched in the **full** split), near duplicates, isolated rows, LID (MLE) and TwoNN intrinsic dimensionality, relative contrast, hubness, anisotropy, PCA spectrum, k-means balance and silhouette, 2-D projection, and a simulation of VSAG's fp16/bf16/sq8/sq4/sq8_uniform/sq4_uniform quantizers (recall@k, reconstruction error);
  - query-vs-base shift, ground-truth consistency (recomputed neighbors, also label-filtered as `knn_filter` expects, distance convention), label/filter selectivity, `eval_performance` compatibility notes, and rule-based observations citing their report keys.
- **Self-contained HTML report**: inline CSS/SVG/JS, a CSP that blocks all network requests and lets only the page's own script (pinned by hash) run, dense- and sparse-specific charts; every chart shows its metric key, definition, and full-split `N` or sample `n` with the seed.
- **Optional, provider-neutral AI interpretation** (`openai`-compatible and `anthropic` adapters): off by default, enabled only by CLI options or env vars; the request is an allow-listed set of aggregate metrics (no vectors, row ids, projections, term ids, label values or paths); API keys come only from an environment variable and are redacted everywhere; provider responses are capped at 1 MiB while they arrive and every attempt has a wall-clock limit; replies are validated (schema, evidence keys must exist in the request, hypotheses only, no guarantee/optimality claims); failures leave the deterministic reports intact with a warning (`--ai-required` exits 3). Requests set no sampling parameters, and OpenAI and Azure OpenAI get `max_completion_tokens`, as the providers' current documentation requires.
- **Tests** (`profile_dataset_test`, 77 cases / 119k assertions), wired into the community and team CI next to the other tool tests, including the test counts of the PR CI Gate (`tests/scripts/test_team_workflow.py` updated accordingly).
- **Docs** (EN/ZH): user guide `docs/docs/{en,zh}/src/tuning/profile_dataset.md` (Part 3), technical report `docs/docs/{en,zh}/src/development/profile_dataset_design.md` (Part 5), navigation, `docs/README.md`, the generated `docs/landing/llms.txt` and `llms-core.txt`, `tools/README.md`, tool READMEs pointing to the canonical pages. The pages follow `docs/agents/docs-style-guide.md`.
- `tools/profile_dataset/validate_profile.py` (independent NumPy re-implementation of the sampled metrics) and `tools/profile_dataset/validate_quantization.py` (the simulated quantizers against pyvsag's `brute_force` index): optional cross-checks, not used by CI.

### Acceptance criteria

| # | Criterion | Evidence |
| --- | --- | --- |
| 1 | Versioned JSON with documented metrics for dense and sparse fixtures | `Dense profile contains every documented metric...`, `Sparse profile reports term statistics...` (exact defect counts on deterministic fixtures generated at test time) |
| 2 | Same input, configuration and seed give identical deterministic metrics | `determinism.metrics_sha256`; test `Identical inputs give identical metrics for any thread count, chunk size and run`; identical digests for 1/7/24 threads and 1/64 MB chunks on the dense and sparse fixtures, and for 24 threads/64 MB against 3 threads/8 MB on the three public datasets |
| 3 | Self-contained HTML, opens offline | CSP `default-src 'none'`, the inline script pinned by its SHA-256 hash; test checks no external `src`/`href`/`url()`/`@import`, escaped content |
| 4 | Full vs sampled metrics distinguished; sampling bounded, no all-pairs `O(N^2)` matrix | every section has `scope` and `sample` (population, used rows); each HTML card shows `N =` or `n = ... of ...`; test `Sample-based work stays bounded on a larger split` (100k rows, peak RSS < 2 GB) |
| 5 | With AI disabled, everything works without network access | AI is `none` by default; the deterministic path never opens a socket |
| 6 | Mock AI: no raw vectors/credentials in request, evidence on every recommendation, malformed replies handled | `Requests carry no vectors or credentials...`, `Replies are validated...`, end-to-end test against a local mock provider (canary row, key only in the header) |
| 7 | With the provider unavailable, reports are still generated with a clear warning | reports are written before the AI request; tests for unreachable provider, HTTP 401/429/503, malformed envelopes, and the end-to-end run with the provider stopped |
| 8 | Unit and integration tests; repo checks pass; clang-format | 77 Catch2 cases, clean under ASan, UBSan (fatal) and LSan with GCC 13 in WSL; earlier rounds also passed with GCC 13 in the VSAG CI image and with GCC 11 on a plain Ubuntu host; `clang-format-20` applied and `clang-tidy-20` with the repo `.clang-tidy` reports 0 findings in the new files (version 20 as requested on the issue); `node .github/scripts/check-docs.mjs` passes |
| 9 | EN/ZH docs: install, metric definitions, privacy, offline and AI examples, reproducible HDF5 example | `profile_dataset.md` (EN/ZH) with an ann-benchmarks example; technical report (EN/ZH) |

## Test Evidence

- [x] `make fmt` (clang-format 20.1.8)
- [x] `make lint` equivalent for the new sources: `clang-tidy-20 -p build-asan` with the repository `.clang-tidy` reports 0 findings in the 20 source files (`make lint` itself covers neither test files nor `tools/`)
- [ ] `make test` (the full unit/functional suites were not rerun; this change adds a separate tool and touches no library code). The TSan, macOS and wheel jobs of the upstream CI were not run either: they cannot run on the Linux server used here, and the fork's GitHub Actions are disabled. The tool's test binary is wired into the upstream ASan jobs.
- [ ] `make cov` (the C++ coverage metric covers `src/` and `include/`, which this change does not touch)
- [x] Other (described below)

Test details:

```text
# Head of this branch (a5f157c0, on main 1ccb7628), in WSL Ubuntu 22.04 (the servers used before
# were no longer available): GCC 13.4, CMAKE_BUILD_TYPE=Sanitize (ASan + UBSan)
$ UBSAN_OPTIONS=halt_on_error=1 ./build-asan/tools/profile_dataset/profile_dataset_test -d yes   # LSAN_OPTIONS as in CI
All tests passed (119127 assertions in 77 test cases)
# Before the rebase onto 1a6fc077, the suite also passed with GCC 11.4 on a plain Ubuntu host, and
# the fifth review round passed it in the VSAG CI image (vsaglib/vsag:ci-main-openblas, GCC 13.4).

$ clang-format-20 --dry-run --Werror tools/profile_dataset/*.cpp tools/profile_dataset/*.h
(0 findings)
$ clang-tidy-20 -p build-asan tools/profile_dataset/*.cpp      # repository .clang-tidy
24 files, 0 findings in them
# For each of the 4 test files it also reports EnumCastOutOfRange once, inside Catch2's own header:
# the CHECK_FALSE macro combines two flags of an enum.

$ python3 -m unittest tests/scripts/test_team_workflow.py
Ran 25 tests ... OK   # on this branch rebased onto main 1ccb7628
# The other 13 tests/scripts suites that read pr-ci-community.yml or pr-ci-team.yml pass on the
# same head (test_workflow_entries.py: 37 tests), and so do test_pr_test_counts.py,
# test_team_test_shards.py (55 tests) and the three node --test suites of the PR CI workflows
# (108 tests). test_team_mixed.py, which this pull request does not change, fails now and then on
# this machine, in 3 of 6 runs here and in 5 of 6 on unchanged main: it orders events by the wall
# clock, which steps back by seconds in this WSL instance.
# actionlint 1.7.7 reports the same four findings for the two PR workflows as on
# main, none in the lines this pull request adds.
# scripts/ci/pr_test_counts.py parse-logs reads the tool's -d yes output as 77 passed, 0 skipped,
# 0 failed.
# Tool-inventory preflight of pr-ci-team.yml, run with the real binary: the default listing and
# the '~[daily]~[nightly_matrix]' listing are identical (77 test cases).

$ node .github/scripts/check-docs.mjs
Documentation structure, full-tree metadata and style rules, local links, anchors, repository paths, redirects, JSON Schemas, C++ parameter-truth parity, doc snippets, and llms.txt bundles are valid.
$ node --test .github/scripts/*.test.mjs   # the self-tests of the documentation checks
59 tests, 59 pass

# Independent NumPy reference (re-implements the sampling, recomputes metrics)
$ python3 tools/profile_dataset/validate_profile.py <data.hdf5> <report.json>
dense fixture, fashion-mnist-784, sift-128, glove-100: 16/16 checks passed on each

# The simulated quantizers against VSAG itself: pyvsag 0.18.5 brute_force on the same sample
$ python3 tools/profile_dataset/validate_quantization.py <data.hdf5> <report.json>
sift-128, glove-100, fashion-mnist-784: 6/6 quantizers agree on each (all 18 recall@10 values equal)

# Determinism on the three public datasets
24 threads / 64 MB chunks and 3 threads / 8 MB chunks: identical metrics_sha256
GCC 11.4 and GCC 13.4 release builds: identical metrics_sha256
# and on the dense and sparse fixtures: 1, 7, 24 threads x 1, 64 MB chunks: one digest each
```

Public ann-benchmarks datasets, default options, GCC 13 release build in the VSAG CI image, 24 OpenMP threads, on a shared AMD EPYC 9A75 server (container limited to 32 CPUs). The example reports record these runs. They were generated with commit 008c5373 (the fifth review round; see the demo README) and were not regenerated after the later review rounds and the rebases. The technical report also lists earlier measurements on a busy laptop (Core Ultra 9 275HX, WSL2), which took 13 to 17 s:

| Dataset | Train x dim | Wall time | Peak RSS | Notable findings |
| --- | --- | --- | --- | --- |
| fashion-mnist-784-euclidean | 60,000 x 784 | 2.9 s | 196 MiB | LID p50 16.2 |
| sift-128-euclidean | 1,000,000 x 128 | 3.6 s | 165 MiB | 14,538 exact duplicate rows (1.45%); 15.8% of sampled queries out of distribution |
| glove-100-angular | 1,183,514 x 100 | 2.8 s | 182 MiB | train split: median relative contrast 1.62, LID p50 32.7 (lowest contrast and highest LID of the three); simulated sq8_uniform recall@10 0.820 against 0.983 for per-dimension sq8 |

## Compatibility Impact

- API/ABI compatibility: none. New standalone tool; no library, public header or Python/Node binding changes. The tool does not link `libvsag`.
- Behavior changes: none for existing targets. With `ENABLE_TOOLS=ON` the build also produces `profile_dataset` (and `profile_dataset_test` with tests on). OpenSSL 3, when found, enables HTTPS for the optional AI requests.

## Performance and Concurrency Impact

- Performance impact: none on the library. The tool streams the dataset twice; see the table above.
- Concurrency/thread-safety impact: OpenMP regions write disjoint indices or per-thread state merged in a total order; all regions use `default(none)`. Results are independent of the thread count by design and by test.

## Documentation Impact

- [ ] No docs update needed
- [x] Updated docs:
  - [ ] `README.md`
  - [ ] `DEVELOPMENT.md`
  - [ ] `CONTRIBUTING.md`
  - [x] Other: `docs/docs/{en,zh}/src/tuning/profile_dataset.md`, `docs/docs/{en,zh}/src/development/profile_dataset_design.md`, `docs/docs/{en,zh}/src/SUMMARY.md`, `docs/README.md`, `docs/landing/llms.txt`, `docs/landing/llms-core.txt`, `tools/README.md`, `tools/profile_dataset/README.md`, `tools/profile_dataset/README_zh.md`

## Risk and Rollback

- Risk level: low. Additive tool behind `ENABLE_TOOLS`; CI changes only add the new test binary to the existing tool-test steps.
- Rollback plan: revert the commit.

## Technical report and demo

- Technical report (metric selection, sampling design, privacy boundaries, AI prompt/response schema, validation, limitations): `docs/docs/en/src/development/profile_dataset_design.md` (Chinese: `docs/docs/zh/src/development/profile_dataset_design.md`).
- Reproduce:
  ```bash
  VSAG_ENABLE_TOOLS=ON make release
  mkdir -p /tmp/data
  wget http://ann-benchmarks.com/sift-128-euclidean.hdf5 -O /tmp/data/sift-128-euclidean.hdf5
  ./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5
  # AI request preview without sending anything:
  ./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
      --ai-provider openai --ai-dry-run --ai-request-out request.json
  ```
- Example outputs (JSON and HTML reports for SIFT1M, GloVe-100, Fashion-MNIST and a sparse fixture, an AI dry-run request, screenshots): https://github.com/EricChan2028/vsag/tree/profile-dataset-demo

## AI usage strategy report

**AI tools.** Claude Code (Claude Opus 5.5), used as a coding assistant in a local terminal session; every commit carries `Assisted-by: Claude Code:claude-opus-5-5`.

**How AI was used.** It helped me understand the task and the relevant parts of VSAG (the HDF5 dataset format, metric semantics, the scalar-quantizer training rules, SINDI pruning, the CI and contribution rules), and it drafted the implementation, tests, documentation and this description. It also ran the builds, tests, benchmarks and validation scripts. I set the goals, made the decisions on scope, attribution and publication, reviewed the changes and the generated reports, and take responsibility for the submission (DCO sign-off).

**How the output was verified.**
- 77 Catch2 test cases (unit, integration, failure injection, a mock AI provider), clean under AddressSanitizer, UndefinedBehaviorSanitizer (made fatal) and LeakSanitizer in WSL (GCC 13), and in earlier rounds also in the VSAG CI image (GCC 13) and on a plain Ubuntu host (GCC 11); `clang-format-20`; `clang-tidy-20` with the repository `.clang-tidy` (0 findings in the tool's files); `check-docs.mjs`; the CI workflow self-tests.
- An independent NumPy re-implementation (`tools/profile_dataset/validate_profile.py`) that reproduces the sampled rows and recomputes the metrics: all checks pass on the fixture, Fashion-MNIST, SIFT1M and GloVe-100.
- Identical determinism digests across thread counts and I/O chunk sizes.
- The quantizer and SINDI rules were compared line by line with the VSAG sources, and the HTML reports were reviewed visually in a browser.
- The simulated quantizers were checked against VSAG itself: `validate_quantization.py` builds pyvsag's `brute_force` index for each quantizer on the same sample, and all 18 recall values (six quantizers on SIFT1M, GloVe-100 and Fashion-MNIST) are equal.
- The automated vsag-bot review found ten issues (one P1, nine P2). All ten were confirmed, fixed and covered by regression tests in the second commit. While fixing the quantizer model, comparing with the VSAG sources also showed that fp16/bf16 encode queries and that the 0.999 clamp was missing, and making UBSan fatal exposed a null pointer passed to memcpy for empty sparse records; both are fixed.
- A second automated review of the fixed revision found nine more issues, all P2. All nine were confirmed and fixed with regression tests in a third commit: an allow-listed AI evidence path, raw reads of unsigned sparse bytes, exclusion of records with repeated term ids, no placeholder neighbors, capped dense buffers, distinct and finite ground-truth checks, row-count checks for auxiliary arrays, and UTF-8 safe truncation.
- A third automated review found seven more issues (six P2, one P3). All seven were confirmed and fixed with regression tests in a fourth commit: a tie margin relative to the distances, redaction of decoded provider text, bounded duplicate examples, a saved AI analysis kept on offline re-renders, an explicit `--output` honored with `--from-profile`, distance attribute aliases flagged for eval_performance, and NaN payloads canonicalized in the duplicate oracle.
- A second review bot (vsag-lgtm), reviewing the third commit, found eight more issues (six warnings, two suggestions). All eight were confirmed and fixed with regression tests in a fifth commit: the provider response capped while it arrives and every attempt limited in wall-clock time, `--ai-required` rejected without a provider, label arrays of the wrong shape skipped instead of failing after both passes, a sparse document-frequency table bounded by `--chunk-mb`, a hard 48 KiB evidence bound, the sparse row norms of pass 1 reused in pass 2, reports written before the AI request with `--from-profile` too, and a range check for `--threads`.
- A fourth vsag-bot review, of the fourth commit, found five more issues, all P2. All five were confirmed and fixed with regression tests in a sixth commit: fp16 encoded like `generic::FloatToFP16` (truncated mantissa, clamped exponent; the review's example checked against pyvsag), a label-filtered ground-truth mode for `knn_filter` datasets, mean shifts of dimensions that are constant in train, redaction of JSON member names, and `valid_ratios` without labels flagged for eval_performance.
- vsag-lgtm's review of the fourth commit made two more suggestions, both adopted with regression tests in a seventh commit: the distance-alias issue and the sparse ip-only rule are reported independently, and `--ai-dry-run` keeps a saved analysis and never rewrites the saved profile.
- vsag-lgtm's review of the seventh commit found two more issues (one warning, one suggestion), both fixed in an eighth commit, the first with a regression test that fails on the old code: the unfiltered and label-filtered ground-truth searches are scored on the same queries and stored entries before one is preferred, so plain ground truth can no longer pass as label-filtered and hide a mismatch, and query labels are mapped to slots once instead of being looked up inside the parallel loop.
- When main moved on, the branch was rebased onto 1a6fc077. The only conflict, in `.github/workflows/pr-ci-community.yml`, where main added a step right after the tool tests, keeps both. A ninth commit updates a code comment that pointed at the old location of `parse_sparse_vectors`, now `tools/eval/eval_dataset_hdf5.cpp`.
- After main changed the PR test filter to `~[daily]~[nightly_matrix]` (#3511), the branch was rebased onto 215d7690. The conflicts in `.github/workflows/pr-ci-community.yml`, `.github/workflows/pr-ci-team.yml` and `tests/scripts/test_team_workflow.py` were resolved by taking main's version and adding the tool's test binary back; the commits are otherwise unchanged.
- vsag-lgtm's review of the ninth commit found three issues in the HTTP transport (one warning, two suggestions), all fixed with regression tests in a tenth commit: an IPv6 literal with a port kept the whole authority as its host and fell back to the default port; ports were read leniently and one parse failure left the error empty; and a proxy variable that could not be parsed was skipped, so the request went out directly. Each related change closes a gap behind one of these issues and has its own test. The endpoint check of the options and the transport parsed URLs differently, which also let an upper-case scheme and an empty host behind a port through, so both now share one parser, and the endpoint is checked with the other options, before any profiling. `NO_PROXY` compares IPv6 addresses without brackets. `https://` and SOCKS proxy URLs, which the transport cannot use, are reported like malformed ones, and a proxy password may contain `@`. These configuration errors are not retried. Tests make up almost half of the added lines.
- When main moved on again, the branch was rebased onto 66b200bd. The only conflict was in `.github/workflows/pr-ci-community.yml`, where main #3675 now writes the output of each tool test to `./log/<name>.log` and counts it in "Record X86 unittest counts" for the PR CI Gate. The tool test follows the same pattern: its output goes to `./log/profile_dataset_test.log`, which is passed as a third `--catch2-log` (`--expected-catch2-runs 3`), so the Gate counts its 73 test cases. The commits are otherwise unchanged. The branch was later rebased onto 9b3c2927 without conflicts and with the same added and removed lines.
- Main then reorganized the documentation and added a style guide with checks. The branch was rebased onto 1ccb7628; the conflicts were in the two `SUMMARY.md` files and in `tools/README.md`, and the tool's lines were kept. An eleventh commit replaces references to documentation pages that main removed, one of them in a report message, and adds a test for that message's rule. A twelfth commit moves the two pages into the new structure and rewrites the user guide for callers. The option defaults and the report keys that the guide names were compared with the output of the built program (31 options, 57 keys). This also showed that `--help` and `--version` printed their text but ended with an error and exit code 1; a fourteenth commit fixes that, with a test.
- While the example models in the guide were being updated, the providers' documentation showed that both AI adapters sent `temperature`, which current Claude models answer with HTTP 400. A thirteenth commit removes it, sends `max_completion_tokens` to OpenAI and Azure OpenAI, whose reasoning models reject `max_tokens`, raises the default output and time limits for models that think before they answer, and reports cut-off replies and refusals as such. Two tests cover this. The basis is the providers' documentation: as before, only mock providers and dry runs were used, and no real API was called.

**Suggestions rejected or revised.**
- Linking `libvsag` for the version string: rejected, because its static initializer prints a banner to stdout and adds a runtime dependency. The generated `src/version.h` is used instead.
- LAPACK/OpenBLAS for PCA: rejected, because results can change with BLAS threading. A serial double-precision eigen-decomposition is used instead.
- `std::uniform_int_distribution` for sampling: rejected, because it differs between standard libraries. A self-contained xoshiro256** generator with Floyd sampling is used instead.
- Histogram ranges over [min, max]: revised after looking at real reports, where a few outliers collapsed every chart into one bar. Plotted ranges are now robust, with exact below/above counts.
- Escaping only `</` in the embedded JSON: revised to escape `<`, `>` and `&`, so untrusted model text stays inert.
- Sending histograms and per-dimension arrays to the AI provider: rejected. Only aggregate scalars are sent, and the request size does not depend on the row count.
- Accepting the API key as a command-line option: rejected. Keys are read only from environment variables.
- A single extreme canary value in the privacy test: revised, because it legitimately appears as an aggregate maximum. The canary is now a mid-range row.
- An early explanation for the low TwoNN on SIFT1M (integer descriptors tie neighbor distances): rejected after measuring it. Ties and duplicates exclude only 2.4% of the queries, and dropping the 10% of queries with the closest first neighbors raises TwoNN only from 3.9 to about 5.0. The docs now make no causal claim, and the report states the excluded share.

**Protection of data and credentials.** Only public ann-benchmarks datasets and synthetic fixtures generated at test time were used. The AI layer was exercised only against mock providers and dry runs, so no third-party model received dataset content and no AI API key was used. GitHub credentials stayed in the local credential manager and were never printed or committed.

## Checklist

- [x] I have linked the relevant issue (required for `kind/bug` and `kind/feature`; see "Linked Issue" above)
- [x] I have added/updated tests for new behavior or bug fixes
- [x] I have considered API compatibility impact
- [x] I have updated docs if behavior/workflow changed
- [x] My commit messages follow project conventions (Conventional Commits, optional `[skip ci]` prefix)
