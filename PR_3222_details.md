# Balanced k-means for IVF: full notes for antgroup/vsag pull request 3222

The pull request, https://github.com/antgroup/vsag/pull/3222, has the summary.

## Change Type

- [ ] Bug fix
- [x] New feature
- [ ] Improvement/Refactor
- [x] Documentation
- [ ] CI/Build/Infra

## Linked Issue

- Fixes: #2870

## What Changed

### Balanced k-means (`src/impl/cluster/balanced_kmeans_cluster.{h,cpp}`)

A reusable `BalancedKMeansCluster` next to `KMeansCluster`, with the same squared-L2 objective and mean update; only the assignment step is constrained. With `n` vectors and `k` clusters, `n % k` clusters hold `ceil(n / k)` vectors and the others `floor(n / k)`.

- **Assignment = transportation problem, solved by an auction** (Bertsekas) with one price per cluster: a vector bids for the cluster with the lowest `distance + price`, a full cluster gives the seat to the higher bid, and prices only rise. With epsilon-scaling every assignment is optimal for its centroids and its cluster sizes within `n * epsilon` for the distances as computed in float (epsilon = 1e-4 of the typical distance gap), so the loss does not grow between iterations. The `n % k` clusters with one vector more start as the ones most vectors prefer, and a vector that saves cost by moving to a cluster without an extra seat takes the seat along; that choice of clusters is a good one, not a jointly optimal one. For L2, when the centroids lie far from the origin compared with their spread (squared norm of their mean above 1024 times their mean squared distance to it), the distances are expanded around that mean, so such data keeps the precision of small distances; otherwise the expansion is unchanged. A greedy pass (each vector in turn to its nearest cluster with a free seat) cannot guarantee that, and for the same centroids it costs 1.2% to 15% more (table below).
- **Warm starts.** Every iteration starts from the previous assignment and prices. Vectors still within epsilon of their best option keep their seats, and each price is raised by how far its centroid moved (`||dc||^2`, the drop of its members' mean cost). A challenged holder first raises its own bid to what it would now pay, instead of leaving and coming back. On SIFT and GloVe this leaves 1.1 and 1.6 bids per vector per iteration.
- **Bounded memory, no `n x k` matrix.** Each vector keeps its 16 cheapest clusters and a lower bound for all the others. Distances are computed in GEMM tiles of at most 64 vectors x 1024 centroids per task. A vector whose remembered clusters all become dearer than its bound is scored again against every centroid; small batches are split by centroids so they still use every thread.
- **Bounded work.** Dense high-dimensional blobs that each need many clusters make any exact assignment expensive (the flat auction took 770 s on the large overlapping mixture below before this bound). Bids and re-scored vectors are counted (deterministic, independent of threads) against a budget. If the first assignment exceeds it, training switches to a two-level decomposition: `~sqrt(k)` super-clusters whose capacities are whole numbers of leaves, each split into its leaves in parallel, with sizes still exact. If a later assignment exceeds it, the result is whichever of the flat iterations so far and the two-level run has the lower loss.
- **API.** `Run(k, data, n, options, &err)` returns the labels (the final vector-to-cluster assignment) and leaves the centroids in `k_centroids_`. `Assign(centroids, k, data, n, metric)` balances vectors over fixed centroids under L2, IP or cosine routing keys; it also takes `k > n`, giving every vector a cluster of its own. `stats_` reports the loss per iteration, bids, re-scored vectors, the path taken and the working set. Invalid inputs (`k == 0`, `n == 0`, `k > n` for `Run`, null or non-finite data, squared norms above `FLT_MAX / 4` where float distances would overflow, non-positive dim, invalid options) throw `INVALID_ARGUMENT`.

### IVF integration

- `ivf_train_type: "balanced_kmeans"` maps to `IVFNearestPartitionTrainerType::BalancedKMeansTrainer` (4, after main's `EMeansTrainer` and `KMedoidsTrainer`; the number is never stored, `ToJson` and serialized indexes keep the name). Parsing, `ToJson` and the compatibility check recognize it; the trainer is not compared, as for `kmeans`/`random`/`e_means` (main compares only whether a trainer is `kmedoids`, whose index stores the IDs of its medoids and can route by them, so `balanced_kmeans` and `kmedoids` are incompatible both ways). Unknown names now return `INVALID_ARGUMENT` naming the valid ones. `partition_strategy_type: "gno_imi"` rejects `balanced_kmeans`, because it always trains plain k-means (main rejects `e_means` and `kmedoids` there too). The default stays `kmeans`, and `kmeans`/`random`/`e_means`/`kmedoids` results are unchanged.
- Training uses the same sample, `kmeans_iter_count` and cosine centroid normalization as the `kmeans` path; the trainer is a branch of main's `TrainFlatCentroids` (#3678), next to the others.
- **Initial bucket assignment.** A partition reports `TrainingCapabilities::assigns_build_jointly` (a new field of main's #3678 query, true for `balanced_kmeans` only); `IVF::Build` into an empty index then passes all its vectors to one `IVFPartitionStrategy::ClassifyDatasForBuild` call (default: `ClassifyDatas`). The nearest partition balances the buckets there:
  - It assigns the vectors to the trained centroids with `Assign` and the metric's routing key (on SIFT1M: 1M vectors to 4096 buckets in 7.3 s on 32 threads, 2.1% above the unconstrained nearest-centroid cost).
  - A Build on a model trained or exported beforehand may bring fewer vectors than buckets; every vector then gets a bucket of its own.
  - Codes kept relative to a bucket centroid (`use_residual`, RaBitQ split storage) are trained on residuals from the same deterministic balanced assignment of the training vectors and, where it differs, from their nearest buckets, where `Add` puts a vector. A new virtual `IVFPartitionStrategy::ClassifyDatasForTrain` names both buckets and `ResidualsForTrain` builds one row per different bucket, shuffled with a fixed seed because product quantizers train on a prefix of the rows. The bucket datacells use these rows only for a partition that assigns a Build jointly; every other trainer runs main's own residual loop. When the training sample is the whole base, the codes see exactly the residuals the Build encodes.
  - With `buckets_per_data > 1`, only the first copy is balanced.
  - `Add` still routes to the nearest bucket.
- With `enable_gpu_build`, the balanced training and bucket assignment stay on the host; only the nearest-bucket assignment uses the device, for later `Add`s and for the training vectors of residual codes, as documented.
- **FP16/BF16 input** (`dtype` `float16` or `bfloat16`, main's #3182): the trainer reads its sample through `IVFInput` (decoded once), `IVF::add` passes a Build into an empty index in one decoded call when the partition assigns a Build jointly (this trainer only), and `BucketDataCell::TrainRows` trains residual codes on the `ResidualsForTrain` rows, as `Train` does for FP32 input. The decoded copy of a Build takes `4 · n · d` bytes, twice the input, during the assignment. The other trainers keep main's typed paths.

### Benchmark: `tools/cluster_benchmark`

Seeded comparison of `kmeans` and `balanced_kmeans`:
- **Data:** uniform, skewed (Zipf Gaussian mixture with duplicates), not-divisible synthetic sets, or `.hdf5`/`.fvecs` files.
- **Reports:** min/max/mean/std/CV of cluster sizes, loss (MSE), training time, and peak trainer memory (through a recording allocator).
- **`--ivf` mode:** builds IVF with both trainers through the public API, and reports bucket sizes, recall@10, QPS and distance evaluations per query.

### Docs

Written for main's documentation rewrite (#3734): the EN/ZH IVF page has a short section on the trainer (what it balances, how it works, complexity, trade-offs, what to expect) and names it in the parameter table; the EN/ZH benchmark page, a Tier 3 subpage of "Automated Tuning and Evaluation", has the tool's options and the measured tables. `index_parameters.md`, `dense_search.md`, `docs/schemas/ivf.schema.json` and the generated `llms.txt` bundles list the new value; `tools/README.md` links the tool.

## Algorithm, Complexity and Trade-offs

| | `kmeans` | `balanced_kmeans` |
|---|---|---|
| Distances per iteration | `O(n·k·d)` | `O(n·k·d)` + `O(r·k·d)` for `r` re-scored vectors |
| Assignment | nearest centroid | auction, `O(b·16)` for `b` bids |
| Working memory | `min(n, 65536) x k` distance block (`k < 10000`) | `O(n·16 + k·d)` + one tile per thread |
| Cluster sizes | unconstrained | `floor(n/k)` or `ceil(n/k)` |

**Clustering** (`cluster_benchmark`, 32 threads on one NUMA node, 25 iterations; peak memory = what the trainer allocates beyond its input; every row is the run with the median time of three):

| Data (`n x d`, `k`) | Trainer | Sizes | CV | Loss | Time | Peak memory |
|---|---|---|---|---|---|---|
| Uniform (100,000 x 64, 256) | `kmeans` | 342–448 | 0.049 | 4.5991 | 0.97 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 4.6000 | 0.85 s | 19.0 MiB |
| Not divisible (99,968 x 64, 256) | `kmeans` | 340–455 | 0.050 | 4.5964 | 1.06 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 4.5966 | 0.85 s | 19.0 MiB |
| Skewed, overlapping (100,000 x 64, 256) | `kmeans` | 5–1327 | 0.393 | 3.5829 | 0.97 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 3.7463 | 4.00 s | 19.0 MiB |
| Skewed, separated + duplicates (100,000 x 64, 256) | `kmeans` | 2–801 | 0.526 | 3.5803 | 1.03 s | 64.4 MiB |
| | `balanced_kmeans` (two-level) | 390–391 | 0.001 | 19.2430 | 4.23 s | 41.8 MiB |
| SIFT1M, first 262,144 (128, 4096) | `kmeans` | 1–355 | 0.525 | 43694 | 53.6 s | 1027 MiB |
| | `balanced_kmeans` | 64–64 | 0 | 43818 | 13.9 s | 60.4 MiB |
| GloVe-100, first 262,144 (100, 4096) | `kmeans` | 1–733 | 1.297 | 21.370 | 40.0 s | 1027 MiB |
| | `balanced_kmeans` | 64–64 | 0 | 21.142 | 21.9 s | 59.9 MiB |
| Skewed, overlapping (262,144 x 128, 4096) | `kmeans` | 1–1698 | 1.305 | 6.9019 | 53.7 s | 1027 MiB |
| | `balanced_kmeans` (two-level) | 64–64 | 0 | 6.9823 | 38.7 s | 95.9 MiB |

- Balance is exact everywhere; plain k-means leaves its largest cluster at 1.1–26.5x the mean and, at 4096 clusters, single-vector clusters.
- Loss: +0.02% (uniform), +0.004% (not divisible), +0.28% (SIFT), −1.07% (GloVe). Equal sizes cost loss where the data is unevenly clustered: +4.6% / +1.2% on the overlapping mixtures; on the separated one, small far-apart components must share clusters.
- Time/memory at IVF scale: 1.4–3.9x faster, 11–17x less memory. With k-means++ seeding (`--init kmeans++`) the balanced trainer takes 12.5 s on SIFT (+0.05% loss), so its speed does not come from its seeding. The rows above 10 s stay within 12% of each other across the three runs; in the rows under 5 s one run of the three took up to twice as long.

**IVF end to end** (`cluster_benchmark --ivf`: full files, 4096 buckets, `fp32` codes, 32 search threads pinned to one NUMA node; values at `scan_buckets_count` 16 / 64 / 128; the run with the median build time of three, with the median QPS of the three at each setting):

| Data | Trainer | Build | Bucket sizes | Recall@10 | Distances per query | QPS |
|---|---|---|---|---|---|---|
| SIFT1M (`l2`) | `kmeans` | 65.2 s | 1–1613 | 0.835 / 0.972 / 0.992 | 5238 / 19504 / 37445 | 127k / 38.8k / 20.5k |
| | `balanced_kmeans` | 30.0 s | 244–245 | 0.827 / 0.971 / 0.993 | 4160 / 16190 / 32078 | 149k / 46.2k / 23.4k |
| GloVe-100 (`cosine`) | `kmeans` | 55.5 s | 1–2638 | 0.775 / 0.901 / 0.941 | 11829 / 43286 / 81713 | 77.5k / 24.8k / 13.2k |
| | `balanced_kmeans` | 48.1 s | 288–289 | 0.699 / 0.853 / 0.908 | 5000 / 19461 / 38521 | 150k / 45.8k / 24.6k |

Queries follow the data, so a bucket is probed more often the larger it is, and the buckets plain k-means probes are larger than average (`1 + CV²` times the mean for size-proportional probing: 1.3 on SIFT, 2.6 on GloVe). At equal `scan_buckets_count` it therefore evaluates 17–26% more distances on SIFT and 2.1–2.4x as many on GloVe, which buys it recall on GloVe; at about equal throughput the balanced index has equal or higher recall (GloVe 0.908 at 24.6k QPS vs 0.901 at 24.8k; SIFT 0.993 at 23.4k vs 0.992 at 20.5k), and the per-query work is bounded by `scan_buckets_count x ceil(n / buckets_count)`. The tables were measured on 55b8035. The last commit re-scores about 2% of the vectors once more when `Assign` settles the extra seats (18,767 of 1,000,000 on SIFT1M, 16,953 of 1,183,514 on GloVe); from the same first assignment the mean cost stays 45654.39 on SIFT1M and 0.384832 on GloVe, and with 12 threads on a 24-thread laptop that step took 3 s and 1 s longer. A first unpinned run showed up to 3x QPS for `balanced_kmeans`, which the distance counts did not support; pinned re-runs agreed in both trainer orders, and every number here is pinned.

**Why an auction, and why train with the constraint.** A short driver around `BalancedKMeansCluster::Assign` places the same vectors on the same centroids with `work_budget = inf` (the auction) and `work_budget = 0` (no auction: every vector is seated greedily at its cheapest cluster with a free seat, the fallback path); cost = mean squared distance, 32 threads on one NUMA node:

| Vectors → centroids | Nearest (no size limit) | Auction | Greedy | Greedy vs auction |
|---|---|---|---|---|
| SIFT sample (262,144) → its balanced centroids | 43783.7 | 43817.4 (+0.08%) | 44464.4 (+1.55%) | +1.5% |
| SIFT1M base (1,000,000) → the same centroids (the IVF Build) | 46166.4 | 47151.7 (+2.13%) | 50753.8 (+9.94%) | +7.6% |
| GloVe sample (262,144) → its balanced centroids | 21.1196 | 21.1419 (+0.11%) | 21.3990 (+1.32%) | +1.2% |
| Skewed separated (100,000, k = 256) → its balanced centroids | 9.4059 | 18.6931 (+98.7%) | 21.2289 (+125.7%) | +13.6% |
| SIFT sample → plain k-means centroids | 43693.5 | 47943.3 (+9.73%) | 55086.8 (+26.1%) | +14.9% |
| GloVe sample → plain k-means centroids | 21.3705 | 33.3855 (+56.2%) | 38.4535 (+79.9%) | +15.2% |

Balancing plain k-means centroids afterwards costs 9.4% (SIFT) and 58% (GloVe) more than training with the constraint, which is why both the training and the first bucket assignment use the balanced trainer.

## Test Evidence

- [x] `make fmt` equivalent: `./scripts/format/check_format.sh` with clang-format 20.1.8
- [x] `make lint` equivalent: `scripts/linters/run-clang-tidy-20.sh` over `src/` and `scripts/linters/check-struct-names.py`; no diagnostic in a file of this PR (details below)
- [x] `make test`: `make test_parallel` with the options of CircleCI's `pull-request-check` (round 5 head; round 9's head, whose trainer this head keeps unchanged: every test case alone against main, see below)
- [x] `make cov`, run tests, and collect coverage
- [ ] Other: macOS arm64 ASan not re-run on this head (no macOS host, and fork Actions are off; it passed on round 5's head). Run on this head: AddressSanitizer + LeakSanitizer on the trainer, the IVF and bucket datacell unit tests and the IVF functional tests, check_format, clang-tidy, and main's documentation checks with their self-tests. Carried over from round 9, whose trainer this head keeps unchanged (round 12 fits the IVF integration around it to main's #3678, which the runs on this head cover): every test case alone against main (686889c), ThreadSanitizer and the Python wheel (native build) with pytest in a clean venv (921c56d, with round 9's production code)

Test details (full logs kept locally):

```text
Source: 27a73b0, the head of this PR, rebased on main 1ccb762.
Base: main 1ccb762.
Round 14 rebases round 13 onto main 1ccb762 (25 new commits). Main rewrote its documentation (#3734),
and only docs conflicted: docs/docs/{en,zh}/src/SUMMARY.md and indexes/ivf.md, and tools/README.md.
This PR's docs now follow the new style guide. The long section on balanced k-means in the IVF page is
a short one (intuition, complexity, trade-offs, what to expect), the measured tables moved to the
benchmark page, and the new JSON schema, parameter reference and llms.txt bundles list the value. Each
commit that touched the docs writes them in the new structure, with the numbers it had measured.
The changes to src/, tests/ and tools/ (without its README) are the same line by line as in round 13,
commit by commit, and all 23 messages are the same (43 files, +5528 -23).
Non-test source files main changed meanwhile: ivf_score_ordered_search.cpp (#3730, IVF's ranked-filter
search), pyramid.cpp, simq.cpp, simq.h and hgraph_analyzer.cpp. This PR changes and calls none of them.

Run on this head (Linux x86_64 with AVX2, no AVX-512; Ubuntu 22.04: GCC 13.4.0, CMake 3.22.1,
clang-format and clang-tidy 20.1.8)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,999 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters with "[IVFHalfInput]", "[ivf_training_rows]",
      "[GNOIMIPartition]" and "[ivf]"                    216,245 assertions, 61 test cases, no report
    unittests_datacell "[BucketDataCell],[IVFRowsBucket]" 1,581,709 assertions, 32 test cases, no report
    functests "[ivf]~[daily]" --rng-seed 424242          1,022,559 assertions, 85 test cases, no report
  This PR's five functional cases one by one with team_test_shards.py run-case: each passed.
  clang-tidy 20.1.8 on the six changed non-test .cpp files of src/: 0 diagnostics
  Main's documentation checks on Linux (Node 24.16.0; 34 C++ snippets compiled with clang++ 14):
    check-docs, check-param-truth, check-doc-snippets, validate-doc-schemas and
    generate-llms-txt --check exit 0; their five self-test files pass, 59 tests
Carried over from round 9 (686889c; ThreadSanitizer and the wheel on 921c56d): every test case
against main, the A/B with main, the reverse checks, coverage, ThreadSanitizer and the Python
wheel. The trainer is round 9's code. macOS arm64 ASan: not run (no macOS host, and Actions are
off on the fork).


Round 13 head edb5fe5 (27a73b0 after the rebase above), rebased on main 9b3c292

Round 13 rebases round 12 onto main 9b3c292 (2 new commits). Main's #3550 split
tests/test_ivf.cpp by scenario, so this PR's five functional cases now sit in
tests/index/ivf/test_ivf_training.cpp, next to main's e_means and kmedoids cases, and the
commits that had added them to the old file add them there. The cases differ from round 12 only
in the new name of the search parameter template (one line is wrapped for it) and an include of
<cmath>. Everything else in the PR is the same line by line: 18 commits apply unchanged (git
range-diff "="), the other five (1, 2, 4, 5, 11) differ in the test file only, and all 23
messages are the same (34 files, +5638 -19).
Main's #3709 packs RaBitQ 3+5 filter codes by SIMD lane inside RaBitQSplitDataCell. The split
buckets this PR trains keep their filter codes themselves, unpacked, and query them as such,
so nothing they call behaves differently.

Run on that head (Linux x86_64 with AVX2, no AVX-512; Ubuntu 22.04: GCC 13.4.0, CMake 3.22.1,
clang-format and clang-tidy 20.1.8)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,999 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters with "[IVFHalfInput]", "[ivf_training_rows]",
      "[GNOIMIPartition]" and "[ivf]"                    216,245 assertions, 61 test cases, no report
    unittests_datacell "[BucketDataCell],[IVFRowsBucket]" 1,581,709 assertions, 32 test cases, no report
    functests "[ivf]~[daily]" --rng-seed 424242          1,032,403 assertions, 85 test cases, no report
  The five cases one by one with main's scripts/testing/team_test_shards.py run-case: each is in
    the binary once and passed without a skip.
  Round 12's tests/test_ivf.cpp compiled against this library, both with seed 424242: the five
    cases make the same number of assertions in the old and the new file
      IVF balanced_kmeans builds balanced buckets                        186,396
      IVF balanced_kmeans builds fewer vectors than buckets on a model        13
      IVF balanced_kmeans trains residual codes on the buckets it builds     605
      IVF balanced_kmeans residual codes cover a later Add                   208
      IVF rejects unknown trainers                                             3
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp, ivf_partition_strategy_parameter.cpp,
    ivf_nearest_partition.cpp, ivf_build.cpp, ivf_partition_strategy.cpp and
    rabitq_split_bucket_datacell.cpp: 0 diagnostics
  node .github/scripts/check-docs.mjs: pass
Carried over from round 9 (686889c; ThreadSanitizer and the wheel on 921c56d): every test case
against main, the A/B with main, the reverse checks, coverage, ThreadSanitizer and the Python
wheel. The trainer is round 9's code. macOS arm64 ASan: not run (no macOS host, and Actions are
off on the fork).


Round 12 head 2a8b703 (edb5fe5 after the rebase above), rebased on main ab6c28e

Round 12 rebases round 11 onto main ab6c28e (79 new commits) and adds 2a8b703. Main's #3678
split the IVF partition into training, centroid routing and residual components and asks a
partition for its TrainingCapabilities instead of casting it. Balanced k-means now plugs into
those pieces:
  - The balanced trainer is a branch of main's TrainFlatCentroids, next to kmeans, e_means,
    kmedoids and random.
  - TrainingCapabilities::assigns_build_jointly, true for balanced_kmeans only, replaces
    ClassifiesBuildJointly(): IVF::add asks it before passing a Build into an empty index to
    ClassifyDatasForBuild in one call.
  - BucketDataCell and RaBitQSplitBucketDataCell train residual codes on ResidualsForTrain
    only for such a partition. Every other trainer runs main's own residual loop again, so
    main's code for it is untouched.
  - ResidualsForTrain moves from the header to ivf_partition_strategy.cpp, virtual like main's
    GetResidual, and subtracts with main's CentroidResidualTransform.
  - The EN/ZH docs now except kmedoids from the trainers the compatibility check ignores
    (#3527); round 11 had missed that sentence.
  - A new datacell test: sq8 (from FP32 and from typed rows) and RaBitQ split codes train on a
    joint Build's rows only when the partition reports one; sq8 codes otherwise match training
    on nearest-bucket residuals byte for byte.
Eight commits meet main's changes: the lines #3678 moved (commits 1, 5, 6, 11, 15), the build
logging of #3227 next to them (1, 2, 5), or only their context (4, 22). The other 14 apply
unchanged (git range-diff "="), and all 22 messages are the same. Main's #3252 appends a
Build's postings to buckets in runs and refuses an invalid bucket id, and #3647 adds lazy index
construction; neither conflicts, and the balanced assignment gives every vector a valid bucket.
Outside its new files, this PR changes seven existing lines of main in src/: the four that read
ivf_train_type, the cluster library's source list, the first branch of IVF::add's assignment
and the nearest partition's capabilities; everything else is added (34 files, +5635 -19).

Run on that head (Linux x86_64 with AVX2, no AVX-512; Ubuntu 22.04: GCC 13.4.0, CMake 3.22.1,
clang-format and clang-tidy 20.1.8)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,999 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters with "[IVFHalfInput]", "[ivf_training_rows]",
      "[GNOIMIPartition]" and "[ivf]"                    216,245 assertions, 61 test cases, no report
    unittests_datacell "[BucketDataCell],[IVFRowsBucket]" 1,581,709 assertions, 32 test cases, no report
    functests "[ivf]~[daily]"                            965,811 assertions, 84 test cases, no report
    Main's #3678 partition cases ran in the IVF filters, its residual dimension case and the new
    test above in the datacell filter.
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp, ivf_partition_strategy_parameter.cpp,
    ivf_nearest_partition.cpp, ivf_build.cpp, ivf_partition_strategy.cpp and
    rabitq_split_bucket_datacell.cpp: 0 diagnostics
  node .github/scripts/check-docs.mjs: pass
Carried over from round 9 (686889c; ThreadSanitizer and the wheel on 921c56d): every test case
against main, the A/B with main, the reverse checks, coverage, ThreadSanitizer and the Python
wheel. The trainer is round 9's code; the IVF integration around it is what round 12 changes,
and the runs above cover it on that head. macOS arm64 ASan: not run (no macOS host, and
Actions are off on the fork).


Round 11 head d8b009f (2a8b703 after the rebase and the commit above), rebased on main ac2a8b2

Round 11 rebases round 10 onto main ac2a8b2 (60 new commits). Main's kmedoids trainer (#3527)
changed the lines next to this PR's first commit (trainer enum and key, parsing, ToJson, the
GNO-IMI and compatibility checks, partition training, the IVF parameter tables), and #3527 and
#3532 append tests where this PR appends its own. That commit is the only one with conflicts;
both sides are kept, following main:
  - BalancedKMeansTrainer moves from 3 to 4, after KMedoidsTrainer; the number is never stored.
  - kmedoids is parsed before unknown names are refused, and the refusal lists all five names.
  - GNO-IMI refuses kmedoids (main) and balanced_kmeans (this PR).
  - CheckCompatibility now compares whether a trainer is kmedoids (main), and this PR's comment
    on the other trainers says so; a test checks balanced_kmeans against kmedoids both ways,
    and the trainer round trip covers e_means and kmedoids too.
The other 21 commits apply unchanged (git range-diff "="), and 27 of the 32 files have the same
added and removed lines as in round 10 (+5533 -43 now, +5523 -42 before). Read for anything this
PR changes or calls: #3527's medoid routing applies to kmedoids only, #3500 guards invalid
futures in typed k-means (the trainer's futures come from packaged tasks and are always valid),
and no new commit touches the training rows, the bucket datacells' training or the IVF Build.

Run on that head (Linux x86_64 with AVX2, no AVX-512; Ubuntu 22.04: GCC 13.4.0, CMake 3.22.1,
clang-format and clang-tidy 20.1.8)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,999 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters with "[IVFHalfInput]", "[ivf_training_rows]",
      "[GNOIMIPartition]" and "[ivf]"                    182,154 assertions, 59 test cases, no report
    unittests_datacell "[BucketDataCell],[IVFRowsBucket]" 1,332,895 assertions, 26 test cases, no report
    functests "[ivf]~[daily]"                            943,430 assertions, 82 test cases, no report
    Main's kmedoids cases ran in the IVF filters and the functests, its new RaBitQ split
    cases in the datacell filter.
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp, ivf_partition_strategy_parameter.cpp,
    ivf_nearest_partition.cpp and ivf_build.cpp: 0 diagnostics
  node .github/scripts/check-docs.mjs: pass
Carried over from round 9 (686889c; ThreadSanitizer and the wheel on 921c56d): every test case
against main, the A/B with main, the reverse checks, coverage, ThreadSanitizer and the Python
wheel. macOS arm64 ASan: not run (no macOS host, and Actions are off on the fork).


Round 10 head f5b92f3 (d8b009f after the rebase above), rebased on main 4224994

Round 10 rebases round 9 onto main 4224994 without a conflict and changes nothing else. The PR's
changes are byte for byte round 9's: the same 32 files with the same added and removed lines
(+5523 -42); 31 files are identical to round 9's, and src/inner_string_params.h differs only by
the MCI keys main's #3415 adds next to this PR's. Main's six new commits (#3441, #3455, #3452,
#3415, #3461, #3418) touch none of the IVF, datacell, cluster or training-row code this PR
changes or calls.

Run on that head (Linux x86_64 with AVX2, no AVX-512; Ubuntu 22.04: GCC 13.4.0, CMake 3.22.1,
clang-format and clang-tidy 20.1.8)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,999 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters with "[IVFHalfInput]", "[ivf_training_rows]" and
      "[GNOIMIPartition]"                                181,950 assertions, 53 test cases, no report
    unittests_datacell "[IVFRowsBucket]"                 15 assertions, 1 test case, no report
    functests "[ivf]~[daily]"                            907,766 assertions, 79 test cases, no report
    The trainer has one assertion more than in round 9: its loss test asserts once per
    iteration run, and where the run stops (labels unchanged, or a loss gain under the
    tolerance) depends on the floating-point path: AVX2 here, AVX-512 on round 9's server.
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp, ivf_partition_strategy_parameter.cpp,
    ivf_nearest_partition.cpp and ivf_build.cpp: 0 diagnostics
  node .github/scripts/check-docs.mjs: pass
Carried over from round 9 below (run on 2026-11-23 on 686889c; ThreadSanitizer and the wheel on
921c56d, which has the same production code): every test case against main, the A/B with main,
the reverse checks, coverage, ThreadSanitizer and the Python wheel. macOS arm64 ASan: not run (no
macOS host, and Actions are off on the fork).


Round 9 head 686889c (f5b92f3 after the rebase above), rebased on main b25bcbc

Round 9 rebases round 8 onto main b25bcbc and adds 686889c. Main's #3182 (FP16/BF16 input with
typed training rows) trains the partition on the half-precision sample, classifies a Build in
blocks of 256 rows and trains residual codes on nearest-bucket residuals. For balanced_kmeans
that read the sample through GetFloat32Vectors (null for FP16/BF16), lost the balanced Build and
trained residual codes that miss its buckets. 686889c:
- the trainer reads its sample through IVFInput: FP32 in place, FP16/BF16 decoded once;
- IVFPartitionStrategy::ClassifiesBuildJointly(), true for balanced_kmeans only, makes IVF::add
  pass an FP16/BF16 Build into an empty index in one call, decoded: 4 * n * d bytes, twice the
  input, released once the buckets are known (512 MiB for 1,000,000 x 128), because the bucket
  sizes bind all vectors and the assignment has to see them together;
- BucketDataCell::TrainRows then trains residual codes on the rows of ResidualsForTrain, as
  Train does for FP32 input.
kmeans, random, e_means and GNO-IMI keep main's paths for FP16/BF16 (blocks, nearest-bucket
residual rows): unit tests pin that they do not classify a Build jointly, and the A/B below
builds identical indexes with main and 686889c. The rebase conflicted in ivf_build.cpp only
(main's typed classification and this PR's Build classification); every other file of the PR
has the same changes as on c1820f1.

Run on 686889c (the server of round 8). The first pass ran on 921c56d, whose production code
is 686889c's; 686889c only extends two test files, and what they touch ran again on it.
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,998 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters with "[IVFHalfInput]", "[ivf_training_rows]" and
      "[GNOIMIPartition]"                                181,950 assertions, 53 test cases, no report
    unittests_datacell "[IVFRowsBucket]"                 15 assertions, 1 test case, no report
  Reverse checks, each change undone alone and the tests rebuilt:
    round 6's cost_spread: the one-candidate test fails (the labels differ between t = 1/1024 and t = 1)
    the trainer reading GetFloat32Vectors again: both new FP16/BF16 tests fail
    no joint FP16/BF16 Build: both fail (the buckets are no longer floor/ceil)
    TrainRows on nearest-bucket rows: the residual test fails, the floor/ceil test passes
  Every test case in a process of its own, on 686889c and on main b25bcbc
    Built with make test_parallel's configuration plus -Wno-error=stringop-overflow, as before.
    2264 test cases on the head, 2230 on main. The same 29 upstream tests fail on both: 20 IO
    tests (this storage rejects 512 B and 1 KiB O_DIRECT), 8 SIMQ tests and "BucketDataCell
    Basic Test" when run alone ("SIMQ: range search", flaky in round 8, failed on both this
    time). A GPU test skips on both (no CUDA device). No test fails on the head alone; the 34 test
    cases this PR adds pass.
  A/B with main for the other trainers on FP16/BF16 input: one test file built into main
  b25bcbc and into 686889c builds kmeans (one bucket: Train, Build and Add), and kmeans, random
  and e_means on one saved 8-bucket model (Build and Add), FP16 and BF16, with and without
  residual codes and two buckets per vector, and hashes each serialized index and its search
  results: 42 configurations, the same on two runs of each tree and the same on main and
  686889c. (Their training draws its seed from std::random_device, hence one bucket or one model.)
  Coverage (round 6's filters plus the FP16/BF16 ones): added executable lines 1123 / 1133 = 99.12%,
    balanced_kmeans_cluster.cpp 974 / 980; elsewhere ResidualsForTrain's early return for no vectors, as
    before, and the base class default of ClassifiesBuildJointly (inline, it runs from the
    GNO-IMI test's object, which the report does not count)
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp, ivf_partition_strategy_parameter.cpp,
    ivf_nearest_partition.cpp and ivf_build.cpp: no diagnostic
  node .github/scripts/check-docs.mjs: pass
  ThreadSanitizer on 921c56d (make tsan with VSAG_OPENBLAS_TARGET=GENERIC), with the maintained
  action's omp.supp and OPENBLAS_NUM_THREADS=1:
    functests "[concurrent]~[daily]"                   2,276,174 assertions, 30 test cases passed
    unittests "[BalancedKMeansCluster]"                169,998 assertions, 22 test cases passed
    unittests "[IVFHalfInput]"                         64,372 assertions, 4 test cases passed
    No ThreadSanitizer report.
  Python wheel on 921c56d: make pyvsag with Docker unavailable, so local_build_wheel.sh takes its
  native path (no cibuildwheel or auditwheel): pyvsag-0.1.0.dev1703-py3-none-linux_x86_64.whl, its
  own test run 144 passed, 1 skipped. Installed in a clean Python 3.12 venv with numpy and
  pytest: tests/python 144 passed, 1 skipped.
  macOS arm64 ASan: not run (no macOS host here, and Actions are off on the fork).


Round 8 head 40cc5f2 (686889c~1 after the rebase above), rebased on main c1820f1

Round 8 rebases round 7 onto main c1820f1. Main's new e_means trainer (#3351) changed the same
files, and both trainers are kept: BalancedKMeansTrainer is now 3, after main's EMeansTrainer = 2
(the number is never stored: ToJson and serialized indexes keep the name); ivf_train_type accepts
kmeans, random, e_means and balanced_kmeans, and the error for any other name lists all four;
gno_imi rejects e_means and balanced_kmeans; the IVF parameter tables (en, zh) follow main's
alignment with the source (#3358, #3411) and name balanced_kmeans in the ivf_train_type and
kmeans_iter_count rows. The balanced k-means code and its tests did not change in the rebase.

Run on 40cc5f2 (Linux x86_64 server, 2 x AMD EPYC 9A75, Ubuntu 22.04: GCC 13.4.0, CMake 4.1.0,
LLVM 20.1.8; another server of the same model as in round 6)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,998 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters                 104,594 assertions, 44 test cases, no report
  Every test case in a process of its own, on this head and on main c1820f1
    Built with make test_parallel's configuration plus -Wno-error=stringop-overflow, as in round 6.
    2111 test cases on the head, 2079 on main. The same 28 upstream tests fail on both: 20 IO
    tests (this storage also rejects 512 B and 1 KiB O_DIRECT), 7 SIMQ tests and "BucketDataCell
    Basic Test" when run alone. "SIMQ: range search" failed only on main in that pass; rerun five
    times on each side, it fails 3 times on the head and 4 times on main, in the same assertions. A
    GPU test skips on both (no CUDA device). The 32 test cases this PR adds pass.
  The one-candidate test with round 6's cost_spread put back: fails (the labels differ between t = 1/1024 and t = 1)
  Coverage, with round 6's filters: added executable lines 1101 / 1109 = 99.28%,
    balanced_kmeans_cluster.cpp 974 / 980
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp, ivf_partition_strategy_parameter.cpp and
    ivf_nearest_partition.cpp: no diagnostic
  node .github/scripts/check-docs.mjs: pass
  ThreadSanitizer (make tsan with VSAG_OPENBLAS_TARGET=GENERIC; this server's kernel runs it),
  with the maintained action's omp.supp and OPENBLAS_NUM_THREADS=1:
    functests "[concurrent]~[daily]"                   2,294,769 assertions, 30 test cases passed
    unittests "[BalancedKMeansCluster]"                169,998 assertions, 22 test cases passed
    No ThreadSanitizer report in either.
  Python wheel: make pyvsag with Docker unavailable, so local_build_wheel.sh takes its native
  path (no cibuildwheel or auditwheel): pyvsag-0.1.0.dev1698-py3-none-linux_x86_64.whl, its own
  test run 144 passed, 1 skipped. Installed in a clean Python 3.12 venv with numpy and pytest:
  tests/python 144 passed, 1 skipped.
  macOS arm64 ASan: not run (no macOS host here, and Actions are off on the fork).


Round 7 head fa2d5c8 (40cc5f2 after the rebase above), on round 6's head 6b76995

Round 7 changes how epsilon is scaled when no vector remembers clusters of different cost (one
candidate each, or equal costs): the gap to the bound on the other clusters now sets the scale.
With the default 16 candidates this branch is not taken.

Run on fa2d5c8 (the Linux server below)
  ./scripts/format/check_format.sh                       exit 0
  AddressSanitizer + LeakSanitizer (make configure-asan)
    unittests_impl "[BalancedKMeansCluster]"             169,998 assertions, 22 test cases, no report
    unittests_algorithm, the IVF filters                 104,583 assertions, 43 test cases, no report
  The new one-candidate test, with round 6's cost_spread put back: fails (the labels differ between t = 1/1024 and t = 1)
  Coverage: added executable lines 1100 / 1108 = 99.28%, balanced_kmeans_cluster.cpp 974 / 980
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp: no diagnostic
  Not re-run, for the reasons given under round 6: TSan, a clean make test_parallel, the Python
  wheel and macOS arm64 ASan.


Round 6 head 6b76995, rebased on main 680cb15

Base: main 680cb15.
Round 6 bounds epsilon_ratio, escapes the tool's JSON output and cleans the tool under clang-tidy
(7c49df5, 6b76995). Apart from main's own changes, src/ differs from round 5's head 74d00a2 only
by the epsilon_ratio check.


Run on 6b76995 (Linux x86_64 server, 2 x AMD EPYC 9A75, Ubuntu 22.04: GCC 13.4.0, CMake 4.1.0,
LLVM 20.1.8)

Format
  ./scripts/format/check_format.sh                       exit 0

AddressSanitizer + LeakSanitizer (make configure-asan)
  unittests_impl "[BalancedKMeansCluster]"               169,970 assertions, 21 test cases, no report
  unittests_algorithm, the IVF filters below             104,583 assertions, 43 test cases, no report

Every test case in a process of its own, on this head and on main 680cb15
  Built with make test_parallel's configuration plus -Wno-error=stringop-overflow, because GCC 13.4
  flags the upstream sindi_parameter_test.cpp on both revisions (GCC 13.3 does not). 2055 test
  cases on the head. The same 29 upstream tests fail on both revisions, as in round 5:
  20 IO tests (this storage rejects 512 B and 1 KiB O_DIRECT reads), 8 SIMQ tests and "BucketDataCell
  Basic Test" when run alone. The 31 test cases this PR adds pass.

Coverage (make cov, gcov 13; unittests "[BalancedKMeansCluster]",
"[IVFPartitionStrategyParameters],[IVFParameter],[IVFNearestPartition]" and "Residual training
rows cover every bucket of a vector", functests "[ivf]~[daily]")
  added executable lines                 1093 / 1101 = 99.27%
  balanced_kmeans_cluster.cpp            967 / 973 = 99.4%
  added lines of ivf_build.cpp 7/7, ivf_nearest_partition.cpp 58/58, ivf_partition_strategy.h 43/45,
  ivf_partition_strategy_parameter.cpp 13/13, bucket_datacell.h 2/2, rabitq_split_bucket_datacell.cpp 3/3
  Not covered: as in round 5 (the budget fallback that keeps the flat result, exception cleanup,
  and the early return of ResidualsForTrain for no vectors). Two upstream [ivf] tests that read with
  O_DIRECT fail on this storage, as they do on main.

Lint and tool
  clang-tidy 20.1.8: balanced_kmeans_cluster.cpp no diagnostic; cluster_benchmark.cpp no diagnostic
  cluster_benchmark --json on a file named data"set\x<TAB>name.fvecs: valid JSON, the name unchanged
  scripts/linters/check-struct-names.py and node .github/scripts/check-docs.mjs: pass

Not re-run on 6b76995
  TSan, a clean make test_parallel, the Python wheel and macOS arm64 ASan. GitHub switched off
  Actions on the fork ("Workflows are not currently being run on this fork due to the scale of
  GitHub Actions usage"), and this server cannot run them: its kernel uses 5-level paging, which
  ThreadSanitizer rejects; its storage rejects 512 B O_DIRECT; Docker would write outside the work
  directory. All four passed on round 5's head 74d00a2 (below). The upstream CI of this PR runs the
  Linux unit and functional tests and ASan; please run or confirm the TSan, Python and macOS jobs.


Round 5 head 74d00a2, rebased on main a2baa8f

Source: 74d00a2, rebased on main a2baa8f. The runs on hosted runners built
that tree plus one workflow file on a temporary branch of the fork (Linux 300a379 and 5cb9f73,
macOS fac16a2); everything else ran on 74d00a2 itself.
Base: main a2baa8f.


Checks moved out of PR CI (docs/agents/contribution-workflow.md)

CircleCI build and tests: GitHub-hosted ubuntu-24.04 runner with the pull-request-check job's own
setup (scripts/deps/install_toolchain_ubuntu.sh, its apt packages, a swap file); GCC 13.3.0, CMake 3.31.6
  CMAKE_GENERATOR=Ninja VSAG_ENABLE_INTEL_MKL=OFF EXTRA_DEFINED=-DUSE_SYSTEM_OPENBLAS=ON \
    COMPILE_JOBS=4 make test_parallel
  exit 0: unit tests, [hgraph] and the other functional tests, 1975 test cases, none failed

TSan: GitHub-hosted ubuntu-24.04 runner, in the maintained job's container (vsaglib/vsag:ci-main-openblas;
GCC 13.4.0, CMake 4.2.3)
  EXTRA_DEFINED=-DVSAG_USE_SYSTEM_OPENBLAS=ON CMAKE_GENERATOR=Ninja make tsan COMPILE_JOBS=4
                                                         exit 0
  With the maintained workflow's omp.supp and OPENBLAS_NUM_THREADS=1:
  ./build/tests/functests "[concurrent]~[daily]"         2,262,381 assertions, 28 test cases passed
  ./build/tests/unittests "[BalancedKMeansCluster]"      169,754 assertions, 21 test cases passed
  No ThreadSanitizer report in either.

Python wheel: GitHub-hosted ubuntu-24.04 runner, Python 3.10
  make pyvsag PY_VERSION=3.10                            exit 0 (cibuildwheel and auditwheel:
                                                         manylinux2014_x86_64; its own test run: 80 passed)
  The wheel, installed in a clean Python 3.10 venv with numpy, pyjson and pytest:
  python -m pytest tests/python -v --tb=short            exit 0, 137 passed

Format: Linux x86_64 server (2 x AMD EPYC 9A75, Ubuntu 22.04), clang-format 20.1.8
  ./scripts/format/check_format.sh                       exit 0

macOS arm64: macos-15-arm64 hosted runner, Xcode 16.4, Apple clang 17.0.0, CMake 4.4.5
  The maintained dependency setup, then
  CMAKE_GENERATOR=Ninja CMAKE_EXPORT_COMPILE_COMMANDS=ON \
    make asan VSAG_ENABLE_EXAMPLES=ON COMPILE_JOBS=3     exit 0, 848 of 848 build steps
  With ASAN_OPTIONS=detect_container_overflow=0:
  ./build/tests/unittests "[BalancedKMeansCluster]"      169,755 assertions, 21 test cases passed
  ./build/tests/unittests "[IVFPartitionStrategyParameters],[IVFParameter],[IVFNearestPartition]"
                                                         104,497 assertions, 39 test cases passed
  ./build/tests/unittests "Residual training rows cover every bucket of a vector"
                                                         117 assertions, 1 test case passed
  ./build/tests/functests "IVF balanced_kmeans*"         137,962 assertions, 4 test cases passed
  The same on macos-26-arm64 (Xcode 26.6, Apple clang 21.0.0).


Further checks (the Linux server above: GCC 13.4.0, CMake 4.1.0, LLVM 20.1.8)

AddressSanitizer + LeakSanitizer (make configure-asan)
  unittests_impl "[BalancedKMeansCluster]"               169,754 assertions, 21 test cases, no report
  unittests_algorithm, the IVF filters above             104,497 assertions, 39 test cases, no report

Every test case in a process of its own, on 74d00a2 and on main a2baa8f
  This server's storage rejects 512 B and 1 KiB O_DIRECT reads, and make test_parallel stops at the
  first test that needs them. Run one by one, the same 26 upstream tests fail on both revisions:
  18 IO tests (AsyncIO, NonContinuousIO, async disk, read-cache and RaBitQ split storage), 7 SIMQ
  tests (2 of them read with O_DIRECT too) and "BucketDataCell Basic Test" when run alone. The 31
  test cases this PR adds pass. On the hosted runner above every test passes.

Deadlock the pool guard prevents (55b8035)
  Without `pool->IsCurrentThread()` in parallel_for, the test "BalancedKMeans runs on a worker of
  its own pool" hangs until a 180 s timeout (exit 124); with it the test takes under 0.1 s.

Coverage (74d00a2, `make cov`, gcov 13; unittests "[BalancedKMeansCluster]", the IVF filters above
and "Residual training rows cover every bucket of a vector", functests "[ivf]~[daily]")
  added executable lines                 1092 / 1100 = 99.27%
  balanced_kmeans_cluster.cpp            966 / 972 = 99.4%
  added lines of ivf_build.cpp 7/7, ivf_nearest_partition.cpp 58/58, ivf_partition_strategy.h 43/45,
  ivf_partition_strategy_parameter.cpp 13/13, bucket_datacell.h 2/2, rabitq_split_bucket_datacell.cpp 3/3
  Not covered: keeping the flat result when a later assignment runs out of budget and the
  two-level run is not better (4 lines; which side wins depends on floating-point rounding of
  nearly equal losses, so a test for it would not be portable); 2 lines gcov attributes to
  exception cleanup; and the early return of ResidualsForTrain for no vectors, which a unit test
  takes, but `make cov` does not instrument test sources. Two upstream [ivf] tests that read with
  O_DIRECT fail on this storage, as they do on main.

Lint
  clang-tidy 20.1.8 on balanced_kmeans_cluster.cpp at 74d00a2: no diagnostic
  On 55b8035 (2 x AMD EPYC 9A75, clang-tidy 20.1.8):
  scripts/linters/run-clang-tidy-20.sh over src/, without tests: no diagnostic in a file of this
  PR; 3 clang-analyzer-cplusplus.NewDeleteLeaks in sindi.cpp and sindi_v2.cpp, not touched here
  scripts/linters/check-struct-names.py                  pass, on 74d00a2
  node .github/scripts/check-docs.mjs                    pass, on 74d00a2
```

## Compatibility Impact

- **API/ABI compatibility:** no public API change. The new class and the new virtual are internal.
- **Behavior changes:**
  - `ivf_train_type` values other than `kmeans`, `random`, `e_means`, `kmedoids` and `balanced_kmeans` used to be silently treated as the default and are now rejected with `INVALID_ARGUMENT`, as the issue requires. Serialized indexes only ever store `kmeans`, `random`, `e_means` or `kmedoids`, so loading existing indexes is unaffected.
  - `kmeans`, `random`, `e_means`, `kmedoids` and their defaults are unchanged.
  - Serialized indexes keep their format; an index trained with `balanced_kmeans` loads into any reader not configured for `kmedoids` (main's compatibility check refuses a `kmedoids` reader for an index of any other trainer, and the reverse).

## Performance and Concurrency Impact

- **Performance impact:** none unless `balanced_kmeans` is selected. Measured trade-offs are above. With FP16/BF16 input, a balanced Build into an empty index holds an FP32 copy of its vectors (`4 · n · d` bytes) during the assignment, because the sizes bind all of them.
- **Concurrency/thread-safety impact:** the trainer uses the index's thread pool, and on a worker of that pool it runs inline, as `KMeansCluster` does, so calling it from a pool task cannot wait for itself. Results are deterministic for a given seed regardless of the thread count, and the unit tests check both.

## Documentation Impact

- [ ] No docs update needed
- [x] Updated docs:
  - [x] Other: `docs/docs/{en,zh}/src/`: `indexes/ivf.md`, `resources/cluster_benchmark.md`, `resources/index_parameters.md`, `scenarios/dense_search.md`, `tuning/autotune_and_eval.md`, `SUMMARY.md`; `docs/schemas/ivf.schema.json`, `docs/landing/llms*.txt`, `tools/README.md`

## Risk and Rollback

- Risk level: low. The new code runs only when `ivf_train_type` is `balanced_kmeans`; the other trainers run main's training, build and residual code unchanged. The only behavior change elsewhere is the clearer rejection of unknown trainer names.
- Rollback plan: revert this commit.

## Checklist

- [x] I have linked the relevant issue (required for `kind/bug` and `kind/feature`; see "Linked Issue" above)
- [x] I have added/updated tests for new behavior or bug fixes
- [x] I have considered API compatibility impact
- [x] I have updated docs if behavior/workflow changed
- [x] My commit messages follow project conventions (Conventional Commits, optional `[skip ci]` prefix)

## AI Usage Strategy Report

**Tools.** Claude Code (Anthropic, model `claude-opus-5-5`) as a terminal coding agent. It read the issue and the code base, proposed the design, wrote the implementation, tests, benchmark tool and documentation, and ran every build, test and benchmark, on a 256-core Linux server over SSH, in a local Linux environment and, for macOS, on hosted runners in the fork. I set the goal, the agent worked against the issue's acceptance criteria (exact sizes, no dense `n x k`, `kmeans` unchanged), and I made the decisions on claiming, attribution and submission.

**Strategy.**

1. Cover every acceptance criterion of #2870 with a test, and keep those tests passing through every optimization.
2. Check the agent's code against independent references: an exact Hungarian solver (a different algorithm) for the assignment, the existing `KMeansCluster` for loss and time, and the ground truth of the ann-benchmarks files for recall.
3. Measure before keeping: every optimization was benchmarked on real data (SIFT, GloVe) and on synthetic worst cases, and removed when it did not pay for its complexity.
4. Treat the repository's rules as gates: clang-format-20, clang-tidy-20, the full unit and functional suites, ThreadSanitizer, the Python wheel, a macOS arm64 ASan build, AddressSanitizer, coverage and the docs check.

**How the outputs were verified.**

- Unit tests compare the auction with the exact optimum (Hungarian algorithm on expanded seats) under L2, IP and cosine, and check exact sizes on divisible, not-divisible, skewed and duplicated data, `k == 1`, `k == n`, every invalid argument, a non-increasing loss, bit-identical results on 1 and 8 threads, an allocation peak below a tenth of an `n x k` float matrix, and the two-level, stop and fallback paths, forced through a test-only budget hook.
- IVF parameter, compatibility and partition tests, and functional tests through the public API (L2/IP/cosine x fp32/sq8 x sampled/unsampled training, serialization round trip, unknown trainer rejected).
- Whole suites: on round 5's head, `make test_parallel` (1975 test cases) and a macOS arm64 ASan build with the new tests on it; on round 9's head (rebased on main b25bcbc; round 10 is the same PR code on main 4224994), every test case run alone against main (2264 test cases), ThreadSanitizer, the Python wheel in a clean environment, AddressSanitizer on the trainer and IVF tests, and 99.12% coverage of the added lines; on round 10's head, AddressSanitizer again on the trainer and the IVF unit and functional tests, and on round 11's head (main ac2a8b2) with main's `kmedoids` cases and the bucket datacell tests as well; on round 12's head (main ab6c28e), the same again, with main's #3678 partition cases and the new datacell test; on round 13's head (main 9b3c292), the same once more, with the functional cases in main's new test files; and on round 14's head (main 1ccb762) the same again.
- Every number in the docs and in this PR comes from a seeded build of 55b8035 with the command shown (the last commit, a five-line fix, leaves the mean cost of the IVF assignments unchanged; see the fifth review below); QPS was re-measured pinned to one NUMA node, in both trainer orders, after a first unpinned run gave numbers that did not match the distance counts. One round was thrown away because other jobs on the machine moved an IVF build by 8%; the numbers here come from a shared machine with about 90% of its CPU idle, and QPS is the median of three runs.
- Environment failures were not waved through: on storage that rejects 1 KiB O_DIRECT reads the failing upstream tests were rebuilt and rerun on the base commit and failed in the same assertions, and the suites were then run on storage that accepts those reads, where nothing fails.

**AI suggestions that were rejected, and why.**

- *Greedy assignment* ("each vector to its nearest cluster with a free seat", what many balanced k-means implementations do): simple, but not optimal for the centroids, so the loss can rise between iterations; for the same centroids it costs 1.2% to 15% more than the auction (table above).
- *Exact min-cost flow or the Hungarian algorithm at full size*: optimal, but `O(n^3)` time or a dense `n x k` matrix, which the issue rules out.
- *Speed-ups the agent tried while tuning and that were removed*: price tâtonnement, bulk (Jacobi) bidding rounds, chunked re-scoring, escalating budgets and environment-variable knobs. They broke the epsilon-optimality argument, made results depend on the thread count, or gained too little for their code.
- *A wall-clock limit for the fallback* was considered and not used: bids and re-scored vectors are counted instead, so the path taken does not depend on machine load or thread count.
- *Problems the checks caught*: on a dense Gaussian mixture (262,144 x 128, 4096 clusters) the flat auction first took 770 s, against 54 s for k-means; this led to the counted work bound and the two-level fallback (now 39 s). A formatter run from the wrong working directory reformatted unrelated files on the build server; they were restored and everything was rebuilt and re-tested. A first IVF benchmark run reported a 3x QPS gain that the distance counts did not support; the pinned re-run is what is reported.
- *Problems the automated reviews of this PR found* (fifteen comments in three rounds, from vsag-bot and a maintainer's review agent): a rounding split that kept a vector asking to be scored again without bidding; finite inputs whose float distances overflow and let the fallback seat outside its arrays; a Build of fewer vectors than buckets on a trained model failing; a reuse key that compared the address of a freed training sample, and then the reuse itself, whose labels residual codes were not trained on; copies left without a bucket defaulting to bucket 0; residual codes trained on nearest-bucket residuals; bids that stopped raising prices once those grew far above epsilon; queued tasks outliving their caller's state when the pool refused one; the caller's OpenMP setting left at one thread; float cancellation of small L2 distances far from the origin; and four input checks in the tool. Each was reproduced or confirmed against the previous library where it could be (rounding split: 48 re-scorings and no bid, then 12 bids; price growth: the whole 128-bid budget, then 12 bids; OpenMP: 3 threads became 1, now stay 3; cancellation: the review's example put each vector in the other cluster at mean cost 1, now 0), fixed in a follow-up commit, and covered by a test. One claim made in a reply was wrong and corrected after measuring: the bid step never fires on SIFT, but it still moves results at noise level through floating-point reordering, so the docs were re-measured.
- *Problems found after those reviews*: main's thread-pool change showed that the trainer could deadlock when called from a worker of its own pool (it now runs inline there, and the test hangs without the guard). Reviews of a parallel implementation of this issue raised two points that also applied here: float running sums that stop absorbing small members, and residual codes that do not cover what `Add` encodes. The second was reproduced first: an added copy of a training vector reported a distance of 100 from itself, now about 0; recall@10 on SIFT1M and GloVe with `sq8` residual codes moved by at most 0.003, so this fixes particular distributions, not average recall. A whole-tree clang-tidy run also found a style violation that an earlier run had missed.
- *Problems the fourth review of this PR found*: the extra seats of a count not divisible by `k` were placed by demand before any vector was, so the auction could not repair them (the review's example cost 1000000 instead of 1, reproduced first; on SIFT1M the fix moves the mean cost from 47156.8 to 47151.7); a `k` beyond the `int32_t` labels; truncated `.fvecs` records; a routing slot without a bucket reaching `GetCentroid`. Reviews of the parallel implementation again helped: product quantizers train on a prefix of the rows, so interleaving residuals lost later vectors and appending them lost the nearest-bucket ones, and the rows are now shuffled. One suggestion was declined with numbers: reusing labels between training and Build, which round three removed, would save 2 to 4 s only with residual codes on a base no larger than the sample.
- *Problems the fifth review of this PR found*: the floor on epsilon had an absolute term, so on distances far below 1 the auction stopped after one phase (the review's two-vector example, and data scaled by 1e-6 ended at twice the loss); and the extra-seat refinement of the fourth round ran its second auction on bounds left in the price frame of the first, which a second review agent found as well. That one was reproduced against the exact optimum first: 385 of 120,000 random instances ended above the test tolerance, the worst 104 times over, and the smallest, nine vectors at twice the optimal cost, is now a unit test. On SIFT1M and GloVe it did no measurable harm: from one first assignment, the mean cost is the same with the old and the fixed bounds. main's quantization change added a test next to one of this PR's, and the branch was rebased on it.
- *Problems the sixth review of this PR found*: an `epsilon_ratio` such as 1e308 passed validation, but the tolerances derived from it overflowed, the prices became NaN and the run never settled (the ratio is now refused outside (0, 1]); and the tool's `--json` wrote file names verbatim between quotes. A clang-tidy run over the tool, which the repository's lint does not cover, found four more findings, fixed in their own commit. The branch was rebased on main again (main added a tool next to this PR's in `tools/CMakeLists.txt`). With Actions switched off on the fork, the checks that need a hosted runner were not repeated; the PR says which.
- *Problems the seventh review of this PR found*: with one remembered cluster per vector, or remembered clusters of equal cost, epsilon fell back to the mean cost or to 1 whatever the gaps (the review's example, vectors on centroids 1/1024 apart, cost 20 t^2 instead of 10 t^2); the gap to the bound now sets the scale. The review's example is a test, checked to fail with the previous scale; an older test whose comment relied on the old fallback now says what holds.
- *Rebase onto main c1820f1*: main's `e_means` trainer (#3351) changed the parameter parsing, the partition dispatch, the trainer enum, the cluster build list, the IVF tests and the IVF parameter tables that this PR also changes. Both trainers are kept (balanced k-means moves to enum value 3, which is never stored), the tables follow main's alignment (#3358, #3411), and the merge was checked by running every test case of the rebased head and of main alone and comparing them one by one.
- *Rebase onto main b25bcbc*: main's FP16/BF16 input (#3182) conflicted textually only in `ivf_build.cpp`, but reading it showed three semantic conflicts for this trainer: a null sample pointer, a Build classified in blocks of 256 rows, and residual rows from nearest buckets. They are fixed in one commit; each fix was checked by undoing it alone (the new tests fail), and an A/B run of main and round 9's head on FP16/BF16 input shows the other trainers unchanged.
- *Rebase onto main 4224994*: no conflict, and the PR's changes are byte for byte round 9's (each of the 32 files compared); main's six new commits were read for anything this PR changes or calls, and none touches it. AddressSanitizer ran the trainer and the IVF unit and functional tests again on the new base, with clang-format and clang-tidy; the other results of round 9 carry over.
- *Rebase onto main ac2a8b2*: main's `kmedoids` trainer (#3527) changed the trainer enum, the parsing, `ToJson`, the GNO-IMI and compatibility checks, the partition training and the IVF parameter tables next to this PR's first commit, the only one that conflicted. Both trainers are kept as main intends: balanced k-means moves to enum value 4 (never stored), unknown names are refused after `kmedoids` is parsed and the message lists it, and a test checks that `balanced_kmeans` and `kmedoids` indexes are incompatible both ways, as main's check requires. The other 21 commits applied unchanged; main's 60 new commits were read for anything this PR changes or calls, and AddressSanitizer ran the trainer, the IVF and bucket datacell unit tests and the IVF functional tests, main's `kmedoids` cases included, with clang-format and clang-tidy.
- *Rebase onto main ab6c28e*: main's #3678 split the IVF partition into training, routing and residual components. The agent read the new components before resolving anything and plugged in there instead of re-creating its old hooks: the trainer joins `TrainFlatCentroids`, a `TrainingCapabilities` field replaces its own virtual, and the datacells use this PR's residual rows only for that capability, so the other trainers run main's residual code again; outside its new files, the PR now changes seven existing lines of main. The 22 existing commits kept their messages; the change is one more commit. A new test checks both residual paths with the capability on and off, and reading the IVF docs again found a sentence round 11 had missed: `kmedoids` is the one trainer the compatibility check compares. AddressSanitizer ran the trainer, the IVF and bucket datacell unit tests and the IVF functional tests, with clang-format and clang-tidy.
- *Rebase onto main 9b3c292*: main's #3550 split the functional test file that five of this PR's commits append to. Each of those commits now adds its cases to `tests/index/ivf/test_ivf_training.cpp`, so the history never touches the removed file, and everything else in the PR is unchanged line by line. Because IVF cases draw their sizes from the seed, totals of two runs cannot show that a move lost nothing; the agent compiled round 12's test file against the new library and compared the five cases one by one with the same seed instead. Main's #3709 changes the RaBitQ datacell that the split buckets use, so every call they make into it was read, and AddressSanitizer ran all four test groups again.
- *Rebase onto main 1ccb762*: main rewrote its documentation and added checks for it (a style guide, JSON schemas, parameter truth, compiled snippets, `llms.txt` bundles). The agent read the guide and rewrote this PR's docs for it instead of merging the old text: the IVF page's section went from about 170 to 45 lines, and the measured tables moved to the benchmark page. A script moved the tables commit by commit, so each commit keeps the numbers it had measured. A comparison of every commit shows the code and tests unchanged. One of main's commits (#3730) changed an IVF search file; it was read, and the tests were run again on the new head instead of being carried over.
