# Medusa: Fast bit-parallel private edit distance over mixed secret-sharing modes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25027174.svg)](https://doi.org/10.5281/zenodo.25027174)

This repository is the codebase for **Medusa** (USENIX Security 2027), which hosts the two private edit distance protocols described in the paper—Medusa-Viper for one-to-one edit distance and Medusa-Hydra for one-to-many edit distance—together with the two secure data cleaning applications built on it: private data imputation and private schema matching.

> [!NOTE]
> **Artifact evaluators:** start with [ARTIFACT.md](./ARTIFACT.md), which covers the
> CloudLab setup, a 5-minute example, and the command that reproduces each claim of the
> paper.

Medusa is implemented on top of **CryptDough**, an MPC framework for secure
mixed-workload analytics. Everything outside `bench/queries/edit-distance/`,
`scripts/edit-distance/`, and the Yao/garbled-circuit machinery listed below is from
CryptDough; our contributions are the additions on top of it:

- **Garbled circuits under CryptDough's vectorized execution model** — Yao
  sharing (`include/core/protocols/yao_gc/`, `include/core/containers/y_shared_vector.h`),
  including the pipelined, multi-connection garbled-table transport and the
  authenticated half-gates variant used for malicious security.
- **The Medusa edit distance primitives** (`include/core/math/distance.h`) — the
  vector protocol over Yao shares, the table protocol over Boolean/SPDZ2k
  shares, and the DP and vanilla-Myers baselines they are measured against.
- **The cost model** that chooses between the two protocols
  (`include/core/math/distance_cost.h`).
- **The applications** — private imputation (`include/core/operators/imputation.h`)
  and private schema matching (`include/core/operators/schema_matching.h`).
- **Multi-segment virtual vectors**, extending CryptDough's virtual vector
  mechanism so that concatenation and slicing avoid copying data.

The full security proofs for all four protocols, deferred from the paper for
space, are in the extended version of the paper.

Everything needed to reproduce Medusa's figures is in
[`scripts/edit-distance/`](./scripts/edit-distance). There is one directory per figure,
each with a `run*.py` that produces the measurements and a `plot.py` that draws
the PDF from the committed JSON in `scripts/edit-distance/data/`.
`scripts/edit-distance/plot_master.py` regenerates every figure at once.

## Table of Contents

- [Repository map](#repository-map)
- [Quickstart: running an edit distance query](#quickstart-running-an-edit-distance-query)
- [Reproducing Medusa's figures](#reproducing-medusas-figures)
- [Building and running](#building-and-running)
  - [Dependencies](#dependencies)
  - [Building by hand](#building-by-hand)
  - [Two-node runs](#two-node-runs)
  - [`run_experiment.py`](#run_experimentpy)
  - [Simulated WAN](#simulated-wan)
  - [Tests](#tests)

## Repository map

The paper's names for Medusa's components, and where each lives:

| Paper | Code |
| --- | --- |
| Myers algorithm, MPC-friendly (§3.2: O1 batched equality, O2 lazy score, O3 stacking) | `include/core/math/distance.h` (`-Q` toggles each optimization for the ablation) |
| Medusa-Viper, Protocol 1 (§3.3), one-to-one over Yao shares | `levenshtein_distance(YSharedVector&, YSharedVector&, ...)` and `levenshtein_distance_batched` in `include/core/math/distance.h` |
| Yao sharing, garbling pipeline and sharded transport (§6) | `include/core/protocols/yao_gc/`, `include/core/containers/y_shared_vector.h` |
| Malicious Yao-to-Boolean conversion via daBits (§3.3) | `y2b()` in `include/core/containers/y_shared_vector.h` |
| Medusa-Hydra, Protocol 2 (§3.4), one-to-many over Boolean/SPDZ2k shares | `levenshtein_distance(Table&, ASharedVector&, ...)`, `levenshtein_distance_edabits` and `levenshtein_distance_batched_edabits` in `include/core/math/distance.h` |
| DP and Myers baselines (§7.2) | `levenshtein_distance_naive_baseline`, `levenshtein_distance_myers_baseline` in `include/core/math/distance.h` |
| Π_ED and the cost model (§3.5, Appendix D) | `select_edit_distance_impl` in `include/core/math/distance_cost.h`; coefficients in `distance_cost_coefficients.h`, fitted by `scripts/edit-distance/cost-model/fit.py` |
| Private imputation, Protocol 3 (§4.1) | `impute` in `include/core/operators/imputation.h` |
| Private schema matching, Protocol 4 (§4.2), with opening schedule σ | `match` / `stable_matching` in `include/core/operators/schema_matching.h` |
| Workloads: iDASH, PGP, OpenML, Valentine | `bench/queries/edit-distance/` (`ed_idash`, `ed_pgp`, `ed_openml`, `ed_valentine`) |
| Experiments, data and figures | `scripts/edit-distance/` (one directory per figure; measurements in `scripts/edit-distance/data/`) |

## Quickstart: running an edit distance query

After [building](#building-and-running), every experiment is launched through
[`scripts/run_experiment.py`](./scripts/run_experiment.py), which compiles the
requested program with the right CMake options and then runs it with one process
per party. Run it from the `build` directory.

The four edit distance queries are:

| Program | Dataset | Protocol |
| --- | --- | --- |
| `ed_idash` | iDASH 2016 genomic sequences | Medusa-Viper |
| `ed_pgp` | Personal Genome Project genomes | Medusa-Viper |
| `ed_openml` | OpenML `credit-g` | Imputation |
| `ed_valentine` | Valentine schema-matching benchmark | Schema Matching |

Medusa functions in the two-party setting, so pass `-p 2` (semi-honest, ABY-style
Arithmetic/Boolean sharing plus Yao) or `-p 5` (malicious, SPDZ2k plus
authenticated garbling). `-s same` runs both parties locally as separate
processes.

For example, to compute the edit distance between two iDASH sequences of length
1000, semi-honest, on one machine:

```bash
$ cd build
$ ../scripts/run_experiment.py -p 2 -s same ed_idash -a "-L 1000"
```

The `run_experiment.py` script compiles `ed_idash`, runs it, and prints the stopwatch breakdown followed by the result:

```
[ SW]          Popcount 0.00176329 sec
[ SW]               Sum 6.5e-06    sec
[ SW]             Flush 0.00109212 sec
[=SW]           Overall 0.608965   sec
Edit distance = 21 (expected 21)
Edit distance (iDASH)...OK
```

`ed_idash` verifies its own output against a plaintext oracle, so `OK` means the
secure computation agreed with the cleartext answer. Useful arguments, passed
through with `-a`:

- `-L` sequence length (default 3444, the full sequence)
- `-X` / `-Y` which two sequences to compare
- `-B` benchmark shape: `0` vector/vector, `1` table/query, `2` batched
- `-A` algorithm: `0` naive DP baseline, `1` Myers baseline, `2` Medusa

Repeat under malicious security by switching the protocol:

```bash
$ ../scripts/run_experiment.py -p 5 -s same ed_idash -a "-L 1000"
```

> [!NOTE]
> The iDASH genomic dataset that `ed_idash` and the SecurED comparison read is
> at `bench/queries/edit-distance/data/idash/idash.txt`. `ed_openml`,
> `ed_valentine` and `ed_pgp` download their public datasets on first run
> (OpenML dataset 31, the Valentine benchmark from Zenodo, and the PGP genomic
> dataset from NCBI) into `bench/queries/edit-distance/data/`.

## Reproducing Medusa's figures

Each figure in Medusa has its own directory under
[`scripts/edit-distance/`](./scripts/edit-distance):

| Directory | Figure |
| --- | --- |
| `vector-comparison/` | Medusa-Viper against SecurED |
| `baseline-comparison/` | Medusa against the DP and Myers baselines |
| `ablation/` | the ablation table: each optimization's contribution (`run_additive.py` runs it, `table.py` prints it) |
| `schema-matching/` | private schema matching against three stable-matching baselines |
| `imputation/` | private imputation scalability |
| `size-comparison/` | the Medusa-Viper / Medusa-Hydra trade-off and cost-model accuracy |
| `main/` | the full-workload results table (`run.py` writes `data/main/main.json`) |
| `cost-model/` | fits the analytic cost model and regenerates `include/core/math/distance_cost_coefficients.h` |
| `analysis/` | offline-phase (preprocessing) costs quoted in the text (`preprocessing.py`), and how far Medusa-Viper and SecurED run from their network lower bound (`lower_bound.py`, supplementary), both computed from the committed data |

Every directory keeps its measurements as JSON under
`scripts/edit-distance/data/`, so the figures can be redrawn without re-running
anything:

```bash
$ ./scripts/edit-distance/plot_master.py
```

To take fresh measurements, run the `run*.py` in the corresponding directory;
each one drives `run_experiment.py` and writes back into the same JSON files.

The competitor systems are driven from
[`scripts/edit-distance/competitors/`](./scripts/edit-distance/competitors).
Those scripts operate on checkouts of SecurED and OblivSM that are expected to
sit **next to** this repository rather than inside it:

```
<parent>/
  <this-repo>/
  SecurED/
  OblivSM/
```

Override those locations with `$SECURED_ROOT` and `$OBLIVSM_ROOT` if the
checkouts live elsewhere. `competitors/run_secured.py --security semihonest`
(garbled circuits and secret sharing) and `--security malicious` (the same
programs on MP-SPDZ's malicious BMR protocol) run SecurED and write
`data/vector-comparison/securED-<security>.json`, the file the figure reads,
through `competitors/convert_secured.py`.

## Building and running

### Dependencies

On Ubuntu, [`scripts/setup/setup.sh`](./scripts/setup/setup.sh) installs every dependency,
from `apt` (GCC with C++20, CMake, OpenMPI, libsodium, SQLite, ...) and from source at
pinned versions: libOTe and cryptoTools (oblivious transfer, for the input labels of the
garbled circuits and for Beaver triples), secure-join, NTL 11.6.0 and Blaze. It builds
them inside `build/`, where CMake looks for them, so it can be run from any directory, and
it is idempotent. (secure-join is only needed for 2PC builds with real Beaver triples,
`-DTRIPLES=REAL`; the paper's experiments time the online phase with `-DTRIPLES=ZERO`.)
The experiment drivers and figure scripts
additionally need Python 3 with `numpy`, `matplotlib`, `pandas` and `scipy`, and LaTeX
(the figures render their text with it). The CloudLab profile ([`cloudlab/`](./cloudlab);
see [ARTIFACT.md](./ARTIFACT.md#setup)) runs `setup.sh` on both nodes at boot, with
transparent huge pages enabled as in the paper's runs (`CDOUGH_ENABLE_THP=1`), and installs
the Python packages and LaTeX.

### Building by hand

`run_experiment.py` configures and builds the program it is asked to run, so there is no
separate build step. To build by hand instead, in `build/`:

```bash
$ cmake .. -DPROTOCOL=2      # 2: semi-honest (ABY + Yao); 5: malicious (SPDZ2k + authenticated garbling)
$ make -j ed-queries         # ed_idash, ed_pgp, ed_openml, ed_valentine
$ make -j tests-only
```

Useful CMake options: `-DTRIPLES=ZERO|DUMMY|REAL` (Beaver triples for 2PC: all-zero, to time
the online phase as in the paper; insecurely generated; or secure), `-DINPUT_OT=LIBOTE|INSECURE`
(the OT that delivers garbled-circuit input labels; libOTe by default), and
`-DBOOLEAN_ADDER=AUTO|RCA|PPA`.

### Two-node runs

Distributed runs use two machines named `node0` and `node1` (another prefix can be passed
with `-x <prefix>`, e.g. `-x aux0-` for `aux0-0`/`aux0-1`). Everything is run from `node0`,
which must reach `node1` over ssh without a password; `run_experiment.py` copies each
binary to `node1` before running it.

> [!WARNING]
> SSH access from one computing party to the other breaks the non-collusion assumption of
> MPC. It is only a convenience for experiments; the parties' own connections do not use
> ssh (and do not use TLS).

The CloudLab profile ([`cloudlab/`](./cloudlab)) sets all of this up. In `build/` on `node0`:

```bash
$ ../scripts/run_experiment.py -p 2 -s lan -c nocopy -n 4 -T 16 ed_idash -a "-L 1000"
```

> [!WARNING]
> Different versions of a binary on the two nodes crash in confusing ways; always let
> `run_experiment.py` build and copy it.

### `run_experiment.py`

[`scripts/run_experiment.py`](./scripts/run_experiment.py) compiles a program with the
right CMake options and runs it with one process per party (`-h` lists every option). The
ones Medusa's experiments use:

- `-p` protocol: `2` semi-honest, `5` malicious
- `-s` setting: `same` (both parties on this machine), `lan`, or `wan` (emulated; see below)
- `-c` communicator: `mpi` (default for `same`) or `nocopy` (use it for `lan`/`wan`)
- `-n` communicator threads (`nocopy` only); the drivers use 4 in LAN and -1 in WAN
- `-T` worker threads per party
- `-e` repetitions
- `-y` Beaver triples (`zero`/`dummy`/`real`); default `zero`
- `-a` arguments for the program itself, e.g. `-a "-L 1000"`
- `-m` extra CMake arguments
- `-x` node prefix (default `node`)
- `--wan-rate` / `--wan-delay` netem overrides for `-s wan`
- `--timeout` kill a run that exceeds this many seconds
- `--build-only` build (and copy to the other node), then exit

It records the stopwatch timings of every run in `build/output.json`, which the drivers in
`scripts/edit-distance/` read.

### Simulated WAN

The WAN of the paper (13 ms RTT, 12 Gbps, modeled on a same-region AWS-to-Google-Cloud
interconnect) is emulated with `tc netem` on the link between the two nodes.
[`scripts/profiling/comm/cluster-wan-sim.sh`](./scripts/profiling/comm/cluster-wan-sim.sh)
turns it on and off; it finds the interface from the host names, so it needs no
configuration, and it needs passwordless `sudo`:

```bash
$ ../scripts/profiling/comm/cluster-wan-sim.sh on node1
$ ../scripts/run_experiment.py -p 2 -s wan -c nocopy ed_idash -a "-L 1000"
$ ../scripts/profiling/comm/cluster-wan-sim.sh off node1
```

The experiment drivers do this themselves. `ping node1` confirms the added latency, and
`iperf3` the bandwidth cap.

### Tests

Medusa's components have unit tests, each checked against a plaintext oracle under both
security models:

| Test | Covers |
| --- | --- |
| `test_yao` | Yao sharing, garbling, authenticated garbling (tampered values must abort), and the Yao-to-Boolean conversion |
| `test_levenshtein` | Medusa-Viper, Medusa-Hydra (including records of different lengths), the baselines, and every ablation setting |
| `test_imputation` | private imputation |
| `test_schema_matching` | private schema matching, under every opening schedule |
| `test_distance_cost` | the cost model's choices |

```bash
$ ../scripts/run_experiment.py -p 2 -s same test_levenshtein
$ ../scripts/run_experiment.py -p 5 -s same test_levenshtein
```

`../scripts/testing/run_multithreaded_test.sh <protocol> <threads>` runs the whole suite.
