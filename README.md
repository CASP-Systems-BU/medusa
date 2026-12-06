# Medusa: Fast bit-parallel private edit distance over mixed secret-sharing modes

This repository is the artifact for **Medusa** (USENIX Security 2027), which hosts the two private edit distance protocols described in the paper—Medusa-Viper for one-to-one edit distance and Medusa-Hydra for one-to-many edit distance—together with the two secure data cleaning applications built on it: private data imputation and private schema matching.

> [!NOTE]
> **Artifact evaluators:** This repository is set up for both phases of the 
> artifact evaluation. Start with [Artifact evaluation](#artifact-evaluation), which
> maps the paper's terms to the code, gives a 5-minute example, and lists the command that
> reproduces each claim of the paper.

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
space, are in [`proofs.pdf`](./proofs.pdf).

Everything needed to reproduce Medusa's figures is in
[`scripts/edit-distance/`](./scripts/edit-distance). There is one directory per figure,
each with a `run*.py` that produces the measurements and a `plot.py` that draws
the PDF from the committed JSON in `scripts/edit-distance/data/`.
`scripts/edit-distance/plot_master.py` regenerates every figure at once.

## Table of Contents

- [Artifact evaluation](#artifact-evaluation)
  - [Repository map](#repository-map)
  - [Supported environments](#supported-environments)
  - [Setup](#setup)
  - [5-minute example](#5-minute-example)
  - [Claims and how to reproduce them](#claims-and-how-to-reproduce-them)
- [Quickstart: running an edit distance query](#quickstart-running-an-edit-distance-query)
- [Reproducing Medusa's figures](#reproducing-medusas-figures)
- [Building and running](#building-and-running)
  - [Dependencies](#dependencies)
  - [Single node](#single-node)
  - [Multi-node](#multi-node)
  - [`run_experiment.py`](#run_experimentpy)
  - [Simulated WAN](#simulated-wan)
  - [Tests](#tests)

## Artifact evaluation

### Repository map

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
| Security proofs (§5) | [`proofs.pdf`](./proofs.pdf) |
| Workloads: iDASH, PGP, OpenML, Valentine | `bench/queries/edit-distance/` (`ed_idash`, `ed_pgp`, `ed_openml`, `ed_valentine`) |
| Experiments, data and figures | `scripts/edit-distance/` (one directory per figure; measurements in `scripts/edit-distance/data/`) |

### Supported environments

- **OS:** Ubuntu 24.04 or 22.04, x86-64. The setup scripts install everything else
  (GCC with C++20, CMake, OpenMPI, libsodium; libOTe, cryptoTools, secure-join, NTL 11.6.0
  and Blaze are built at pinned versions by `scripts/setup/setup.sh`).
- **Hardware for reproducing the paper's numbers:** two machines, ideally identical, with at
  least 16 cores and 64 GB of RAM each, on a LAN of 10 Gbps or more, with passwordless
  `sudo` (for `tc` network emulation) and ssh from `node0` to `node1`. The paper used two
  AMD EPYC 9655P machines (96 cores, 256 GB) on a 25 Gbps LAN, with the WAN emulated at
  13 ms RTT and 12 Gbps. Plan for about 50 GB of free disk on `node0`, plus up to 250 GB
  for the malicious SecurED baseline, whose preprocessing files are deleted after each
  configuration.
- **For a functional check only:** one machine (or the Docker image) is enough; both parties
  then run as two local processes.

### Setup

Choose one:

- **CloudLab (recommended for reproducing the numbers).** Create an experiment from the
  profile in [`cloudlab/profile.py`](./cloudlab/profile.py), backed by this repository.
  It allocates two AMD EPYC nodes, `node0` and `node1`, on one LAN; each node installs and
  builds every dependency at boot (about 30-40 minutes) and writes `/local/medusa-ready`
  when done. Work from `node0` in `/local/repository`. The WAN is emulated on the
  experiment LAN by `scripts/profiling/comm/cluster-wan-sim.sh`, which is invoked for you.
- **Docker (functional check).** `docker build -t medusa-ae .` (30-60 minutes), then
  `docker run --rm -it medusa-ae` for both parties in one container, or
  `docker compose up -d && docker compose exec node0 bash` for two containers, `node0` and
  `node1`, that run the cluster scripts unchanged (see
  [`docker-compose.yml`](./docker-compose.yml)). Containers share the host's cores, so
  their runtimes are not comparable with the paper's.
- **Your own machines.** On each node: `./scripts/setup/setup.sh` (set
  `CDOUGH_ENABLE_THP=1` to enable transparent huge pages, as in the paper's runs), and
  `sudo apt install python3-numpy python3-matplotlib python3-pandas python3-scipy
  texlive-latex-recommended texlive-fonts-recommended cm-super dvipng` on `node0` for the
  drivers and figures. Name the machines `node0` and `node1` (or pass `-x <prefix>` /
  set `ED_NODE_PREFIX`). See [Multi-Node](#multi-node) for the cluster details.

The two baselines are separate projects. `scripts/edit-distance/competitors/setup_secured.sh`
(SecurED on MP-SPDZ, for C1) and `.../setup_oblivsm.sh` (Mondal et al.'s stable matching,
for C4) clone them at the commits we measured, next to this repository, and build them.

### 5-minute example

In the Docker container, or in `build/` on any node after setup:

```bash
# Semi-honest Medusa-Viper on two iDASH sequences of length 1000, both parties local.
../scripts/run_experiment.py -p 2 -s same ed_idash -a "-L 1000"
# The same under malicious security (SPDZ2k + authenticated garbling).
../scripts/run_experiment.py -p 5 -s same ed_idash -a "-L 1000"
# Medusa-Hydra: one query against a 1,000-record table.
../scripts/run_experiment.py -p 2 -s same ed_idash -a "-B 1 -R 1000 -C 32 -E 8 -W 32"
```

Each run builds the program for that protocol (a minute or two the first time), runs it,
and checks the secure result against a plaintext oracle: `Edit distance (iDASH)...OK`
means the two agree. On a cluster, replace `-s same` with `-s lan -c nocopy` (or `-s wan`
for the emulated WAN) to run the two parties on `node0` and `node1`. The unit tests for
Medusa's components are `test_yao`, `test_levenshtein`, `test_imputation`,
`test_schema_matching` and `test_distance_cost`, e.g.
`../scripts/run_experiment.py -p 2 -s same test_levenshtein` (also `-p 5`).

### Claims and how to reproduce them

Every claim has one command, run on `node0`:

```bash
scripts/edit-distance/reproduce.sh <quick|full> [C1|C2|...|C7]   # no claim: all of them
```

`full` uses the paper's grids and repetitions; `quick` uses a reduced grid and one
repetition and still shows every trend the claim states. Runs never overwrite the committed
data: each works on a copy in `results/<tier>/data/`, writes its figures to
`results/<tier>/figures/` and its log to `results/<tier>/logs/`, so each new figure can be
compared with the committed one (`scripts/edit-distance/<dir>/<dir>.pdf`, the figure in the
paper). `reproduce.sh <tier> plots` only redraws.

| Claim | Paper | Statement | Full / quick runtime (paper's machines) |
| --- | --- | --- | --- |
| C1 | Fig. 5 | Medusa-Viper is faster than SecurED's garbled-circuit and secret-sharing variants at every input size, under semi-honest and malicious security, in LAN and WAN. | Medusa ~7 h, SecurED ~40 h / ~1.5 h (size 1000 only) |
| C2 | Fig. 6 | Medusa's Myers variant beats the oblivious DP baseline and the unoptimized Myers baseline. | ~13 h / ~1 h (sizes 25, 50) |
| C3 | Table 2 | Ablation: the contribution of each optimization (O1, O2, O3, Yao sharing, system optimizations) for both protocols, both security models, LAN and WAN. | ~20 h / ~1 h (LAN only, plus every step's round count) |
| C4 | Fig. 7 | Schema matching needs 28-759x fewer rounds than Chothia et al. and Mondal et al. and is 11-19x faster with malicious security in WAN, at no cost in bandwidth. | Medusa ~4 h, Mondal et al. ~6 h / ~2 h |
| C5 | Fig. 8 | Imputation's amortized cost per candidate record falls as the candidate set grows (5.9-9.7x over an 8x larger set). | ~5.5 h / ~1.5 h (125 and 1000 records) |
| C6 | Fig. 9 | The Medusa-Viper/Medusa-Hydra crossover moves with input shape, threat model and network; the cost model picks the faster protocol in 125 of 140 configurations and generalizes to a held-out network. | ~26 h plus the network ladder / ~2 h (a 3x2 subgrid) |
| C7 | Table 3 | End-to-end workloads finish in seconds to minutes with semi-honest security; malicious security costs more, most in WAN. | ~36 h / ~1 h (iDASH, Valentine) |

**What to compare, and tolerances.** The claims are about relative performance (which
system wins, by roughly how much, and how that changes with size, threat model and
network), and those are what should hold on other hardware. Absolute runtimes will differ:
WAN runs are dominated by round trips and should land close to the paper's numbers on any
machines, while LAN runs are compute-bound and scale with the core count (the CloudLab nodes
have a third of the paper's cores, so expect LAN runtimes up to about 3x higher). Speedup
factors can move by tens of percent between machines, and repeated WAN runs vary by a few
percent. Bandwidth labels on the figures are deterministic and should match exactly, as
should every round count. For C6, the exact cells the cost model gets wrong depend on the
hardware, since it is fitted to the paper's machines; a refit on new measurements
(`cost-model/fit.py`) should again pick the faster protocol in most cells, with the errors
near the break-even region.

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
`-DTRIPLES=REAL`; the paper's experiments time the online phase with `-DTRIPLES=ZERO`.) Set `CDOUGH_ENABLE_THP=1` to also enable transparent
huge pages system-wide, as in the paper's runs. The experiment drivers and figure scripts
additionally need Python 3 with `numpy`, `matplotlib`, `pandas` and `scipy`, and LaTeX
(the figures render their text with it); see [Setup](#setup).

### Single node

```bash
$ cd <this-repository>
$ ./scripts/setup/setup.sh
$ mkdir -p build && cd build
$ ../scripts/run_experiment.py -p 2 -s same ed_idash -a "-L 1000"
```

`run_experiment.py` configures and builds the program it is asked to run, so there is no
separate build step. To build by hand instead:

```bash
$ cmake .. -DPROTOCOL=2      # 2: semi-honest (ABY + Yao); 5: malicious (SPDZ2k + authenticated garbling)
$ make -j ed-queries         # ed_idash, ed_pgp, ed_openml, ed_valentine
$ make -j tests-only
```

Useful CMake options: `-DTRIPLES=ZERO|DUMMY|REAL` (Beaver triples for 2PC: all-zero, to time
the online phase as in the paper; insecurely generated; or secure), `-DINPUT_OT=LIBOTE|INSECURE`
(the OT that delivers garbled-circuit input labels; libOTe by default), `-DBOOLEAN_ADDER=AUTO|RCA|PPA`,
and `-DNO_X86_SSE=1` on non-x86 machines.

### Multi-node

Distributed runs use two machines named `node0` and `node1` (another prefix can be passed
with `-x <prefix>`, e.g. `-x aux0-` for `aux0-0`/`aux0-1`). Everything is run from `node0`,
which must reach `node1` over ssh without a password; `run_experiment.py` copies each
binary to `node1` before running it.

> [!WARNING]
> SSH access from one computing party to the other breaks the non-collusion assumption of
> MPC. It is only a convenience for experiments; the parties' own connections do not use
> ssh (and do not use TLS).

The CloudLab profile ([`cloudlab/`](./cloudlab)) sets all of this up. On other machines:

```bash
$ cd <this-repository>
$ ./scripts/setup/_update_hostfile.sh -x node -i <ip-0>,<ip-1>   # only if the names do not resolve
$ ./scripts/orchestration/deploy.sh ~/<this-repository> node0 node1
```

`deploy.sh` runs `setup.sh` on every node. Then, in `build/` on `node0`:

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
