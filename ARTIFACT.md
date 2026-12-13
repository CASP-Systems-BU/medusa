# Medusa: artifact evaluation

This file is for the artifact evaluation of **Medusa** (USENIX Security 2027): it covers
the evaluation environment, its setup, a 5-minute example, and the command that reproduces
each claim of the paper. The [README](./README.md) describes the codebase itself, including
a [map from the paper's terms to the code](./README.md#repository-map).

- [Environment](#environment)
- [Setup](#setup)
- [5-minute example](#5-minute-example)
- [Claims and how to reproduce them](#claims-and-how-to-reproduce-them)

## Environment

Medusa's artifact is evaluated on CloudLab, with the two-node profile in
[`cloudlab/profile.py`](./cloudlab/profile.py):

- **Nodes:** two AMD EPYC nodes, `node0` and `node1`, on one LAN (default type `d6515`:
  32 cores, 128 GB, 100 Gbps), running Ubuntu 24.04 (or 22.04). The paper used two AMD
  EPYC 9655P machines (96 cores, 256 GB) on a 25 Gbps LAN, with the WAN emulated at
  13 ms RTT and 12 Gbps.
- **Disk:** about 50 GB on `node0`, plus up to 250 GB for the malicious SecurED baseline,
  whose preprocessing files are deleted after each configuration.

## Setup

Create an experiment from the profile in [`cloudlab/profile.py`](./cloudlab/profile.py),
backed by this repository. Each node installs and builds every dependency at boot (about
30-40 minutes; progress in `/local/logs/medusa-setup.log`) and writes `/local/medusa-ready`
when done. Work from `node0` in `/local/repository`. The WAN is emulated on the experiment
LAN by `scripts/profiling/comm/cluster-wan-sim.sh`, which the experiment drivers invoke
for you.

The two baselines are separate projects. `scripts/edit-distance/competitors/setup_secured.sh`
(SecurED on MP-SPDZ, for C1) and `.../setup_oblivsm.sh` (Mondal et al.'s stable matching,
for C2) clone them at the commits we measured, next to this repository, and build them.

## 5-minute example

In `/local/repository/build` on `node0` (create it with `mkdir -p build`):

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
means the two agree. Replace `-s same` with `-s lan -c nocopy` (or `-s wan` for the
emulated WAN) to run the two parties on `node0` and `node1`. The unit tests for
Medusa's components are `test_yao`, `test_levenshtein`, `test_imputation`,
`test_schema_matching` and `test_distance_cost`, e.g.
`../scripts/run_experiment.py -p 2 -s same test_levenshtein` (also `-p 5`).

## Claims and how to reproduce them

The artifact supports the paper's three main claims, C1-C3. Each has one command, run on
`node0`:

```bash
scripts/edit-distance/reproduce.sh <quick|full> [C1|C2|C3]   # no claim: C1-C3
```

`full` uses the paper's grids and repetitions; `quick` uses a reduced grid and one
repetition and still shows every trend the claim states. Runs never overwrite the committed
data: each works on a copy in `results/<tier>/data/`, writes its figures to
`results/<tier>/figures/` and its log to `results/<tier>/logs/`, so each new figure can be
compared with the committed one (`scripts/edit-distance/<dir>/<dir>.pdf`, the figure in the
paper). `reproduce.sh <tier> plots` only redraws.

| Claim | Paper | Statement | Full / quick runtime (paper's machines) |
| --- | --- | --- | --- |
| C1 | Fig. 5 | Medusa-Viper is faster than SecurED's garbled-circuit and secret-sharing variants at every input size, under semi-honest and malicious security, in LAN and WAN. | Medusa ~7 h, SecurED ~8 h / ~1.5 h (size 1000 only) |
| C2 | Fig. 7 | Schema matching needs 28-759x fewer rounds than Chothia et al. and Mondal et al. and is 11-19x faster with malicious security in WAN, at no cost in bandwidth. | Medusa ~4 h, Mondal et al. ~6 h / ~2 h |
| C3 | Fig. 8 | Imputation's amortized cost per candidate record falls as the candidate set grows (5.9-9.7x over an 8x larger set). | ~5.5 h / ~1.5 h (125 and 1000 records) |

SecurED is measured once per configuration in both tiers, rather than the paper's five
times: its runs are deterministic to within 0.1%, and its WAN runs take hours each.

### Optional experiments

The remaining experiments of the paper are microbenchmarks and appendix results. They are
not needed to check C1-C3, and some take more than a day, but each still has one command:

```bash
scripts/edit-distance/reproduce.sh <quick|full> [S1|S2|S3|S4|optional]   # optional: S1-S4
```

| Experiment | Paper | What it shows | Full / quick runtime (paper's machines) |
| --- | --- | --- | --- |
| S1 | Fig. 6 | Medusa's Myers variant beats the oblivious DP baseline and the unoptimized Myers baseline. | ~13 h / ~1 h (sizes 25, 50) |
| S2 | Table 2 | Ablation: the contribution of each optimization (O1, O2, O3, Yao sharing, system optimizations) for both protocols, both security models, LAN and WAN. | ~20 h / ~1 h (LAN only, plus every step's round count) |
| S3 | Fig. 9 | The Medusa-Viper/Medusa-Hydra crossover moves with input shape, threat model and network; the cost model picks the faster protocol in 125 of 140 configurations and generalizes to a held-out network. | ~26 h plus the network ladder / ~2 h (a 3x2 subgrid) |
| S4 | Table 3 | End-to-end workloads finish in seconds to minutes with semi-honest security; malicious security costs more, most in WAN. | ~36 h / ~1 h (iDASH, Valentine) |

**What to compare, and tolerances.** The claims are about relative performance (which
system wins, by roughly how much, and how that changes with size, threat model and
network), and those are what should hold on other hardware. Absolute runtimes will differ:
WAN runs are dominated by round trips and should land close to the paper's numbers on any
machines, while LAN runs are compute-bound and scale with the core count (the CloudLab nodes
have a third of the paper's cores, so expect LAN runtimes up to about 3x higher). Speedup
factors can move by tens of percent between machines, and repeated WAN runs vary by a few
percent. Bandwidth labels on the figures are deterministic and should match exactly, as
should every round count. For S3, the exact cells the cost model gets wrong depend on the
hardware, since it is fitted to the paper's machines; a refit on new measurements
(`cost-model/fit.py`) should again pick the faster protocol in most cells, with the errors
near the break-even region.
