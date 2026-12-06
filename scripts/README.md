The `scripts/` directory aggregates helper scripts for setting up CryptDough's dependencies, running experiments, and visualizing results.

Sub-directories:
- `edit-distance/` - everything for the Medusa paper: one directory per figure, the committed measurement data, and the competitor drivers
- `orchestration/` - cluster setup, AWS
- `others/` - miscellaneous helpers
- `plot/` - plotting scripts
- `profiling/` - profiling scripts, including `comm/` (communication and WAN simulation) and `flamegraphs/`
- `release/` - preparing the public release (`scrub_data.py`, `make_snapshot.sh`)
- `setup/` - dependency installation
- `testing/` - test helpers

Top-level scripts:
- `run_experiment.py` – Generic wrapper that compiles and executes a program.

`setup/`:
- `setup.sh` – One-shot installer for CryptDough's external dependencies; calls:
    - `_setup_required.sh` – `apt install` required dependencies
    - `_setup_cryptotools.sh` – fetches and builds cryptoTools
    - `_setup_ntl.sh` – fetches and builds NTL
    - `_setup_libote.sh` – fetches and builds libOTe
    - `_setup_securejoin.sh` – fetches and builds secureJoin
    - `_setup_blaze.sh` – fetches Blaze
- `_update_hostfile.sh` – Updates the hostfile for multi-node runs.

`profiling/`:
- `query-experiments.sh` – Helper for query benchmarks.
- `comm/cluster-wan-sim.sh` – Enables/disables the simulated WAN on a cluster.

`others/`:
- `compare-to.py` – Compares two branches' performance.

`release/`:
- `scrub_data.py` – Removes environment metadata (git state, lab host names, scratch paths) from the committed measurement data. Run it after collecting new data and before committing.
- `make_snapshot.sh` – Exports a commit, minus `export-ignore` paths, as a history-free snapshot for the public repository and Zenodo.
