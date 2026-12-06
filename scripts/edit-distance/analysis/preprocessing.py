#!/usr/bin/env python3
"""Offline (preprocessing) cost of every Medusa experiment and of SecurED, from the committed counts.

Neither Medusa nor SecurED times its offline phase:
- Medusa's correlations come from dummy generators: Beaver triples and permutation correlations
  in the semi-honest build; SPDZ2k triples, randoms, masks and edaBits, and the authenticated
  garbling dealer (F_Pre), in the malicious build.
- SecurED's malicious runs (real-bmr-party.x -F) read pre-generated material from disk.

This script prices what each run consumes. It does not measure an offline phase.

Counts:
- Medusa: one LAN pass of a -DCOUNT_CORRELATIONS build over every configuration
  (data/preprocessing/medusa-counts.json, party 0's counters; written by run_counting.py).
- SecurED: MP-SPDZ's compile-time requirements of the timed programs; one bit triple is one AND
  gate (data/preprocessing/secured-compile-requirements.json).

Unit costs are offline bytes for 2 parties. They are computed from the formulas in MP-SPDZ
0.4.3's Compiler/cost.py (ot_cost = 64, spdz2k_sec = 64), with l the word length in bytes:
- semi2k ring triple: N(N-1) * l * (ot_cost + 8l), i.e. 2,048 B at 64 bits;
- semi2k bit triple: 1/64 of a 64-bit ring triple (cost.py prices bit triples as a fraction of
  a ring multiplication), i.e. 32 B;
- OT: ot_cost = 64 B;
- SPDZ2k triple (k = s = 64): the 'spdz2k' variable entry, 33,792 B;
- SPDZ2k input mask: (N-1) * 2 * ot_cost * l = 1,024 B; random: N masks = 2,048 B;
- SPDZ2k random bit (one per edaBit bit): priced as a square, i.e. as a triple. This is an
  upper estimate; dedicated edaBit protocols are cheaper;
- MASCOT GF(2^128) triple: the 'mascot' entry at l = 16, 38,912 B; input: 2,048 B;
- BMR per AND gate (BMR/RealGarbleWire.hpp): 1 + 4N = 9 triples and (1 + 4N)N = 18 inputs,
  387,072 B;
- authenticated garbling F_Pre per AND (not in MP-SPDZ): one authenticated AND triple. The
  published range is (5*rho + 1) bits with rho = 40, i.e. 25.125 B, down to 2 bits (0.25 B).
  The upper figure is used for every total below.
Permutation correlations (shuffles) are counted, not priced: MP-SPDZ has no entry for them.

Offline time is offline bytes / link bandwidth on the paper's two networks, LAN (25 Gbps) and
WAN (12 Gbps, 13 ms RTT). This is a communication lower bound; generator compute is not included.
It is compared with the measured malicious online time of the same configuration on the same
network, from the paper's runs:
- Medusa: data/main/main.json (full workloads), data/vector-comparison/ (vector comparison) and
  data/imputation/imputation-malicious-{lan,wan}.json (imputation), timed as in the paper;
- SecurED: the BMR rows of data/vector-comparison/securED-malicious.json.

Usage:
    python3 preprocessing.py            # headline numbers, then the full tables
    python3 preprocessing.py --check    # also compare with data/preprocessing/offline-estimates.json
    python3 preprocessing.py --json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ED_DIR = os.path.dirname(HERE)
DATA = os.environ.get("ED_DATA_DIR") or os.path.join(ED_DIR, "data")

N_PARTIES = 2
OT_COST = 64
SPDZ2K_SEC = 64
RHO = 40
NETWORK_GBPS = {"lan": 25.0, "wan": 12.0}  # the paper's networks
SIZES = (1000, 2000, 3000, 4000)
IMPUTATION_SIZES = (125, 250, 500, 1000)
WORKLOADS = {"idash": "main/ed_idash", "pgp": "main/ed_pgp", "openml": "main/ed_openml",
             "valentine": "main/ed_valentine"}


# --- unit costs (MP-SPDZ 0.4.3 Compiler/cost.py) ------------------------------------------------

def semi_triple(l, n=N_PARTIES):
    return n * (n - 1) * l * (OT_COST + 8 * l)


def mascot_triple(l, n=N_PARTIES):
    return n * (n - 1) * l * (3 * OT_COST + 64 * l)


def spdz2k_triple(l, n=N_PARTIES, s=SPDZ2K_SEC):
    return n * (n - 1) * (OT_COST * (2 * l + 4 * s // 8)
                          + (l + s // 8) * (4 * s + 2 * l * 8)
                          + 5 * (l + 2 * s // 8) * s)


def mascot_spdz2k_input(l, n=N_PARTIES):
    return (n - 1) * OT_COST * 2 * l


UNIT = {
    "semi2k_ring_triple_64": semi_triple(8),
    "semi2k_bit_triple": semi_triple(8) / 64,
    "ot": OT_COST,
    "spdz2k_triple": spdz2k_triple(8),
    "spdz2k_mask": mascot_spdz2k_input(8),
    "spdz2k_random": N_PARTIES * mascot_spdz2k_input(8),
    "spdz2k_bit": spdz2k_triple(8),
    "mascot_gf2_128_triple": mascot_triple(16),
    "mascot_gf2_128_input": mascot_spdz2k_input(16),
}
BMR_TRIPLES_PER_AND = 1 + 4 * N_PARTIES
BMR_INPUTS_PER_AND = (1 + 4 * N_PARTIES) * N_PARTIES
UNIT["bmr_per_and"] = (BMR_TRIPLES_PER_AND * UNIT["mascot_gf2_128_triple"]
                       + BMR_INPUTS_PER_AND * UNIT["mascot_gf2_128_input"])
FPRE = {"5rho+1 bits (rho=40)": (5 * RHO + 1) / 8, "2 bits": 2 / 8}
FPRE_UPPER = "5rho+1 bits (rho=40)"


# --- data -----------------------------------------------------------------------------------------

def path(*parts):
    return os.path.join(DATA, *parts)


def load_counts():
    """{(label, security): counters of party 0}."""
    out = {}
    for r in json.load(open(path("preprocessing", "medusa-counts.json")))["results"]:
        if r.get("returncode") == 0 and r.get("party0_counts"):
            out[(r["label"], r["security"])] = r["party0_counts"][0]
    return out


def offline_bytes(c):
    """MP-SPDZ-model offline bytes of one run's counters, by component (F_Pre separately)."""
    parts = {}
    if c.get("bool_triple_bits"):
        parts["bit triples"] = c["bool_triple_bits"] * UNIT["semi2k_bit_triple"]
    if c.get("arith_triples"):
        # The counter records the triple count and total bits; widths are uniform per run.
        l = c["arith_triple_bits"] / c["arith_triples"] / 8
        parts["ring triples"] = c["arith_triples"] * semi_triple(l)
    if c.get("ot_chosen"):
        parts["OTs"] = c["ot_chosen"] * UNIT["ot"]
    if c.get("auth_triples"):
        parts["SPDZ2k triples"] = c["auth_triples"] * UNIT["spdz2k_triple"]
    if c.get("auth_randoms"):
        parts["SPDZ2k randoms"] = c["auth_randoms"] * UNIT["spdz2k_random"]
    if c.get("auth_masks"):
        parts["SPDZ2k input masks"] = c["auth_masks"] * UNIT["spdz2k_mask"]
    if c.get("edabit_bits"):
        parts["edaBit bits"] = c["edabit_bits"] * UNIT["spdz2k_bit"]
    fpre = None
    if c.get("gc_auth_bits"):
        fpre = {k: c["gc_and_gates"] * v for k, v in FPRE.items()}
    return parts, fpre


def total_offline(c):
    parts, fpre = offline_bytes(c)
    return sum(parts.values()) + (fpre[FPRE_UPPER] if fpre else 0.0)


def secured_and_gates():
    per_n = json.load(open(path("preprocessing", "secured-compile-requirements.json")))["per_n"]
    return {n: per_n[str(n)]["bit_triples"] for n in SIZES}


def read_concatenated(file):
    """Objects of a file that holds several JSON documents back to back (raw output.json)."""
    text, dec, i, out = open(file).read(), json.JSONDecoder(), 0, []
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        obj, i = dec.raw_decode(text, i)
        out.append(obj)
    return out


def online_times():
    """{(config, network): mean seconds}, malicious, on the paper's networks."""
    t = {}
    for wl, by_sec in json.load(open(path("main", "main.json")))["results"].items():
        for net, cell in by_sec.get("malicious", {}).items():
            if net in NETWORK_GBPS:
                t[(WORKLOADS[wl], net)] = cell["time_seconds"]["mean"]
    for r in json.load(open(path("vector-comparison",
                                 "secure-edit-distance-malicious.json")))["results"]:
        if r["category"] == "ours" and r["network"] in NETWORK_GBPS:
            t[(f"vector/{r['n']}", r["network"])] = r["time_seconds"]["mean"]
    for net in NETWORK_GBPS:
        for obj in read_concatenated(path("imputation", f"imputation-malicious-{net}.json")):
            args = obj["config"]["exp_args"]
            t[(f"imputation/{args[args.index('-M') + 1]}", net)] = \
                obj["aggregated_data"]["Overall"]["mean"]
    for r in json.load(open(path("vector-comparison", "securED-malicious.json")))["results"]:
        if r["category"] == "GC" and r["network"] in NETWORK_GBPS:
            t[(f"securED/{r['n']}", r["network"])] = r["time_seconds"]["mean"]
    return t


# --- analysis -------------------------------------------------------------------------------------

def seconds(nbytes, network):
    return nbytes / (NETWORK_GBPS[network] * 1e9 / 8)


def analyse():
    counts = load_counts()
    a_s = secured_and_gates()
    online = online_times()

    experiments = []
    for (label, sec), c in counts.items():
        parts, fpre = offline_bytes(c)
        experiments.append({"experiment": label, "security": sec, "counts":
                            {k: v for k, v in c.items() if isinstance(v, int) and v
                             and k not in ("pid",)},
                            "offline_bytes_mpspdz_model": sum(parts.values()),
                            "breakdown_bytes": parts, "fpre_bytes": fpre,
                            "perm_elems": c.get("perm_elems", 0)})

    vector = []
    for n in SIZES:
        ours = counts[(f"vector/{n}", "malicious")]
        ours_b = {k: ours["gc_and_gates"] * v for k, v in FPRE.items()}
        theirs = a_s[n] * UNIT["bmr_per_and"]
        vector.append({"n": n, "and_gates_medusa": ours["gc_and_gates"],
                       "and_gates_secured": a_s[n], "medusa_fpre_bytes": ours_b,
                       "secured_bmr_bytes": theirs,
                       "ratio_secured_over_medusa": {k: theirs / v for k, v in ours_b.items()}})

    # Offline vs online, malicious.
    configs = [("Viper", label) for label in ("main/ed_idash", "main/ed_pgp")]
    configs += [("Viper", f"vector/{n}") for n in SIZES]
    configs += [("Hydra", "main/ed_openml"), ("Hydra", "main/ed_valentine")]
    configs += [("Hydra", f"imputation/{r}") for r in IMPUTATION_SIZES]
    configs += [("SecurED BMR", f"securED/{n}") for n in SIZES]
    ratios = []
    for kind, label in configs:
        if kind == "SecurED BMR":
            off = a_s[int(label.split("/")[1])] * UNIT["bmr_per_and"]
        else:
            off = total_offline(counts[(label, "malicious")])
        for net in NETWORK_GBPS:
            t = online.get((label, net))
            if t is not None:
                ratios.append({"system": kind, "config": label, "network": net,
                               "offline_bytes": off, "offline_s": seconds(off, net),
                               "online_s": t, "offline_over_online": seconds(off, net) / t})

    # Headline numbers.
    viper = [(c["gc_and_gates"], label) for (label, sec), c in counts.items()
             if sec == "malicious" and c.get("gc_auth_bits")]
    largest_ands, largest = max(viper)
    largest_bytes = largest_ands * FPRE[FPRE_UPPER]
    hydra_1000 = total_offline(counts[("imputation/1000", "malicious")])

    def span(system, net):
        xs = [r["offline_over_online"] for r in ratios
              if r["system"] == system and r["network"] == net]
        return (min(xs), max(xs)) if xs else None
    headline = {
        "fpre_bytes_per_and": FPRE[FPRE_UPPER],
        "largest_viper_workload": largest, "largest_viper_and_gates": largest_ands,
        "largest_viper_offline_bytes": largest_bytes,
        "largest_viper_offline_s": {net: seconds(largest_bytes, net) for net in NETWORK_GBPS},
        "secured_bmr_bytes_per_and": UNIT["bmr_per_and"],
        "hydra_imputation_1000_offline_bytes": hydra_1000,
        "offline_over_online": {net: {k: span(k, net) for k in ("Viper", "Hydra", "SecurED BMR")}
                                for net in NETWORK_GBPS},
    }
    return {"unit_costs_bytes": dict(UNIT, fpre_per_and=FPRE), "headline": headline,
            "per_experiment": experiments, "viper_vs_secured": vector,
            "offline_vs_online": ratios}


# --- report ---------------------------------------------------------------------------------------

def fmt_bytes(b):
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= scale:
            return f"{b / scale:,.{1 if b / scale >= 100 else 2}f} {unit}"
    return f"{b:,.2f} B"


def fmt_s(s):
    if s >= 86400:
        return f"{s / 86400:.1f} d"
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.1f} s"


def report(res):
    h, u = res["headline"], res["unit_costs_bytes"]
    print("## Headline numbers\n")
    print(f"- Authenticated garbling F_Pre: {h['fpre_bytes_per_and']:.3f} B per AND gate "
          f"(one authenticated AND triple, 5*rho+1 bits, rho = {RHO}).")
    print(f"- Largest malicious Viper workload ({h['largest_viper_workload']}, "
          f"{h['largest_viper_and_gates'] / 1e9:.2f} G ANDs): "
          f"{fmt_bytes(h['largest_viper_offline_bytes'])}, "
          + " / ".join(f"{fmt_s(h['largest_viper_offline_s'][n])} at {g:g} Gbps ({n.upper()})"
                       for n, g in NETWORK_GBPS.items()) + ".")
    print(f"- SecurED (BMR): {u['bmr_per_and']:,} B ≈ {u['bmr_per_and'] / 1e3:.0f} KB per AND "
          f"gate ({BMR_TRIPLES_PER_AND} MASCOT triples + {BMR_INPUTS_PER_AND} inputs).")
    print(f"- Malicious Hydra, imputation |T| = 1000: "
          f"{fmt_bytes(h['hydra_imputation_1000_offline_bytes'])} (MP-SPDZ model; edaBit bits "
          "priced as squares, an upper estimate).")
    for net, spans in h["offline_over_online"].items():
        print(f"- Offline / online on {net.upper()}: " + "; ".join(
            f"{k} {lo:,.3g}-{hi:,.3g}" for k, v in spans.items() if v for lo, hi in [v]) + ".")

    print("\n## Unit costs (bytes, 2 parties)\n")
    for k, v in u.items():
        if k == "fpre_per_and":
            v = ", ".join(f"{name}: {b:g}" for name, b in v.items())
        print(f"- {k}: {v:,}" if isinstance(v, (int, float)) else f"- {k}: {v}")

    print("\n## Offline bytes per Medusa run\n")
    print("| Experiment | Security | MP-SPDZ model | F_Pre (25 B / 2 bits) | Breakdown |")
    print("|---|---|---:|---:|---|")
    for e in sorted(res["per_experiment"], key=lambda e: (e["security"] != "semihonest",
                                                          e["experiment"])):
        fpre = e["fpre_bytes"]
        fp = f"{fmt_bytes(fpre[FPRE_UPPER])} / {fmt_bytes(fpre['2 bits'])}" if fpre else "--"
        parts = ", ".join(f"{k} {fmt_bytes(v)}" for k, v in e["breakdown_bytes"].items()
                          if v >= 1e6)
        if e["perm_elems"]:
            parts += (", " if parts else "") + f"{e['perm_elems']:,} perm. elements (unpriced)"
        print(f"| {e['experiment']} | {e['security']} | "
              f"{fmt_bytes(e['offline_bytes_mpspdz_model']) if e['offline_bytes_mpspdz_model'] else '0'} "
              f"| {fp} | {parts} |")

    print("\n## Viper vs SecurED, malicious vector comparison\n")
    print("| n | ANDs Medusa | ANDs SecurED | SecurED BMR | Medusa F_Pre 25 B | 2 bits "
          "| SecurED / Medusa |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for v in res["viper_vs_secured"]:
        m = v["medusa_fpre_bytes"]
        print(f"| {v['n']} | {v['and_gates_medusa'] / 1e6:.1f} M | "
              f"{v['and_gates_secured'] / 1e6:.1f} M | {fmt_bytes(v['secured_bmr_bytes'])} | "
              f"{fmt_bytes(m[FPRE_UPPER])} | {fmt_bytes(m['2 bits'])} | "
              f"{v['ratio_secured_over_medusa'][FPRE_UPPER]:,.0f}x |")

    print("\n## Offline (estimated, bytes / bandwidth) vs online (measured), malicious\n")
    print("| System | Config | Network | Offline | Offline time | Online | Offline / online |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in res["offline_vs_online"]:
        print(f"| {r['system']} | {r['config']} | {r['network']} | "
              f"{fmt_bytes(r['offline_bytes'])} | {fmt_s(r['offline_s'])} | "
              f"{fmt_s(r['online_s'])} | {r['offline_over_online']:,.2f} |")


def check(res):
    """Compare per-experiment totals with the committed estimates (GB, 3 decimals)."""
    ref = json.load(open(path("preprocessing", "offline-estimates.json")))
    want = {(e["experiment"], e["security"]): e for e in ref["per_experiment"]}
    worst = 0.0
    for e in res["per_experiment"]:
        r = want.get((e["experiment"], e["security"]))
        if r is None:
            continue
        got = e["offline_bytes_mpspdz_model"] / 1e9
        worst = max(worst, abs(got - r["offline_GB_mpspdz_model"]))
        if r.get("fpre_GB_range"):
            worst = max(worst, abs(e["fpre_bytes"][FPRE_UPPER] / 1e9
                                   - r["fpre_GB_range"][FPRE_UPPER]))
    for k, v in ref["unit_costs_bytes"].items():
        if k in res["unit_costs_bytes"] and res["unit_costs_bytes"][k] != v:
            print(f"unit cost {k}: {res['unit_costs_bytes'][k]} != {v}")
    print(f"\nCheck against offline-estimates.json: largest difference {worst:.4f} GB")
    return worst < 0.002


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--check", action="store_true",
                    help="compare with data/preprocessing/offline-estimates.json")
    args = ap.parse_args()
    res = analyse()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        report(res)
    if args.check and not check(res):
        sys.exit(1)


if __name__ == "__main__":
    main()
