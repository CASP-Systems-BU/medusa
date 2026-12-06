#!/usr/bin/env python3
"""How far Medusa-Viper and SecurED run from their network lower bound (vector comparison).

Both systems evaluate a garbled Boolean circuit, so a run cannot finish faster than it takes to
put that circuit's garbled material on the wire:

    lower bound  =  A  x  (bytes per AND gate)  /  link bandwidth

- A, the number of AND gates, is counted exactly:
  - Medusa: `gc_and_gates` from the -DCOUNT_CORRELATIONS build
    (data/preprocessing/medusa-counts.json, entries vector/<n>);
  - SecurED: MP-SPDZ's compile-time bit-triple count for the programs that were timed
    (data/preprocessing/secured-compile-requirements.json).
- Bytes per AND, as implemented (both checked against the systems' byte counters):

  | Setting     | Medusa                                    | SecurED (MP-SPDZ)              |
  |-------------|-------------------------------------------|--------------------------------|
  | semi-honest | 32 B (half-gates)                         | 32 B (half-gates, yao-party.x) |
  | malicious   | 120 B (authenticated half-gates: 48 B of  | 1,120 B (BMR, real-bmr-party.x:|
  |             | table, 24 B of masked values, 48 B of     | 9 GF(2^128) multiplications,   |
  |             | MAC-checked openings)                     | 18 inputs, the table opening)  |

  Medusa's dummy authenticated-garbling dealer adds 112 B/AND when it refills its pool inside
  the timed region, as in the paper's runs. That traffic stands in for the offline phase, so it
  is not part of the protocol's bound.
- Bandwidth: the paper's LAN (25 Gbps) and WAN (12 Gbps).

The ratio measured / bound is printed for each n. The measured times are the paper's runs:
Medusa's from data/vector-comparison/secure-edit-distance-*.json, SecurED's from the GC rows of
data/vector-comparison/securED-*.json, as means over the recorded repetitions. These numbers are
not quoted in the paper.

Usage:
    python3 lower_bound.py                          # malicious, WAN
    python3 lower_bound.py --security semihonest --network lan
    python3 lower_bound.py --network lan --json
"""

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ED_DIR = os.path.dirname(HERE)
DATA = os.environ.get("ED_DATA_DIR") or os.path.join(ED_DIR, "data")

SIZES = (1000, 2000, 3000, 4000)
NETWORK_GBPS = {"lan": 25.0, "wan": 12.0}
BYTES_PER_AND = {
    "semihonest": {"medusa": 32, "secured": 32},
    "malicious": {"medusa": 120, "secured": 1120},
}
DEALER_BYTES_PER_AND = 112  # dummy F_Pre refill traffic inside the timed region (not bounded)


def path(*parts):
    return os.path.join(DATA, *parts)


def and_gates():
    """{n: (A_medusa, A_secured)}. Medusa's count is the same in both security models."""
    medusa = {}
    for r in json.load(open(path("preprocessing", "medusa-counts.json")))["results"]:
        if r["label"].startswith("vector/") and r["security"] == "malicious":
            medusa[int(r["label"].split("/")[1])] = r["party0_counts"][0]["gc_and_gates"]
    secured = json.load(open(path("preprocessing", "secured-compile-requirements.json")))["per_n"]
    return {n: (medusa[n], secured[str(n)]["bit_triples"]) for n in SIZES}


def summary_times(file, category, network):
    """{n: mean seconds} from a figure-schema JSON (data/vector-comparison/*.json)."""
    if not os.path.exists(file):
        return {}
    return {r["n"]: r["time_seconds"]["mean"] for r in json.load(open(file))["results"]
            if r["category"] == category and r["network"] == network}


def medusa_times(security, network):
    return summary_times(path("vector-comparison", f"secure-edit-distance-{security}.json"),
                         "ours", network)


def secured_times(security, network):
    return summary_times(path("vector-comparison", f"securED-{security}.json"), "GC", network)


def analyse(security, network):
    bps = NETWORK_GBPS[network] * 1e9 / 8
    per_and = BYTES_PER_AND[security]
    gates = and_gates()
    medusa, secured = medusa_times(security, network), secured_times(security, network)
    rows = []
    for n in SIZES:
        a_m, a_s = gates[n]
        bound_m, bound_s = a_m * per_and["medusa"] / bps, a_s * per_and["secured"] / bps
        row = {"n": n, "and_gates_medusa": a_m, "and_gates_secured": a_s,
               "bound_medusa_s": bound_m, "bound_secured_s": bound_s}
        for name, times, bound in (("medusa", medusa, bound_m), ("secured", secured, bound_s)):
            t = times.get(n)
            row[name] = {"time_s": t, "ratio": t / bound} if t is not None else None
        rows.append(row)
    return {"security": security, "network": network, "bandwidth_gbps": NETWORK_GBPS[network],
            "bytes_per_and": per_and, "rows": rows}


def span(values):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    lo, hi = min(values), max(values)
    return f"{lo:.1f}x" if round(lo, 1) == round(hi, 1) else f"{lo:.1f}-{hi:.1f}x"


def report(res):
    sec, net, b = res["security"], res["network"], res["bytes_per_and"]
    print(f"Network lower bound, {sec}, {net} ({res['bandwidth_gbps']:g} Gbps); "
          f"Medusa {b['medusa']} B/AND, SecurED {b['secured']} B/AND\n")
    head = ("| n | A Medusa | A SecurED | bound Medusa | bound SecurED | Medusa | ratio "
            "| SecurED | ratio |")
    print(head)
    print("|" + "---:|" * (head.count("|") - 1))
    for r in res["rows"]:
        cells = [str(r["n"]), f"{r['and_gates_medusa'] / 1e6:.2f} M",
                 f"{r['and_gates_secured'] / 1e6:.2f} M",
                 f"{r['bound_medusa_s']:.2f} s", f"{r['bound_secured_s']:.2f} s"]
        for name in ("medusa", "secured"):
            m = r[name]
            cells += [f"{m['time_s']:.1f} s", f"{m['ratio']:.2f}x"] if m else ["--", "--"]
        print("| " + " | ".join(cells) + " |")
    print()
    print(f"Medusa:  {span((r['medusa'] or {}).get('ratio') for r in res['rows'])} "
          "of its lower bound")
    print(f"SecurED: {span((r['secured'] or {}).get('ratio') for r in res['rows'])} "
          "of its lower bound")
    if sec == "malicious":
        print(f"\nMedusa's times include the dummy dealer's {DEALER_BYTES_PER_AND} B/AND and its "
              "refill round trips, as in the paper's runs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--security", choices=sorted(BYTES_PER_AND), default="malicious")
    ap.add_argument("--network", choices=sorted(NETWORK_GBPS), default="wan")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args()
    res = analyse(args.security, args.network)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        report(res)


if __name__ == "__main__":
    main()
