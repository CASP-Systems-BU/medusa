#!/usr/bin/env python3
"""OblivSM stable-matching benchmark across a two-node cluster.

This is the driver for the RAM-model stable-matching baseline of the
schema-matching experiment. It operates on an OblivSM checkout, which is
expected to sit *next to* this repository rather than inside it:

    <parent>/
      <this-repo>/scripts/edit-distance/competitors/run_oblivsm.py
      OblivSM/

Override that location with $OBLIVSM_ROOT if the checkout lives elsewhere.

Compares the four stable-matching circuits in OblivSM's programs/ over four
categories:

    semi2k LAN   (semi-honest, ring Z_2^64)    spdz2k LAN   (malicious, ring Z_2^64)
    semi2k WAN   (semi-honest, ring Z_2^64)    spdz2k WAN   (malicious, ring Z_2^64)

The set size defaults to 32, which is what the schema-matching comparison
needs. lookup.mpc's masked-index reveal admits only power-of-two set sizes, and
everything the circuit does is at least cubic in n, so running the pair's full
51 columns would mean padding up to 64 and measuring this baseline on a quarter
more participants than the approaches it is compared against. Thirty-two is the
largest power of two the pair holds outright: no padding, and the same real
columns everything else runs on.

LAN is the cluster's own link. WAN is emulated with tc/netem at 12Gbit and
6.5ms per link -- 13ms RTT -- applied symmetrically on both nodes, matching
scripts/profiling/comm/wan-sim.py so the numbers are comparable to the
edit-distance schema-matching results.

Run this ON node0, which plays party 0 locally and reaches party 1 over ssh:

    ./run_oblivsm.py                # full 4 programs x 2 protocols x 2 networks
    ./run_oblivsm.py --dry-run      # print every command without touching anything
    ./run_oblivsm.py --check        # toolchain/ssh/sudo preflight only
    ./run_oblivsm.py --setup-only   # build here and on the peer, then stop
    ./run_oblivsm.py --programs oram --networks lan
    ./run_oblivsm.py --peer node1 --advertise-host node0

The OblivSM checkout is party 0's working tree; nothing is deployed to it. The
peer gets a copy of the tree at --peer-dir. Results land in OblivSM's results/
as results.json, and the per-configuration sidecars are written straight into
this repository's schema-matching data directory, in the schema that
scripts/edit-distance/data_loader.py expects. Time, rounds and bandwidth all
come from the MP-SPDZ virtual machine's own accounting.
"""

import argparse
import json
import os

import re
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# This script lives in <repo>/scripts/edit-distance/competitors/. The OblivSM
# checkout it drives is a sibling of the repository, one level further up.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
ROOT = Path(os.environ.get("OBLIVSM_ROOT", REPO_ROOT.parent / "OblivSM")).expanduser()

MPSPDZ_LOCAL = ROOT / "third_party" / "MP-SPDZ"
PROGRAMS_DIR = ROOT / "programs"
TOOLS_DIR = ROOT / "tools"
RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"

# Sidecars go directly into the plotting scripts' data directory.
SIDECAR_DIR = Path(os.environ.get("ED_DATA_ROOT") or REPO_ROOT / "scripts" / "edit-distance" / "data") / "schema-matching"

sys.path.insert(0, str(TOOLS_DIR))

# --------------------------------------------------------------------------
# Experiment catalogue
# --------------------------------------------------------------------------

# Both are two-party dishonest-majority over Z_2^64, so semi2k -> spdz2k is a
# clean semi-honest/malicious comparison: same domain, same circuits, same
# bytecode shape. Only the sharing and preprocessing change.
PROTOCOLS = {
    "semi2k": {
        "binary": "semi2k-party.x",
        "security": "semihonest",
        "domain": "ring Z_2^64",
        "note": "OT-based semi-honest SPDZ2k",
    },
    "spdz2k": {
        "binary": "spdz2k-party.x",
        "security": "malicious",
        "domain": "ring Z_2^64",
        "note": "SPDZ2k with MACs and sacrifice",
    },
}

PROGRAMS = {
    "naive": "Fully data-oblivious linear scan, n outer iterations, no reveals",
    "optimized": "Linear scan with an early exit once every suitor is matched",
    "lookup": "Permutation-matrix lookup tables (n must be a power of two)",
    "oram": "OptimalORAM-backed oblivious array and matrix access",
}

# WAN emulation, matching scripts/comm/wan-sim.py (AWS-GCP interconnect model).
WAN_RATE = "12Gbit"
WAN_DELAY_PER_LINK = "6.5ms"   # RTT is twice this: 13ms

NETWORKS = ("lan", "wan")

# Pre-generated ("fake") preprocessing. MP-SPDZ normally produces its own
# correlated randomness during the run, so its Time= figure includes the offline
# phase; our schema-matching numbers are measured with ZERO triples and
# exclude it. Generating the material up front with Fake-Offline.x and running
# the virtual machine with -F puts the two on the same footing: what is left is
# the online phase alone. Both are insecure by construction and are a
# benchmarking device, not a protocol.
FAKE_OFFLINE = "Fake-Offline.x"
# Both protocols live in Z_2^64; -Z selects SPDZ2k-style generation, which
# covers the ring domain both share.
FAKE_PREP_RING_BITS = 64

DEFAULT_PEER = "node1"          # this machine is party 0; the peer is party 1
DEFAULT_PEER_DIR = "~/OblivSM"
# The largest power of two the Valentine pair holds outright; see the module
# docstring. The three timeouts are budgets rather than expectations: at this
# size the compiler unrolls a cubic amount of work, the preprocessing it then
# asks for grows with it, and a malicious WAN run is tens of minutes.
DEFAULT_N = 32
COMPILE_TIMEOUT = 28800
PREP_TIMEOUT = 14400
RUN_TIMEOUT = 10800
# How many of those participants are real Valentine columns -- all of them, at
# this size -- and the name-length cap the distances are computed under: -N 32
# -L 45 in ed_valentine, 45 being the longest column name in the slice, so no
# name is truncated.
DEFAULT_COLUMNS = 32
DEFAULT_NAME_CAP = 45
VALENTINE_MAPPING = (REPO_ROOT / "bench" / "queries" / "edit-distance" / "data"
                     / "valentine" / "Valentine-datasets" / "OpenData" / "Unionable"
                     / "miller2_horizontal_50_ac3_ev"
                     / "miller2_horizontal_50_ac3_ev_mapping.json")
DEFAULT_REPEAT = 5             # matches REPETITIONS in schema-matching/run.py

APT_PACKAGES = [
    "automake", "build-essential", "clang", "cmake", "git",
    "libboost-dev", "libboost-filesystem-dev", "libboost-iostreams-dev",
    "libboost-thread-dev", "libgmp-dev", "libntl-dev", "libsodium-dev",
    "libssl-dev", "libtool", "python3", "iproute2",
]

# --------------------------------------------------------------------------
# MP-SPDZ virtual-machine output formats (0.4.x, all on stderr)
#   Processor/BaseMachine.cpp:242  Time = <s> seconds
#   Processor/BaseMachine.cpp:403  Data sent = <mb> MB in ~<n> rounds (party <i> only...)
#   Processor/BaseMachine.cpp:351  Global data sent = <mb> MB (all parties)
#   Processor/BaseMachine.cpp:236  The following benchmarks are (in|ex)cluding preprocessing
# --------------------------------------------------------------------------

RE_TIME = re.compile(r"^Time = ([0-9.eE+-]+) seconds", re.M)
RE_DATA = re.compile(r"^Data sent = ([0-9.eE+-]+) MB in ~(\d+) rounds", re.M)
RE_GLOBAL = re.compile(r"^Global data sent = ([0-9.eE+-]+) MB", re.M)
RE_PREP = re.compile(r"^The following benchmarks are (in|ex)cluding preprocessing", re.M)
RE_PING = re.compile(r"min/avg/max\S* = [\d.]+/([\d.]+)/")


class Fail(Exception):
    """Fatal, user-actionable problem."""


VERBOSE = False


def say(msg):
    print("==> %s" % msg, flush=True)


def step(msg):
    print("    %s" % msg, flush=True)


def warn(msg):
    print("WARNING: %s" % msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Remote execution
# --------------------------------------------------------------------------

class Node:
    """One compute node. Party 0 is this machine; party 1 is reached over ssh.

    Both are driven through the same interface so callers never branch on
    locality, and so --dry-run has a single place to intercept.
    """

    SSH_OPTS = [
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
    ]

    # base_dir is interpolated into remote shell commands unquoted so a leading
    # ~ expands there. Everything else is quoted, so restrict it to characters
    # that cannot start a new command or a substitution.
    SAFE_DIR = re.compile(r"^[~/][\w./~-]*$")

    def __init__(self, name, base_dir, local, dry_run=False):
        if not local and not self.SAFE_DIR.match(str(base_dir)):
            raise Fail("--peer-dir must be an absolute or ~-relative path made "
                       "of letters, digits, '.', '_', '-' and '/': %r" % base_dir)
        self.name = name
        self.base_dir = str(base_dir).rstrip("/")
        self.local = local
        self.dry_run = dry_run

    def __repr__(self):
        return "<Node %s %s>" % (self.name, "local" if self.local else "ssh")

    @property
    def tag(self):
        return "%s%s" % (self.name, "" if self.local else " (ssh)")

    @property
    def mpspdz_dir(self):
        return "%s/third_party/MP-SPDZ" % self.base_dir

    def in_mpspdz(self, command):
        return "cd %s && %s" % (self.mpspdz_dir, command)

    def argv(self, command):
        if self.local:
            return ["bash", "-lc", command]
        return ["ssh"] + self.SSH_OPTS + [self.name, command]

    def run(self, command, check=True, timeout=None, label=None):
        argv = self.argv(command)
        if VERBOSE or self.dry_run:
            print("    [%s] %s" % (self.name, command), flush=True)
        if self.dry_run:
            return subprocess.CompletedProcess(argv, 0, "", "")
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        if check and proc.returncode != 0:
            raise Fail("Command failed on %s (rc=%d)%s:\n  %s\n%s"
                       % (self.name, proc.returncode,
                          " during %s" % label if label else "",
                          command, (proc.stderr or "").strip()[-1500:]))
        return proc

    def popen(self, command):
        argv = self.argv(command)
        if VERBOSE or self.dry_run:
            print("    [%s &] %s" % (self.name, command), flush=True)
        if self.dry_run:
            return None
        return subprocess.Popen(argv, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def put(self, src, dest, exclude=(), delete=False):
        """Copy from this machine (party 0's host) onto this node.

        `delete` mirrors removals, which matters for the bytecode directory:
        each protocol compiles a different set of .bc files, and a stale one
        left from the previous protocol must not survive into the next run.
        """
        src = str(src)
        if Path(src).is_dir() and not src.endswith("/"):
            src += "/"
        if self.local:
            # Same filesystem: a local rsync still honours --exclude/--delete,
            # and falls back to cp when rsync is absent.
            if _have("rsync"):
                argv = ["rsync", "-a"]
            else:
                if delete:
                    raise Fail("rsync is required to mirror %s with deletion" % src)
                argv = ["cp", "-R"]
        elif _have("rsync"):
            argv = ["rsync", "-az", "--partial",
                    "-e", " ".join(["ssh"] + self.SSH_OPTS)]
        else:
            if delete:
                raise Fail("rsync is required to mirror %s with deletion" % src)
            argv = ["scp"] + self.SSH_OPTS + ["-r"]
        if argv[0] == "rsync":
            if delete:
                argv.append("--delete")
            for pattern in exclude:
                argv += ["--exclude", pattern]
        argv += [src, dest if self.local else "%s:%s" % (self.name, dest)]
        if VERBOSE or self.dry_run:
            print("    [%s <-] %s" % (self.name, " ".join(argv)), flush=True)
        if self.dry_run:
            return
        proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            raise Fail("Copy to %s failed:\n  %s\n%s"
                       % (self.name, " ".join(argv), (proc.stderr or "").strip()[-1500:]))


class Cluster:
    """The pair of nodes: party 0 here, party 1 over ssh."""

    def __init__(self, peer_name, peer_dir, advertise_host, dry_run=False):
        self.dry_run = dry_run
        # Party 0 runs out of this checkout, so its base dir is the repo root
        # and nothing needs deploying to it.
        self.local = Node(advertise_host, str(ROOT), local=True, dry_run=dry_run)
        self.peer = Node(peer_name, peer_dir, local=False, dry_run=dry_run)
        # The name party 1 dials to reach party 0. MP-SPDZ routes over whatever
        # interface this resolves to, which must be the interface tc shapes.
        self.advertise_host = advertise_host

    @property
    def nodes(self):
        return [self.local, self.peer]

    @property
    def names(self):
        return [n.name for n in self.nodes]

    def run_all(self, command, **kwargs):
        """Run the same command on both nodes, in parallel."""
        results, errors = {}, {}

        def worker(node):
            try:
                results[node.name] = node.run(command, **kwargs)
            except Exception as exc:          # surfaced after the join
                errors[node.name] = exc

        threads = [threading.Thread(target=worker, args=(n,)) for n in self.nodes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise Fail("; ".join("%s: %s" % (n, e) for n, e in errors.items()))
        return results


def _have(tool):
    from shutil import which
    return which(tool) is not None

# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------

def preflight(cluster, check_build_deps=True):
    """Check toolchain, headers, sudo and mutual reachability on both nodes.

    ``check_build_deps`` is what --skip-build turns off: the development
    headers are needed to compile the virtual machines and irrelevant to a node
    that was handed a tree already built for its architecture, which is a
    supported way to run this (that is what --skip-build means). The runtime
    checks below still apply -- a node that cannot resolve its peer or run the
    compiler is a problem either way.
    """
    report = {}
    say("preflight")

    for node in cluster.nodes:
        info = {"role": "party %d" % cluster.nodes.index(node),
                "access": "local" if node.local else "ssh"}
        proc = node.run("uname -s -r -m && hostname -s", label="reachability")
        info["uname"] = (proc.stdout or "").strip()
        step("%s [%s]: %s" % (node.name, info["access"],
                              info["uname"].replace("\n", " | ") or "(dry-run)"))

        # C++20 is required throughout MP-SPDZ 0.4.3.
        proc = node.run(
            "for c in g++ clang++; do "
            "  if command -v $c >/dev/null; then echo \"$c $($c -dumpversion)\"; fi; "
            "done", check=False)
        info["compilers"] = (proc.stdout or "").strip()

        # Ask the compiler rather than probing /usr/include: on Debian/Ubuntu
        # gmp.h lives under the multiarch path (/usr/include/x86_64-linux-gnu),
        # so a literal path test reports it missing when it is perfectly fine.
        missing = []
        headers = () if not check_build_deps else (("boost/version.hpp", "libboost-dev"),
                                ("gmp.h", "libgmp-dev"),
                                ("sodium.h", "libsodium-dev"),
                                ("openssl/ssl.h", "libssl-dev"),
                                ("NTL/ZZ.h", "libntl-dev"))
        for header, package in headers:
            probe = node.run(
                "echo '#include <%s>' | "
                "{ g++ -x c++ -fsyntax-only - || clang++ -x c++ -fsyntax-only -; } "
                ">/dev/null 2>&1" % header, check=False)
            if probe.returncode != 0:
                missing.append(package)
        info["missing_packages"] = missing if check_build_deps else "not checked"
        if missing and not cluster.dry_run:
            where = "" if node.local else "ssh %s " % node.name
            raise Fail("%s is missing build prerequisites: %s\nInstall with:\n"
                       "    %ssudo apt update && sudo apt install -y %s"
                       % (node.name, ", ".join(missing), where, " ".join(APT_PACKAGES)))

        for tool in ("make", "cmake", "git", "python3", "tc", "ping"):
            probe = node.run("command -v %s >/dev/null" % tool, check=False)
            if probe.returncode != 0 and not cluster.dry_run:
                raise Fail("%s: '%s' not found. tc comes from the iproute2 package."
                           % (node.name, tool))

        # Probe the exact privilege the run needs, not blanket sudo: a sudoers
        # NOPASSWD rule scoped to `tc qdisc *` is enough for WAN emulation and
        # is what these clusters typically grant, so testing `sudo -n true`
        # would report a failure that does not exist.
        probe = node.run("sudo -n tc qdisc show >/dev/null 2>&1", check=False)
        info["tc_without_password"] = (probe.returncode == 0) or cluster.dry_run
        if not info["tc_without_password"]:
            warn("%s: 'sudo -n tc qdisc' is not permitted without a password -- "
                 "WAN emulation will fail. Use --networks lan to skip it."
                 % node.name)

        report[node.name] = info

    # Party 1 dials --advertise-host to reach party 0, and tc shapes whichever
    # interface that name routes over. If it does not resolve on the peer, or
    # resolves to the loopback, the run either fails or silently measures the
    # wrong link.
    probe = cluster.peer.run("getent hosts %s"
                             % shlex.quote(cluster.advertise_host), check=False)
    resolved = (probe.stdout or "").split()
    if probe.returncode != 0 and not cluster.dry_run:
        raise Fail("%s cannot resolve --advertise-host %r. Party 1 needs a name "
                   "that reaches this machine; pass --advertise-host explicitly."
                   % (cluster.peer.name, cluster.advertise_host))
    if resolved and resolved[0].startswith("127."):
        raise Fail("--advertise-host %r resolves to %s on %s, which is that "
                   "node's own loopback. Pass the name or address of this "
                   "machine as the peer sees it."
                   % (cluster.advertise_host, resolved[0], cluster.peer.name))
    report["advertise_host"] = {
        "name": cluster.advertise_host,
        "resolves_on_peer_to": resolved[0] if resolved else None,
    }
    probe = cluster.local.run("getent hosts %s" % shlex.quote(cluster.peer.name),
                              check=False)
    if probe.returncode != 0 and not cluster.dry_run:
        raise Fail("this machine cannot resolve the peer %r" % cluster.peer.name)
    say("preflight ok")
    return report


def detect_iface(node, peer_name):
    """Interface on `node` that routes to `peer_name` -- the one tc must shape.

    Mirrors wan-sim.py's get_interface_for_host: resolve the peer, then ask the
    kernel which device the route uses. MP-SPDZ dials the same name, so it
    traverses the same device and the shaping actually applies to it.
    """
    cmd = ("ip route get \"$(getent hosts %s | awk '{print $1; exit}')\" "
           "| grep -oP '(?<=dev )\\S+' | head -n1" % shlex.quote(peer_name))
    proc = node.run(cmd, check=False)
    iface = (proc.stdout or "").strip()
    if not iface:
        if node.dry_run:
            return "<iface>"
        raise Fail("Could not determine the interface from %s to %s"
                   % (node.name, peer_name))
    return iface

class WanEmulation:
    """Symmetric tc/netem shaping on both nodes, as a context manager.

    wan-sim.py applies `netem rate <r> delay <d>` to each node's egress device
    toward its peer. delay is per link, so the observed RTT is twice it. The
    qdisc is torn down on exit whatever happens -- leaving a cluster shaped
    would silently corrupt every later measurement.
    """

    def __init__(self, cluster, rate, delay, enabled=True):
        self.cluster = cluster
        self.rate = rate
        self.delay = delay
        self.enabled = enabled
        self.ifaces = {}
        self.measured_rtt_ms = None

    def __enter__(self):
        if not self.enabled:
            return self
        local, peer = self.cluster.local, self.cluster.peer
        # Each node shapes the device facing the other. Party 0 is shaped
        # toward the peer's name; the peer is shaped toward --advertise-host,
        # which is the same name MP-SPDZ dials.
        self.ifaces = {
            local.name: detect_iface(local, peer.name),
            peer.name: detect_iface(peer, self.cluster.advertise_host),
        }

        baseline = self._ping_rtt()
        if baseline is not None:
            step("baseline RTT %s -> %s: %.3f ms"
                 % (local.name, peer.name, baseline))

        for node in self.cluster.nodes:
            iface = self.ifaces[node.name]
            # Delete first: an aborted earlier run may have left a qdisc.
            node.run("sudo -n tc qdisc del dev %s root" % iface, check=False)
            node.run("sudo -n tc qdisc add dev %s root netem rate %s delay %s"
                     % (iface, self.rate, self.delay),
                     label="enabling WAN emulation")
            step("%s: netem rate %s delay %s on %s"
                 % (node.name, self.rate, self.delay, iface))

        time.sleep(0.5)
        self.measured_rtt_ms = self._ping_rtt()
        if self.measured_rtt_ms is not None:
            step("shaped RTT %s -> %s: %.3f ms (target %g ms)"
                 % (local.name, peer.name, self.measured_rtt_ms,
                    self._target_rtt_ms()))
            if abs(self.measured_rtt_ms - self._target_rtt_ms()) > 3.0:
                warn("Measured RTT %.3f ms is far from the %g ms target; "
                     "check that tc shaped the interface MP-SPDZ actually uses."
                     % (self.measured_rtt_ms, self._target_rtt_ms()))
        return self

    def __exit__(self, *exc):
        if not self.enabled:
            return False
        for node in self.cluster.nodes:
            iface = self.ifaces.get(node.name)
            if not iface:
                continue
            node.run("sudo -n tc qdisc del dev %s root" % iface, check=False)
            step("%s: netem removed from %s" % (node.name, iface))
        time.sleep(1.0)
        restored = self._ping_rtt()
        if restored is not None:
            step("restored RTT: %.3f ms" % restored)
        return False

    @staticmethod
    def _delay_to_ms(value):
        """Parse a netem delay ('6.5ms', '20ms', '1s', '500us') into ms."""
        match = re.match(r"^\s*([\d.]+)\s*(us|usec|ms|msec|s|sec)?\s*$", str(value))
        if not match:
            raise Fail("could not parse netem delay %r" % value)
        amount = float(match.group(1))
        unit = match.group(2) or "ms"        # netem's own default unit
        return amount * {"us": 1e-3, "usec": 1e-3, "ms": 1.0, "msec": 1.0,
                         "s": 1e3, "sec": 1e3}[unit]

    def _target_rtt_ms(self):
        return 2 * self._delay_to_ms(self.delay)

    def _ping_rtt(self):
        proc = self.cluster.local.run(
            "ping -q -c 3 -w 10 %s" % shlex.quote(self.cluster.peer.name),
            check=False)
        match = RE_PING.search(proc.stdout or "")
        return float(match.group(1)) if match else None


# --------------------------------------------------------------------------
# Deploy and build
# --------------------------------------------------------------------------

# Build output and per-run state are node-local; never ship them from control.
# Build output and per-run state are node-local; never ship them to the peer.
DEPLOY_EXCLUDES = (
    ".git", "results", "__pycache__", "*.pyc",
    "third_party/MP-SPDZ/local", "third_party/MP-SPDZ/deps/*/",
    "third_party/MP-SPDZ/static", "third_party/MP-SPDZ/CONFIG.mine",
    "*.o", "*.d", "*.a", "*.so", "*.x",
    "third_party/MP-SPDZ/Programs/Bytecode",
    "third_party/MP-SPDZ/Programs/Schedules",
    "third_party/MP-SPDZ/Player-Data",
)


def deploy(cluster):
    """Copy this tree to the peer. Party 0 already has it -- we are running in it."""
    peer = cluster.peer
    say("deploying source to %s:%s" % (peer.name, peer.base_dir))
    peer.run("mkdir -p %s" % peer.base_dir)   # unquoted so ~ expands remotely
    peer.put(ROOT, peer.base_dir, exclude=DEPLOY_EXCLUDES)
    step("%s: %s" % (peer.name, peer.base_dir))
    step("%s: using this checkout at %s" % (cluster.local.name, ROOT))


def build(cluster, protocols, jobs, rebuild=False, fake_prep=True):
    """Build the MP-SPDZ virtual machines on both nodes, in parallel."""
    binaries = sorted({PROTOCOLS[p]["binary"] for p in protocols})
    if fake_prep:
        binaries.append(FAKE_OFFLINE)
    say("building %s on both nodes (first run fetches deps and takes a while)"
        % ", ".join(binaries))

    # CONFIG.mine overrides MP-SPDZ's defaults (which pick clang++) without
    # touching CONFIG itself. printf interprets the \n escapes.
    #
    # Generating preprocessing with Fake-Offline.x is benchmarking-only
    # functionality, and MP-SPDZ refuses to do it unless the whole tree was
    # built with -DINSECURE. That is a compile-time flag, so switching it on or
    # off invalidates every object file: the guard below forces a clean rebuild
    # whenever it differs from what the tree was last built with.
    config_mine = "CXX = g++\\nARCH = -march=native\\n"
    if fake_prep:
        config_mine += "MY_CFLAGS = -DINSECURE\\n"

    for node in cluster.nodes:
        current = node.run(node.in_mpspdz("cat CONFIG.mine 2>/dev/null || true"),
                           check=False).stdout or ""
        wanted = config_mine.replace("\\n", "\n")
        if current.strip() != wanted.strip():
            step("%s: build configuration changed, cleaning" % node.name)
            node.run(node.in_mpspdz("make clean >/dev/null 2>&1 || true"),
                     check=False, timeout=1800)
        node.run(node.in_mpspdz("printf '%s' > CONFIG.mine" % config_mine))

    if rebuild:
        for node in cluster.nodes:
            node.run(node.in_mpspdz("rm -f %s" % " ".join(binaries)), check=False)

    missing_check = " || ".join("[ ! -x %s ]" % b for b in binaries)
    make = ("if %s; then make -j%d setup && make -j%d %s; "
            "else echo 'already built'; fi"
            % (missing_check, jobs, jobs, " ".join(binaries)))

    results, errors = {}, {}

    def worker(node):
        try:
            node.run(node.in_mpspdz(make), timeout=7200, label="build")
            node.run(node.in_mpspdz(" && ".join("test -x %s" % b for b in binaries)),
                     label="verifying binaries")
            results[node.name] = True
        except Exception as exc:
            errors[node.name] = exc

    threads = [threading.Thread(target=worker, args=(n,)) for n in cluster.nodes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise Fail("; ".join("%s: %s" % (n, e) for n, e in errors.items()))
    say("build ok on both nodes")


def setup_ssl(cluster):
    """Generate certificates locally and mirror them to the peer.

    Both parties must trust the same pair, so they cannot be generated
    independently. Dishonest-majority protocols default to plaintext channels,
    so this only matters under --encrypted, but it is cheap.
    """
    local, peer = cluster.local, cluster.peer
    local.run(local.in_mpspdz(
        "mkdir -p Player-Data && "
        "{ test -f Player-Data/P0.pem && test -f Player-Data/P1.pem; } || "
        "Scripts/setup-ssl.sh 2"), check=False, timeout=300)
    peer.run(peer.in_mpspdz("mkdir -p Player-Data"))
    if not cluster.dry_run:
        for name in ("P0.pem", "P0.key", "P1.pem", "P1.key"):
            src = MPSPDZ_LOCAL / "Player-Data" / name
            if src.exists():
                peer.put(src, "%s/Player-Data/%s" % (peer.mpspdz_dir, name))
    for node in cluster.nodes:
        node.run(node.in_mpspdz(
            "command -v c_rehash >/dev/null && c_rehash Player-Data || true"),
            check=False)


def stage_inputs(cluster, n, seed, preferences="valentine",
                 columns=DEFAULT_COLUMNS, cap=DEFAULT_NAME_CAP,
                 mapping=VALENTINE_MAPPING):
    """Write party 0's input here and give the peer only its own.

    Party i must not hold party (1-i)'s input file, and fixed inputs keep every
    protocol/network configuration matching on identical data so the differences
    are the protocol's, not the instance's.

    Under `preferences="valentine"` the matrices are the ones the schema-matching
    comparison is about: the Levenshtein distances between the pair's column
    names, ranked, with any padding participants pairing off among themselves
    (see valentine_prefs). Under `"random"` they are gen_inputs' independent
    random permutations, which compare MP-SPDZ protocols against each other but
    are a different workload from the one ours and Chothia's runs measure --
    every one of the three matching loops is data-dependent.
    """
    import random

    staging = LOG_DIR / ("inputs-n%d-%s" % (n, preferences))
    staging.mkdir(parents=True, exist_ok=True)

    if preferences == "valentine":
        import valentine_prefs
        real = min(columns, n)
        valentine_prefs.write_inputs(str(mapping), n, str(staging), cap,
                                     real=real, parties=2)
    else:
        from gen_inputs import write_inputs
        write_inputs(n, str(staging), seed=seed, parties=2)

    local, peer = cluster.local, cluster.peer
    local.run(local.in_mpspdz("mkdir -p Player-Data"))
    local.put(staging / "Input-P0-0",
              "%s/Player-Data/Input-P0-0" % local.mpspdz_dir)
    peer.run(peer.in_mpspdz("mkdir -p Player-Data"))
    peer.put(staging / "Input-P1-0",
             "%s/Player-Data/Input-P1-0" % peer.mpspdz_dir)

    # The same matrices again, in the clear, for the correctness check. Both
    # branches are deterministic, so these are what was just written.
    if preferences == "valentine":
        import valentine_prefs
        return valentine_prefs.preference_matrices(str(mapping), n, cap,
                                                   real=min(columns, n))
    from gen_inputs import preference_matrix
    rng = random.Random(seed)
    return preference_matrix(n, rng), preference_matrix(n, rng)


def generate_fake_preprocessing(cluster, program, n):
    """Pre-generate this program's correlated randomness on both nodes.

    Fake-Offline.x --program reads the compiled bytecode's own declared
    requirements, so each circuit gets exactly the material it asks for rather
    than a guessed bulk figure. The amount is program-specific, so this reruns
    per circuit; it costs seconds.

    Each party's shares are generated together and then split: party 1's files
    go to the peer, and neither node is given the other's. The virtual machine
    reads these instead of running an offline phase, which is what takes the
    preprocessing back out of the reported time.
    """
    node0, peer = cluster.local, cluster.peer
    prog_name = "%s-%d" % (program, n)

    # Clear first: stale material from another circuit would either be consumed
    # by mistake or mask a generation that silently produced too little.
    for node in cluster.nodes:
        node.run(node.in_mpspdz("rm -rf Player-Data/2-*"), check=False)

    node0.run(node0.in_mpspdz(
        "./%s 2 -Z %d --program %s" % (FAKE_OFFLINE, FAKE_PREP_RING_BITS,
                                       shlex.quote(prog_name))),
        timeout=PREP_TIMEOUT, label="generating fake preprocessing for %s" % prog_name)

    listing = node0.run(node0.in_mpspdz(
        "ls -d Player-Data/2-*/ 2>/dev/null | tr '\n' ' '"), check=False)
    dirs = (listing.stdout or "").split()
    if not dirs and not cluster.dry_run:
        raise Fail("Fake-Offline.x produced no preprocessing for %s" % prog_name)

    # Mirror to the peer. Both parties' shares are generated on node0, so this
    # ships the peer its own; MP-SPDZ opens only the files for its own party.
    relay = LOG_DIR / "prep"
    if not cluster.dry_run:
        if relay.exists():
            subprocess.run(["rm", "-rf", str(relay)], check=False)
        relay.mkdir(parents=True, exist_ok=True)
        pull = subprocess.run(
            ["bash", "-lc", "cp -r %s/Player-Data/2-*/ %s/ 2>/dev/null; true"
             % (node0.mpspdz_dir, relay)], capture_output=True, text=True)
        del pull
    for d in dirs:
        name = d.rstrip("/").split("/")[-1]
        peer.run(peer.in_mpspdz("mkdir -p Player-Data/%s" % name))
        peer.put("%s/%s" % (relay, name), "%s/Player-Data/%s"
                 % (peer.mpspdz_dir, name))
    step("fake preprocessing: %d domain(s) staged on both nodes" % len(dirs))
    return dirs


def compile_circuits(cluster, programs, n, protocol):
    """Compile here, then mirror the bytecode to the peer.

    -E <protocol> lets the compiler choose the domain (ring Z_2^64 here) and
    switch on protocol-specific optimisations such as local share splitting for
    semi2k. Both parties must execute byte-identical bytecode, so it is
    compiled once and copied rather than compiled twice.
    """
    local, peer = cluster.local, cluster.peer
    say("compiling %s for n=%d under %s" % (", ".join(programs), n, protocol))
    local.run(local.in_mpspdz("mkdir -p Programs/Source && "
                              "cp ../../programs/*.mpc Programs/Source/"))
    compiled = {}
    for program in programs:
        if program == "lookup" and (n < 2 or n & (n - 1)):
            step("skipping lookup: n=%d is not a power of two" % n)
            continue
        proc = local.run(local.in_mpspdz("./compile.py -E %s %s %d"
                                         % (protocol, program, n)),
                         timeout=COMPILE_TIMEOUT, label="compiling %s" % program)
        compiled[program] = _parse_compile_output(proc.stdout or "")
        step("%s-%d compiled" % (program, n))

    # Ship Programs/{Bytecode,Schedules} wholesale: which .bc files a circuit
    # produces depends on the subroutines it instantiated, so mirroring the
    # directories is more robust than naming files. Source is local, so this is
    # a plain local->peer copy.
    peer.run(peer.in_mpspdz("mkdir -p Programs/Bytecode Programs/Schedules"))
    for sub in ("Bytecode", "Schedules"):
        peer.put(MPSPDZ_LOCAL / "Programs" / sub,
                 "%s/Programs/%s" % (peer.mpspdz_dir, sub), delete=True)
    step("bytecode mirrored to %s" % peer.name)
    return compiled

def _parse_compile_output(text):
    metrics = {}
    match = re.search(
        r"Expected communication is ([0-9.eE+-]+) MB online and "
        r"([0-9.eE+-]+) MB offline", text)
    if match:
        metrics["expected_online_mb"] = float(match.group(1))
        metrics["expected_offline_mb"] = float(match.group(2))
    requirements, capture = {}, False
    for line in text.splitlines():
        if line.startswith("Program requires at most:"):
            capture = True
            continue
        if not capture:
            continue
        m = re.match(r"^\s+(inf|[\d,]+)\s+(\S.*)$", line)
        if not m:
            if requirements:
                break
            continue
        amount, label = m.group(1), m.group(2).strip()
        requirements[label] = None if amount == "inf" else int(amount.replace(",", ""))
    if requirements:
        metrics["preprocessing_requirements"] = requirements
    return metrics


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

def run_once(cluster, protocol, prog_name, port, timeout, encrypted=False,
             verbose_vm=False, fake_prep=True):
    """Run one two-party execution and return both parties' output.

    Party 0 is this machine and party 1 is the peer. Both dial
    --advertise-host, which is party 0's coordination address as the peer sees
    it -- the same name whose route tc shapes.
    """
    binary = PROTOCOLS[protocol]["binary"]

    flags = ["-N", "2", "-h", cluster.advertise_host, "-pn", str(port)]
    if fake_prep:
        # Read preprocessing from the files staged by Fake-Offline.x instead of
        # generating it live. The virtual machine then reports "excluding
        # preprocessing", which parse_vm_output records per run.
        flags.append("-F")
    if encrypted:
        flags.append("-e")
    if verbose_vm:
        flags.append("-v")

    procs = []
    for party, node in enumerate(cluster.nodes):
        cmd = node.in_mpspdz(
            "./%s -p %d %s %s" % (binary, party, " ".join(flags),
                                  shlex.quote(prog_name)))
        procs.append((party, node, node.popen(cmd)))
        if party == 0:
            time.sleep(0.4)      # let the coordination server bind first

    if cluster.dry_run:
        return [{"party": p, "node": nd.name, "returncode": 0,
                 "stdout": "", "stderr": ""} for p, nd, _ in procs]

    outputs = []
    deadline = time.time() + timeout
    try:
        for party, node, proc in procs:
            remaining = max(1.0, deadline - time.time())
            stdout, stderr = proc.communicate(timeout=remaining)
            outputs.append({"party": party, "node": node.name,
                            "returncode": proc.returncode,
                            "stdout": stdout, "stderr": stderr})
    except subprocess.TimeoutExpired:
        for _, node, proc in procs:
            proc.kill()
        # ssh carries the kill signal poorly, so clean up the far side directly.
        for node in cluster.nodes:
            node.run("pkill -f %s || true" % shlex.quote(binary), check=False)
        raise Fail("run timed out after %ds (%s / %s)" % (timeout, protocol, prog_name))

    failed = [o for o in outputs if o["returncode"] != 0]
    if failed:
        detail = "\n".join(
            "-- party %d on %s (rc=%d):\n%s"
            % (o["party"], o["node"], o["returncode"],
               "\n".join((o["stderr"] or "").strip().splitlines()[-15:]))
            for o in failed)
        raise Fail("party failed for %s / %s:\n%s" % (protocol, prog_name, detail))
    return outputs


def parse_vm_output(outputs):
    per_party = []
    for out in outputs:
        text = out.get("stderr") or ""
        entry = {"party": out["party"], "node": out.get("node")}
        m = RE_TIME.search(text)
        if m:
            entry["time_seconds"] = float(m.group(1))
        m = RE_DATA.search(text)
        if m:
            entry["data_sent_mb"] = float(m.group(1))
            entry["rounds"] = int(m.group(2))
        m = RE_GLOBAL.search(text)
        if m:
            entry["global_data_sent_mb"] = float(m.group(1))
        m = RE_PREP.search(text)
        if m:
            entry["includes_preprocessing"] = (m.group(1) == "in")
        per_party.append(entry)

    times = [e["time_seconds"] for e in per_party if "time_seconds" in e]
    if not times:
        raise Fail("could not parse timing from the virtual machine output")
    rounds = [e["rounds"] for e in per_party if "rounds" in e]
    sent = [e["data_sent_mb"] for e in per_party if "data_sent_mb" in e]
    glob = [e["global_data_sent_mb"] for e in per_party if "global_data_sent_mb" in e]
    return {
        "time_seconds": max(times),            # the slower party bounds the protocol
        "rounds": max(rounds) if rounds else None,
        "data_sent_mb_per_party": max(sent) if sent else None,
        "global_data_sent_mb": max(glob) if glob else (sum(sent) if sent else None),
        "includes_preprocessing": next(
            (e["includes_preprocessing"] for e in per_party
             if "includes_preprocessing" in e), None),
        "per_party": per_party,
    }


# --------------------------------------------------------------------------
# Correctness
# --------------------------------------------------------------------------

def parse_matching(stdout, n):
    lines = [ln.strip() for ln in (stdout or "").splitlines()]
    result = {}
    for label, key in (("Suitor Matching", "suitor"),
                       ("Reviewer Matching", "reviewer")):
        if label not in lines:
            return None
        start = lines.index(label) + 1
        rows = []
        for line in lines[start:start + n]:
            parts = line.split()
            if len(parts) != 2:
                return None
            try:
                rows.append((int(parts[0]), int(parts[1])))
            except ValueError:
                return None
        if len(rows) != n:
            return None
        result[key] = rows
    return result


def reference_gale_shapley(suitor_prefs, reviewer_prefs):
    """Suitor-proposing Gale-Shapley on preference scores (higher is better)."""
    n = len(suitor_prefs)
    order = [sorted(range(n), key=lambda r: -suitor_prefs[s][r]) for s in range(n)]
    nxt = [0] * n
    match_s, match_r = [-1] * n, [-1] * n
    free = list(range(n))
    while free:
        s = free.pop()
        while nxt[s] < n:
            r = order[s][nxt[s]]
            nxt[s] += 1
            cur = match_r[r]
            if cur == -1:
                match_r[r], match_s[s] = s, r
                break
            if reviewer_prefs[r][s] > reviewer_prefs[r][cur]:
                match_r[r], match_s[s] = s, r
                match_s[cur] = -1
                free.append(cur)
                break
    return match_s


def check_correctness(matching, suitor_prefs, reviewer_prefs):
    n = len(suitor_prefs)
    if not matching:
        return {"parsed": False}
    match_s = [row[0] for row in matching["suitor"]]
    report = {"parsed": True, "suitor_matching": match_s}
    perfect = sorted(match_s) == list(range(n))
    report["perfect_matching"] = perfect
    if not perfect:
        report.update(stable=False, matches_reference_gale_shapley=False)
        return report
    match_r = [-1] * n
    for s, r in enumerate(match_s):
        match_r[r] = s
    blocking = [[s, r] for s in range(n) for r in range(n)
                if r != match_s[s]
                and suitor_prefs[s][r] > suitor_prefs[s][match_s[s]]
                and reviewer_prefs[r][s] > reviewer_prefs[r][match_r[r]]]
    report["stable"] = not blocking
    if blocking:
        report["blocking_pairs"] = blocking[:10]
    reference = reference_gale_shapley(suitor_prefs, reviewer_prefs)
    report["matches_reference_gale_shapley"] = (reference == match_s)
    return report


# --------------------------------------------------------------------------
# Statistics and output
# --------------------------------------------------------------------------

def stats(values):
    """Summary in the edit-distance/experiment_runner.time_stats shape."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return {
        "mean": round(statistics.mean(vals), 6),
        "median": round(statistics.median(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "stdev": round(statistics.stdev(vals), 6) if len(vals) >= 2 else None,
        "count": len(vals),
    }


def write_sidecars(record, out_dir):
    """Per-configuration files in the schema data_loader.py expects.

    data_loader.overall_stats reads aggregated_data["Overall"], rounds_count
    reads rounds.avg, and the bandwidth plots read ["2pc"]["avg_total_mb"], so
    these drop straight into the edit-distance plotting scripts.
    """
    stem = "oblivsm-%s" % record["category"]
    security = record["security"]
    network = record["network"]
    out_dir.mkdir(parents=True, exist_ok=True)

    time_stats_ = record.get("time_seconds") or {}
    timings = [r["time_seconds"] for r in record.get("runs", [])
               if r.get("time_seconds") is not None]
    payload = {
        "config": {
            "exp_name": "oblivsm_stable_matching",
            "approach": record["category"],
            "protocol": record["protocol"],
            "security": security,
            "setting": network,
            "num_parties": 2,
            "n": record["n"],
            "mp_spdz_version": record.get("mp_spdz_version"),
        },
        "raw_data": [{"Overall": t} for t in timings],
        "aggregated_data": {
            "Overall": {
                "mean": time_stats_.get("mean"),
                "min": time_stats_.get("min"),
                "max": time_stats_.get("max"),
            }
        },
    }
    (out_dir / ("%s-%s-%s.json" % (stem, security, network))).write_text(
        json.dumps(payload, indent=1) + "\n")

    # Rounds and bandwidth are properties of the circuit and protocol, not the
    # link, so they are written once per (approach, security) from the LAN run.
    if network != "lan":
        return
    rounds = record.get("rounds") or {}
    if rounds:
        (out_dir / ("%s-%s-rounds.json" % (stem, security))).write_text(
            json.dumps({"rounds": {"avg": rounds.get("mean"),
                                   "min": rounds.get("min"),
                                   "max": rounds.get("max"),
                                   "num_runs": rounds.get("count")}},
                       indent=1) + "\n")
    band = record.get("global_data_sent_mb") or {}
    if band:
        (out_dir / ("%s-%s-bandwidth.json" % (stem, security))).write_text(
            json.dumps({"2pc": {"avg_total_mb": band.get("mean"),
                                "min_total_mb": band.get("min"),
                                "max_total_mb": band.get("max"),
                                "num_runs": band.get("count")}},
                       indent=1) + "\n")


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_configuration(cluster, program, n, protocol, network, args,
                      plaintext, compile_metrics):
    meta = PROTOCOLS[protocol]
    record = {
        "category": program,
        "description": PROGRAMS[program],
        "approach": program,
        "protocol": protocol,
        "security": meta["security"],
        "domain": meta["domain"],
        "network": network,
        "n": n,
        "num_parties": 2,
        "compile": compile_metrics.get(program, {}),
    }
    prog_name = "%s-%d" % (program, n)
    fake_prep = not args.live_preprocessing
    record["preprocessing"] = "fake (pre-generated)" if fake_prep else "live"
    if fake_prep:
        try:
            generate_fake_preprocessing(cluster, program, n)
        except Fail as exc:
            warn(str(exc))
            record.update(status="failed", error=str(exc), runs=[])
            return record
    runs = []
    for attempt in range(1, args.repeat + 1):
        # Party i binds base+i, so successive attempts need a stride wider than
        # the party count or a socket still in TIME_WAIT can refuse the bind.
        port = args.port + 10 * (attempt % 20)
        try:
            outputs = run_once(cluster, protocol, prog_name, port, args.timeout,
                               encrypted=args.encrypted, verbose_vm=args.verbose_vm,
                               fake_prep=fake_prep)
            metrics = parse_vm_output(outputs) if not cluster.dry_run else {
                "time_seconds": 0.0, "rounds": 0,
                "data_sent_mb_per_party": 0.0, "global_data_sent_mb": 0.0,
                "per_party": []}
        except Fail as exc:
            warn(str(exc))
            record["status"] = "failed"
            record["error"] = str(exc)
            record["runs"] = runs
            return record

        if attempt == 1 and not cluster.dry_run:
            record["correctness"] = check_correctness(
                parse_matching(outputs[0]["stdout"], n), *plaintext)
        if fake_prep and metrics.get("includes_preprocessing") and not cluster.dry_run:
            raise Fail(
                "%s/%s reported timings *including* preprocessing despite -F; "
                "the run would not be comparable to the online-only baselines"
                % (protocol, program))
        metrics["run"] = attempt
        runs.append(metrics)
        step("%-9s %-7s %-3s run %d/%d: %8.3fs  %6s rounds  %9.3f MB"
             % (program, protocol, network, attempt, args.repeat,
                metrics["time_seconds"], metrics["rounds"],
                metrics["global_data_sent_mb"] or 0.0))
        if attempt < args.repeat:
            time.sleep(args.sleep)

    record["runs"] = runs
    record["n_runs"] = len(runs)
    record["time_seconds"] = stats([r["time_seconds"] for r in runs])
    record["rounds"] = stats([r["rounds"] for r in runs])
    record["data_sent_mb_per_party"] = stats(
        [r["data_sent_mb_per_party"] for r in runs])
    record["global_data_sent_mb"] = stats([r["global_data_sent_mb"] for r in runs])
    record["status"] = "ok"
    return record


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--peer", default=DEFAULT_PEER,
                   help="the other machine, reached by ssh; it plays party 1 "
                        "(default: %s). This machine plays party 0." % DEFAULT_PEER)
    p.add_argument("--advertise-host", default=None,
                   help="the name the peer uses to reach this machine; party 1 "
                        "dials it and tc shapes its route (default: hostname -s)")
    p.add_argument("--peer-dir", default=DEFAULT_PEER_DIR,
                   help="where to deploy on the peer (default: %s)" % DEFAULT_PEER_DIR)
    p.add_argument("--programs", default="all",
                   help="circuits: %s, or 'all' (default: all)" % ", ".join(PROGRAMS))
    p.add_argument("--protocols", default="all",
                   help="protocols: %s, or 'all' (default: all)" % ", ".join(PROTOCOLS))
    p.add_argument("--networks", default="all",
                   help="networks: lan, wan, or 'all' (default: all)")
    p.add_argument("--n", type=int, default=DEFAULT_N,
                   help="set size; must be a power of two for lookup, which is "
                        "why the comparison runs on a 32-column slice of the "
                        "51-column pair (default: %d)" % DEFAULT_N)
    p.add_argument("--repeat", type=int, default=DEFAULT_REPEAT,
                   help="runs per configuration (default: %d)" % DEFAULT_REPEAT)
    p.add_argument("--preferences", choices=("valentine", "random"),
                   default="valentine",
                   help="where the preference matrices come from: the Valentine "
                        "pair's column-name distances, the same input ours and "
                        "Chothia's runs match on, or gen_inputs' random "
                        "permutations (default: valentine)")
    p.add_argument("--columns", type=int, default=DEFAULT_COLUMNS,
                   help="[valentine] real columns a side; the rest of --n is "
                        "padding (default: %d)" % DEFAULT_COLUMNS)
    p.add_argument("--name-cap", dest="name_cap", type=int, default=DEFAULT_NAME_CAP,
                   help="[valentine] name length cap the distances use, matching "
                        "ed_valentine's -L (default: %d)" % DEFAULT_NAME_CAP)
    p.add_argument("--seed", type=int, default=20240814,
                   help="[random] input seed; shared by every configuration")
    p.add_argument("--timeout", type=int, default=RUN_TIMEOUT,
                   help="per-run timeout in seconds (default: %d)" % RUN_TIMEOUT)
    p.add_argument("--sleep", type=float, default=1.0,
                   help="settle time between repetitions (default: 1.0s)")
    p.add_argument("--port", type=int, default=15000, help="MP-SPDZ base port")
    p.add_argument("--jobs", type=int, default=16, help="parallel make jobs per node")
    p.add_argument("--wan-rate", default=WAN_RATE,
                   help="netem rate for WAN (default: %s)" % WAN_RATE)
    p.add_argument("--wan-delay", default=WAN_DELAY_PER_LINK,
                   help="netem PER-LINK delay; RTT is twice this (default: %s)"
                        % WAN_DELAY_PER_LINK)
    p.add_argument("--encrypted", action="store_true",
                   help="use TLS between parties (-e)")
    p.add_argument("--verbose-vm", action="store_true",
                   help="pass -v to the VMs for a per-operation breakdown")
    p.add_argument("--out", default=str(RESULTS_DIR / "results.json"))
    p.add_argument("--sidecar-dir", default=str(SIDECAR_DIR),
                   help="where to write the per-configuration data_loader files")
    p.add_argument("--check", action="store_true", help="preflight only")
    p.add_argument("--setup-only", action="store_true",
                   help="deploy and build, then stop")
    p.add_argument("--skip-deploy", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--live-preprocessing", action="store_true",
                   help="generate preprocessing during the run instead of "
                        "pre-generating it; the reported time then includes the "
                        "offline phase (MP-SPDZ's default, and not comparable "
                        "to online-only baselines)")
    p.add_argument("--dry-run", action="store_true",
                   help="print every remote command without running anything")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def default_advertise_host():
    """This machine's short hostname -- what the peer most likely calls it.

    Matches `me=$(hostname --short)` in cluster-wan-sim.sh. Preflight
    checks the peer can actually resolve it to something other than loopback,
    so a wrong guess fails loudly rather than measuring the wrong link.
    """
    try:
        proc = subprocess.run(["hostname", "-s"], capture_output=True,
                              text=True, timeout=10)
        name = (proc.stdout or "").strip()
        if name:
            return name
    except (OSError, subprocess.SubprocessError):
        pass
    return socket.gethostname().split(".")[0]


def parse_list(value, valid, label):
    if value.strip() == "all":
        return list(valid)
    items = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [i for i in items if i not in valid]
    if unknown:
        raise Fail("unknown %s: %s (choose from %s)"
                   % (label, ", ".join(unknown), ", ".join(valid)))
    return items


def main(argv=None):
    global VERBOSE
    args = build_parser().parse_args(argv)
    VERBOSE = args.verbose or args.dry_run

    programs = parse_list(args.programs, list(PROGRAMS), "program")
    protocols = parse_list(args.protocols, list(PROTOCOLS), "protocol")
    networks = parse_list(args.networks, list(NETWORKS), "network")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    advertise = args.advertise_host or default_advertise_host()
    cluster = Cluster(args.peer, args.peer_dir, advertise, dry_run=args.dry_run)
    nodes = cluster.names

    say("OblivSM cluster benchmark  (party 0 = %s [here], party 1 = %s [ssh])"
        % (advertise, args.peer))
    say("matrix: %d programs x %d protocols x %d networks, n=%d, %d runs each"
        % (len(programs), len(protocols), len(networks), args.n, args.repeat))

    env = preflight(cluster, check_build_deps=not args.skip_build)
    if args.check:
        print(json.dumps(env, indent=2))
        return 0

    if not args.skip_deploy:
        deploy(cluster)
    if not args.skip_build:
        build(cluster, protocols, args.jobs, rebuild=args.rebuild,
              fake_prep=not args.live_preprocessing)
    setup_ssl(cluster)

    if args.setup_only:
        say("setup complete")
        return 0

    plaintext = stage_inputs(cluster, args.n, args.seed,
                             preferences=args.preferences, columns=args.columns,
                             cap=args.name_cap)

    version_file = MPSPDZ_LOCAL / ".oblivsm-vendored-version"
    mp_version = version_file.read_text().strip() if version_file.exists() else "unknown"

    results = []
    wan_info = {}
    try:
        # Protocol is the outer loop because every protocol needs its own
        # compilation pass -- all domains write the same
        # Programs/Bytecode/<prog>-<n>-*.bc path, so switching protocols means
        # recompiling. Networks are inner: toggling netem takes a couple of
        # seconds, whereas recompiling the circuits for each network would
        # double a compile phase that dominates setup for the larger circuits.
        for protocol in protocols:
            say("=== %s (%s) ===" % (protocol, PROTOCOLS[protocol]["security"]))
            compile_metrics = compile_circuits(cluster, programs, args.n, protocol)
            for network in networks:
                say("--- %s over %s ---" % (protocol, network.upper()))
                emulation = WanEmulation(cluster, args.wan_rate, args.wan_delay,
                                         enabled=(network != "lan"))
                with emulation:
                    if network != "lan":
                        wan_info = {
                            "network": network,
                            "rate": rate,
                            "delay_per_link": delay,
                            "target_rtt_ms": emulation._target_rtt_ms(),
                            "measured_rtt_ms": emulation.measured_rtt_ms,
                            "interfaces": emulation.ifaces,
                        }
                    for program in programs:
                        if program not in compile_metrics:
                            continue
                        record = run_configuration(
                            cluster, program, args.n, protocol, network,
                            args, plaintext, compile_metrics)
                        record["mp_spdz_version"] = mp_version
                        results.append(record)
                        # Persist after every configuration so an interrupted
                        # sweep still leaves usable data behind.
                        _write_results(args, nodes, mp_version, wan_info, results)
    finally:
        _write_results(args, nodes, mp_version, wan_info, results)

    for record in results:
        if record.get("status") == "ok":
            write_sidecars(record, Path(args.sidecar_dir))

    print()
    say("results: %s" % args.out)
    say("sidecars: %s" % args.sidecar_dir)
    print_summary(results)
    return 0 if all(r.get("status") == "ok" for r in results) else 1


def _write_results(args, nodes, mp_version, wan_info, results):
    payload = {
        "system": "OblivSM (MP-SPDZ %s)" % mp_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "control_host": socket.gethostname(),
            "nodes": {"party0": nodes[0], "party1": nodes[1]},
            "n": args.n,
            "repetitions": args.repeat,
            "seed": args.seed,
            "preferences": args.preferences,
            "valentine_columns": args.columns if args.preferences == "valentine" else None,
            "encrypted_channels": args.encrypted,
            "preprocessing": ("fake (pre-generated with Fake-Offline.x; "
                              "timings are online-phase only)"
                              if not args.live_preprocessing
                              else "live (timings include the offline phase)"),
            "mp_spdz_version": mp_version,
            "wan_emulation": wan_info or {
                "rate": args.wan_rate,
                "delay_per_link": args.wan_delay,
                "note": "not enabled in this run",
            },
            "notes": [
                "time_seconds is the MP-SPDZ 'Time =' figure from the slower party.",
                "With pre-generated preprocessing the time and bandwidth are the "
                "online phase only; each run records includes_preprocessing to "
                "confirm what the virtual machine actually measured.",
                "rounds and bandwidth are link-independent, so LAN and WAN values "
                "for the same (program, protocol) should agree.",
            ],
        },
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(out)


def print_summary(results):
    ok = [r for r in results if r.get("status") == "ok"]
    if not ok:
        warn("no configuration completed")
        return
    header = ("%-10s %-8s %-11s %-4s %10s %9s %12s"
              % ("program", "protocol", "security", "net", "time(s)", "rounds",
                 "global(MB)"))
    print()
    print(header)
    print("-" * len(header))
    for r in sorted(ok, key=lambda r: (r["network"], r["protocol"], r["category"])):
        print("%-10s %-8s %-11s %-4s %10.3f %9d %12.3f"
              % (r["category"], r["protocol"], r["security"], r["network"],
                 r["time_seconds"]["mean"], int(r["rounds"]["mean"]),
                 r["global_data_sent_mb"]["mean"]))
    print()
    print("means over %s runs; time is the slower party's, bandwidth is both parties combined."
          % ok[0].get("n_runs", "?"))
    unstable = [r for r in ok
                if r.get("correctness", {}).get("stable") is False]
    if unstable:
        warn("no stable matching produced by: %s"
             % ", ".join("%s/%s" % (r["category"], r["protocol"]) for r in unstable))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Fail as exc:
        print("\nERROR: %s" % exc, file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
