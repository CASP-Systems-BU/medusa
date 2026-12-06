#!/usr/bin/env python3
"""The structural cost model behind the Medusa-Viper / Medusa-Hydra choice.

Neither implementation dominates: the crossover moves with the input shape, the
security model, and the network, and system-comparison.tex measures that surface
but leaves the reader to eyeball a heatmap. This is the closed form that replaces
the eyeballing. Each implementation is described by bytes on the wire, round
depth, a throughput ceiling and a link efficiency -- terms traceable to specific
kernels in include/core/math/distance.h rather than curves that happened to fit,
and documented at the field that carries them. fit.py calibrates them against the
measured data; the composition of the terms is a named choice (see COMPOSITIONS)
that fit.py picks on held-out data rather than something asserted here.
"""

import math
from dataclasses import asdict, dataclass, field

# Element widths the engine dispatches on (-W), narrowest first.
ELEMENT_WIDTHS = (32, 64, 128)

# Widest element SPDZ2k can carry: it authenticates a k-bit value inside a
# strictly wider share type and has nothing beyond __int128_t.
SPDZ2K_MAX_ELEMENT_BITS = 64

# Bytes of Yao label material per input bit: one 128-bit label.
YAO_BYTES_PER_INPUT_BIT = 16

# Reference element width the Hydra byte coefficients are expressed at.
REFERENCE_ELEMENT_BITS = 32

MB = 1e6
GBPS_TO_MBPS = 1e9 / 8 / MB  # 1 Gbps in MB/s


def element_bits(cols: int) -> int:
    """Narrowest element width that can hold a `cols`-bit Myers word."""
    for width in ELEMENT_WIDTHS:
        if cols <= width:
            return width
    raise ValueError(
        f"cols={cols} exceeds the widest element the engine has "
        f"({ELEMENT_WIDTHS[-1]} bits)")


@dataclass(frozen=True)
class Workload:
    """One edit-distance query: `rows` records of `cols` characters each."""
    rows: int
    cols: int
    elt_bits: int = 0  # 0 => narrowest that fits

    def width(self) -> int:
        return self.elt_bits or element_bits(self.cols)


@dataclass(frozen=True)
class Network:
    """RTT in milliseconds and bandwidth cap in Gbps."""
    rtt_ms: float
    bandwidth_gbps: float

    def rtt_s(self) -> float:
        return self.rtt_ms / 1000.0

    def bandwidth_mbps(self) -> float:
        """Nominal capacity in MB/s. Infinite bandwidth means an unshaped link."""
        return self.bandwidth_gbps * GBPS_TO_MBPS


@dataclass
class Coefficients:
    """One implementation under one security model.

    Every field is fit by fit.py; the defaults are all zero so that a partially
    fit model is obviously incomplete rather than quietly plausible.
    """
    # Bytes on the wire, megabytes.
    bytes_setup: float = 0.0        # constant: correlated randomness, input sharing
    bytes_linear: float = 0.0       # per rows * cols, at REFERENCE_ELEMENT_BITS
    bytes_quadratic: float = 0.0    # per rows * cols^2, at REFERENCE_ELEMENT_BITS
    bytes_scales_with_width: bool = True

    # Serialized round trips on the critical path.
    #
    # The (1, cols, MB) basis is not a default anyone should widen casually: fit
    # against the measured per-cell depths, it is the best or tied-best of six
    # candidate forms for all four kernels, and adding a rows or rows*cols term
    # helps none of them -- the semi-honest table kernel's depth is flat in rows
    # across three decades (744/835/852 rounds at 1/100/10000). If depth looks
    # wrong, the fit is far likelier to be at fault than the basis; see the note
    # on fit_depth's objective.
    depth_setup: float = 0.0        # constant: setup and teardown rounds
    depth_per_col: float = 0.0      # per column of the query
    depth_per_mb: float = 0.0       # per MB, for protocols whose checks interact

    # Wall-clock floor, seconds: process start, input sharing, correlated
    # randomness -- everything that costs the same at one row as at ten thousand.
    # Without it the small cells have nowhere to put their few milliseconds and
    # the depth fit inflates to cover them, which is what put the rows=1 cells
    # 20-66x wrong before this term existed.
    setup_s: float = 0.0

    # Seconds of local work per round trip, on top of the RTT: syscalls,
    # serialisation, and the thread barrier each round costs whether or not the
    # link is slow. On the WAN the RTT swamps it; on the LAN it *is* the latency
    # term, which is why the model ran 0.75x fast there while matching the shaped
    # profiles. A 1x64 semi-honest table query does 1,968 rounds and spends 0.86 s
    # on a link whose round trip is 0.1 ms -- that time is this coefficient.
    round_overhead_s: float = 0.0

    # Throughput ceiling, MB/s, and the fraction of nominal bandwidth achieved.
    # `throughput_mbps` is the CPU-side ceiling on pushing bytes; it caps the
    # achieved transfer rate whatever the compute basis below.
    throughput_mbps: float = math.inf
    link_efficiency: float = 1.0

    # How compute time is modelled. "bytes" charges it per megabyte, which is a
    # proxy: bytes and CPU work only track each other while the bytes-per-gate
    # ratio is fixed. "work" charges it per rows*cols*width, the actual operation
    # count. "none" drops the term, which is right when the floor and the
    # transfer term already account for everything off the critical path.
    # fit.py picks one basis for all four kernels on held-out data.
    compute_basis: str = "bytes"
    compute_ops_per_s: float = math.inf  # used when compute_basis == "work"

    # Provenance, carried through to the generated header and the report.
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def bytes_mb(coef: Coefficients, w: Workload) -> float:
    """Total megabytes both parties put on the wire for this workload."""
    width = w.width()
    scale = (width / REFERENCE_ELEMENT_BITS) if coef.bytes_scales_with_width else 1.0
    return (coef.bytes_setup
            + coef.bytes_linear * w.rows * w.cols * scale
            + coef.bytes_quadratic * w.rows * w.cols * w.cols * scale)


def compute_work(w: Workload) -> float:
    """Bit-operations in the kernel: one Myers word per character pair."""
    return w.rows * w.cols * w.width()


def depth(coef: Coefficients, w: Workload, megabytes: float = None) -> float:
    """Round trips on the critical path.

    Not the `rounds` the communicator reports, and not fixable by switching to
    ROUNDS_MAX either. Both counters increment on every initiated send, including
    the non-blocking ones a kernel pipelines without ever waiting for a reply, so
    they measure round-trip *work*. Against the depth these coefficients are fit
    to -- (T[lat13] - T[lan]) / dRTT, latency measured directly -- ROUNDS_TOTAL is
    off by 16x to 376x depending on the cell, and ROUNDS_MAX only runs 1-7x below
    ROUNDS_TOTAL, nowhere near enough to close that. Depth has to come from the
    timing contrast; a counter cannot stand in for it. See
    RunTime::print_communicator_statistics for what the counters do mean.
    """
    if megabytes is None:
        megabytes = bytes_mb(coef, w)
    return (coef.depth_setup
            + coef.depth_per_col * w.cols
            + coef.depth_per_mb * megabytes)


@dataclass(frozen=True)
class Cost:
    """An estimate, with its terms kept separate so a decision can be explained."""
    seconds: float
    latency_s: float
    bandwidth_s: float
    compute_s: float
    depth: float
    bytes_mb: float


def _additive(latency_s, bandwidth_s, compute_s):
    """Latency serializes with the data; the data streams at whichever of the
    link and the CPU is slower."""
    return latency_s + max(bandwidth_s, compute_s)


def _maximum(latency_s, bandwidth_s, compute_s):
    """Everything overlaps; the slowest resource sets the pace."""
    return max(latency_s, bandwidth_s, compute_s)


# The floor is outside the composition on purpose: process start and input
# sharing overlap with neither the round trips nor the transfer, whichever way
# those two compose.


COMPOSITIONS = {
    "additive": _additive,
    "max": _maximum,
}

DEFAULT_COMPOSITION = "additive"


def estimate(coef: Coefficients, w: Workload, net: Network,
             composition: str = DEFAULT_COMPOSITION) -> Cost:
    """Predicted runtime for one implementation on one workload and network."""
    megabytes = bytes_mb(coef, w)
    d = depth(coef, w, megabytes)

    latency_s = d * (net.rtt_s() + coef.round_overhead_s)
    capacity = net.bandwidth_mbps() * coef.link_efficiency
    bandwidth_s = megabytes / capacity if capacity > 0 else math.inf

    if coef.compute_basis == "none":
        compute_s = 0.0
    elif coef.compute_basis == "work":
        compute_s = (compute_work(w) / coef.compute_ops_per_s
                     if coef.compute_ops_per_s > 0 else math.inf)
    else:
        compute_s = (megabytes / coef.throughput_mbps
                     if coef.throughput_mbps > 0 else math.inf)

    return Cost(
        seconds=coef.setup_s + COMPOSITIONS[composition](latency_s, bandwidth_s, compute_s),
        latency_s=latency_s,
        bandwidth_s=bandwidth_s,
        compute_s=compute_s,
        depth=d,
        bytes_mb=megabytes,
    )


# Feasibility checks

def hydra_feasible(w: Workload, security: str) -> bool:
    """Hydra keeps a row's whole Myers state in one element and indexes it with
    `num_cols % B`, so the query has to fit the element width. Under malicious
    security the element cannot exceed 64 bits."""
    width = w.width()
    if w.cols > width:
        return False
    return not (security == "malicious" and width > SPDZ2K_MAX_ELEMENT_BITS)


def viper_batched_feasible(w: Workload, security: str) -> bool:
    """The batched Yao kernel asserts max_m <= B_bits: one word per lane."""
    width = w.width()
    if w.cols > width:
        return False
    return not (security == "malicious" and width > SPDZ2K_MAX_ELEMENT_BITS)


def viper_input_bytes(w: Workload) -> float:
    """Bytes of Yao input labels alone, one 128-bit label per bit.

    The same expression as max_rows() in size_comparison_common.py. Working
    state is a multiple of this, so it is a lower bound on the memory a
    configuration needs, and a configuration that cannot fit in memory should
    not be recommended however fast the model believes it is.
    """
    return w.rows * w.cols * w.width() * YAO_BYTES_PER_INPUT_BIT
