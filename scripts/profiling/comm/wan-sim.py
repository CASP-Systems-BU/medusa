#!/usr/bin/env python3

import argparse
import subprocess
import sys

# Simulated WAN (modeling AWS-GCP interconnect) uses 12Gbps and 13 ms RTT.
BANDWIDTH_LIMIT = "12Gbit"

# this is the PER LINK latency; actual RTT will be double.
# e.g. 40ms => 80ms RTT.
LATENCY = "6.5ms"

# Spelling of "leave this half of the emulation off", for --rate/--delay.
OFF = "none"

def get_interface_for_host(host):
    try:
        print(f"Checking {host} => ", end='')
        # Resolve the way the MPC binaries do (NSS: /etc/hosts first, then DNS), so the
        # shaped interface is the one the parties' traffic uses. On CloudLab `dig` alone
        # returns the control-network address instead of the experiment link.
        ip = subprocess.getoutput(f"getent ahostsv4 {host} | awk 'NR==1{{print $1}}'").strip()
        if not ip:
            ip = subprocess.getoutput(f"dig +short {host}").split('\n')[-1]
        print(f"{ip} => ", end='')
        result = subprocess.run(['ip', 'route', 'get', ip], capture_output=True, text=True, check=True)
        output = result.stdout.split()
        if "dev" in output:
            iface = output[output.index("dev") + 1]
            print(iface)
            return iface
    except subprocess.CalledProcessError:
        pass

    print("???")
    return None

def main():
    parser = argparse.ArgumentParser(description="Configure WAN simulator")

    parser.add_argument('state', choices=['on', 'off'], help="Turn simulator on or off")

    iface_group = parser.add_mutually_exclusive_group(required=True)
    iface_group.add_argument('-i', '--iface', type=str, help="Interface to simulate WAN over")
    iface_group.add_argument('-H', '--host', type=str, help="Auto-determine interface via this host")

    parser.add_argument('--rate', type=str, default=BANDWIDTH_LIMIT,
                        help=f"netem rate, e.g. '5Gbit', or '{OFF}' for no cap "
                             f"(default: {BANDWIDTH_LIMIT})")
    parser.add_argument('--delay', type=str, default=LATENCY,
                        help=f"netem PER-LINK delay, e.g. '20ms', or '{OFF}' for "
                             f"no added latency; the RTT is twice this "
                             f"(default: {LATENCY})")

    args = parser.parse_args()

    if args.iface:
        iface = args.iface
    if args.host:
        iface = get_interface_for_host(args.host)
        if not iface:
            print(f"Error: Unable to determine the interface for host {args.host}.", file=sys.stderr)
            sys.exit(1)

    # need to reset either way
    subprocess.run(f"sudo -S tc qdisc del dev {iface} root", shell=True)

    if args.state == 'on':
        netem = []
        if args.rate != OFF:
            netem += ["rate", args.rate]
        if args.delay != OFF:
            netem += ["delay", args.delay]
        if not netem:
            # Both halves off is a no-op qdisc, not an error: it is how a caller
            # asks for the unshaped link while keeping the rest of the sweep's
            # plumbing identical.
            print(f"Nothing to emulate on {iface} (rate and delay both {OFF})")
            return
        print(f"Enabling WAN on {iface}@ {args.rate}, {args.delay}")
        subprocess.run(f'sudo -S tc qdisc add dev {iface} root netem {" ".join(netem)}',
                        shell=True)
    else:
        print(f"Disabled WAN on {iface}...")

if __name__ == "__main__":
    main()
