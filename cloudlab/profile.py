"""Medusa artifact evaluation: two bare-metal nodes on one LAN, built and ready to run.

Instantiate this profile from the artifact repository (CloudLab: "Create Experiment
Profile" -> "Git Repository" -> this repository's URL); CloudLab then clones the
repository to /local/repository on every node. Each node runs cloudlab/startup.sh at boot,
which installs every dependency and builds them (about 30-40 minutes); it writes
/local/medusa-ready when done, and logs to /local/logs/medusa-setup.log.

The nodes are named node0 and node1, the names every script in the repository assumes,
and share one experiment LAN. Run everything from node0, which reaches node1 over ssh. The
WAN of the paper (13 ms RTT, 12 Gbps) is emulated on that LAN with tc/netem by
scripts/profiling/comm/cluster-wan-sim.sh, which finds the right interface from the host
names, so nothing here is tied to an IP address or an interface name.

Instructions:
Wait until `/local/medusa-ready` exists on both nodes, then on node0 follow the
"Artifact evaluation" section of README.md, e.g. `scripts/edit-distance/reproduce.sh quick C1`.
"""

import geni.portal as portal
import geni.rspec.pg as pg

pc = portal.Context()

# The paper's machines are AMD EPYC 9655P (96 cores, 256 GB) on a 25 Gbps LAN. These
# CloudLab types are the closest widely available AMD EPYC nodes; any x86-64 type with
# at least 16 cores and 64 GB works, with absolute runtimes scaling accordingly.
pc.defineParameter(
    "hwtype", "Hardware type", portal.ParameterType.NODETYPE, "d6515",
    [("d6515", "d6515 (Utah): AMD EPYC 7452, 32 cores, 128 GB, 100 Gbps"),
     ("c6525-100g", "c6525-100g (Utah): AMD EPYC 7402P, 24 cores, 128 GB, 100 Gbps"),
     ("c6525-25g", "c6525-25g (Utah): AMD EPYC 7302P, 16 cores, 128 GB, 25 Gbps"),
     ("r6525", "r6525 (Clemson): 2x AMD EPYC 7543, 64 cores, 256 GB, 100 Gbps")],
    longDescription="Both nodes use the same type, so the two parties are symmetric.")
pc.defineParameter(
    "image", "Disk image", portal.ParameterType.IMAGE,
    "urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU24-64-STD",
    [("urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU24-64-STD", "Ubuntu 24.04"),
     ("urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD", "Ubuntu 22.04")])
pc.defineParameter(
    "build", "Build dependencies at boot", portal.ParameterType.BOOLEAN, True,
    longDescription="Run cloudlab/startup.sh on each node at boot. Turn off to set up by hand.")
params = pc.bindParameters()

request = pc.makeRequestRSpec()
lan = request.LAN("lan")
lan.best_effort = True  # use the nodes' native link speed rather than a shaped one

for i in range(2):
    node = request.RawPC("node%d" % i)
    node.hardware_type = params.hwtype
    node.disk_image = params.image
    iface = node.addInterface("if%d" % i)
    lan.addInterface(iface)
    if params.build:
        node.addService(pg.Execute(
            shell="bash",
            command="sudo bash /local/repository/cloudlab/startup.sh"))

pc.printRequestRSpec(request)
