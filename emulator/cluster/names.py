"""The names of what the emulator makes on the host, and the rules that tell them from others': a node's network
namespace and cgroup n<i>, the router's namespace, a burner's cgroup burn<cpu> (under the nodes' cgroup); its resctrl
groups oldnet-g<k> (another OldNet on the same host names its groups the same way)."""
import re

WAN = "wan"                                      # the router's namespace
NETNS_RE = re.compile(r"^(n\d+|wan)$")              # the emulator's namespaces: the nodes and the router
CGROUP_RE = re.compile(r"n\d+|burn\d+")
BURNER_RE = re.compile(r"burn(\d+)")
GROUP_RE = re.compile(r"^oldnet-g\d+$")


def node_name(i):
    return f"n{i}"


def burner_cgroup(cpu):
    return f"burn{cpu}"


def rdt_group_name(k):
    return f"oldnet-g{k}"
