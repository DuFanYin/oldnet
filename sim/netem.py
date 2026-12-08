"""Link shaping with one netem qdisc on each end of every node's veth.

The bridge-side end shapes traffic towards the node, the node's eth0 shapes
traffic from it, so each direction of the access link gets the configured rate,
delay, jitter and loss once. Between two nodes a packet crosses two access
links: one-way delay is twice the link delay. In a tree, each group's uplink
(swg<g>u on the group bridge, swg<g>c on the core) is shaped the same way, so a
packet between groups also crosses two uplinks.
"""
from sim import netns

# Queue length in packets: large enough that the rate limit, not the queue, decides.
LIMIT = 100000


def netem_args(link):
    args = [f"limit {LIMIT}", f"delay {link['delay']}"]
    if float(link["jitter"][:-2]) > 0:
        args.append(link["jitter"])
    if link["loss"] != "0%":
        args.append(f"loss {link['loss']}")
    args.append(f"rate {link['rate']}")
    return " ".join(args)


def apply(topo):
    # topo["shaping"] is the configured links after time dilation (the same when there is none)
    spec = netem_args(topo["shaping"]["access"])
    host = [f"qdisc replace dev {n['veth']} root netem {spec}" for n in topo["nodes"]]
    if topo["topology"] == "tree":
        # both ends of each group's uplink: towards the core and back down to the group
        up = netem_args(topo["shaping"]["uplink"])
        host += [f"qdisc replace dev swg{g}{end} root netem {up}" for g in range(topo["groups"]) for end in "uc"]
    netns.run_batch(host, tool="tc")
    for n in topo["nodes"]:
        netns.run_batch([f"qdisc replace dev eth0 root netem {spec}"], netns=n["ns"], tool="tc")
