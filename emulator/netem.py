"""Link shaping with one netem qdisc on each end of every node's veth pair (emulator/network.py).

The node's end shapes what leaves the node, its link up: the network's one-way delay and jitter, the loss, the rate
up; the router's end what comes to it, its link down: the rate down. A packet from one node to another so takes the
delay once. The link's "shaping" is the configured link dilated (emulator/config.py's dilate): its delay there is
netem's, the configured delay and the jitter's mean, and its jitter netem's spread about it (netem draws a delay
uniformly from delay - jitter to delay + jitter: the configured delay plus 0 to twice the mean, the simulator's draw).
With a rate netem sends a link's packets in order, jitter and all: a packet does not leave before the one ahead of it.
Loss in runs (burst over 1) is netem's Gilbert model (gemodel): from the good state, which loses none, into the bad,
which loses all, at loss / (1 - loss) / burst a packet, back at 1 / burst, as the simulator draws it.
"""
from emulator import netns

# Queue length in packets: large enough that the rate limit, not the queue, decides.
LIMIT = 100000


def loss_args(up):
    """netem's loss for a link up: none, at random, or in runs"""
    loss = float(up["loss"].rstrip("%")) / 100
    if loss <= 0:
        return []
    burst = float(up["burst"])
    if burst <= 1:
        return [f"loss random {up['loss']}"]
    leave = 1 / burst
    return [f"loss gemodel {100 * loss / (1 - loss) * leave:.6f}% {100 * leave:.6f}%"]


def up_args(up):
    args = [f"limit {LIMIT}", f"delay {up['delay']}"]
    if float(up["jitter"][:-2]) > 0:
        args.append(up["jitter"])
    return " ".join(args + loss_args(up) + [f"rate {up['rate']}"])


def down_args(down):
    return f"limit {LIMIT} rate {down['rate']}"


def apply(cluster):
    by_ns = {}
    for ln in cluster["links"]:
        node, router = ln["ends"]
        sh = ln["shaping"]
        by_ns.setdefault(node["ns"], []).append(f"qdisc replace dev {node['dev']} root netem {up_args(sh['up'])}")
        by_ns.setdefault(router["ns"], []).append(
            f"qdisc replace dev {router['dev']} root netem {down_args(sh['down'])}")
    netns.each_ns(lambda e: netns.run_batch(e[1], netns=e[0], tool="tc"), by_ns.items())
