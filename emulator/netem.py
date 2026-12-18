"""Link shaping with one netem qdisc on each end of every link's veth pair.

Each end shapes what leaves through it, so each direction of a link gets its configured rate,
delay, jitter and loss once (emulator/network.py's link "shaping": the configured link, dilated).
Between two nodes of an access switch a packet crosses two access links: one-way delay is twice
the access delay; between access switches it also crosses the fabric links of its path.
"""
from emulator import netns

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


def apply(cluster):
    by_ns = {}
    for ln in cluster["links"]:
        spec = netem_args(ln["shaping"])
        for e in ln["ends"]:
            by_ns.setdefault(e["ns"], []).append(f"qdisc replace dev {e['dev']} root netem {spec}")
    netns.each_ns(lambda e: netns.run_batch(e[1], netns=e[0], tool="tc"), by_ns.items())
