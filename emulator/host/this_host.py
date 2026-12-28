"""This one host, by its CPU and as measured on it: what cannot be read from it. Another host needs numbers of its own
here, and nowhere else."""

# Cores of two threads in CCDs of 8, each CCD with an L3 of its own. resctrl (AMD L3 QoS): 16 classes of service, one
# kept by the root group; a bandwidth limit applies to all the threads of a class on one CCD together; L3 has 16 ways
# of 2 MB per CCD, a group gets one
CCD0 = "0-7,32-39"      # both threads of CCD 0's 8 cores: where experiments run unless told otherwise
RDT_GROUPS = 15
RDT_SUPPLY_GBS = 50     # what all of a CCD's groups may draw at once, under its ~55 GB/s
STREAM32_GBS = 1.75     # what each of 32 nodes on a CCD, two a thread, reads of memory with all of them streaming at
                        # once (uv run -m emulator.validate calib)

# the CPUs the checks take of CCD 0: one thread of each of 4, 5 and 8 cores; both threads of 2 cores
CORES4, CORES5, CORES8 = "0-3", "1-5", "0-7"
CORES2_BOTH = "2-3,34-35"
MEMORY_FLOOR = 60 << 30     # what of the host's memory is its other users': with less available, what is up is
                            # ended, and what would leave less does not come up
MEMORY_MARGIN = 8 << 30     # the room between what the container holds and its limit, in which it is a node over its
                            # own limit that is killed: closer to it, whatever asks next in the container is
RUN_CCDS = (0, 1, 2)    # the CCDs a run's nodes are on unless told otherwise
