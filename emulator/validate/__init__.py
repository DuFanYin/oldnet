"""How faithful the emulator is: its checks (python -m emulator.validate: isolation, CPU, scheduling,
memory, network) and the network at scale (emulator.validate.scale). The probes they run inside nodes are
in emulator/validate/probes/; what a check measured is in runs/emulator/<check>-<time>/."""
