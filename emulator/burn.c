// burn: keeps one hardware thread busy at the lowest priority, so that its core neither clocks down nor
// sleeps while the nodes on it sleep through their padding (model/pad.h, padding slept). Started by
// `up` with [emulation] burn, in a cgroup of its own with cpu.idle 1 beside the nodes' (cgroup.py):
// any node takes the thread from it at once, and it gets no share against them. Even PAUSE slows the
// core's other thread (a node there took 11.4 ms of CPU against 7.8 alone): put nodes on one thread of
// a core, and leave the other free.
int main(void)
{
	for (;;)
		__builtin_ia32_pause();
}
