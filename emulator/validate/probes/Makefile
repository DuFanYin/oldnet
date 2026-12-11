# The probes: small programs emulator/validate runs inside the nodes; built inside the container
# into emulator/validate/probes/build/.
CC ?= cc
CFLAGS ?= -O3 -march=native -Wall -Wextra
PROGS := matvec stream latency scheduling
B := build

all: $(addprefix $(B)/,$(PROGS))

$(B)/%: %.c common.h | $(B)
	$(CC) $(CFLAGS) -o $@ $< -lm

$(B):
	mkdir -p $@

clean:
	rm -rf $(B)

.PHONY: all clean
