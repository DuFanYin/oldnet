# Stage 0 microbenchmarks; built inside the swarm container into bench/build/.
CC ?= cc
CFLAGS ?= -O3 -march=native -Wall -Wextra
PROGS := vb_matvec vb_tick vb_stream vb_net
B := build

all: $(addprefix $(B)/,$(PROGS))

$(B)/%: %.c common.h | $(B)
	$(CC) $(CFLAGS) -o $@ $< -lm

$(B):
	mkdir -p $@

clean:
	rm -rf $(B)

.PHONY: all clean
