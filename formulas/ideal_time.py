"""A request's ideal time, the yardstick: the link and the core free, the protocol's work the least.

  t_ideal = t_in + (m + G - 1) t_chunk + (n - 1) t_token

m the prompt's chunks (a pipeline, full), t_chunk a chunk on a stage, n the tokens generated, t_in a poll
period at most and the request's way to the nodes. t_chunk is measured, not reckoned.
"""

from . import facts

CHUNK_STAGE_S = 0.715  # a prompt's chunk on a stage, the pipeline full: measured (an earlier simulator)


def main():
    G, P, S = facts.layout()
    m = 30
    facts.head(f"{G} x {P}; a chunk on a stage {CHUNK_STAGE_S} s (measured)")
    facts.say("prompt_30_chunks_s", f"{(m + G - 1) * CHUNK_STAGE_S:.1f}", "30 chunks through every stage")


if __name__ == "__main__":
    main()
