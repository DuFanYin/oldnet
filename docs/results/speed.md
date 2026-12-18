# The model against llama.cpp

How the model on the nodes ([compute.md](../compute.md)) compares with llama.cpp's: the same numbers on one node, the same tokens with its layers split, and the ops it computes its own way. The checks are `experiments.llama.model_check` and `model-check` ([experiments.md](../experiments.md#checks)).

## Correctness

Against llama.cpp, every saved tensor of the prefill and the first decode steps is identical, with the weights mapped, loaded as a node loads them, and layer by layer.

## Split layers

A stage of P nodes shares every layer of its range ([compute.md](../compute.md#split-layers)).

- Split over 1 node, the same graphs give llama.cpp's numbers bit for bit (every saved logit, all 64 tokens).
- Split over 2, 4 and 8 nodes the sums are added in another order. Every layer alone on llama.cpp's input (`model-check --layerwise <ref> --split P`): median error 1e-7 for both kinds of layer, the worst layers 5e-4 to 1.2e-3. Those are single tokens whose input to a quantized product sits on a rounding boundary of its 8-bit blocks: the same experts, in the same order, with the same weights as llama.cpp's, and the same error for every P.
- The model amplifies such rounding: unsplit, a 1e-5 change of layer 1's input moves the last layer by 7% and the logits as much as splitting does (9-15%). Fed llama.cpp's tokens, 57-59 of 64 greedy tokens are llama.cpp's; generating freely, the tokens part at the first near tie (llama.cpp's top two are 0.03 apart at step 1). Distributed, every run gives the tokens of the same split in one process bit for bit. With the 7352-token prompt split over 8 nodes in one process (one thread each), 61 of 64 tokens are llama.cpp's when fed its tokens: QSA works with a node's own query heads and one KV head.

## Hyper-connection ops

Of the graph ops on small tensors, the hyper-connections' two fused ops took the most: ggml's `DSV4_HC_POST` (the residual combine) and `DSV4_HC_PRE` (the gated mix) took about 50 µs of a host thread each on 2048 x 4 values, with the bandwidth capped or not. ggml loops over the output's elements and works out each one's place with 64-bit divisions; the mix also takes a sigmoid (`expf`) per element. OldNet runs both as ops of its own (`ggml_custom_4d`, `graph.cpp`): the same arithmetic per element in the same order, row by row. The combine now takes 4.9 µs; the mix still takes 47.5 µs, spent in its 8192 `expf`, which a vector version would not compute bit for bit as glibc's does (each timed alone in a node, one thread, CPU padded, the bandwidth not capped). To stay bit for bit with llama.cpp the combine must not fuse its multiply and add, which ggml's code leaves in separate blocks, and the mix must, as ggml's does.
