# A request, from its number to its end

The requester is the one endpoint outside the nodes. It submits one request and collects the tokens (`protocol/requester/requester.h`). No node is in charge of the request, and the requester addresses no particular one, because any node it chose might be destroyed. What takes the place of a node in charge is the **request header**, of which every node keeps its own copy: the request, and the tokens made of it so far (`protocol/serving/request_headers.h`).

## Coming in

Requests need an order that every node finds alike without asking. Each request has a **number**. The requester takes one above the highest that is known to the first node that tells it one, and above every number it has used before. A node that has heard no other node yet tells none. Nodes compute the lowest number first. If two requesters take the same number, the lower requester goes first (`RequestOrder`).

The requester tells nodes of its request and goes on telling until `required_writers` of them, or as many as there are shards if that is fewer, have each said that they **wrote** it to their storage. Then the request is accepted. For each node that is silent for a retry interval it tells two more. So the number of nodes told doubles with each interval while none answers, and it does not matter how many in a row are gone.

The nodes pass the request on among themselves: each reports up to `max_request_reports` of the requests it knows in the datagrams it sends anyway, and a node that hears of one it lacks fetches it like any other value. The number of writers is chosen so that a blow that falls before the request has spread hardly ever takes all of them. If it does, the nodes learn of the request again, because the requester goes on saying it to one node once per refresh interval, and to another when that one does not answer.

A node reports only what its storage has written, so what it said stays true when its process restarts. Its storage may be lost, though, and then it says less than before. So requesters and nodes go by which word was said last, by its stamp, and not by which datagram came last.

## Being computed

After each input a node decides again which request to compute: the first in the order of which no live node says that it has every token (`RequestHeaders::choose_request`). If it is computing one already, it changes to an earlier one only when nobody has said for a failure timeout that the earlier one is complete, since such a word may still be on its way, and to change costs its KV cache.

The node then has a **run** of that request in its **lane**: the values in memory, the KV cache, the step it is at (`protocol/serving/lane.h`). A run ends when another request is chosen or the request is over. Then all that belongs to it goes at once. Answers of the compute side and the storage that were still on their way carry the run they were asked for, and are ignored.

The last stage yields the tokens. Every node fetches them into its header, and so does the requester, from any node that says it has the next one. The first stage needs each token as the input of its next step. The others need it to know how far the request is.

## Ending

A request ends for a node in two steps.

- **Every token is written.** From then on the node computes nothing for it, and drops its logs and snapshots. The header stays, because the requester may still lack a token.
- **The requester has moved on.** Once it has every token, the requester announces its next number, which names no request yet. A node that hears a number of a requester knows that the requester's lower ones have ended, and drops their headers.

The requester is done when `required_writers` nodes have written the new number. So the end spreads as the request did, and needs no list of who still keeps something. A node that was away learns of it as soon as it reports the old number to anyone who knows the new one.
