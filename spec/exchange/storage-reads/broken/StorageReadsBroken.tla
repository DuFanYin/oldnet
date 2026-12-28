-------------------------- MODULE StorageReadsBroken --------------------------
(*****************************************************************************)
(* The broken variants of StorageReads: a configuration of this directory    *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS StorageReads

\* a node never says that it is reading: it says how much is before the value, or that it is sending it, and nothing
\* comes with that while it reads
NeverSaysReading(x) == FALSE
\* one word for reading the value and for sending it, "providing", which the fetcher takes for going on
SaysReadingWhileSending(x) == read_room[x] # "other-ready"
\* the fetcher compares two answers as it hears the second: what is sent again after it has not come
ComparesAsItHears == FALSE
\* a piece counts as given only if the fetcher lacked it when it came
CountsOnlyMissingPiece(p) == p \notin received_pieces
\* what is read is sent only to a fetcher that is asking this node now: one that switched gets nothing of it
SendsOnlyToCurrentFetcher(x) == last_asked = x
\* what is read is dropped once its last piece is sent
DropsAtOnce(x) == TRUE
\* a node's answer is compared with its last one, however long ago the fetcher switched from it to another
NeverStartsNewStay(x) == FALSE
=============================================================================
