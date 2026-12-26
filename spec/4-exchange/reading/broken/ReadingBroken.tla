---------------------------- MODULE ReadingBroken ----------------------------
(***************************************************************************)
(* Reading's broken variants: a configuration of this directory swaps one  *)
(* in ("Op <- Other"). Each must fail the property its configuration       *)
(* names.                                                                  *)
(***************************************************************************)
EXTENDS Reading

\* a node never says that it is reading: it says how much is before the value, or that it is sending it, and nothing
\* comes with that while it reads
ReadingNotSaid(x) == FALSE
\* one word for reading the value and for sending it, "giving", which the asker takes for going on
GivingIsOneWord(x) == room[x] # "other-ready"
\* the asker compares two answers as it hears the second: what is sent again after it has not come
AsItHears == FALSE
\* a piece counts as given only if the asker lacked it when it came
GaveNew(p) == p \notin got
\* what is read is sent only to an asker that is asking this node now: one that moved on gets nothing of it
ReadForWhoAsksNow(x) == last = x
\* what is read is let go once its last piece is sent
OverAtOnce(x) == TRUE
\* a node's answer is compared with its last one, however long ago the asker left it for another
AnewNever(x) == FALSE
=============================================================================
