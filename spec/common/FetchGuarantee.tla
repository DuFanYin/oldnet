---------------------------- MODULE FetchGuarantee ----------------------------
(*****************************************************************************)
(* What taking a value comes to, with no mechanism in it: a value that a     *)
(* node which is running and within reach goes on holding comes to whoever   *)
(* lacks it.                                                                 *)
(*                                                                           *)
(* The models of the decisions have no datagrams: there a step is enabled    *)
(* once a running node holds its input, which takes this for granted. Fetch, *)
(* StorageReads, OnDemandValues, AskPlaces, ManyFetchers, ProviderSlots,     *)
(* FetchSeveral and KeptAsks each check that their mechanism brings it       *)
(* about, in these very words. (That the condition of the decisions' models  *)
(* is this one is read, not checked: they have nothing a datagram could be   *)
(* lost in.)                                                                 *)
(*****************************************************************************)
\* held: a node that is running and within reach holds the value; done: who lacked it has it, or wants it no more
FetchedWhenHeld(held, done) == <>[]held => <>done
=============================================================================
