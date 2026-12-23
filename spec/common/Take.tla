-------------------------------- MODULE Take --------------------------------
(***************************************************************************)
(* What taking a value comes to, with no mechanism in it. Written here     *)
(* once.                                                                   *)
(*                                                                         *)
(* Integrated has no datagrams: there a step is enabled once an up node    *)
(* holds its input. That takes this for granted: a value that a node which *)
(* is up and within reach goes on holding comes to whoever lacks it.       *)
(* Taking, Turns and Awaiting each check that their mechanism brings it    *)
(* about, in these very words. (That Integrated's condition is this one is *)
(* read, not checked: Integrated has nothing a datagram could be lost in.) *)
(***************************************************************************)
\* held: a node that is up and within reach holds the value; done: who lacked it has it, or wants it no more
TakenOf(held, done) == <>[]held => <>done
=============================================================================
