-------------------------------- MODULE Take --------------------------------
(***************************************************************************)
(* What taking a value comes to, with no mechanism in it. Written here     *)
(* once.                                                                   *)
(*                                                                         *)
(* The models of the decisions have no datagrams: there a step is enabled  *)
(* once an up node holds its input. That takes this for granted: a value   *)
(* that a node which is up and within reach goes on holding comes to       *)
(* whoever lacks it.                                                       *)
(* Taking, Turns and Awaiting each check that their mechanism brings it    *)
(* about, in these very words. (That the condition of those models is this *)
(* one is read, not checked: they have nothing a datagram could be lost    *)
(* in.)                                                                    *)
(***************************************************************************)
\* held: a node that is up and within reach holds the value; done: who lacked it has it, or wants it no more
TakenOf(held, done) == <>[]held => <>done
=============================================================================
