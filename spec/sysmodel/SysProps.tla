------------------------------ MODULE SysProps ------------------------------
(***************************************************************************)
(* The properties of the current protocol (step 3 of the design notes) *)
(* and its refinement of the top-level Ideal (step 4), over SysModel.      *)
(* SysModel is the model of the code's rules; what is added here is a      *)
(* ghost variable and the properties. Each property has a deliberately    *)
(* broken variant, made in a .cfg by replacing one definition (TLC's       *)
(* "Op <- Other"), so SysModel's rules themselves are not touched.         *)
(*                                                                         *)
(* Safety at this abstraction. The model has no bits: a value is right by *)
(* its name (F1) as long as it is made from values that exist. So the      *)
(* safety property is causal: every sum a node holds, every state a node   *)
(* computes from, every input it took and every token the client counts   *)
(* was made, at some time, from all of its parts. The ghost `made` records *)
(* the sums that were so made: a sum (g, y) is made when every shard of    *)
(* group g has a node at sync point y with its part ready.                 *)
(***************************************************************************)
EXTENDS SysModel

VARIABLE made   \* the sums <<g, y>> (group g, sync point y) made from all their parts so far

varsP == <<vars, made>>

Groups == 0 .. G - 1
Points == 0 .. LJ - 1

\* the sums whose parts are all there now (CanSync's second way, for some node of every shard)
Gen == {gy \in Groups \X Points :
          \A p \in 0 .. P - 1 :
            \E b \in Act : /\ nodes[b].seat = gy[1] * P + p
                           /\ nodes[b].x = gy[2]
                           /\ (gy[2] % J # 0 \/ nodes[b].inp)}

InitP == Init /\ made = Gen
NextP == Next /\ made' = made \cup Gen'
SpecP == InitP /\ [][NextP]_varsP

\* the last sum of step s of group g: it gives H(g, s), or the token of step s for the last group
EndOf(g, s) == <<g, s * J + J - 1>>

-----------------------------------------------------------------------------
(* Safety *)

\* every sum a node holds was made
SafeSums == \A i \in Nodes : nodes[i].st # "gone" =>
                \A y \in nodes[i].hv : <<Grp(nodes[i].seat), y>> \in made

\* a node computing from position x > 0 has a state made from the sum at x - 1
SafeStates == \A i \in Act : nodes[i].x > 0 => <<Grp(nodes[i].seat), nodes[i].x - 1>> \in made

\* an input a node took exists: the request (step 0), the token of the step before (group 0),
\* or H of the same step from the group before
SafeInputs == \A i \in Act :
                 LET s == nodes[i].x \div J
                     g == Grp(nodes[i].seat)
                 IN (nodes[i].inp /\ nodes[i].x % J = 0) =>
                       IF g = 0 THEN s = 0 \/ EndOf(LAST, s - 1) \in made
                       ELSE EndOf(g - 1, s) \in made

\* every token a last-group node or the client holds was made
SafeTokens == \A s \in 0 .. ct - 1 : EndOf(LAST, s) \in made
SafeMadeTokens == \A i \in Nodes :
                     (nodes[i].st = "up" /\ Grp(nodes[i].seat) = LAST) =>
                        \A s \in 0 .. nodes[i].tk - 1 : EndOf(LAST, s) \in made

Safe == SafeSums /\ SafeStates /\ SafeInputs /\ SafeTokens /\ SafeMadeTokens

-----------------------------------------------------------------------------
(* Liveness. Faults are bounded (F, RS, HB), and NoCycle says the rank     *)
(* rises on every step, so every behaviour is finite up to stuttering.    *)
(* With weak fairness of the whole next-state relation a behaviour cannot *)
(* stop while a step is enabled. The property: if from some time on the   *)
(* world stays feasible (enough nodes up), the client gets every token.   *)

FairSpecP == SpecP /\ WF_varsP(NextP)

Feasible == ~Infeasible
Live == <>[]Feasible => <>Finished

-----------------------------------------------------------------------------
(* The other three properties are SysModel's invariants:                  *)
(*   at most one restart after the last fault the client knows of: NoZ3;  *)
(*   the guard (an assignment never moves the farthest state): NoS2;      *)
(*   bounded: the rounds stay within F + RS + 2 HB + 3: NoRcap.           *)

-----------------------------------------------------------------------------
(* Refinement of Ideal: the client's tokens are Ideal's delivered ones    *)
(* (it hands them on to the requester in order, a take-over too), and     *)
(* they are right while every one of them was made.                       *)

I == INSTANCE Ideal WITH delivered <- ct, good <- SafeTokens

IdealSafe == I!SafeSpec
IdealLive == <>[]Feasible => I!Answered

-----------------------------------------------------------------------------
(* Broken variants, swapped in by a .cfg ("CanSync <- CanSyncShort").     *)

\* a node takes a sum when all but one shard of its group have their part ready
CanSyncShort(i) ==
    LET x == nodes[i].x
        Same == {b \in Act : Grp(nodes[b].seat) = Grp(nodes[i].seat)}
        Ready == {nodes[b].seat % P : b \in {b \in Same : nodes[b].x = x /\ (x % J # 0 \/ nodes[b].inp)}}
    IN \/ \E b \in Same : x \in nodes[b].hv
       \/ Cardinality(Ready) >= P - 1 /\ nodes[i].seat % P \in Ready

\* the client counts a token as soon as a last-group node is at the step that makes it (TokNow's
\* body written out: in the swap TokNow <- TokNowEarly a reference to TokNow would be to itself)
TokNowEarly ==
    \E i \in Nodes :
        LET n == nodes[i] IN
        /\ n.st = "up" /\ Seen(i)
        /\ \/ Grp(n.seat) = LAST /\ n.tk > ct
           \/ Grp(n.seat) = LAST /\ n.hs /\ n.x \div J >= ct
           \/ /\ Grp(n.seat) = 0 /\ n.hs /\ n.x >= J
              /\ (n.x \div J - 1) + B2N(n.x % J # 0 \/ n.inp) > ct
=============================================================================
