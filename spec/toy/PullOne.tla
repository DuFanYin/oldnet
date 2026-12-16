---------------------------- MODULE PullOne ----------------------------
(* A toy to try the tools on: one value, made by its maker, pulled by    *)
(* a taker over a link that may lose messages. The value's bits follow   *)
(* from its name, so a copy is right if it equals the made value.        *)
(* BROKEN = TRUE lets the taker make up a value of its own when a pull    *)
(* is lost, which the safety property must catch.                        *)
EXTENDS Naturals, FiniteSets

CONSTANTS Bits, BROKEN

VARIABLES made, held, net

vars == <<made, held, net>>

Value == 7            \* the value's bits: a function of its name

Init == /\ made = FALSE
        /\ held = 0        \* 0: nothing held
        /\ net = {}

Make == /\ ~made
        /\ made' = TRUE
        /\ UNCHANGED <<held, net>>

Pull == /\ held = 0        \* 0: nothing held
        /\ net' = net \cup {"pull"}
        /\ UNCHANGED <<made, held>>

Answer == /\ "pull" \in net
          /\ made
          /\ net' = (net \ {"pull"}) \cup {"value"}
          /\ UNCHANGED <<made, held>>

Take == /\ "value" \in net
        /\ held' = Value
        /\ net' = net \ {"value"}
        /\ UNCHANGED made

Lose == /\ net # {}
        /\ \E m \in net : net' = net \ {m}
        /\ UNCHANGED <<made, held>>

Guess == /\ BROKEN
         /\ held = 0        \* 0: nothing held
         /\ \E b \in Bits : held' = b
         /\ UNCHANGED <<made, net>>

Done == /\ held = Value
        /\ UNCHANGED vars

Next == Make \/ Pull \/ Answer \/ Take \/ Lose \/ Guess \/ Done

Spec == Init /\ [][Next]_vars
        /\ WF_vars(Make) /\ WF_vars(Pull)
        \* a link that loses messages may not lose them forever: an answer or a
        \* value that keeps becoming possible is eventually delivered
        /\ SF_vars(Answer) /\ SF_vars(Take)

TypeOK == /\ made \in BOOLEAN
          /\ held \in {0} \cup Bits \cup {Value}
          /\ net \subseteq {"pull", "value"}

Safe == held # 0 => held = Value

Gets == <>(held = Value)
=========================================================================
