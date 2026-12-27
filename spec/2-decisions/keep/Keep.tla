-------------------------------- MODULE Keep --------------------------------
(***************************************************************************)
(* Values kept, and who leaves a shard. A node writes to its storage (its  *)
(* log) what it used and made of each step of its stage, and a node that   *)
(* lost its KV cache replays its own log. No value is ever said to be      *)
(* gone: a node takes a value of a node that holds it, and a step that     *)
(* nobody holds is done as an ordinary step. A node leaves its shard only  *)
(* on the word of a node of its shard with a lower id, heard while there   *)
(* is a shard with no node for it to go to.                                *)
(*                                                                         *)
(* There are no messages and no time, only the order of events. That a     *)
(* value an up node holds comes to whoever asks for it is taken as given   *)
(* (Taken, ../../4-exchange/taking/), and so is who is where. A shard with *)
(* no node is filled by a node that may leave its own, which goes there by *)
(* itself; which of them, where there are several, is left open here       *)
(* (../filling/).                                                          *)
(*                                                                         *)
(* A step t of stage g: the input (stage 0: a chunk of the prompt, t < PR, *)
(* or token t - 1; else what stage g - 1 handed on at t and, with more     *)
(* shards than one a stage, the sum of that stage's handoff, added of its  *)
(* shards' parts); then the stage's all-reduce, whose sum every node of    *)
(* the stage needs to finish the step. Finishing it, a node of the last    *)
(* stage has the token (t >= PR - 1), a node of another its shard's part   *)
(* of the handoff. An entry of the log (lg) is a step whole: its input and *)
(* the sum. The handoff's parts are the shard's own (hp). The requester is *)
(* silent for good: the prompt is in the nodes' storage, the tokens in the *)
(* last stage's log.                                                       *)
(*                                                                         *)
(* With HEAD, a token a node holds also goes into its head (in its         *)
(* storage; a node takes the tokens its head lacks of one whose head has   *)
(* them), and a node lets the request go: once its own head has every      *)
(* token, or once it is told the request ended, it drops its KV cache, its *)
(* log and its parts and computes the request no more; told the end, it    *)
(* drops its head too, the request itself with it. The requester may end   *)
(* the request at any time (ENDS). Without HEAD there is no head, and the  *)
(* request's things are kept for good.                                     *)
(*                                                                         *)
(* The operators a broken variant swaps in (broken/KeepBroken.tla) are     *)
(* marked "rule".                                                          *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS G, P, N, T,  \* stages, shards a stage, nodes, steps
    PR,      \* the prompt's steps: step t >= PR takes token t - 1; steps before PR - 1 give no token
    FA,      \* at most so many faults in all
    DN, RS, WP, MIS,  \* at most so many stops, restarts, wipes (each with a restart), misjudged moves
    HEAD,    \* the head is modelled, and the request is let go once done or ended (FALSE: kept for good)
    ENDS,    \* at most so many times the requester ends the request (0 or 1; with HEAD)
    ROOM     \* a node's storage may be found too full at any time (FALSE: there is always room)
ASSUME HEAD \in BOOLEAN /\ ENDS \in 0 .. 1 /\ (ENDS > 0 => HEAD) /\ ROOM \in BOOLEAN

VARIABLES st,  \* "up"; "off": down, may come back; "gone"
    at,      \* the shard it is on
    w,       \* the weights of its shard are loaded
    p,       \* its KV cache: the step it has done (-1: the empty one)
    in,      \* "none"; else it has the input of step p + 1 in hand, has made its part of that step's all-reduce,
             \* and waits for the sum: "any": of who has it, or added of the parts; "parts": added of the parts only
    lg,      \* its log, by stage: the steps it holds whole
    hp,      \* the parts of handoffs in its storage: <<shard, step>>
    wt, pr,  \* the weights in its storage; the request itself is in its storage
    said,    \* the nodes whose word it has that they are on its shard, heard since it may go (the word may be old by now)
    ok,      \* a ghost: no fault since it had the first of those words, nor since any word the ones it heard went on
             \* had (when it heard them)
    hd,      \* the tokens in its head, in its storage (with HEAD)
    te,      \* it was told the request ended: the lane's last admission row, in its storage, kept once heard
    ended,   \* the requester ended the request
    made,    \* a ghost: the last token was made once, as every node would come to be told (read by a variant alone)
    dn, rs, wp, mis
vars == <<st, at, w, p, in, lg, hp, wt, pr, said, ok, hd, te, ended, made, dn, rs, wp, mis>>
spent == <<dn, rs, wp, mis>>
req == <<hd, te, ended, made>>

Is(x) == x = TRUE         \* a condition taken as one value: TLC would make a successor for each witness of its \E
S == G * P
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Stages == 0 .. G - 1
Steps == 0 .. T - 1
Tokens == {t \in Steps : t >= PR - 1}  \* the steps that give a token
Home(n) == n % S
ShardsOf(g) == {q \in Shards : q \div P = g}
Up == {n \in Nodes : st[n] = "up"}
Stage(n) == at[n] \div P
Of(g) == {n \in Up : Stage(n) = g}
\* how far the log is whole from the start (-1: not at all)
L(n, g) == LET X == {t \in -1 .. T - 1 : \A u \in 0 .. t : u \in lg[n][g]} IN CHOOSE t \in X : \A u \in X : u <= t
Lat(n) == L(n, Stage(n))

\* who gives what: any node that is up gives what is in its storage, wherever it is now; one of the stage what it has
\* in hand
Logged(g, t) == \E m \in Up : t \in lg[m][g]
Handoff(g, t) == \A k \in ShardsOf(g) : \E m \in Up : <<k, t>> \in hp[m]
InputThere(g, t) ==
    \/ Logged(g, t)
    \/ \E m \in Of(g) : in[m] # "none" /\ p[m] + 1 = t
    \/ g = 0 /\ t < PR /\ \E m \in Up : pr[m]
    \/ g = 0 /\ t >= PR /\ Logged(G - 1, t - 1)
    \/ g > 0 /\ Logged(g - 1, t) /\ (P = 1 \/ Handoff(g - 1, t))

-----------------------------------------------------------------------------
\* The rules a broken variant swaps out.

\* rule: a value that comes to hand goes into the log, and the copy in memory stays until it is written; so what a
\* node made of a step is in its log for good (till the request is done, which is not modelled)
Logs(n, g, t) == lg[n][g] \cup {t}
\* rule: a node keeps its part of every handoff it made, not of the last one only. The last stage hands on nothing
Parts(n, t) == IF Stage(n) = G - 1 THEN hp[n] ELSE hp[n] \cup {<<at[n], t>>}
\* rule: having made its part of an all-reduce, a node waits for the sum both ways at once: of a node of its stage
\* that has it, or added of the parts of every shard of the stage. Neither way waits for the other to fail
Waits(n) == "any"
\* rule: a node fills its log at any time: not waiting for an input, nor for its own replay
MayFill(n) == TRUE
\* rule: a node replays a step off its own log, asking nobody
MayReplay(n) == TRUE
\* rule: with no room in its storage, a node lets go of its log of a stage it is not on, while the request goes on;
\* never of the stage it is on
MayLetGoLog(n, g) == Stage(n) # g
\* or of any stage's, as long as it holds no KV cache of the request (one that waits its turn in the node's queue)
MayLetGoLogUncomputed(n, g) == Stage(n) # g \/ (p[n] = -1 /\ in[n] = "none")
\* rule: a node leaves on the word of a node of its shard with a lower id; the lowest one never leaves
Lower(m, n) == m < n
\* rule: a node that may leave goes at once, waiting for nothing of the one that stays
Ready(n) == TRUE
\* rule: a node lets the request go once its own head has every token, or once it is told the request ended
LetsGo(n) == Tokens \subseteq hd[n] \/ te[n]
\* rule: the end comes to every node that is up, at any time after it is said: every datagram carries the lane's
\* last admission row, the end with it, and the row stays
EndHeard(n) == ended

-----------------------------------------------------------------------------
Init ==
    /\ st = [n \in Nodes |-> "up"]
    /\ at = [n \in Nodes |-> Home(n)]
    /\ w = [n \in Nodes |-> TRUE]
    /\ p = [n \in Nodes |-> -1] /\ in = [n \in Nodes |-> "none"]
    /\ lg = [n \in Nodes |-> [g \in Stages |-> {}]] /\ hp = [n \in Nodes |-> {}]
    /\ wt = [n \in Nodes |-> Shards]
    /\ pr = [n \in Nodes |-> TRUE]
    /\ said = [n \in Nodes |-> {}] /\ ok = [n \in Nodes |-> TRUE]
    /\ hd = [n \in Nodes |-> {}] /\ te = [n \in Nodes |-> FALSE] /\ ended = FALSE /\ made = FALSE
    /\ dn = 0 /\ rs = 0 /\ wp = 0 /\ mis = 0

\* a node on a shard loads its weights: its own, or pulled of a node that stores them (and then stored)
Load(n) ==
    /\ n \in Up /\ ~w[n] /\ Is(\E m \in Up : at[n] \in wt[m])
    /\ w' = [w EXCEPT ![n] = TRUE] /\ wt' = [wt EXCEPT ![n] = @ \cup {at[n]}]
    /\ UNCHANGED <<st, at, p, in, lg, hp, pr, said, ok, req, spent>>

\* with HEAD, a token a node comes to hold goes into its head; the last one told made (a variant's)
Head(n, g, t) == /\ hd' = IF HEAD /\ g = G - 1 /\ t \in Tokens THEN [hd EXCEPT ![n] = @ \cup {t}] ELSE hd
                 /\ made' = (made \/ (HEAD /\ g = G - 1 /\ t = T - 1))
                 /\ UNCHANGED <<te, ended>>

\* the log's next step, of any other node that holds that step of the stage's log
FillLog(n) ==
    /\ n \in Up /\ Lat(n) < T - 1 /\ Is(MayFill(n)) /\ ~LetsGo(n)
    /\ LET g == Stage(n)  t == Lat(n) + 1 IN
        /\ Is(\E m \in Up \ {n} : t \in lg[m][g])
        /\ lg' = [lg EXCEPT ![n][g] = @ \cup {t}]
        /\ Head(n, g, t)
    /\ UNCHANGED <<st, at, w, p, in, hp, wt, pr, said, ok, spent>>

\* a step that is in its log, on its own KV cache: nothing asked of anyone. Its part of the handoff is made again
Replay(n) ==
    /\ n \in Up /\ w[n] /\ p[n] < Lat(n) /\ Is(MayReplay(n)) /\ ~LetsGo(n)
    /\ p' = [p EXCEPT ![n] = @ + 1] /\ in' = [in EXCEPT ![n] = "none"]
    /\ hp' = [hp EXCEPT ![n] = Parts(n, p[n] + 1)]
    /\ UNCHANGED <<st, at, w, lg, wt, pr, said, ok, req, spent>>

\* a step not yet in its log: the input, of who has it, and its part of the all-reduce made; then the sum
TakeInput(n) ==
    /\ n \in Up /\ w[n] /\ p[n] = Lat(n) /\ p[n] < T - 1 /\ in[n] = "none" /\ ~LetsGo(n)
    /\ Is(InputThere(Stage(n), p[n] + 1))
    /\ in' = [in EXCEPT ![n] = Waits(n)]
    /\ UNCHANGED <<st, at, w, p, lg, hp, wt, pr, said, ok, req, spent>>
AllParts(n) == \A k \in ShardsOf(Stage(n)) : \E m \in Up : at[m] = k /\ in[m] # "none" /\ p[m] = p[n]
Finish(n) ==
    /\ n \in Up /\ w[n] /\ in[n] # "none" /\ ~LetsGo(n)
    /\ LET g == Stage(n)  t == p[n] + 1 IN
        /\ Is((in[n] = "any" /\ Logged(g, t)) \/ AllParts(n))
        /\ lg' = [lg EXCEPT ![n][g] = Logs(n, g, t)]
        /\ p' = [p EXCEPT ![n] = t] /\ in' = [in EXCEPT ![n] = "none"]
        /\ hp' = [hp EXCEPT ![n] = Parts(n, t)]
        /\ Head(n, g, t)
    /\ UNCHANGED <<st, at, w, wt, pr, said, ok, spent>>

\* who may leave its shard: one that has the word of a node of its shard with a lower id, heard since there is a shard
\* for it to go to (../filling/ has the rule, and what it is for). Nothing of how far either is
Empty(q) == Is(\A m \in Up : at[m] # q)
\* a node may find itself paired with a shard that has no node, or take one so wrongly
MayBePaired == Is(\E q \in Shards : Empty(q)) \/ mis < MIS
\* a step after which it may not ends the pairs: with them go the words heard in them. n is the node that moves or starts
Unpaired(n) == [x \in Nodes |-> x = n \/ ~MayBePaired']
Stays(m, n) == m \in Up /\ at[m] = at[n] /\ Lower(m, n)
Hear(n, m) == /\ n \in Up /\ MayBePaired /\ Is(Stays(m, n)) /\ m \notin said[n]
              /\ said' = [said EXCEPT ![n] = @ \cup {m}]
              /\ ok' = [ok EXCEPT ![n] = IF said[n] = {} THEN ok[m] ELSE @ /\ ok[m]]
              /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, req, spent>>
MayLeave(n) == Is(n \in Up /\ said[n] # {} /\ Ready(n))
Go(n, q) == /\ at' = [at EXCEPT ![n] = q]
            /\ w' = [w EXCEPT ![n] = FALSE] /\ p' = [p EXCEPT ![n] = -1] /\ in' = [in EXCEPT ![n] = "none"]
            /\ UNCHANGED <<st, lg, hp, wt, pr, req>>
            /\ said' = [x \in Nodes |-> IF Unpaired(n)[x] THEN {} ELSE said[x]]
            /\ ok' = [x \in Nodes |-> Unpaired(n)[x] \/ ok[x]]
\* a node that may leave goes to a shard with no node
Fill(n, q) == Empty(q) /\ MayLeave(n) /\ UNCHANGED spent /\ Go(n, q)
\* "this shard has no node", taken so wrongly
Misjudged(n) == /\ mis < MIS /\ mis' = mis + 1 /\ MayLeave(n)
                /\ \E q \in Shards \ {at[n]} : ~Empty(q) /\ Go(n, q)
                /\ UNCHANGED <<dn, rs, wp>>

-----------------------------------------------------------------------------
\* Faults. ks: how much of the log had been written (the last steps may not have been; they go with the KV cache)
Fail(n, to, ks, wiped) ==
    /\ dn + rs + wp < FA
    /\ st[n] = "up" /\ st' = [st EXCEPT ![n] = to] /\ at' = [at EXCEPT ![n] = Home(n)]
    /\ w' = [w EXCEPT ![n] = FALSE] /\ p' = [p EXCEPT ![n] = -1] /\ in' = [in EXCEPT ![n] = "none"]
    /\ lg' = [lg EXCEPT ![n] = [g \in Stages |-> {t \in @[g] : t < ks}]]
    /\ hp' = [hp EXCEPT ![n] = {x \in @ : x[2] < ks}]
    /\ wt' = IF wiped THEN [wt EXCEPT ![n] = {}] ELSE wt
    /\ pr' = IF wiped THEN [pr EXCEPT ![n] = FALSE] ELSE pr
    /\ said' = [said EXCEPT ![n] = {}]
    /\ ok' = [x \in Nodes |-> IF x # n /\ said[x] # {} THEN FALSE ELSE IF x = n THEN TRUE ELSE ok[x]]
    \* a token goes from the head with its step of the log, if that was not written; a wipe takes the head whole
    /\ hd' = [hd EXCEPT ![n] = IF wiped THEN {} ELSE {t \in @ : t < ks \/ t \notin lg[n][G - 1]}]
    /\ te' = IF wiped THEN [te EXCEPT ![n] = FALSE] ELSE te
    /\ UNCHANGED <<ended, made, mis>>
Hope(X) == Is(Cardinality(X) >= S /\ (\A q \in Shards : \E n \in X : q \in wt[n]) /\ \E n \in X : pr[n])
Alive == {n \in Nodes : st[n] # "gone"}
StoredBy(X) == Is((\A q \in Shards : \E m \in X : q \in wt[m]) /\ \E m \in X : pr[m])
Stop(n) == dn < DN /\ dn' = dn + 1 /\ Fail(n, "gone", 0, TRUE) /\ Hope(Alive \ {n}) /\ UNCHANGED <<rs, wp>>
Restart(n) == /\ rs < RS /\ rs' = rs + 1 /\ UNCHANGED <<dn, wp>>
              /\ \E ks \in 0 .. T : /\ Is(ks \in 1 .. T - 1 => \E g \in Stages : ks - 1 \in lg[n][g])
                                    /\ Fail(n, "off", ks, FALSE)
Wipe(n) == /\ wp < WP /\ wp' = wp + 1 /\ UNCHANGED <<dn, rs>> /\ Fail(n, "off", 0, TRUE) /\ StoredBy(Alive \ {n})
Back(n) == /\ st[n] = "off" /\ st' = [st EXCEPT ![n] = "up"]
           /\ UNCHANGED <<at, w, p, in, lg, hp, wt, pr, req, spent>>
           /\ said' = [x \in Nodes |-> IF Unpaired(n)[x] THEN {} ELSE said[x]]
           /\ ok' = [x \in Nodes |-> Unpaired(n)[x] \/ ok[x]]

\* The world's: n's storage is found too full, whatever fills it (other requests' heads and logs), and n lets go of its
\* log of stage g, its parts of that stage's handoffs with it
MakeRoom(n, g) ==
    /\ ROOM /\ n \in Up /\ Is(MayLetGoLog(n, g))
    /\ LET parts == {x \in hp[n] : x[1] \in ShardsOf(g)} IN
        /\ lg[n][g] # {} \/ parts # {}
        /\ hp' = [hp EXCEPT ![n] = @ \ parts]
    /\ lg' = [lg EXCEPT ![n][g] = {}]
    /\ UNCHANGED <<st, at, w, p, in, wt, pr, said, ok, req, spent>>

-----------------------------------------------------------------------------
\* The head and letting go (with HEAD)

\* a node takes the tokens its head lacks of nodes whose heads have them (the head is everyone's)
TakeTokens(n) ==
    /\ n \in Up /\ ~te[n]
    /\ LET there == {t \in Tokens \ hd[n] : \E m \in Up : t \in hd[m]} IN
        /\ there # {} /\ hd' = [hd EXCEPT ![n] = @ \cup there]
    /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, said, ok, te, ended, made, spent>>
\* the requester ends the request, at any time: its tokens are all in, or it asks for another
End == /\ ENDS > 0 /\ ~ended /\ ended' = TRUE
       /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, said, ok, hd, te, made, spent>>
\* a node that is up is told the end
HearEnd(n) == /\ n \in Up /\ ~te[n] /\ Is(EndHeard(n)) /\ te' = [te EXCEPT ![n] = TRUE]
              /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, said, ok, hd, ended, made, spent>>
\* what a node computes of the request: its KV cache, the input in hand, its log, its parts of handoffs
Holds(n) == p[n] >= 0 \/ in[n] # "none" \/ (\E g \in Stages : lg[n][g] # {}) \/ hp[n] # {}
\* a node that lets the request go drops what it computes of it; told the end, its head too, the request with it
Drop(n) ==
    /\ n \in Up /\ LetsGo(n) /\ (Holds(n) \/ (te[n] /\ (hd[n] # {} \/ pr[n])))
    /\ p' = [p EXCEPT ![n] = -1] /\ in' = [in EXCEPT ![n] = "none"]
    /\ lg' = [lg EXCEPT ![n] = [g \in Stages |-> {}]] /\ hp' = [hp EXCEPT ![n] = {}]
    /\ hd' = IF te[n] THEN [hd EXCEPT ![n] = {}] ELSE hd
    /\ pr' = IF te[n] THEN [pr EXCEPT ![n] = FALSE] ELSE pr
    /\ UNCHANGED <<st, at, w, wt, said, ok, te, ended, made, spent>>

Own(n) == \/ Load(n) \/ FillLog(n) \/ Replay(n) \/ TakeInput(n) \/ Finish(n)
          \/ (\E q \in Shards : Fill(n, q)) \/ (\E m \in Nodes : Hear(n, m))
          \/ TakeTokens(n) \/ HearEnd(n) \/ Drop(n)
Progress == \E n \in Nodes : Own(n)
World == \/ \E n \in Nodes : Stop(n) \/ Restart(n) \/ Wipe(n) \/ Back(n) \/ Misjudged(n)
         \/ \E n \in Nodes, g \in Stages : MakeRoom(n, g)
         \/ End
Next == Progress \/ World
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* Properties

\* feasible: as many nodes as there are shards are up, and each shard's weights and the request are in the storage of
\* one of them
Feasible == Hope(Up)
\* done: every token is in the last stage's log or the head of a node that is up; or the requester ended the request
Done == ended \/ \A t \in Tokens : \E m \in Up : t \in lg[m][G - 1] \/ t \in hd[m]
\* complete: feasible and not done, something can be done (with Onward: it comes to an end, and ends done)
NoStall == Feasible /\ ~Done => ENABLED Progress

\* a node that has passed a step holds that step: done no further than its log is whole
Kept == \A n \in Up : p[n] <= Lat(n)
\* a move by itself leaves no shard without a node, unless a fault came after a word of the chain it went on: the
\* word it had, the word the one it heard had had, and so on. So a fault before its own word is one too, for it may
\* empty the shard: m has the word of a lower k, k stops, n hears m, and m and then n leave
NoneEmptied == [][st' = st => \A n \in Nodes : at'[n] # at[n] /\ ok[n]
                                  => \E m \in Up : at'[m] = at[n]]_vars
\* the same with no exception: holds in a world with no fault
NoneEmptiedEver == [][st' = st => \A n \in Nodes : at'[n] # at[n]
                                      => \E m \in Up : at'[m] = at[n]]_vars
\* the request is over for n: its own head has every token, or it was told the request ended
Over(n) == Tokens \subseteq hd[n] \/ te[n]
\* thrift: a node's KV cache goes back only by its own fault or its own move, never by another's (or as it lets the
\* request go, the request over for it)
NoneTakenBack == [][\A n \in Nodes : p'[n] < p[n] => st'[n] # st[n] \/ at'[n] # at[n] \/ Over(n)]_vars

\* a node lets a request's log go only once the request is over for it, a fault aside (and, where its storage may be too
\* full, its log of a stage it is not on)
NoneDroppedEarly ==
    [][\A n \in Nodes : st'[n] = st[n] /\ (\E g \in Stages : ~(lg[n][g] \subseteq lg'[n][g]) /\ (ROOM => g = Stage(n)))
                          => Over(n)]_vars
\* what is left of the request at a node once it is done: what the node computes of it; once it ended, its head and
\* the request itself too (the lane's last admission row stays)
Left(n) == \/ p[n] >= 0 \/ in[n] # "none" \/ (\E g \in Stages : lg[n][g] # {}) \/ hp[n] # {}
           \/ ended /\ (hd[n] # {} \/ pr[n])
\* thrift: once the request is done or ended, while an up node keeps something of it, something can be done (with
\* Onward: in the end no node that is up keeps anything of it)
LetGo == Done /\ (\E n \in Up : Left(n)) => ENABLED Progress

\* What happens by itself comes to an end (so NoStall is that it ends done): each step but a fault or a misjudged
\* move raises Rank; letting go of the log of a stage a node is not on too
RECURSIVE Sum(_, _)
Sum(f, X) == IF X = {} THEN 0 ELSE LET x == CHOOSE y \in X : TRUE IN f[x] + Sum(f, X \ {x})
Covered == Cardinality({q \in Shards : ~Empty(q)})
Work(n) == 20 * p[n] + (IF in[n] # "none" THEN 1 ELSE 0) + (IF w[n] THEN 1 ELSE 0) + Cardinality(wt[n])
           + Cardinality(said[n])
           + Sum([g \in Stages |-> IF g = Stage(n) THEN 10 * Cardinality(lg[n][g])
                                   ELSE -Cardinality(lg[n][g]) - Cardinality({x \in hp[n] : x[1] \in ShardsOf(g)})],
                 Stages)
\* letting go: over, then what it computes dropped, then (told the end) its head dropped
Clear(n) == ~(p[n] >= 0 \/ in[n] # "none" \/ (\E g \in Stages : lg[n][g] # {}) \/ hp[n] # {})
Gone(n) == IF ~Over(n) THEN 0 ELSE IF ~Clear(n) THEN 1 ELSE IF hd[n] # {} \/ pr[n] THEN 2 ELSE 3
Let == 1000000 * Sum([n \in Nodes |-> Gone(n)], Nodes) + 1000 * Cardinality({n \in Nodes : te[n]})
       + Sum([n \in Nodes |-> Cardinality(hd[n])], Nodes)
Rank == 100000 * Covered + Sum([n \in Nodes |-> Work(n)], Nodes) + Let
Onward == [][spent' = spent /\ st' = st /\ ended' = ended /\ (\A n \in Nodes : at'[n] # at[n] => ok[n])
             => Rank' > Rank]_vars
=============================================================================
