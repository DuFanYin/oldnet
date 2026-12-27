-------------------------------- MODULE Whole --------------------------------
(***************************************************************************)
(* Keep's decisions with what Keep takes as given put back in, small: what *)
(* a node says it holds apart from what it holds, whom a node asks found   *)
(* in a roster that may be old, and a network that cuts a node off. Keep   *)
(* (../keep/), Roster (../../4-exchange/roster/) and Taking                *)
(* (../../4-exchange/taking/) each hold alone; this model asks whether     *)
(* they hold together, where each takes the others as given:               *)
(*                                                                         *)
(*   - a node says how far its log of a stage is whole (its record), and   *)
(*     an asker asks only a node that says it holds the value. Whether a   *)
(*     value nobody truly holds, while somebody says he does, is made      *)
(*     again (Keep cannot tell, for there to say is to hold; Taking cannot *)
(*     tell, for there the asker moves on from a node that gives nothing); *)
(*   - whether one rule waits for another that waits for it: filling a     *)
(*     log, leaving a shard for one with no node;                          *)
(*   - the roster says only whom to ask: whether a roster that is old, or  *)
(*     says too much, makes a node do what it need not (a cost) or never   *)
(*     do what it must (a stall).                                          *)
(*                                                                         *)
(* One request, as in Keep: a step t of stage g takes an input and then    *)
(* the stage's all-reduce; a node writes the step to its log. The model    *)
(* takes Keep's actions and changes where a value comes from: in Keep any  *)
(* up node gives what is in its storage; here a node m gives a value to n  *)
(* only if m is up, within n's reach, among the nodes n's roster (or the   *)
(* layout) names for the value's stage, says it holds the value, and does  *)
(* hold it. An ask that brings nothing is no step at all: the asker asks   *)
(* another, or the same one again (Taking checks that it moves on; here    *)
(* that is taken as given). So a node that says it holds what it does not  *)
(* only takes the asker's time, unless some rule waits for what is said.   *)
(*                                                                         *)
(* A record is the node's own and current: what a node heard of another's  *)
(* record may be older, which only makes an ask come to nothing; that is   *)
(* not modelled. The roster is: n's entry in m's roster is what n said     *)
(* where it is and whose stages' logs it keeps away from its place, when m *)
(* last heard it from n (Listed: two nodes that stay up come to hold each  *)
(* other's entry as it is). The entry of a node that stopped stays as it   *)
(* was last heard.                                                         *)
(*                                                                         *)
(* No time and no datagrams; the request's head (its admission, the lane,  *)
(* the tokens told) is not here but for one count a broken variant reads.  *)
(* The operators a broken variant swaps in (broken/WholeBroken.tla) are    *)
(* marked "rule".                                                          *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS G, P, N, T,  \* stages, shards a stage, nodes, steps
    PR,      \* the prompt's steps: step t >= PR takes token t - 1; steps before PR - 1 give no token
    FA,      \* at most so many stops, restarts and wipes in all
    DN, RS, WP, MIS,  \* at most so many stops, restarts, wipes (each with a restart), misjudged moves
    CUTS,    \* at most so many times a node is cut off from the rest (and the cut heals)
    LOSSES,  \* at most so many asks come to nothing for a reason of the network's (a lost datagram)
    UNREAD,  \* at most so many times a step of a log can be read no more while the process runs (the storage's)
    ASIDE    \* at most so many times a node turns to a request before this one in its queue, and then back to this one

VARIABLES st,  \* "up"; "off": down, may come back; "gone"
    at,      \* the shard it is on
    w,       \* the weights of its shard are loaded
    p,       \* its KV cache: the step it has done (-1: the empty one)
    in,      \* it has the input of step p + 1 in hand, has made its part of that step's all-reduce and waits for the sum
    lg,      \* its log, by stage: the steps it holds whole
    hp,      \* the parts of handoffs in its storage: <<shard, step>>
    wt, pr,  \* the weights in its storage; the request itself is in its storage
    said,    \* the nodes whose answer it has that they are on its shard, heard since it may go (it may be old by now)
    ok,      \* a ghost: no fault since it had the first of those answers, nor since any the ones it heard went on had
    ros,     \* ros[m][n]: n's entry in m's roster, as m last heard it: <<where n is, the stages whose log it keeps
             \* away from its place>>
    hw,      \* hw[n][g]: how far n's log of stage g ever came since its storage was last emptied (a variant's record)
    tk,      \* the last token any node made, as far as it ever came (what the head tells; a variant's)
    iso,     \* the node cut off from the rest, {} for none
    gaveup,  \* gaveup[m]: the <<node, stage, step>> m asks no more (a variant's alone)
    dn, rs, wp, mis, cuts, losses, unread, aside
vars == <<st, at, w, p, in, lg, hp, wt, pr, said, ok, ros, hw, tk, iso, gaveup, dn, rs, wp, mis, cuts, losses, unread,
          aside>>
spent == <<dn, rs, wp, mis, cuts, losses, unread, aside>>
faults == <<dn, rs, wp>>

Is(x) == x = TRUE         \* a condition taken as one value: TLC would make a successor for each witness of its \E
Max(a, b) == IF a > b THEN a ELSE b
S == G * P
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Stages == 0 .. G - 1
Steps == 0 .. T - 1
Home(n) == n % S
ShardsOf(g) == {q \in Shards : q \div P = g}
Up == {n \in Nodes : st[n] = "up"}
Stage(n) == at[n] \div P
Of(g) == {n \in Up : Stage(n) = g}
\* how far the log is whole from the start (-1: not at all)
L(n, g) == LET X == {t \in -1 .. T - 1 : \A u \in 0 .. t : u \in lg[n][g]} IN CHOOSE t \in X : \A u \in X : u <= t
Lat(n) == L(n, Stage(n))
\* datagrams pass between a and b
Reach(a, b) == (a \in iso) = (b \in iso)

\* a node's roster entry as it says it now, and as the layout has it
Away(n) == {g \in Stages : lg[n][g] # {} /\ at[n] \notin ShardsOf(g)}
Entry(n) == <<at[n], Away(n)>>
Layout(n) == <<Home(n), {}>>

-----------------------------------------------------------------------------
\* The rules a broken variant swaps out.

\* rule: the roster says which stages' logs a node keeps away from its place (it may say less: see the README)
AwayListed(m, n, g) == g \in ros[m][n][2]
\* whom m may ask for a value of stage g: the layout's nodes of the stage, and those m's roster says are on it or
\* keep its log. Only whom to ask: whether one holds the value is its answer
Cand(m, g) == {n \in Nodes \ {m} : Home(n) \in ShardsOf(g) \/ ros[m][n][1] \in ShardsOf(g) \/ AwayListed(m, n, g)}

\* rule: what a node says of its log of a stage is how far the log is whole, read off the log
Rec(n, g) == L(n, g)
\* rule: a node whose KV cache is at its log's head does the next step, asking nobody whether it is held: a step
\* nobody holds is done as an ordinary step, and nothing need be said of who holds what first
MayDo(n) == TRUE
\* rule: a node fills its log at any time, not waiting for its own replay
MayFill(n) == TRUE
\* rule: an ask that brought nothing says nothing: the asker asks that node again in turn
GiveUp(m, x) == gaveup[m]
\* rule: a node leaves on the answer of a node of its shard with a lower id; the lowest one never leaves
Lower(m, n) == m < n
\* rule: a log is the request's and the stage's, not the shard's nor the lane's: a node that leaves its shard, or turns
\* to a request before this one, keeps its log of the stage and its parts of handoffs, and gives them to whoever asks
KeptLeaving(n) == <<lg[n], hp[n]>>
KeptAside(n) == <<lg[n], hp[n]>>
\* rule: a node takes a shard as having a node when its roster has one there that is up, as far as it hears (that a
\* node that stopped, or is cut off, is taken as absent is given here: ../../5-evidence/hearsay/)
Occupied(n, q) == \E m \in Up : Reach(n, m) /\ (IF m = n THEN at[n] ELSE ros[n][m][1]) = q

-----------------------------------------------------------------------------
\* Who gives what. n gives m a value of its log only if n is up, within reach, named for the stage, says it holds
\* the value, does hold it, and m has not given n up for it
Says(n, g, t) == t <= Rec(n, g)
Gives(m, n, g, t) == /\ n \in Up /\ Reach(m, n) /\ n \in Cand(m, g) /\ <<n, g, t>> \notin gaveup[m]
                     /\ Says(n, g, t) /\ t \in lg[n][g]
Held(m, g, t) == t \in lg[m][g] \/ \E n \in Nodes : Gives(m, n, g, t)
PartThere(m, k, t) == \E n \in Up : Reach(m, n) /\ <<k, t>> \in hp[n] /\ (n = m \/ n \in Cand(m, k \div P))
\* a node of the stage that has the input in hand (its record says how far into the step it is)
InHand(m, g, t) == \E n \in Of(g) : n # m /\ Reach(m, n) /\ n \in Cand(m, g) /\ in[n] /\ p[n] + 1 = t
InputThere(m, g, t) ==
    \/ Held(m, g, t)
    \/ InHand(m, g, t)
    \/ g = 0 /\ t < PR /\ \E n \in Up : Reach(m, n) /\ pr[n]
    \/ g = 0 /\ t >= PR /\ Held(m, G - 1, t - 1)
    \/ g > 0 /\ Held(m, g - 1, t) /\ (P = 1 \/ \A k \in ShardsOf(g - 1) : PartThere(m, k, t))
AllParts(n) == \A k \in ShardsOf(Stage(n)) :
                   \E m \in Up : /\ at[m] = k /\ in[m] /\ p[m] = p[n] /\ Reach(n, m)
                                 /\ (m = n \/ m \in Cand(n, Stage(n)))

\* a value that comes to hand goes into the log, the copy in memory kept till written; a node keeps its part of
\* every handoff (both Keep's, with broken variants there)
Logs(n, g, t) == lg[n][g] \cup {t}
Parts(n, t) == IF Stage(n) = G - 1 THEN hp[n] ELSE hp[n] \cup {<<at[n], t>>}

-----------------------------------------------------------------------------
Init ==
    /\ st = [n \in Nodes |-> "up"]
    /\ at = [n \in Nodes |-> Home(n)]
    /\ w = [n \in Nodes |-> TRUE]
    /\ p = [n \in Nodes |-> -1] /\ in = [n \in Nodes |-> FALSE]
    /\ lg = [n \in Nodes |-> [g \in Stages |-> {}]] /\ hp = [n \in Nodes |-> {}]
    /\ wt = [n \in Nodes |-> Shards]
    /\ pr = [n \in Nodes |-> TRUE]
    /\ said = [n \in Nodes |-> {}] /\ ok = [n \in Nodes |-> TRUE]
    /\ ros = [m \in Nodes |-> [n \in Nodes |-> Layout(n)]]
    /\ hw = [n \in Nodes |-> [g \in Stages |-> -1]] /\ tk = -1
    /\ iso = {} /\ gaveup = [n \in Nodes |-> {}]
    /\ dn = 0 /\ rs = 0 /\ wp = 0 /\ mis = 0 /\ cuts = 0 /\ losses = 0 /\ unread = 0 /\ aside = 0

other == <<ros, iso, gaveup, spent>>

\* a node on a shard loads its weights: its own, or pulled of a node within reach that stores them
Load(n) ==
    /\ n \in Up /\ ~w[n] /\ Is(\E m \in Up : Reach(n, m) /\ at[n] \in wt[m])
    /\ w' = [w EXCEPT ![n] = TRUE] /\ wt' = [wt EXCEPT ![n] = @ \cup {at[n]}]
    /\ UNCHANGED <<st, at, p, in, lg, hp, pr, said, ok, hw, tk, other>>

\* the log's next step, of a node that says it holds it and gives it
FillLog(n) ==
    /\ n \in Up /\ Lat(n) < T - 1 /\ Is(MayFill(n))
    /\ LET g == Stage(n)  t == Lat(n) + 1 IN
        /\ Is(\E m \in Nodes \ {n} : Gives(n, m, g, t))
        /\ lg' = [lg EXCEPT ![n][g] = @ \cup {t}]
        /\ hw' = [hw EXCEPT ![n][g] = Max(@, t)]
    /\ UNCHANGED <<st, at, w, p, in, hp, wt, pr, said, ok, tk, other>>

\* a step that is in its log, on its own KV cache: nothing asked of anyone. Its part of the handoff is made again
Replay(n) ==
    /\ n \in Up /\ w[n] /\ p[n] < Lat(n)
    /\ p' = [p EXCEPT ![n] = @ + 1] /\ in' = [in EXCEPT ![n] = FALSE]
    /\ hp' = [hp EXCEPT ![n] = Parts(n, p[n] + 1)]
    /\ UNCHANGED <<st, at, w, lg, wt, pr, said, ok, hw, tk, other>>

\* a step not yet in its log: the input, of who gives it, and its part of the all-reduce made; then the sum, of a
\* node that says it holds it and gives it, or added of the parts, whichever comes first
TakeInput(n) ==
    /\ n \in Up /\ w[n] /\ p[n] = Lat(n) /\ p[n] < T - 1 /\ ~in[n] /\ Is(MayDo(n))
    /\ Is(InputThere(n, Stage(n), p[n] + 1))
    /\ in' = [in EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<st, at, w, p, lg, hp, wt, pr, said, ok, hw, tk, other>>
Finish(n) ==
    /\ n \in Up /\ w[n] /\ in[n]
    /\ LET g == Stage(n)  t == p[n] + 1 IN
        /\ Is(Held(n, g, t) \/ AllParts(n))
        /\ lg' = [lg EXCEPT ![n][g] = Logs(n, g, t)]
        /\ hw' = [hw EXCEPT ![n][g] = Max(@, t)]
        /\ tk' = IF g = G - 1 THEN Max(tk, t) ELSE tk
        /\ p' = [p EXCEPT ![n] = t] /\ in' = [in EXCEPT ![n] = FALSE]
        /\ hp' = [hp EXCEPT ![n] = Parts(n, t)]
    /\ UNCHANGED <<st, at, w, wt, pr, said, ok, other>>

\* who may leave its shard: one that has the answer of a node of its shard with a lower id, found by the roster (or
\* the layout) and asked since there is a shard for it to go to (../filling/ has the rule, and what it is for). Nothing
\* of how far either is
\* n may find itself paired with a shard that has no node by its roster, or take one so wrongly
MayBePaired(n) == Is(\E q \in Shards : ~Is(Occupied(n, q))) \/ mis < MIS
\* a step after which a node may not ends its pair: with it go the answers heard in it. (A step that says this says all
\* that MayBePaired reads before it.) n is the node that moves or starts, NONE for none
NONE == -1
Unpaired(n) == [x \in Nodes |-> x = n \/ ~MayBePaired(x)']
Answers(n) == /\ said' = [x \in Nodes |-> IF Unpaired(n)[x] THEN {} ELSE said[x]]
              /\ ok' = [x \in Nodes |-> Unpaired(n)[x] \/ ok[x]]
Stays(m, n) == m \in Up /\ at[m] = at[n] /\ Lower(m, n) /\ Reach(n, m) /\ (Home(m) = at[n] \/ ros[n][m][1] = at[n])
Hear(n, m) == /\ n \in Up /\ MayBePaired(n) /\ Is(Stays(m, n)) /\ m \notin said[n]
              /\ said' = [said EXCEPT ![n] = @ \cup {m}]
              /\ ok' = [ok EXCEPT ![n] = IF said[n] = {} THEN ok[m] ELSE @ /\ ok[m]]
              /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, hw, tk, other>>
MayLeave(n) == Is(n \in Up /\ said[n] # {})
Go(n, q) == /\ at' = [at EXCEPT ![n] = q]
            /\ w' = [w EXCEPT ![n] = FALSE] /\ p' = [p EXCEPT ![n] = -1] /\ in' = [in EXCEPT ![n] = FALSE]
            /\ lg' = [lg EXCEPT ![n] = KeptLeaving(n)[1]] /\ hp' = [hp EXCEPT ![n] = KeptLeaving(n)[2]]
            /\ UNCHANGED <<st, wt, pr, hw, tk, ros, iso, gaveup>> /\ Answers(n)
\* a node that may leave goes to a shard that has no node by its roster. (Which of several goes is ../filling/'s)
Fill(n, q) == ~Is(Occupied(n, q)) /\ MayLeave(n) /\ UNCHANGED spent /\ Go(n, q)
\* m hears n's roster entry
Learn(m, n) == /\ m \in Up /\ n \in Up /\ m # n /\ Reach(m, n) /\ ros[m][n] # Entry(n)
               /\ ros' = [ros EXCEPT ![m][n] = Entry(n)]
               /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, hw, tk, iso, gaveup, spent>> /\ Answers(NONE)
\* the cut heals (the network's premise: datagrams between two up nodes get through in the end)
Heal == /\ iso # {} /\ iso' = {}
        /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, ros, hw, tk, gaveup, spent>> /\ Answers(NONE)

\* "this shard has no node", taken so wrongly though the roster has one there that is up
Misjudged(n) == /\ mis < MIS /\ mis' = mis + 1 /\ MayLeave(n)
                /\ \E q \in Shards \ {at[n]} : Is(Occupied(n, q)) /\ Go(n, q)
                /\ UNCHANGED <<dn, rs, wp, cuts, losses, unread, aside>>

-----------------------------------------------------------------------------
\* Faults. ks: how much of the log had been written (the last steps may not have been; they go with the KV cache).
\* A node starts again at home with an empty roster but the layout, asking no more of anyone than before
Fail(n, to, ks, wiped) ==
    /\ dn + rs + wp < FA
    /\ st[n] = "up" /\ st' = [st EXCEPT ![n] = to] /\ at' = [at EXCEPT ![n] = Home(n)]
    /\ w' = [w EXCEPT ![n] = FALSE] /\ p' = [p EXCEPT ![n] = -1] /\ in' = [in EXCEPT ![n] = FALSE]
    /\ lg' = [lg EXCEPT ![n] = [g \in Stages |-> {t \in @[g] : t < ks}]]
    /\ hp' = [hp EXCEPT ![n] = {x \in @ : x[2] < ks}]
    /\ wt' = IF wiped THEN [wt EXCEPT ![n] = {}] ELSE wt
    /\ pr' = IF wiped THEN [pr EXCEPT ![n] = FALSE] ELSE pr
    /\ hw' = IF wiped THEN [hw EXCEPT ![n] = [g \in Stages |-> -1]] ELSE hw
    /\ said' = [said EXCEPT ![n] = {}]
    /\ ok' = [x \in Nodes |-> IF x # n /\ said[x] # {} THEN FALSE ELSE IF x = n THEN TRUE ELSE ok[x]]
    /\ ros' = [ros EXCEPT ![n] = [x \in Nodes |-> Layout(x)]]
    /\ gaveup' = [gaveup EXCEPT ![n] = {}]
    /\ UNCHANGED <<tk, iso, mis, cuts, losses, aside>>
Hope(X) == Is(Cardinality(X) >= S /\ (\A q \in Shards : \E n \in X : q \in wt[n]) /\ \E n \in X : pr[n])
Alive == {n \in Nodes : st[n] # "gone"}
StoredBy(X) == Is((\A q \in Shards : \E m \in X : q \in wt[m]) /\ \E m \in X : pr[m])
Stop(n) == dn < DN /\ dn' = dn + 1 /\ Fail(n, "gone", 0, TRUE) /\ Hope(Alive \ {n}) /\ UNCHANGED <<rs, wp, unread>>
Restart(n) == /\ rs < RS /\ rs' = rs + 1 /\ UNCHANGED <<dn, wp, unread>>
              /\ \E ks \in 0 .. T : /\ Is(ks \in 1 .. T - 1 => \E g \in Stages : ks - 1 \in lg[n][g])
                                    /\ Fail(n, "off", ks, FALSE)
Wipe(n) == /\ wp < WP /\ wp' = wp + 1 /\ UNCHANGED <<dn, rs, unread>> /\ Fail(n, "off", 0, TRUE)
           /\ StoredBy(Alive \ {n})
\* rule: a node that finds a step of its log it cannot read takes its storage as emptied, and starts again as a node
\* whose storage was emptied does: it holds no step for which an asker might wait on it alone
Unreadable(n, g, t) == Fail(n, "off", 0, TRUE)
\* step t of n's log of stage g can be read no more, the process running on (the storage's fault: a read that fails)
Unread(n, g, t) == /\ unread < UNREAD /\ n \in Up /\ t \in lg[n][g] /\ unread' = unread + 1
                   /\ UNCHANGED <<dn, rs, wp>> /\ Unreadable(n, g, t)
Back(n) == /\ st[n] = "off" /\ st' = [st EXCEPT ![n] = "up"]
           /\ UNCHANGED <<at, w, p, in, lg, hp, wt, pr, ros, hw, tk, iso, gaveup, spent>> /\ Answers(n)
\* a node is cut off from the rest
Cut(n) == /\ cuts < CUTS /\ iso = {} /\ n \in Up /\ cuts' = cuts + 1 /\ iso' = {n}
          /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, said, ok, ros, hw, tk, gaveup, dn, rs, wp, mis, losses,
                         unread, aside>>
\* m asks n, named for stage g and saying it holds step t, for that step, and nothing comes: a datagram lost
Miss(m, n, g, t) ==
    /\ losses < LOSSES /\ m \in Up /\ n \in Cand(m, g) /\ Says(n, g, t) /\ t \notin lg[m][g]
    /\ <<n, g, t>> \notin gaveup[m]
    /\ losses' = losses + 1 /\ gaveup' = [gaveup EXCEPT ![m] = GiveUp(m, <<n, g, t>>)]
    /\ UNCHANGED <<st, at, w, p, in, lg, hp, wt, pr, said, ok, ros, hw, tk, iso, dn, rs, wp, mis, cuts, unread, aside>>
\* no fault: n turns to a request before this one in its queue, letting go of its KV cache of this one, and is back at
\* this one (when it goes on with it is when it next acts)
TurnAside(n) == /\ aside < ASIDE /\ aside' = aside + 1 /\ n \in Up /\ (p[n] >= 0 \/ in[n])
                /\ p' = [p EXCEPT ![n] = -1] /\ in' = [in EXCEPT ![n] = FALSE]
                /\ lg' = [lg EXCEPT ![n] = KeptAside(n)[1]] /\ hp' = [hp EXCEPT ![n] = KeptAside(n)[2]]
                /\ UNCHANGED <<st, at, w, wt, pr, said, ok, ros, hw, tk, iso, gaveup, dn, rs, wp, mis, cuts, losses,
                               unread>>

Own(n) == \/ Load(n) \/ FillLog(n) \/ Replay(n) \/ TakeInput(n) \/ Finish(n)
          \/ (\E q \in Shards : Fill(n, q)) \/ (\E m \in Nodes : Hear(n, m) \/ Learn(n, m))
Progress == (\E n \in Nodes : Own(n)) \/ Heal
World == \/ \E n \in Nodes : Stop(n) \/ Restart(n) \/ Wipe(n) \/ Back(n) \/ Misjudged(n) \/ Cut(n) \/ TurnAside(n)
         \/ \E m, n \in Nodes, g \in Stages, t \in Steps : Miss(m, n, g, t)
         \/ \E n \in Nodes, g \in Stages, t \in Steps : Unread(n, g, t)
Next == Progress \/ World
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* Properties

\* feasible: as many nodes as there are shards are up, and each shard's weights and the request are in the storage of
\* one of them (a cut is no infeasibility: it heals)
Feasible == Hope(Up)
\* done: the last stage's log has every token, in a node that is up
Done == \A t \in PR - 1 .. T - 1 : \E m \in Up : t \in lg[m][G - 1]
\* live, first half: feasible and not done, something can be done (Onward, the second half: it comes to an end, and
\* so ends done)
NoStall == Feasible /\ ~Done => ENABLED Progress

\* a node that has passed a step holds that step
Kept == \A n \in Up : p[n] <= Lat(n)
\* what a node says it holds it can read out: an up node gives every step it says of a stage
SaysHas == \A n \in Up, g \in Stages : Rec(n, g) <= L(n, g)
\* a move by itself leaves no shard without a node, unless a fault came after an answer of the chain it went on (Keep)
NoneEmptied == [][st' = st => \A n \in Nodes : at'[n] # at[n] /\ ok[n]
                                  => \E m \in Up : at'[m] = at[n]]_vars
NoneEmptiedEver == [][st' = st => \A n \in Nodes : at'[n] # at[n]
                                      => \E m \in Up : at'[m] = at[n]]_vars
\* thrift: a node's KV cache goes back only by its own fault or its own move, or as it turns to a request before this
\* one, never by another's
NoneTakenBack == [][\A n \in Nodes : p'[n] < p[n] => st'[n] # st[n] \/ at'[n] # at[n] \/ aside' # aside]_vars

\* What happens by itself comes to an end, once the faults and cuts are spent and the network is whole: each step
\* but a fault, a misjudged move, a lost ask, a cut and its healing, a move a fault excuses, or one by an old roster to
\* a shard that has a node (those come to an end: MovesEnd, ../filling/) raises Rank
RECURSIVE Sum(_, _)
Sum(f, X) == IF X = {} THEN 0 ELSE LET x == CHOOSE y \in X : TRUE IN f[x] + Sum(f, X \ {x})
Covered == Cardinality({q \in Shards : \E m \in Up : at[m] = q})
Work(n) == 20 * p[n] + (IF in[n] THEN 1 ELSE 0) + (IF w[n] THEN 1 ELSE 0) + Cardinality(wt[n])
           + Cardinality(said[n]) + 10 * Sum([g \in Stages |-> Cardinality(lg[n][g])], Stages)
Synced == Cardinality({x \in Nodes \X Nodes : x[1] # x[2] /\ ros[x[1]][x[2]] = Entry(x[2])})
\* (an entry learnt may end a pair, and with it go at most N - 1 answers)
Rank == 100000 * Covered + Sum([n \in Nodes |-> Work(n)], Nodes) + N * Synced
InVain(n) == \E m \in Up : at[m] = at'[n]
Onward == [][spent' = spent /\ st' = st /\ iso = {} /\ iso' = {}
             /\ (\A n \in Nodes : at'[n] # at[n] => ok[n] /\ ~InVain(n)) => Rank' > Rank]_vars
=============================================================================
