(* keeps what it made). The layout names the nodes of the shard that makes *)
(* the value and of the shards that use it: a node comes to hold a value   *)
(* by making it or by taking it for its own step. The value is of several  *)
(* pieces. An answer says whether the node holds the value, and carries a  *)
(* piece of it if so: whoever gives a piece, it is the value's, so pieces  *)
(* of several nodes make it up. A node answers by what it holds, not by    *)
(* what its record says: a record may say less (what a node took of        *)
(* another is not in it).                                                  *)
    HOME,     \* those of them the layout names for the value (the nodes of the shards that make it or use it): the
              \* asker's candidates from the start
