    // what the time axis draws: the tokens, the blows (nodes stopped within half a second of each other), and
    // how many shards had no node, as it changed
    p.tokens = []; p.blows = []; p.empty = []; p.marks = [];
    p.marks = [0, ...p.blows.map(b => b.t), ...(p.tokens.length ? [p.tokens[0]] : []),
      this.tokens = 0; this.tokenAt = -1e9;
