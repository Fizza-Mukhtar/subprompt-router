# Chat sessions (20261205-083938, backend: anthropic, script: chat.txt)

| policy | cost | latency | turns ok | checks | switches | below required tier | KV what-if differs |
|---|---|---|---|---|---|---|---|
| per_turn | $0.03315 | 24.3s | 5/5 | 5/5 | 3 | 0 | 0 |
| first_turn | $0.01466 | 12.7s | 5/5 | 4/5 | 0 | 0 | 0 |
| fixed:haiku | $0.00071 | 9.4s | 5/5 | 5/5 | 0 | 0 | 0 |
| fixed:opus | $0.04270 | 16.9s | 5/5 | 5/5 | 0 | 0 | 0 |

```
=== Chat session | policy: per_turn | backend: anthropic ===
turn 1 [general | low | exact] -> sonnet (start, ok)  $0.00032  3.38s  checks 1/1
    message: Hi! What is the capital of Japan? One word, please.
    why: sonnet: cheapest eligible over 3 turn(s) ($0.03020); required tier 2
    call: sonnet ok  in=94 cache_read=0 cache_write=0 out=7  $0.00026
turn 2 [reasoning | high | exact] -> opus (switch_up, ok)  $0.02437  10.94s  checks 1/1
    message: A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Work it out step by st
    why: sonnet cannot take this turn (tier 2 < required 3); opus is the cheapest eligible over 3 turn(s) ($0.06218, incl. re-reading 101 history tokens for $0.00040)
    call: opus ok  in=224 cache_read=0 cache_write=0 out=1,170  $0.02430
turn 3 [summarization | low] -> haiku (switch, ok)  $0.00028  1.90s  checks 1/1
    message: Great. Summarize what we found in one sentence.
    why: switch opus -> haiku: $0.00171 vs $0.06122 for staying over 3 turn(s), after paying $0.00017 to re-read 1,394 history tokens
    call: haiku ok  in=36 cache_read=0 cache_write=1,332 out=64  $0.00020
turn 4 [general | low] -> haiku (stay, ok)  $0.00015  4.20s  checks 1/1
    message: Translate that sentence into French.
    why: stay on haiku: $0.00155 over 3 turn(s) vs $0.03404 for sonnet, which would first re-read 1,432 history tokens ($0.00358)
    call: haiku ok  in=30 cache_read=1,332 cache_write=122 out=97  $0.00008
turn 5 [code | medium | exact] -> sonnet (switch_up, ok)  $0.00803  3.88s  checks 1/1
    message: Write a Python function ball_price(total, diff) that returns the ball's price using your formula, wi
    why: haiku cannot take this turn (tier 1 < required 2); sonnet is the cheapest eligible over 3 turn(s) ($0.03459, incl. re-reading 1,581 history tokens for $0.00395)
    call: sonnet ok  in=62 cache_read=0 cache_write=1,603 out=383  $0.00796
TOTALS  cost $0.03315 | 10 calls | 24.3s | turns ok 5/5 | checks 5/5 | switches 3 | below required tier 0 | KV what-if would differ on 0 turn(s)
```

```
=== Chat session | policy: first_turn | backend: anthropic ===
turn 1 [general | low | exact] -> sonnet (start, ok)  $0.00032  2.06s  checks 1/1
    message: Hi! What is the capital of Japan? One word, please.
    why: sonnet: cheapest eligible over 3 turn(s) ($0.03020); required tier 2
    call: sonnet ok  in=94 cache_read=0 cache_write=0 out=7  $0.00026
turn 2 [not labelled] -> sonnet (keep, ok)  $0.00684  4.80s  checks 1/1
    message: A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Work it out step by st
    why: first_turn policy uses sonnet
    call: sonnet ok  in=224 cache_read=0 cache_write=0 out=639  $0.00684
turn 3 [not labelled] -> sonnet (keep, ok)  $0.00307  1.67s  checks 1/1
    message: Great. Summarize what we found in one sentence.
    why: first_turn policy uses sonnet
    call: sonnet ok  in=36 cache_read=0 cache_write=886 out=78  $0.00307
turn 4 [not labelled] -> sonnet (keep, ok)  $0.00161  1.70s  checks 0/1
    message: Translate that sentence into French.
    why: first_turn policy uses sonnet
    call: sonnet ok  in=30 cache_read=886 cache_write=137 out=112  $0.00161
turn 5 [not labelled] -> sonnet (keep, ok)  $0.00282  2.49s  checks 1/1
    message: Write a Python function ball_price(total, diff) that returns the ball's price using your formula, wi
    why: first_turn policy uses sonnet
    call: sonnet ok  in=62 cache_read=1,023 cache_write=165 out=218  $0.00282
TOTALS  cost $0.01466 | 6 calls | 12.7s | turns ok 5/5 | checks 4/5 | switches 0 | below required tier 0 | KV what-if would differ on 0 turn(s)
```

```
=== Chat session | policy: fixed:haiku | backend: anthropic ===
turn 1 [not labelled] -> haiku (start, ok)  $0.00001  0.96s  checks 1/1
    message: Hi! What is the capital of Japan? One word, please.
    why: fixed:haiku policy uses haiku
    call: haiku ok  in=94 cache_read=0 cache_write=0 out=7  $0.00001
turn 2 [not labelled] -> haiku (keep, ok)  $0.00037  3.94s  checks 1/1
    message: A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Work it out step by st
    why: fixed:haiku policy uses haiku
    call: haiku ok  in=223 cache_read=0 cache_write=0 out=687  $0.00037
turn 3 [not labelled] -> haiku (keep, ok)  $0.00015  0.81s  checks 1/1
    message: Great. Summarize what we found in one sentence.
    why: fixed:haiku policy uses haiku
    call: haiku ok  in=36 cache_read=0 cache_write=932 out=68  $0.00015
turn 4 [not labelled] -> haiku (keep, ok)  $0.00007  1.50s  checks 1/1
    message: Translate that sentence into French.
    why: fixed:haiku policy uses haiku
    call: haiku ok  in=30 cache_read=932 cache_write=126 out=90  $0.00007
turn 5 [not labelled] -> haiku (keep, ok)  $0.00010  2.17s  checks 1/1
    message: Write a Python function ball_price(total, diff) that returns the ball's price using your formula, wi
    why: fixed:haiku policy uses haiku
    call: haiku ok  in=62 cache_read=1,058 cache_write=142 out=133  $0.00010
TOTALS  cost $0.00071 | 5 calls | 9.4s | turns ok 5/5 | checks 5/5 | switches 0 | below required tier 0 | KV what-if would differ on 0 turn(s)
```

```
=== Chat session | policy: fixed:opus | backend: anthropic ===
turn 1 [not labelled] -> opus (start, ok)  $0.00052  0.58s  checks 1/1
    message: Hi! What is the capital of Japan? One word, please.
    why: fixed:opus policy uses opus
    call: opus ok  in=94 cache_read=0 cache_write=0 out=7  $0.00052
turn 2 [not labelled] -> opus (keep, ok)  $0.02509  10.15s  checks 1/1
    message: A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Work it out step by st
    why: fixed:opus policy uses opus
    call: opus ok  in=222 cache_read=0 cache_write=0 out=1,210  $0.02509
turn 3 [not labelled] -> opus (keep, ok)  $0.00851  1.66s  checks 1/1
    message: Great. Summarize what we found in one sentence.
    why: fixed:opus policy uses opus
    call: opus ok  in=36 cache_read=0 cache_write=1,381 out=73  $0.00851
turn 4 [not labelled] -> opus (keep, ok)  $0.00252  1.86s  checks 1/1
    message: Translate that sentence into French.
    why: fixed:opus policy uses opus
    call: opus ok  in=30 cache_read=1,381 cache_write=121 out=76  $0.00252
turn 5 [not labelled] -> opus (keep, ok)  $0.00606  2.68s  checks 1/1
    message: Write a Python function ball_price(total, diff) that returns the ball's price using your formula, wi
    why: fixed:opus policy uses opus
    call: opus ok  in=62 cache_read=1,502 cache_write=127 out=244  $0.00606
TOTALS  cost $0.04270 | 5 calls | 16.9s | turns ok 5/5 | checks 5/5 | switches 0 | below required tier 0 | KV what-if would differ on 0 turn(s)
```
