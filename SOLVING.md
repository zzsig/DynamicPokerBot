# Solving the turn and river while playing

`--solve` adds this to either stored strategy. `pokerbot/search.py` describes the method and
`pokerbot/solver.py` the solver.

## What it can and cannot do

- It solves the turn and river with every hand kept apart and the real pot, stacks and board. The
  bets it considers are 0.5 and 1 pot on the turn, and 0.33, 0.75 and 1.5 pots on the river, with
  pot-sized raises and all in. Any other bet the opponent makes is added when it happens.
- During the turn, the river is planned with fewer bets (0.75 pot and all in). When the river
  comes, it is solved again with all of them.
- Before the turn, nothing changes. Mistakes there stay.
- It assumes the opponent got to the turn by playing like the stored strategy nine times in ten,
  and at random otherwise. An opponent who plays very differently can still gain from that.

## Plan for the measurements

Written before any of these runs. Until then I had only used practice seed 99, with 600 hands each:
the attacker from the turn won -116 ± 182 against our trained strategy and -244 ± 141 with solving,
and 251 ± 148 against the published strategy and 5 ± 118 with solving. Head to head, solving gained
20 ± 35 and 31 ± 74. The settings were chosen by how exact the turn solutions are, not from matches.
The share of random play (one in ten) is a judgement and was not tested against other values.

All runs use seed 2033 and the same deals with and without solving. Numbers are big blinds per 100
hands with 95% ranges. "Trained" is the trial strategy from our own training (2.7 billion deals).

1. Gain head to head: the solving bot against the same strategy without solving. 10,000 hands on
   trained and 6,000 on published. A hand that ends before the turn counts as zero, because both
   play alike until then. Any other hand counts as its result minus the average of 30 ways in which
   the plain strategy plays the same cards on against itself, which is zero on average.
2. Attacker who knows the bot's exact play, from the turn on: 3,000 hands for each strategy, with
   and without solving. This is the main measure of how much the bot can lose.
3. The 12 scripted opponents, 800 hands each, on trained. The average change over all of them is
   the measure; one opponent alone has too few hands.
4. Attacker from before the flop on: 2,000 hands each.
5. Attacker from the turn with bet sizes that the bot mostly does not consider: 300 hands each.
6. Memory and time per decision.

Solving counts as an improvement if 1 is above zero and the paired change in 2 is below zero, each
with its whole range, for that strategy. Every result is reported.
