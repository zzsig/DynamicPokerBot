# Solving the turn and river while playing

`--solve` adds this to either stored strategy. `pokerbot/search.py` describes the method and
`pokerbot/solver.py` the solver.

## What it can and cannot do

- It solves the turn and river with every hand kept apart and the real pot, stacks and board. The
  bets it considers are 0.5 and 1 pot on the turn, and 0.33, 0.75 and 1.5 pots on the river, with
  pot-sized raises, and all in where that is at most 4 pots. Any other bet the opponent makes is
  added when it happens.
- During the turn, the river is planned with fewer bets (0.75 pot and all in). When the river
  comes, it is solved again with all of them.
- Solutions are not exact. With all hands equally likely on one test board, both players together
  could still gain 1 to 2% of the pot on the turn when 100 to 300 chips each are in, and up to 3%
  in the middle sizes. That includes the planned river play, which is solved again later.
- Leaving out very large all-ins costs almost nothing: on that board, going all in where the bot
  had not planned for it was worth at most 0.1% of the pot (the reviewer's check).
- Each street is solved on its own terms. Nothing guarantees that the opponent cannot do better on
  the river than the turn's solution expected ("unsafe" solving in the literature).
- Before the turn, nothing changes. Mistakes there stay.
- It assumes the opponent got to the turn by playing like the stored strategy nine times in ten,
  and at random otherwise. An opponent who plays very differently can still gain from that.

## First version, stopped early

The first version (b37f2a5) always considered all in, even for 99 times the pot. The review found that
this left its turn solutions rough: in the smallest pots, 27% of the pot could still be gained, against
1.4% now. I stopped its measurements when this was found. Three runs had finished, on seed 2033:

- Gain head to head, by the method below: +2.7 ± 6.5 on our trained strategy (10,000 hands) and
  +19.3 ± 22.9 on the published one (6,000 hands).
- The attacker from the turn against trained without solving: -167.3 ± 68.0 (3,000 hands). The same
  run with solving had not finished, and I did not see any of it.

## Plan for the measurements of the current version

Written before any of these runs. On practice hands (seed 98) this version gained 1.5 ± 9.3 head to
head on trained, over 6,000 hands. With the first version and 600 hands on seed 99, the attacker from
the turn won -116 ± 182 against trained and -244 ± 141 with solving, and 251 ± 148 against published
and 5 ± 118 with solving. The settings were chosen by how exact the turn solutions are, not from
matches. The share of random play (one in ten) is a judgement and was not tested against other values.

All runs use the new seed 2034, and the same deals with and without solving. Numbers are big blinds per
100 hands with 95% ranges. "Trained" is the trial strategy from our own training (2.7 billion deals).

1. Attacker who knows the bot's exact play, from the turn on: 4,000 hands for each strategy, with and
   without solving. This is the main measure of how much the bot can lose. The attacker uses the bet
   sizes of the strategy it attacks, so the strategies without solving are also attacked with the
   solver's sizes. Solving is compared with whichever of the two wins more.
2. Gain head to head: the solving bot against the same strategy without solving. 20,000 hands on
   trained and 10,000 on published. A hand that ends before the turn counts as zero, because both
   play alike until then. Any other hand counts as its result minus the average of 30 ways in which
   the plain strategy plays the same cards on against itself, which is zero on average. This flatters
   solving a little, because the opponent is the very player that the solver assumes.
3. The 12 scripted opponents, 1,000 hands each, on trained. The average change over all of them is
   the measure; one opponent alone has too few hands.
4. Attacker from before the flop on: 2,000 hands each.
5. Attacker from the turn with one shared set of sizes, most of which the solver does not consider:
   0.33, 0.5, 0.75, 1, 1.5 and 2.5 pots and all in. 800 hands each.
6. Memory and time per decision.

For each strategy, solving counts as an improvement if the paired change in 1 is below zero with its
whole range, and 2 is not below zero with its whole range. Every result is reported.
