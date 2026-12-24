# Solving the turn and river while playing

The play page does this by default (`--no-solve` turns it off). The commands for measuring only do it with
`--solve`. It works on either stored strategy and with any stack. `pokerbot/search.py` describes the method
and `pokerbot/solver.py` the solver.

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
   the plain strategy plays the same cards on from the same turn. So it is how much more the solving
   bot wins than the plain one would. This flatters solving a little, because the opponent is the
   very player that the solver assumes.
3. The 12 scripted opponents, 1,000 hands each, on trained. The average change over all of them is
   the measure; one opponent alone has too few hands.
4. Attacker from before the flop on: 2,000 hands each.
5. Attacker from the turn with one shared set of sizes, most of which the solver does not consider:
   0.33, 0.5, 0.75, 1, 1.5 and 2.5 pots and all in. 800 hands each.
6. Memory and time per decision.

For each strategy, solving counts as an improvement if the paired change in 1 is below zero with its
whole range, and 2 is not below zero with its whole range. Every result is reported.

## Results

All at commit 368c5df, seed 2034. The raw results of every pair of hands, the script and a table that
recomputes these numbers are kept with the project's files, in `solving-measurements`.

**Attacker from the turn on** (the main measure; lower is better for the bot), 4,000 hands:

| Strategy | Without solving | Without, solver's sizes | With solving | Change against the stronger attack |
| --- | --- | --- | --- | --- |
| Published | +305.5 ± 55.4 | +239.3 ± 48.0 | +7.9 ± 39.0 | **-297.5 ± 56.1** |
| Trained | -97.2 ± 55.3 | -84.5 ± 54.1 | -211.1 ± 52.4 | **-126.6 ± 45.3** |

This attacker only checks and calls before the turn, so a negative number does not mean that a better
attacker would lose. The attacker's winnings are a lower bound on what the bot can lose.

**Head to head against the same strategy without solving** (higher is better): +24.8 ± 16.6 on
published over 10,000 hands, and +3.9 ± 5.0 on trained over 20,000 hands, which is too close to zero
to tell. The opponent here is the very player that the solver assumes, which flatters solving a little.

So by the rule above, solving is an improvement for both strategies.

**Scripted opponents**, on trained, 1,000 hands each, change in the bot's winnings: +20.0 ± 16.2 on
average over all 12, which are played on the same cards. Single opponents are too uncertain to
judge: they range from -21.7 ± 84.6
(always-calls) to +58.9 ± 62.9 (calls-too-much).

**Attacker from before the flop on**, 2,000 hands:

| Strategy | Without solving | With solving | Change |
| --- | --- | --- | --- |
| Published | +114.9 ± 65.6 | +79.8 ± 64.7 | -35.1 ± 39.4 |
| Trained | +30.7 ± 45.4 | +28.8 ± 46.5 | -1.9 ± 25.3 |

No clear change. This attacker does much of its betting before the turn, where solving does not help.
That is the next thing to improve.

**Attacker from the turn with shared sizes**, 800 hands:

| Strategy | Without solving | With solving | Change |
| --- | --- | --- | --- |
| Published | +436.5 ± 138.9 | -15.1 ± 102.9 | -451.6 ± 148.3 |
| Trained | -126.3 ± 132.0 | -239.1 ± 128.6 | -112.9 ± 121.7 |

Solving also helps published against bet sizes that it had not considered. The change on trained points
the same way, but it is not clear with this few hands.

**Time and memory**, on one core of a 2.1 GHz cloud server, over 100 hands that the bot played
against itself (15 turn and 9 river decisions): a turn decision
that needs solving took about 2.7 seconds in the middle case and 4.3
at most, and a river decision under 0.1 seconds. An unknown bet on the turn needs a second solution,
so it takes about twice as long. The process used about 60 to 90 MB of its own memory, plus the
stored strategy, which the system can drop from memory when it needs space.

**On a Mac**, GitHub's test machine with an M1 chip took 1.8 to 2.5 seconds for a turn decision and 0.1
seconds on the river. It is a virtual machine, so a real M1 may differ a little. The automatic tests print
these times for every push.

## The final trained strategy

The strategies above were the published one and our short trial. The longer training run (11.7 billion
deals) became easier to attack from the turn on as it trained, so solving was tested on it as well. The
plan was written before these runs, on the new seed 2035. The code was commit e3a16c4 and none of the
solver's settings were changed. The plan, script and raw results are with the project's files, in
`solving-measurements/final-strategy`.

What the attacker wins, in big blinds per 100 hands (lower is better for the bot):

| Attacker | Hands | Without solving | With solving | Change |
| --- | --- | --- | --- | --- |
| From the turn, own sizes | 8,000 | +59.4 ± 35.6 | -110.8 ± 33.7 | **-170.1 ± 34.5** |
| From the turn, shared sizes | 2,400 | +99.9 ± 67.0 | -99.4 ± 63.0 | **-199.3 ± 71.1** |
| From before the flop, own sizes | 20,000 | +9.1 ± 15.8 | -16.1 ± 16.3 | **-25.2 ± 10.4** |
| From before the flop, shared sizes | 4,000 | +100.9 ± 40.6 | +38.0 ± 41.7 | **-62.9 ± 29.7** |

With the solver's sizes, the attacker from the turn wins +45.7 ± 36.0 without solving, so its own sizes
are the stronger attack.

The two rows from before the flop should not be compared with each other: the 4,000 hands with shared
sizes were lucky deals for the attacker. On those same hands its own sizes win +50.1 ± 33.0 without
solving. With solving, the attacker with shared sizes may still win there.

Head to head, over 20,000 hands each, solving gains +7.6 ± 7.2 against the same strategy without it, and
+6.9 ± 10.6 against the published strategy, which is too close to zero to tell. The
first only just clears zero, and its opponent plays exactly as the solver assumes, which flatters solving
a little.

By the rule of the plan, solving is an improvement here too. From the turn on, these attackers found no
way to win against solving, but a better one still might. The most room left is before the turn.

## Shorter stacks

On the play page chips carry over, so most hands are not played for 100 big blinds. The solver now uses the
hand's real stack.

**On the final trained strategy.** Before the turn, the bot then plays the 100 big blind strategy, fitted to
the stack ([stacks.py](pokerbot/stacks.py)). This was tested at 20, 50 and 75 big blinds each. The plan was written before these runs, on the new seed 2037, and the code was commit 14c2f7e. None of
the solver's settings were changed. The plan, script and raw results are with the project's files, in
`default-strategy/short-stacks`.

What the attacker from the turn on wins, in big blinds per 100 hands (lower is better for the bot), over
2,000 hands at each stack:

| Stack | Without solving | Without, solver's sizes | With solving | Change against the stronger attack |
| --- | --- | --- | --- | --- |
| 20 | +9.0 ± 24.6 | +15.5 ± 25.2 | -38.4 ± 26.6 | **-53.9 ± 24.2** |
| 50 | +25.8 ± 42.7 | +50.6 ± 42.6 | -43.4 ± 46.8 | **-94.1 ± 47.3** |
| 75 | +23.3 ± 57.7 | +30.4 ± 57.9 | -94.8 ± 55.6 | **-125.2 ± 60.6** |

Head to head against the same strategy without it, over 6,000 hands at each stack, solving gains +0.8 ± 3.5
at 20 big blinds, +3.5 ± 7.5 at 50 and +1.9 ± 10.5 at 75. None of these is clear.

By the rule of the plan, solving is an improvement at all three stacks: it makes the bot harder to attack
from the turn on, but no gain shows against a player who does not attack. As above, this attacker only checks
and calls before the turn, so a better one may still win. Attacks with shared sizes or from before the flop
were not run at these stacks.

**On the strategies for each stack size**, which the bot plays by default since PR 20. Before the turn, each
hand uses the size nearest to its stack ([depths.py](pokerbot/depths.py)). The plan was written before these
runs, with the same rule. The hands at 20, 50 and 75 big blinds are the same as above, 100 was added, and the
code was commit ad80c70, which plays like PR 20. Everything is with the project's files, in
`default-strategy/short-stacks-sizes`. What the attacker from the turn on wins, over 2,000 hands at each stack:

| Stack | Without solving | Without, solver's sizes | With solving | Change against the stronger attack |
| --- | --- | --- | --- | --- |
| 20 | -10.7 ± 22.4 | +2.4 ± 23.6 | -35.3 ± 23.3 | **-37.7 ± 22.1** |
| 50 | +38.1 ± 48.0 | +53.8 ± 49.0 | -50.0 ± 42.6 | **-103.7 ± 50.6** |
| 75 | -6.1 ± 60.9 | +19.1 ± 59.7 | -92.2 ± 51.0 | **-111.3 ± 62.2** |
| 100 | +95.4 ± 68.2 | +78.7 ± 70.3 | -31.4 ± 56.3 | **-126.7 ± 77.4** |

Head to head against the same strategies without it, over 6,000 hands at each stack, solving changes the
result by -3.4 ± 11.7 at 50 big blinds, which is not clear, and gains +24.6 ± 15.7 at 75. A time limit
stopped the runs at 20 (392 of 6,000 hands) and at 100 (not started), so the gain there is not known.

By the rule, solving is an improvement at 50 and 75 big blinds. At 20 and 100 only the first half of the rule
was checked, and it is met. At 20, 50 and 75 the attacker wins about as much from these strategies with solving
as from the long-trained one.
