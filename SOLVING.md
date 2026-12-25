# Solving hands while playing

The first part is about the turn and river, `--solve`. The flop, `--solve flop`, comes after it.

# The turn and river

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

# The flop

`--solve flop` also works out the flop, and then the turn and river as above. Every hand is weighed by
the flop's solution when the turn comes. It works on every stored strategy and with any stack, but nothing
does it by default. `pokerbot/flop.py` describes the method.

## What it can and cannot do

- On the flop it considers bets of 0.33 and 0.75 pots, one pot-sized raise, and all in where that is
  at most 4 pots. Any other bet the opponent makes is added when it happens, and the flop is solved
  again.
- While solving the flop, it plans the turn and river with one bet size, 0.75 pots, and all in.
  River hands are put into 63 groups by strength. Both are worked out again when those cards come.
- It takes the opponent to have played like the stored strategy nine times in ten before the flop, and
  at random otherwise. The stored strategy's mistakes before the flop stay, and an opponent who starts with very
  different hands can gain from that.
- As on the turn, each street is solved on its own terms ("unsafe" solving).
- It makes the bot harder to beat, but once the bot has adapted to a weak test player it wins less with it than
  without, because the solution has no very big bets
  ([measurement 7](#the-same-with-players-fitted-to-real-hands)). These players were fitted to real hands, but still
  had a fault that may make the loss look too large. So the play page does not solve the flop.

## How good its flop play is

These checks were made while choosing the settings, on flops that I picked myself. The first one was
repeated afterwards with the solver as it is now.

- **Against an exact solution.** On two flops with one bet size, a slow program solved the whole game with
  every river hand kept apart (20,000 rounds, about 12 minutes on four cores). Then one player's flop play
  was fixed to that of this solver, as used in the bot, and the slow program worked out the rest again. This
  sees every mistake that comes from the solver's simplifications. The slow solutions are not finished
  either, so each loss has an estimate and a limit that it can't pass:

  | Flop | Loss, first player | Loss, second player |
  | --- | --- | --- |
  | J♣ T♥ 8♥ after a raise and a call | 0.4% of the pot, at most 0.8% | 0.4%, at most 0.9% |
  | 7♣ 7♦ 2♥ after a reraise and a call | 0.5% of the pot, at most 0.9% | 0.2%, at most 0.7% |

- **Against a plain version of the method.** The tests hold a second version in plain Python. After three
  rounds it gives the same strategy and values as the C part. This shows that the C part does what
  this page says, and not how good the method is.
- **Rounds.** With 500 rounds, the setting used in play, the cost against a much longer solution was
  0.32% and 0.18% of the pot on J♣ T♥ 8♥. With 1,000 rounds it was under 0.1%.
- **Simpler later streets.** Leaving out raises on the turn cost at most 0.1% of the pot on two flops.
  Leaving out river bets cost up to 1.5%, so one river bet stays.
- **Against the stored strategies.** On eight chosen situations, the flop play of our long-trained
  strategy (11.7 billion deals) lost 3.6 to 23% of the pot to an opponent who knows it. The solver's
  lost 0.7% at most. The solver itself is the judge here, as in measurement 1 below. It can't see
  mistakes that come from its own groups of river hands or its correction for shared cards.
- **Time and memory**, on a 2.3 GHz cloud server: 4 to 5.3 seconds on one core, and 1.8 to 2.5 on four, for each
  flop. An unknown bet needs a second solution. The process used up to 160 MB. On GitHub's virtual
  Mac with an M1 it took 4.2 to 5.7 seconds on one core, and 2.0 to 4.4 on its three.

## Plan for the measurements

Written before any of these runs, which use the commit that adds this plan. Nothing about the solver
changes until they are done. All use the new seed 2050. Numbers are big blinds per 100 hands with 95% ranges. "Trained" is
the long-trained strategy, and "turn" and "flop" say from which street the hand is solved.

1. **Random flops**, the most precise measure: 16 flops that come up when a stored strategy plays itself, for each
   of the two stored strategies. For each flop, both seats and two sets of bet sizes for the opponent,
   it measures what the bot's flop play loses to an opponent who knows it, if later play is
   perfect. One set is the trained strategy's own sizes. The other set (0.5, 1 and 2.5 pots) is new to all.
   The average loss times the share of hands that see a flop gives big blinds per 100 hands.
2. **Attacker who knows the bot's exact play, from the flop on**, as in `python -m pokerbot attack`: 4,000 hands
   on trained, with turn and with flop.
3. **Head to head**, flop against turn, both on trained: 6,000 hands. A hand counts as its result minus
   the average of 30 ways in which the stored strategy plays the same cards on from the same flop. That
   average is zero over all hands, because both seats play alike there, so it takes out luck and nothing
   else. This flatters flop solving a little, because the opponent starts with the very hands
   that the solver assumes.
4. **Attacker from before the flop on**, 4,000 hands on trained, with turn and with flop.

Solving the flop counts as an improvement if the loss in 1 is clearly smaller than the stored strategy's on
both, and neither 2 nor 3 is worse with its whole range. Every result is reported, clear or not.

## Results

**1. Random flops.** What the bot's flop play loses to an opponent who knows it, in big blinds per 100 hands:

| Strategy | Opponent's bet sizes | Stored flop play | Solved flop play |
| --- | --- | --- | --- |
| Trained | its own | 8.3 ± 3.4 | **0.2 ± 0.1** |
| Trained | new to all | 9.6 ± 3.6 | **0.3 ± 0.2** |
| Published | trained's | 48.4 ± 28.3 | **0.4 ± 0.2** |
| Published | new to all | 47.3 ± 27.3 | **0.6 ± 0.4** |

On average, the stored flop play loses 13 to 25% of the pot and the solved play 0.2 to 0.3%. The published
strategy loses more per 100 hands, also because it sees a flop with chips left in 35% of its hands, and
trained in 13%. The solver is the judge here, so its own simplifications don't show in these numbers.
The check against exact solutions found losses of 0.2 to 0.5% of the pot, so the true losses of the solved
play may be about twice as large. That changes little next to the stored play.

**2 to 4. In real play**, in big blinds per 100 hands. All solving is on trained. In the first two rows a
lower number is better for the bot, and in the last row a higher one is:

| Measurement | Hands | Solving from the turn | Solving from the flop | Change |
| --- | --- | --- | --- | --- |
| 2. Attacker from the flop wins | 4,000 | -1.8 ± 37.5 | -34.7 ± 31.5 | -32.9 ± 44.4 |
| 4. Attacker from before the flop wins | 4,000 | -35.3 ± 36.8 | -37.7 ± 38.8 | -2.5 ± 31.5 |
| 3. Head to head, flop against turn | 6,000 | | | +3.9 ± 15.7 |

None of these changes is clear. They rule out that solving the flop makes the bot more than about 12 worse in 2 and 3,
and 29 worse in 4. A gain of about 8, which measurement 1 suggests, is too small to see with this many hands.

By the rule of the plan, solving the flop is an improvement. What it is worth against real opponents is not
shown, because measurement 1 is about a perfect one, and the solver itself is the judge there.

**A perfect opponent before the flop.** The bot takes the other player to choose hands like the stored
strategy, so hands that it does not expect were an open risk. A separate calculation, made for the study of better play
before the flop, lets the opponent choose its hands perfectly too. On 12 flops it wins 40 ± 8 from trained when
the turn is solved, and 9 ± 8 when the flop is solved. These numbers are a little low on average, and the first
one a little lower still, because there the bot knows how the opponent plays the flop. Two versions
are too high: with the opponent fitted to these 12 flops it wins 54 and 28, and with the best reply to the
solver's rough plan for the turn and river 57 ± 9 and 27 ± 9. The solver is the judge here as well.

The scripts and raw results are with the project's files, in `flop-solving`, and those of the last
calculation in `better-start-research/solving-test`.

## The default strategies

The strategies for each stack size became the default after all of the above. Plan, written before the runs, which
use commit bf7f82b and the new seed 2071:

5. **Random flops**, as in measurement 1: 16 flops each with 20, 50 and 100 big blinds, from hands in which the
   default strategies play each other. Nothing about the method or the settings changes. Solving the flop counts as
   an improvement at a stack if it clearly loses less there than the stored flop play.
6. **Weak players**, which is what the bot is for: the eight practice players with human mistakes from pull request 22,
   160 flops with 100 big blinds, each against a new person, on seed 2072. The bot solves from the turn or from the
   flop, and plays either as it is or adapted to this person after 300 hands, with the bolder settings that were chosen
   for pull request 8. Everything from the flop on is added up over the hands that both can have,
   for one turn and one river card. The result is the difference between flop and turn solving
   in big blinds per 100 hands, as an average over the eight kinds. If its 95% range leaves out zero for the adapted
   bot, solving the flop wins more, or less, from weak players. Otherwise it is not clear.

The code for 6 was checked against hands that were really played, and three flops with solving were run on
another seed to see how long it takes. In one of them, against a player who calls too much, the adapted bot won
less with flop solving.

### Results

**5. Random flops.** What the bot's flop play loses to a perfect opponent, in big blinds per 100 hands. The flop came
with chips left in 40 to 42% of the hands at each stack, over 20,000 hands of the default strategies against
themselves:

| Stack | Opponent's bet sizes | Stored flop play | Solved flop play |
| --- | --- | --- | --- |
| 20 | our trained strategies' | 6.1 ± 1.0 | **0.3 ± 0.1** |
| 20 | new to all | 7.2 ± 1.1 | **0.6 ± 0.2** |
| 50 | our trained strategies' | 11.9 ± 3.3 | **0.5 ± 0.3** |
| 50 | new to all | 15.6 ± 4.8 | **0.9 ± 0.6** |
| 100 | our trained strategies' | 17.3 ± 6.4 | **0.5 ± 0.1** |
| 100 | new to all | 21.6 ± 8.0 | **0.9 ± 0.4** |

By the rule of the plan, solving the flop is an improvement at all three stacks. The stored flop play loses 4 to 9%
of the pot on average, and the solved play 0.2 to 0.4%. As in measurement 1, the solver is the judge.

**6. Weak players.** In big blinds per 100 hands from the flop on, solving from the turn against solving from the flop:

| Player | As it is: turn | flop | Change | Adapted: turn | flop | Change |
| --- | --- | --- | --- | --- | --- | --- |
| `station` | +53.6 ± 43.3 | +39.9 ± 29.6 | -13.7 ± 17.0 | +291.3 ± 74.0 | +89.6 ± 41.4 | -201.7 ± 51.6 |
| `nit` | +5.8 ± 11.9 | +8.9 ± 12.3 | +3.2 ± 2.0 | +13.8 ± 14.3 | +23.7 ± 20.9 | +9.9 ± 9.0 |
| `maniac` | +72.3 ± 23.1 | +66.8 ± 25.7 | -5.5 ± 11.0 | +146.8 ± 80.5 | +134.8 ± 82.7 | -12.1 ± 19.1 |
| `fit-or-fold` | +27.0 ± 18.9 | +33.3 ± 14.4 | +6.3 ± 9.3 | +61.7 ± 25.8 | +54.2 ± 16.4 | -7.5 ± 21.2 |
| `one-shot` | +24.4 ± 7.9 | +32.5 ± 11.1 | +8.0 ± 11.6 | +48.7 ± 19.0 | +43.9 ± 23.7 | -4.8 ± 15.4 |
| `chaser` | +17.3 ± 16.7 | +20.0 ± 14.7 | +2.7 ± 7.4 | +94.9 ± 37.8 | +38.9 ± 25.3 | -55.9 ± 25.3 |
| `cheapskate` | +4.4 ± 20.6 | +14.7 ± 22.3 | +10.3 ± 13.5 | +20.9 ± 28.8 | +16.9 ± 27.1 | -4.0 ± 19.8 |
| `slow-player` | +9.8 ± 21.3 | +14.8 ± 17.7 | +5.0 ± 11.1 | +14.8 ± 42.3 | -2.5 ± 34.0 | -17.3 ± 16.1 |
| **Average** | +26.8 ± 7.6 | +28.8 ± 6.5 | +2.0 ± 3.7 | +86.6 ± 15.5 | +49.9 ± 13.1 | -36.7 ± 8.4 |

Once the bot has adapted, **solving the flop wins clearly less from this first, exaggerated version of the weak
players: 36.7 ± 8.4 less.** Almost all of that comes from the two kinds who call too much, `station` and `chaser`.
Over the other six the change is -5.9 ± 6.7, which is not clear. The bot as it is wins 2.0 ± 3.7 more, which is
not clear either.

These players came from poker guides. Real people fold far more often to very big bets than this `station`
does, so a loss of this size should not be expected against them. Measurement 7 repeats this with players that
were fitted to real hands.

The likely reason is the all in. Adapting only moves toward bets that the strategy has, and the stored flop play has
an all in, which it almost never uses by itself. When nobody has bet yet on the flop, the adapted bot goes all in
with 3 to 24% of its hands against these players, the most against `station`. The flop's solution leaves out an all
in of more than 4 pots, so the adapted bot can't choose it.

So `--solve flop` is for playing against strong opponents, and the play page keeps solving from the turn.

Three things about this measurement. The turn and river cards came from the same deal as the hands that led to the
flop, which makes cards that the players often hold a little too rare. The reviewer found this, and the numbers above are
corrected for it by weighing each flop. Without that the changes are 2.1 and -36.6. The adapted bot was looked at with 40
of its hands on each flop, which adds some luck but no bias. And the reason given above was only likely at this
point. Measurement 7 tests it.

### The same with players fitted to real hands

Plan, written before the run, for the code of commit bf7f82b and the new seed 2074:

7. As measurement 6, with the eight practice players of pull request 22 as they are at commit 381163c, fitted to
   real hands, and its usual casual player. 162 flops, 18 for each. The turn and river cards are drawn without looking
   at the hands, so no correction is needed. There is a third bot, "bigger bets": it solves from the
   flop, but when nobody has bet yet the adapted bot may also bet 1.5 pots, 3 pots or all in there. The main result is
   the difference between flop and turn solving for the adapted bot, as an average over the eight practice
   players. The second is the same for the bot with bigger bets. If the 95% range of either is above zero, that way of
   solving the flop is worth suggesting for the play page. Otherwise the page stays as it is. The casual player is
   reported apart.

**Results** for the bot that has adapted to the player, in big blinds per 100 hands from the flop on. "Change" is against
solving from the turn, as the play page does:

| Player | Turn | Flop | Flop, bigger bets | Change, flop | Change, bigger bets |
| --- | --- | --- | --- | --- | --- |
| `station` | +103.3 ± 52.2 | +43.9 ± 33.9 | +107.1 ± 57.5 | -59.4 ± 29.7 | +3.8 ± 8.9 |
| `nit` | -15.6 ± 28.7 | -11.9 ± 26.5 | -11.3 ± 29.1 | +3.7 ± 10.2 | +4.3 ± 11.9 |
| `maniac` | +67.7 ± 32.8 | +45.8 ± 30.3 | +77.9 ± 31.7 | -21.9 ± 21.5 | +10.2 ± 15.0 |
| `fit-or-fold` | +43.4 ± 60.3 | +39.0 ± 34.2 | +52.8 ± 42.5 | -4.4 ± 33.9 | +9.4 ± 24.3 |
| `one-shot` | +4.7 ± 38.0 | -6.5 ± 50.3 | +2.4 ± 53.0 | -11.2 ± 19.4 | -2.3 ± 19.3 |
| `chaser` | +47.9 ± 45.9 | +10.6 ± 35.8 | +52.8 ± 43.3 | -37.3 ± 23.1 | +4.9 ± 10.0 |
| `cheapskate` | +70.9 ± 41.0 | +21.0 ± 35.3 | +64.7 ± 42.6 | -49.9 ± 24.9 | -6.3 ± 13.6 |
| `slow-player` | +67.4 ± 39.0 | +47.6 ± 27.3 | +86.3 ± 35.7 | -19.8 ± 39.3 | +18.9 ± 22.5 |
| **Average of the eight** | +48.7 ± 14.4 | +23.7 ± 11.6 | +54.1 ± 14.2 | -25.0 ± 8.8 | +5.4 ± 5.5 |
| `casual` | +41.6 ± 61.1 | +31.0 ± 38.4 | +43.6 ± 63.1 | -10.6 ± 48.2 | +2.0 ± 10.7 |

- **Solving the flop as `--solve flop` does wins clearly less, also against these players: 25.0 ± 8.8 less.**
- **The bigger bets win all of that back.** With them the bot wins 30.4 ± 6.6 more than without. So the missing very
  big bets were the reason.
- Against solving from the turn, the bot with bigger bets wins 5.4 ± 5.5 more. That is just not clear, so by the rule
  of the plan the play page stays as it is.
- The bot that has not adapted wins 0.3 ± 4.3 less with flop solving, which is not clear.

**The sizes may be too large for real people.** A fault in these players was found after the run, and pull request 26
corrects it. First to act against whoever raised last, they bet about 80% of their great hands, and real people 10 to
26%. So their check on the flop tells the adapted bot too much, on the very street that is measured here. All three
bots met the same players, so the comparison is fair, but the 25.0 and the 30.4 should not be expected from real
people. The measurement has to be repeated with the corrected players before the bigger bets are built into flop
solving.

The bigger bets were only tried in this measurement and are not in the bot. They have a chance of zero in the solution, and
only adapting moves toward them. A time limit stopped the run after 137 flops, and the other 25 were done afterwards
with the same code and seed. The scripts are with the project's files, in `flop-solving/weak`.
