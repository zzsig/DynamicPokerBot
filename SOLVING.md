# Solving hands while playing

Instead of looking up a stored strategy, the bot can work out the street it is on, with the real cards, pot
and bets. `--solve` does this on the turn and river, and `--solve flop` on the flop as well. The play page
solves the turn and river by default (`--no-solve` turns it off). The commands for measuring only solve when
asked to. It works on every stored strategy and with any stack.

The code is in `pokerbot/solving`: `search.py` describes the method, and `solver.py` and `flop.py` the two solvers.

All results are in big blinds per 100 hands with 95% ranges. "Published" is the strategy of CFR-NLHE-6max,
"trial" the first one that we trained (2.7 billion deals), "long-trained" the longer run after it (11.7
billion deals), and "default" the strategies for each stack size that the bot started with. They have been
trained again since, and not every measurement was repeated ([MEASUREMENTS.md](MEASUREMENTS.md)). The plan for
each measurement was written before its runs. The plans, scripts and raw results are with the project's
files, in `solving-measurements`, `default-strategy` and `flop-solving`. This page at commit d8d1e11 has the
plans too, and smaller results that are left out here.

# The turn and river

## What it can and cannot do

- Every hand is kept apart. The bets it considers are 0.5 and 1 pot on the turn, and 0.33, 0.75 and 1.5 pots
  on the river, with pot-sized raises, and all in where that is at most 4 pots. Any other bet the opponent
  makes is added when it happens.
- During the turn, the river is planned with fewer bets (0.75 pot and all in). When the river comes, it is
  solved again with all of them.
- Solutions are not exact. With all hands equally likely on one test board, both players together could still
  gain 1 to 2% of the pot on the turn when 100 to 300 chips each are in, and up to 3% in the middle sizes.
  That includes the planned river play, which is solved again later.
- Leaving out very large all-ins costs almost nothing: at most 0.1% of the pot on that board. Always
  considering them left the smallest pots much rougher (27% of the pot to gain, against 1.4%).
- Each street is solved on its own terms. Nothing guarantees that the opponent cannot do better on the river
  than the turn's solution expected ("unsafe" solving in the literature).
- Mistakes before the turn stay.
- It assumes the opponent got to the turn by playing like the stored strategy nine times in ten, and at
  random otherwise. An opponent who plays very differently can still gain from that. The share of random play
  is a judgement and was not tested against other values.

**Time and memory.** On one core of a 2.1 GHz cloud server, a turn decision that needs solving took about 2.7
seconds in the middle case and 4.3 at most, and a river decision under 0.1 seconds. An unknown bet on the turn
needs a second solution, so it takes about twice as long. The process used 60 to 90 MB of its own memory. On
GitHub's virtual Mac with an M1 chip the turn took 1.8 to 2.5 seconds and the river 0.1.

## Results

The main measure is an attacker who knows the bot's exact play and checks and calls until the turn. Lower is
better for the bot. Without solving, the attacker uses its own or the solver's bet sizes, whichever wins more.
Its winnings are a lower bound on what the bot can lose, so a better attacker may still win.

| Strategy | Stack | Hands | Without solving | With solving | Change |
| --- | --- | --- | --- | --- | --- |
| Published | 100 | 4,000 | +305.5 ± 55.4 | +7.9 ± 39.0 | **-297.5 ± 56.1** |
| Trial | 100 | 4,000 | -84.5 ± 54.1 | -211.1 ± 52.4 | **-126.6 ± 45.3** |
| Long-trained | 100 | 8,000 | +59.4 ± 35.6 | -110.8 ± 33.7 | **-170.1 ± 34.5** |
| Long-trained | 75 | 2,000 | +30.4 ± 57.9 | -94.8 ± 55.6 | **-125.2 ± 60.6** |
| Long-trained | 50 | 2,000 | +50.6 ± 42.6 | -43.4 ± 46.8 | **-94.1 ± 47.3** |
| Long-trained | 20 | 2,000 | +15.5 ± 25.2 | -38.4 ± 26.6 | **-53.9 ± 24.2** |
| Default | 100 | 2,000 | +95.4 ± 68.2 | -31.4 ± 56.3 | **-126.7 ± 77.4** |
| Default | 75 | 2,000 | +19.1 ± 59.7 | -92.2 ± 51.0 | **-111.3 ± 62.2** |
| Default | 50 | 2,000 | +53.8 ± 49.0 | -50.0 ± 42.6 | **-103.7 ± 50.6** |
| Default | 20 | 2,000 | +2.4 ± 23.6 | -35.3 ± 23.3 | **-37.7 ± 22.1** |

Below 100 big blinds, the long-trained strategy is fitted to the stack ([stacks.py](pokerbot/strategies/stacks.py)), and the
default one uses the nearest size ([depths.py](pokerbot/strategies/depths.py)).

Other attackers, at 100 big blinds. "Shared sizes" are 0.33, 0.5, 0.75, 1, 1.5 and 2.5 pots and all in, most of
which the solver does not consider:

| Strategy | Attacker | Hands | Without solving | With solving | Change |
| --- | --- | --- | --- | --- | --- |
| Published | From the turn, shared sizes | 800 | +436.5 ± 138.9 | -15.1 ± 102.9 | **-451.6 ± 148.3** |
| Trial | From the turn, shared sizes | 800 | -126.3 ± 132.0 | -239.1 ± 128.6 | -112.9 ± 121.7 |
| Long-trained | From the turn, shared sizes | 2,400 | +99.9 ± 67.0 | -99.4 ± 63.0 | **-199.3 ± 71.1** |
| Published | From before the flop | 2,000 | +114.9 ± 65.6 | +79.8 ± 64.7 | -35.1 ± 39.4 |
| Trial | From before the flop | 2,000 | +30.7 ± 45.4 | +28.8 ± 46.5 | -1.9 ± 25.3 |
| Long-trained | From before the flop | 20,000 | +9.1 ± 15.8 | -16.1 ± 16.3 | **-25.2 ± 10.4** |
| Long-trained | From before the flop, shared sizes | 4,000 | +100.9 ± 40.6 | +38.0 ± 41.7 | **-62.9 ± 29.7** |

The last two rows should not be compared with each other: the 4,000 hands with shared sizes were lucky deals
for the attacker.

Head to head, against the same strategy without solving (higher is better). A hand counts as its result minus
the average of 30 ways in which the plain strategy plays the same cards on. The opponent is the very player
that the solver assumes, which flatters solving a little:

| Strategy | Stack | Hands | Gain |
| --- | --- | --- | --- |
| Published | 100 | 10,000 | **+24.8 ± 16.6** |
| Trial | 100 | 20,000 | +3.9 ± 5.0 |
| Long-trained | 100 | 20,000 | **+7.6 ± 7.2** |
| Long-trained | 75 / 50 / 20 | 6,000 each | +1.9 ± 10.5 / +3.5 ± 7.5 / +0.8 ± 3.5 |
| Default | 75 | 6,000 | **+24.6 ± 15.7** |
| Default | 50 | 6,000 | -3.4 ± 11.7 |

A time limit stopped the runs of the default strategies at 20 and 100 big blinds, so the gain there is not known.
The long-trained strategy with solving won +6.9 ± 10.6 against the published one. Against the 12 scripted
opponents, 1,000 hands each on the trial strategy, solving won +20.0 ± 16.2 more on average.

So solving makes the bot much harder to attack from the turn on, with every strategy and stack tested. Against a
player who does not attack, the gain is small or not clear.

# The flop

`--solve flop` also works out the flop, and then the turn and river as above. Every hand is weighed by the flop's
solution when the turn comes. Nothing does it by default: it makes the bot harder to beat, but once the bot has
adapted to a weak player it wins less with it ([weak players](#weak-players)).

## What it can and cannot do

- On the flop it considers bets of 0.33 and 0.75 pots, one pot-sized raise, and all in where that is at most 4
  pots. Any other bet the opponent makes is added when it happens, and the flop is solved again.
- While solving the flop, it plans the turn and river with one bet size, 0.75 pots, and all in. River hands are
  put into 63 groups by strength. Both are worked out again when those cards come. Leaving out raises on the
  turn cost at most 0.1% of the pot on two flops, but leaving out river bets up to 1.5%.
- It takes the opponent to have played like the stored strategy nine times in ten before the flop, and at random
  otherwise. Mistakes before the flop stay.
- As on the turn, each street is solved on its own terms ("unsafe" solving).

**Time and memory**, on a 2.3 GHz cloud server: 4 to 5.3 seconds on one core, and 1.8 to 2.5 on four, for each flop.
An unknown bet needs a second solution. The process used up to 160 MB. On GitHub's virtual Mac with an M1 it took
4.2 to 5.7 seconds on one core, and 2.0 to 4.4 on its three.

## How good its flop play is

**Against an exact solution.** On two flops with one bet size, a slow program solved the whole game with every river
hand kept apart (20,000 rounds). Then one player's flop play was fixed to that of this solver, and the slow program
worked out the rest again. This sees every mistake that comes from the solver's simplifications. The slow solutions
are not finished either, so each loss has an estimate and a limit that it can't pass:

| Flop | Loss, first player | Loss, second player |
| --- | --- | --- |
| J♣ T♥ 8♥ after a raise and a call | 0.4% of the pot, at most 0.8% | 0.4%, at most 0.9% |
| 7♣ 7♦ 2♥ after a reraise and a call | 0.5% of the pot, at most 0.9% | 0.2%, at most 0.7% |

**Random flops.** What the bot's flop play loses to an opponent who knows it, if later play is perfect, on 16 flops
that come up when the strategy plays itself. The solver is the judge, so its own simplifications don't show, and the
true losses of the solved play may be about twice as large:

| Strategy | Stack | Opponent's bet sizes | Stored flop play | Solved flop play |
| --- | --- | --- | --- | --- |
| Long-trained | 100 | its own | 8.3 ± 3.4 | **0.2 ± 0.1** |
| Long-trained | 100 | new to all | 9.6 ± 3.6 | **0.3 ± 0.2** |
| Published | 100 | long-trained's | 48.4 ± 28.3 | **0.4 ± 0.2** |
| Published | 100 | new to all | 47.3 ± 27.3 | **0.6 ± 0.4** |
| Default | 20 | our trained strategies' | 6.1 ± 1.0 | **0.3 ± 0.1** |
| Default | 20 | new to all | 7.2 ± 1.1 | **0.6 ± 0.2** |
| Default | 50 | our trained strategies' | 11.9 ± 3.3 | **0.5 ± 0.3** |
| Default | 50 | new to all | 15.6 ± 4.8 | **0.9 ± 0.6** |
| Default | 100 | our trained strategies' | 17.3 ± 6.4 | **0.5 ± 0.1** |
| Default | 100 | new to all | 21.6 ± 8.0 | **0.9 ± 0.4** |

**In real play**, on the long-trained strategy, flop solving against turn solving shows no clear change: an attacker
from the flop on wins -32.9 ± 44.4 more (4,000 hands), one from before the flop -2.5 ± 31.5 (4,000 hands), and head to
head solving the flop gains +3.9 ± 15.7 (6,000 hands).

**A perfect opponent before the flop** can choose hands that the bot does not expect. On 12 flops it wins 40 ± 8 from the
long-trained strategy when the turn is solved, and 9 ± 8 when the flop is solved. These numbers are a little low
(`better-start-research/solving-test` in the project's files has others that are too high: 54 and 28).

## Weak players

What the bot wins from the flop on after it has adapted to a player, on 162 flops against the practice players of pull
request 22, fitted to real hands. "Bigger bets" solves the flop too, but when nobody has bet yet the adapted bot may
also bet 1.5 pots, 3 pots or all in there. The changes are against solving from the turn, as the play page does:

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
| **Average of the eight** | +48.7 ± 14.4 | +23.7 ± 11.6 | +54.1 ± 14.2 | **-25.0 ± 8.8** | +5.4 ± 5.5 |
| `casual` | +41.6 ± 61.1 | +31.0 ± 38.4 | +43.6 ± 63.1 | -10.6 ± 48.2 | +2.0 ± 10.7 |

- **Solving the flop wins clearly less.** The missing very big bets are the reason: with them the bot wins 30.4 ± 6.6
  more than without. Adapting only moves toward bets that the solution has, and this one leaves out an all in of more
  than 4 pots.
- Against solving from the turn, the bot with bigger bets wins 5.4 ± 5.5 more, which is just not clear.
- The bot that has not adapted wins 0.3 ± 4.3 less with flop solving, which is not clear either.
- Real people should give smaller differences. These players bet about 80% of their great hands into whoever raised last,
  and real people 10 to 26%, which pull request 26 corrected. So their check on the flop tells the adapted bot too much.
  With the first, exaggerated players from poker guides the change was -36.7 ± 8.4, nearly all from `station` and `chaser`.

The bigger bets were only a trial here. [EXPLOITING.md](EXPLOITING.md) has the flop solving against habits that grew out
of it.
