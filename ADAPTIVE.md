# Adapting to the opponent

The adapting bot starts every opponent on the baseline strategy. It keeps a model of how that player
plays, and shifts its betting only as far as the evidence supports. With nothing learned it plays
the baseline exactly.

```sh
python -m pokerbot.sessions --set tuning     # compare it with the baseline over whole sessions
python -m pokerbot.sessions --opponent maniac --sessions 8 --hands 300   # a quick look
python -m pokerbot match --adapt             # play the scripted opponents
python -m pokerbot watch --adapt --hands 20 --opponent maniac   # see what it does
python -m pokerbot attack --adapt            # try to mislead it, then attack it
```

The bot's own strategy comes with its habits already measured. For any other, such as `--published`,
and whenever the code that plays the strategy changes, run `python -m pokerbot.calibrate` first with
the same option. The published strategy was the bot's default until 24 December 2026, and the results
below are for that one unless they say otherwise. Add `--published` to repeat them.

## How it works

| File | What it does |
| --- | --- |
| `pokerbot/public.py` | Follows the public betting and names the kind of decision a player faces. |
| `pokerbot/boards.py` | Strengths and showdown results for every possible hand on a board. |
| `pokerbot/calibrate.py` | Measures the baseline's own habits, where every opponent model starts. |
| `pokerbot/player_types.py` | Describes the common types of real player, from the numbers in `people.npz`. |
| `pokerbot/opponent_model.py` | Learns how one opponent plays, and which type they are. |
| `pokerbot/adaptive.py` | Turns the model into a shift away from the baseline. |
| `pokerbot/practice.py` | Opponents with a planted leak, and ones that change style. |
| `pokerbot/sessions.py` | Plays whole sessions and measures the gain. |
| `pokerbot/mislead.py` | Misleads the bot on purpose and then attacks it. |

**Learning.** After each hand the bot learns from the public betting, its own cards, and cards shown
at a showdown. It never sees folded cards. Three models learn side by side:

- **Types** compares the opponent with eight types that are common among real people, such as "raises
  often, but folds to raises", and with a player close to the baseline. See "Recognizing types" below.
- **Leaks** takes the opponent for a strong player and looks for a leak: folding or raising more or less often
  than a strong player would with the same hands. See "A strong player who seldom raises" below.
- **Strength** looks for the hand strengths at which the opponent folds and raises.

The model that has predicted this opponent best is used. Types has a head start, because it is the only
one that knows something after a few hands. The other two take over if the opponent fits no type.
They count only while they predict better than the baseline's own habits do, and the closer to the baseline
the opponent seems, the more of that they have to show: strong players differ a little from each other too,
and shifting for that only costs. If the types see a strong player, another model that has shown enough, because
it found a large leak, goes first even if the types predict better. Old evidence fades, and a run of bad predictions wipes most of it.

**Recognizing types.** Before the first hand the bot takes the opponent to be close to the baseline with a
chance of 25%, and otherwise of each of the eight types as often as real people are. After every hand each
type's chance grows or shrinks by how well the type explains everything the opponent did in it, the sizes of
their bets included, and the cards if they were shown. Four things follow:

- **An unknown weak player is expected to play as people usually do,** and not as the baseline does. That is
  worth the most in the first hands. For example, people reraise before the flop about half as often.
- **A type speaks for spots not seen yet.** Someone who keeps limping in also calls more raises. So the bot
  can use its read in every spot from the first hands on.
- **The type is only the start.** Each type stands for 120 different sets of habits in each of ten kinds
  of spot, from the first action before the flop to a raise on the river. What the opponent does in a spot
  shifts the weight between those, so the read becomes that of this one player. One of these habits is how
  much more often they bet good hands than poor ones, which the bot learns from the cards they show.
  A few of the sets are far from the type, because a few people do things like calling nearly every bet.
- **Checks, bets and their sizes are read as people mean them.** For example, people nearly always check to
  whoever raised last, so that check says little about their hand. After the flop, great hands
  bet larger on average than middling ones. Before it, people like suited and connected cards better
  than those deserve.

Each type is a table of how often its people fold, check or call, and bet or raise in each of four sizes,
for 38 kinds of decision and every strength of hand. The tables were fitted to 330,328 hands of 3,843 real
people, who played for small money in 2009, in Juho Kim's
[Dataset of Poker Hand Histories](https://doi.org/10.5281/zenodo.24632964) (CC BY 4.0). See "Tables of what
people do with each hand" below. The player close to the baseline is described by four tables of the same form,
each fitted to the play of another strong strategy with 100 big blinds. In each kind of spot they may play like
any of the four, perhaps with a leak. No strong player is quite like those, so each hand also counts a little for
them (0.02 nats): a weak player has to keep showing it.

**Everybody may like some sizes of bets** more than others. For every type, the bot learns in each kind of spot whether this player has such a taste.
Real people have mild ones, and hardly any uses a single size. A strong player may well do that. So always the same size soon speaks for a strong player.

The bot trusts this read as far as it doubts that the opponent is close to the baseline. Before the first
hand it does not use it at all, so it opens with the baseline.
`pokerbot watch --adapt` and the page for playing the bot name the likeliest type.

In large pots the trust can be lower. Someone may show a habit only while it is cheap, for example to mislead the bot. So the bot compares, for
nine sizes of pots, how well the habit and strong play foresaw what the opponent did there. The habit is taken to hold in every pot or
only up to some size, and what is seen in large pots decides. Before that, a type of weak player is hardly doubted, and a single leak of someone who
otherwise plays well is doubted by half. A bet counts for the pot with the call in it, so an all in from a small pot is a decision about a large one.

**Deciding.** For each action the bot estimates the winnings against the opponent as learned, and
against a player with the baseline's habits. A strong player with a leak is compared with the same strong
player without it instead. The bot moves toward the action that gains most from
the difference, if that action also looks better in itself.
The move grows with the trust and the expected gain, and never passes 95% of the way. With the
strength model it also grows with the number of decisions seen.
It never raises more often than the baseline when there are chips to call. That includes the button's
first raise before the flop.

**Limits.** The estimate looks one action ahead and then assumes both players check and call. It does
not search the rest of the hand. A player who knows the strategy wins a lot from it, as from the
baseline. Runs E and I found no loss from being misled on purpose, but can't rule out one. The strength model's rules look like the scripted opponents' own rules,
which makes those easier to read than a real player. The leaky opponents play the baseline with one
planted fault, so they are the fairer test.

## Running it on another strategy

```sh
python -m pokerbot.calibrate --trained FOLDER     # once for each strategy and training stage
python -m pokerbot match --adapt --trained FOLDER
python -m pokerbot match --adapt --trained FOLDER --solve
python -m pokerbot.sessions --trained FOLDER --opponents-from published
python -m pokerbot.sessions --try cap=0.6 worthwhile=100   # compare changed settings
```

- Every stored strategy has its own file of habits. The bot refuses to start if the strategy has
  changed since they were measured.
- With `--solve`, opponent models start from the habits of the stored strategy below the solving.
  Measuring a bot that solves would take hours. On the turn and river those habits are therefore
  not quite the solving bot's own.
- The solver takes both players to have reached the turn by playing the stored strategy. It knows
  neither the bot's own shift nor what the bot has learned about the opponent. So once the bot has
  shifted its play, the solved turn and river balance hands that it no longer holds in those shares.
- Opponents with a planted fault play the bot's own stored strategy, without solving. They change
  with the strategy, so results on two strategies are not comparable unless both use
  `--opponents-from published`.
- Always test against strong players who play another strategy too, with `--opponents-from FOLDER`. The bot
  knows its own strategy best, so `itself` is the easiest strong player to recognize.
- Every strategy uses the same settings, the bold ones that run F found on the strategy we trained
  ourselves. To play the cautious ones from before in `pokerbot.sessions`, add
  `--try cap=0.8 evidence_needed=20`. Runs A to E used the cautious ones.

## How it is measured

A session is many hands in a row against one opponent. Each session is played twice with the cards
swapped, by two separate copies of the bot, so neither sees a deal twice. All players get the same
cards. The 95% ranges are worked out over sessions. These comparisons separate adapting from luck
and from faults of the baseline:

- **baseline:** the same bot without adapting.
- **average-model:** does not learn, and uses one model of all the tuning opponents together.

The baseline has known faults, so a gain over it alone could be a repair that has nothing to do with
the opponent. A gain over the average model shows that reading the right player matters.

Run A also had a `wrong-model` player, with a model of a different opponent. It was too easy to beat to
prove anything, so it was removed. Run B used the `call` setting, which was removed too. Commits
e3e0eea and 3db39ee can still repeat those runs.

## Tuning

These six opponents were used to find faults and pick settings, so their results flatter the bot.
The last tuning run, with the chosen settings, played 20 sessions of 300 deals each (seed 7).

| Opponent | Baseline | Gain from adapting |
| --- | --- | --- |
| leaky-passive | -1.2 | -0.6 ± 18.2 |
| leaky-folds | +70.6 | +0.7 ± 17.6 |
| folds-too-much | +18.7 | +17.6 ± 7.9 |
| calls-too-much | -79.5 | +145.2 ± 24.5 |
| maniac | +183.2 | +53.3 ± 24.0 |
| itself | -16.2 | -2.9 ± 7.1 |

An earlier version lost up to 43 bb/100 to `leaky-passive`, because it raised weak hands too freely.

## Plan for the main measurement

Written before any of these runs. The settings do not change after this point.

- **Run A:** the twelve held-out opponents and `itself`, all four players, 24 sessions of 500 deals
  each, seed 2030. That is 24,000 hands for each player against each opponent.
- **Run B:** the same opponents, seed 2031, with the baseline repaired by `--thin-raises call`, which
  loses far less to players who call too much. Baseline and adapting only.

Pass marks, all for run A:

1. The average gain over the baseline, over the twelve held-out opponents, is above zero with 95%
   confidence.
2. It is not clearly worse against any of them. Clearly worse means the whole 95% range of the gain
   is below -5 bb/100.
3. The average gain over `wrong-model` and the average gain over `average-model` are each above zero
   with 95% confidence.
4. Against `itself`, the range of the gain does not lie wholly below -1 bb/100. The range is too wide
   to show that the loss is under 1 bb/100, only to catch a large one.
5. In the second half of the sessions against `switches-to-maniac` and `baits-then-calls`, it is not
   clearly worse than the baseline.

### Changes after the first review

Made while run A was playing and before any of its results were seen:

- **Main result:** the average gain over the three leaky held-out opponents, reported apart from the
  scripted ones. Only if that average is above zero with 95% confidence does this show that adapting
  works on players near the baseline.
- **Easy opponents:** the average is also shown without `random` and `always-calls`, which could carry
  it alone.
- **Fixed models:** `wrong-model` and `average-model` are also compared with the baseline. Most wrong
  models are close to the opposite of the opponent, which makes them easy to beat, so any claim that
  the bot reads its opponent rests on `average-model`.
- **Run B** also plays `average-model`.
- **Ranges** use Student's t, because 24 sessions are few.
- Passing marks 2 and 5 does not rule out a real loss. The ranges are about ± 20, so only a large
  loss would show.

## Results of run A

**The run missed its plan.** Pass marks 1, 3, 4 and 5 were met, but mark 2 was not: the bot is clearly
worse than the baseline against `leaky-aggressive`, a near-GTO player who raises too much.

The fairest single number is the average over the ten opponents that are left without `random` and
`always-calls`: +24.5 ± 5.3 over the baseline and +25.6 ± 5.5 over the average model.

Commit e3e0eea, seed 2030, in bb/100 with 95% ranges. Each cell compares the same 24,000 hands.

| Opponent | Baseline | Adapting | Gain over baseline | Gain over average-model |
| --- | --- | --- | --- | --- |
| leaky-calls | +159.9 | +225.7 | +65.8 ± 26.7 | +104.5 ± 22.7 |
| leaky-gives-up | +61.0 | +57.8 | -3.2 ± 6.0 | +27.8 ± 10.2 |
| leaky-aggressive | +32.8 | +9.5 | **-23.3 ± 12.8** | +5.9 ± 19.1 |
| tight-aggressive | -6.8 | +17.2 | +24.1 ± 11.1 | -1.6 ± 9.1 |
| always-calls | +262.8 | +726.6 | +463.8 ± 28.7 | +246.9 ± 23.1 |
| very-tight | +28.0 | +26.8 | -1.3 ± 5.1 | **-12.8 ± 4.5** |
| random | +336.1 | +887.2 | +551.1 ± 49.7 | +238.9 ± 44.8 |
| traps | -22.5 | +32.8 | +55.3 ± 8.7 | **-13.9 ± 6.4** |
| bets-often | +43.1 | +50.3 | +7.2 ± 9.1 | +8.0 ± 9.0 |
| solid | -5.5 | +68.4 | +73.9 ± 15.5 | +22.7 ± 16.6 |
| switches-to-maniac | +75.0 | +89.0 | +14.1 ± 13.4 | +36.4 ± 12.8 |
| baits-then-calls | +129.2 | +161.7 | +32.5 ± 23.0 | +79.0 ± 23.4 |
| itself | +1.6 | +0.8 | -0.8 ± 7.5 | -4.8 ± 13.3 |

| Average | Gain over baseline | Gain over wrong-model | Gain over average-model |
| --- | --- | --- | --- |
| **3 leaky opponents (main result)** | **+13.1 ± 10.4** | +98.0 ± 12.5 | +46.1 ± 11.2 |
| 9 with rules of their own | +135.6 ± 8.5 | +151.9 ± 6.9 | +67.1 ± 7.2 |
| 7 of those, without the easiest two | +29.4 ± 6.0 | +28.7 ± 7.3 | +16.8 ± 6.0 |
| all 12 | +105.0 ± 7.5 | +138.5 ± 6.5 | +61.8 ± 7.1 |

- **Leaky opponents:** the average is above zero, but `leaky-calls` alone carries it. Without it, the
  other two average -13.2 ± 7.0. So the bot exploits a near-GTO player who calls too much. It does
  not yet work on near-GTO players in general.
- **Reading or repairing:** against the nine opponents with rules of their own, the average model
  already gains +68.6 ± 6.3 without reading anyone. The other half of the gain comes from reading
  the opponent. Against `very-tight` and `traps` the average model did better than adapting.
- **Playing itself:** no sign of harm, but the range is too wide to rule out a loss of a few bb/100.

## Results of run B

Commit 3db39ee, seed 2031, with the repaired baseline (`--thin-raises call`), in bb/100. The average
model was trained again for this run.

| Opponent | Baseline | Adapting | Gain over baseline | Gain over average-model | Average-model over baseline |
| --- | --- | --- | --- | --- | --- |
| leaky-calls | +65.9 | +199.3 | +133.4 ± 21.3 | +71.6 ± 21.9 | +61.7 ± 24.7 |
| leaky-gives-up | +49.9 | +67.7 | +17.8 ± 5.5 | **-58.1 ± 13.3** | +75.9 ± 10.7 |
| leaky-aggressive | -5.5 | -20.3 | -14.8 ± 18.7 | +12.7 ± 18.8 | -27.5 ± 24.0 |
| tight-aggressive | +12.1 | +58.3 | +46.2 ± 10.7 | +126.6 ± 18.7 | -80.4 ± 14.5 |
| always-calls | +274.4 | +846.9 | +572.5 ± 30.7 | +381.7 ± 26.0 | +190.7 ± 16.9 |
| very-tight | +48.1 | +45.4 | -2.7 ± 3.9 | +7.1 ± 5.8 | -9.8 ± 4.9 |
| random | +299.6 | +720.9 | +421.3 ± 42.3 | **-149.5 ± 44.9** | +570.8 ± 41.7 |
| traps | +0.3 | +49.7 | +49.4 ± 8.5 | +79.7 ± 15.8 | -30.4 ± 13.7 |
| bets-often | +29.1 | +43.3 | +14.2 ± 9.6 | +16.4 ± 10.9 | -2.2 ± 8.7 |
| solid | +14.2 | +119.0 | +104.8 ± 18.1 | +216.8 ± 23.5 | -112.0 ± 22.3 |
| switches-to-maniac | +74.6 | +71.1 | -3.5 ± 20.8 | +36.9 ± 22.2 | -40.4 ± 25.8 |
| baits-then-calls | +58.4 | +115.0 | +56.7 ± 16.9 | +13.6 ± 20.8 | +43.1 ± 17.3 |
| itself | +3.3 | +2.7 | -0.6 ± 1.8 | +27.6 ± 14.4 | -28.2 ± 14.5 |

| Average | Gain over baseline | Gain over average-model | Average-model over baseline |
| --- | --- | --- | --- |
| 3 leaky opponents | +45.4 ± 10.9 | +8.7 ± 11.7 | +36.7 ± 15.0 |
| 9 with rules of their own | +139.9 ± 7.7 | +81.0 ± 10.9 | +58.8 ± 7.5 |
| **10, without `random` and `always-calls`** | **+40.1 ± 5.4** | +52.3 ± 8.1 | -12.2 ± 7.5 |
| all 12 | +116.3 ± 6.6 | +63.0 ± 8.9 | +53.3 ± 7.1 |

- The gain does not come only from the baseline raising too freely over bets, because it is still there
  after that repair.
- `leaky-calls` carries the leaky average again. The other two gain +1.5 ± 10.4 over the baseline and
  lose 22.7 ± 12.3 to the average model.
- On the leaky opponents the average model alone gains +36.7 ± 15.0, so most of the +45.4 could be a
  general repair. This run does not show that reading those players was what helped.
- The gain over the average model for the ten opponents flatters the bot, because that model was
  itself worse than the baseline there. The +40.1 ± 5.4 over the baseline is the figure to quote.
- The average models of the two runs did very differently against the same opponents, so the gain
  over that model depends on how it happened to be trained.
- The saved file names its commit as "3db39ee-dirty". The only uncommitted change was this document.

## The fault and its fix

Against `leaky-aggressive` the loss came mostly from raising over bets, before and on the flop, with
hands the baseline would fold or call. A separate check by the reviewer, 24 new sessions with seed
4040, puts 10.2 ± 6.4 bb/100 of the loss there. Looking one action ahead overrates such raises, and
not only against that opponent.

Two fixes were tried on five opponents already met, 24 sessions of 400 deals each (seed 11). Each
number is the gain over the baseline.

| Opponent | Before | 1: more evidence first | 2: no extra raises over a bet |
| --- | --- | --- | --- |
| leaky-aggressive | -26.7 ± 14.9 | -18.3 ± 15.2 | -4.8 ± 8.0 |
| leaky-passive | +4.3 ± 13.1 | +3.6 ± 9.8 | +8.3 ± 8.5 |
| leaky-folds | -1.9 ± 14.7 | -5.4 ± 15.2 | +5.2 ± 8.0 |
| leaky-calls | +75.3 ± 24.2 | +58.2 ± 24.7 | +48.8 ± 25.8 |
| solid | +69.9 ± 16.1 | +63.6 ± 16.9 | +55.4 ± 15.1 |

Fix 2 is in place: when facing a bet the bot may raise less often than the baseline, but never more
often. The rule applies whenever there are chips to call, so it also stops the button from opening
more hands before the flop. In the reviewer's check, allowing that would have won 4.1 ± 3.4 bb/100
more against `folds-too-much`. The fix also gives up some gain against players who call too much. Two stronger versions of fix 1 did no
better on `leaky-aggressive`. A version of fix 2 that still raised strong hands lost 10.0 ± 7.4 to
it. Runs A and B used the bot from before the fix.

## Plan for run C

Written before the run. The settings do not change after this point.

The bot has never met the eleven opponents in `--set confirm`. Seven play the baseline with one
leak, and two of those raise too much on every street. Run C plays them and `itself` with the
baseline, adapting and average-model players, 40 sessions of 500 deals each, seed 2032, with the
default baseline, from a clean checkout. That is 40,000 hands for each player against each opponent.

Pass marks:

1. The average gain over the baseline, over the seven leaky opponents, is above zero with 95%
   confidence.
2. No opponent, leaky or not, has the whole 95% range of its gain below -5 bb/100.
3. Against `leaky-raises-calls` and `leaky-raises-folds` the best estimate of the gain is above -10.
4. The average gain over the four scripted opponents is above zero with 95% confidence.
5. Against `itself`, the range of the gain does not lie wholly below -1 bb/100.

The claim that reading the opponent helps on near-GTO players needs more: an average gain over
`average-model` above zero for the seven leaky opponents, and an average model that is not itself
clearly worse than the baseline there. The leaky average is also shown without its best opponent.

## Results of run C

**All five pass marks were met.** Commit 49ef3d5, seed 2032, in bb/100. Each cell compares the same
40,000 hands.

| Opponent | Baseline | Adapting | Gain over baseline | Gain over average-model | Average-model over baseline |
| --- | --- | --- | --- | --- | --- |
| leaky-raises-calls | +11.7 | +14.0 | +2.3 ± 4.7 | +10.3 ± 9.4 | -8.0 ± 9.4 |
| leaky-raises-folds | +89.4 | +102.0 | +12.6 ± 12.4 | +30.3 ± 13.7 | -17.7 ± 9.4 |
| leaky-raises-late | +6.5 | +6.8 | +0.4 ± 3.1 | +1.7 ± 7.8 | -1.3 ± 7.9 |
| leaky-calls-a-little | +52.8 | +63.9 | +11.1 ± 9.9 | +14.6 ± 12.3 | -3.6 ± 9.6 |
| leaky-folds-a-little | +35.3 | +33.0 | -2.3 ± 3.9 | +0.1 ± 7.6 | -2.4 ± 8.2 |
| leaky-slows-down | +1.1 | +3.7 | +2.5 ± 6.6 | +2.4 ± 7.2 | +0.1 ± 5.6 |
| leaky-switches | +71.4 | +86.7 | +15.3 ± 11.3 | +23.1 ± 13.3 | -7.9 ± 12.9 |
| bets-big | +24.5 | +45.3 | +20.8 ± 8.8 | +11.8 ± 8.6 | +9.1 ± 3.9 |
| bets-small | +1.5 | +86.8 | +85.3 ± 13.5 | +62.9 ± 12.9 | +22.4 ± 9.1 |
| gambler | +111.9 | +276.3 | +164.4 ± 18.1 | +116.6 ± 18.7 | +47.8 ± 10.2 |
| careful | -8.5 | +27.8 | +36.2 ± 5.7 | +27.5 ± 5.5 | +8.8 ± 4.1 |
| itself | -6.2 | -5.8 | +0.3 ± 3.4 | -2.8 ± 7.6 | +3.1 ± 8.0 |

| Average | Gain over baseline | Gain over average-model | Average-model over baseline |
| --- | --- | --- | --- |
| **7 leaky opponents** | +6.0 ± 3.9 | +11.8 ± 6.5 | -5.8 ± 6.8 |
| 6 of those, without the best, `leaky-switches` | +4.4 ± 3.6 | +9.9 ± 6.5 | -5.5 ± 6.5 |
| 4 scripted | +76.7 ± 6.2 | +54.7 ± 6.2 | +22.0 ± 3.6 |
| all 11 | +31.7 ± 3.2 | +27.4 ± 4.0 | +4.3 ± 4.3 |

- **The fault:** adapting did not lose to any of the three new opponents that raise too much. The gains
  are +2.3 ± 4.7, +12.6 ± 12.4 and +0.4 ± 3.1. That rules out a loss as large as the old one, but
  not one of a few bb/100.
- **Near-GTO players:** the gain in this run is small. Without the best opponent it is +4.4 ± 3.6.
- **Reading the opponent:** the condition set before the run is met. But the average model did
  5.8 ± 6.8 worse than the baseline on the leaky opponents, so the +11.8 over it overstates what
  reading is worth. The figure for near-GTO players is +6.0 ± 3.9 over the baseline, but run D did not
  repeat it.
- **Simple players:** nearly all of the large gains still come from opponents with rules of their own.

## Plan for run D: opening more hands

Written before the run. The settings do not change after this point.

The rule against extra raises over a bet also stops the button from opening more hands before the flop.
Run D asks whether to allow that. The candidate, `opens-more`, is the same bot, except that its first
raise from the button is free. The ten opponents in `--set openings` are new to the bot. Some fold too
much before the flop. Others raise back or do not give up, which should punish extra openings.

Run D plays them and `itself` with the baseline, adapting and opens-more players, 40 sessions of 500
deals each, seed 2033. The candidate becomes the bot's normal play only if it meets all of these:

1. Its average gain over the adapting bot, over the ten opponents, is above zero with 95% confidence.
2. Against no opponent is the whole 95% range of that gain below -5 bb/100.
3. Against `leaky-reraises-first` and `reraiser` the best estimate of that gain is above -10.
4. Against `itself`, the range of that gain does not lie wholly below -1 bb/100.

## Results of run D

**Opening more hands won nothing, so the rule stays.** `opens-more` missed mark 1: its average gain over
the adapting bot was -0.4 ± 0.9. It met the other three. The setting was removed again. Commit c94bd72,
seed 2033, in bb/100. Each cell compares the same 40,000 hands.

| Opponent | Baseline | Adapting | Adapting over baseline | Opens-more over adapting |
| --- | --- | --- | --- | --- |
| leaky-folds-first | +24.8 | +24.8 | -0.1 ± 5.5 | -4.9 ± 4.2 |
| leaky-reraises-first | +30.4 | +23.6 | -6.8 ± 7.4 | +1.3 ± 4.0 |
| leaky-calls-first | +20.6 | +17.4 | -3.1 ± 9.5 | +1.2 ± 3.9 |
| leaky-folds-flop | +38.3 | +39.9 | +1.5 ± 3.0 | -0.9 ± 1.4 |
| leaky-raises-flop | +9.9 | +7.8 | -2.1 ± 3.3 | -0.1 ± 1.4 |
| leaky-calls-late | +32.2 | +29.2 | -3.0 ± 4.7 | -0.5 ± 2.0 |
| nit | +22.3 | +34.4 | +12.1 ± 3.6 | +1.9 ± 1.6 |
| sticky | -56.3 | +81.7 | +138.0 ± 11.0 | +0.5 ± 0.9 |
| reraiser | +48.0 | +67.8 | +19.8 ± 9.1 | -0.9 ± 3.2 |
| half-bluffer | +26.2 | +30.5 | +4.3 ± 4.1 | -1.9 ± 2.2 |
| itself | +5.1 | +4.1 | -1.0 ± 3.2 | -0.1 ± 1.2 |

| Average | Adapting over baseline | Opens-more over adapting |
| --- | --- | --- |
| **6 leaky opponents** | -2.3 ± 3.3 | -0.7 ± 1.4 |
| 4 with rules of their own | +43.6 ± 3.6 | -0.1 ± 1.2 |
| all 10 | +16.1 ± 2.5 | -0.4 ± 0.9 |

**This run does not repeat the result of run C.** There, adapting gained +6.0 ± 3.9 on seven near-GTO
players with one leak. Here it gained nothing on six others. So a gain on near-GTO players is not shown.

- **The runs really differ:** run C less run D is +8.3 ± 5.0. The average over all thirteen opponents,
  +2.2 ± 2.5, mixes two unlike groups. That range covers only luck with the cards. With the
  thirteen taken as a sample of possible opponents it is about ± 4.1.
- **A likely reason, not tested:** the leaks in run D are on one or two streets only.
- **Playing longer did not help:** the gain on the leaky opponents was -0.1 ± 3.4 in the first half of a
  session and -4.4 ± 4.7 in the second. The worst were `leaky-reraises-first`, -10.0 ± 9.6 in the second half, and
  `leaky-raises-flop`, -4.8 ± 4.5. With six opponents, one or two such results can be chance.
- **Simple players:** the large gains on players with rules of their own appear again.

## Plan for run E: misleading the bot on purpose

Written before the run, and changed once after the reviewer's comments, also before the run.

The opponent knows how the bot learns. For the first 75 deals it plays near-GTO with a big false
habit: it folds 70% of the hands it would check or call with, calls with 70% of those it would fold, or
raises half of those it would check or call with. By then the bot mostly trusts what it saw, and a
longer show would only cost the attacker more. Then it attacks for 225 deals, knowing how the bot plays
by now. The bot keeps learning. A fourth attacker shows no false habit and attacks from the start.

Each of the four attacks on every street and from the turn on, in 10 sessions of 300 deals, seed 2034.
That is 6,000 hands against the adapting bot and the same 6,000 against the baseline. The bot is
the one that run D left as normal, without the extra openings.

A cost is what the attacker wins from the adapting bot, less what it wins from the baseline.

1. **Main mark:** the average cost of the six attacks that mislead first, while attacking. A patient
   opponent could go on longer than this, so the chips spent on misleading do not count here. It fails
   if the whole 95% range is above zero.
2. The same average over the whole session, misleading included. It fails in the same way.
3. The best attack on the adapting bot does not win over 20 bb/100 more over the whole session than
   the best attack on the baseline, by the best estimate.

All six attacks use the same deals, so their costs are averaged within each session first. The range
then comes from the 10 session averages.

Passing does not make the bot safe. The result must name the largest loss that the ranges leave
possible. The attacker is not perfect either: it looks one action ahead, and it reads hands that the
baseline plays alike as one. So a better attacker could win more.

## Results of run E

**Misleading the bot did not clearly pay, but the test can only rule out a large loss.** All three marks
were met. Commit c8af394, seed 2034, in bb/100. Lower is better for the bot in every column.
"From baseline" and "From adapting" are what the attacker wins over the whole session.

| Attack | False habit | From baseline | From adapting | Cost, whole session | Cost, while attacking |
| --- | --- | --- | --- | --- | --- |
| Every street | folds | +38.1 | +40.9 | +2.8 ± 40.8 | +5.0 ± 56.0 |
| Every street | calls | -2.7 | -2.6 | +0.2 ± 52.4 | +19.7 ± 71.8 |
| Every street | raises | +37.9 | +47.9 | +10.0 ± 43.8 | +8.7 ± 56.6 |
| Every street | none | +79.0 | +86.7 | +7.7 ± 48.1 | the same |
| From the turn | folds | +174.7 | +170.7 | -4.0 ± 54.5 | -4.1 ± 74.2 |
| From the turn | calls | +133.9 | +103.2 | -30.7 ± 50.4 | -21.5 ± 65.9 |
| From the turn | raises | +174.6 | +145.1 | -29.4 ± 36.9 | -43.8 ± 43.6 |
| From the turn | none | +262.8 | +225.8 | -37.0 ± 59.0 | the same |
| **Average of the six that mislead** | | | | **-8.5 ± 26.4** | **-6.0 ± 35.6** |

- **Marks 1 and 2:** the average cost is -6.0 ± 35.6 while attacking and -8.5 ± 26.4 over the whole
  session. So against these attacks an average loss of more than about 30 bb/100 while attacking, or 18 over the
  whole session, is unlikely. A smaller loss is possible.
- **Single attacks are far less certain.** The three on every street cost +11.1 ± 57.4 on average while
  attacking, so a loss of up to about 68 still fits there, and up to about 91 for `calls` alone. The
  attacks from the turn on, -23.1 ± 48.4, pull the average down.
- **Mark 3:** the best attack wins 225.8 from the adapting bot and 262.8 from the baseline.
- **Misleading cost the attacker in sessions of this length:** the best attack on either bot was the one
  without a false habit. But a quarter of each session went to misleading. While attacking from the
  turn on, the attackers who had shown `folds` and `calls` won 260.3 and 242.9 from the adapting bot,
  against 225.8 without a false habit. That is too close to tell apart, and not over the same deals,
  but a more patient attacker could still gain.
- **The real weakness is the baseline.** An attacker who knows the strategy wins over 200 bb/100 from both
  bots. Adapting does not repair that.

## Practice on the trial strategy

Only a check that the pieces work, with known opponents, 12 sessions of 250 deals each (seed 98) and
the settings chosen for the published strategy. All opponents with a fault play the
published strategy, so both bots met the same ones, on the same cards. Commit 2362095, bb/100.

| Average over | Published: fixed, adapting | Trial: fixed, adapting | Adapting on trial less adapting on published |
| --- | --- | --- | --- |
| 5 near-GTO | +83.1, +97.4 | +28.5, +79.7 | -17.7 ± 27.6 |
| 4 of those, without `leaky-calls` | +66.6, +62.5 | -3.7, +1.4 | -61.1 ± 27.4 |
| 3 simple (`calls-too-much`, `maniac`, `solid`) | +46.1, +121.8 | +44.5, +174.3 | +52.6 ± 39.2 |
| all 8 | +69.2, +106.6 | +34.5, +115.2 | +8.6 ± 19.5 |

Adapting gains more on the trial strategy (+80.7 ± 14.3 over not adapting, against +37.3 ± 7.8 on
published), but that is mostly the simple players and `leaky-calls`. On the other four near-GTO
players no gain shows: +5.1 ± 12.0 on trial and -4.1 ± 11.4 on published. The trial bot also starts lower, so the two adapting bots end up about even overall. The
trial strategy is harder to attack, and yet wins much less from players who are near the published
strategy.

## Plan for run F: settings for the strongest strategy

Written before any tuning, and changed once after the reviewer's comments, also before any tuning.
Nothing here changes the default strategy, which is Zachary's decision.

**Which strategy.** The candidates are published and our own trained strategy, each with and without
live solving. The strongest is the one that loses least to its best attack, using the results of the
plans for training and for solving, where the attacker must have the same bet sizes against each. The
trained strategy is the last stage of the long run of 23 December 2026, once that has ended. Its stage
is named here before tuning starts. If two cannot be told apart, both are tuned.

Named on 24 December 2026, before tuning: batch 12 of that run, 11.7 billion deals. With the same bet
sizes, the best attack wins 102 ± 38 bb/100 from it and at least 371 ± 62 from published. Solving was
only tested on the trial strategy, where it made the attack from the turn much weaker (SOLVING.md). So
the strongest is taken to be batch 12 with solving, and tuning uses batch 12 without it.

**Opponents.** Those with a fault, and `itself`, play the bot's own stored strategy
(`--opponents-from own`) in every part of run F.

**Tuning.** Solving takes about a second of one core per hand, so tuning uses the stored strategy
without it. Each of these changes is tried alone with `--try`, against the opponents of the sets
tuning, held-out, confirm and openings, without `random`, `always-calls` and `itself`:

| Setting | Now | Tried |
| --- | --- | --- |
| cap | 0.8 | 0.6, 0.95 |
| evidence_needed | 20 | 10, 40 |
| worthwhile | 200 | 100, 400 |
| behind_costs | 1.5 | 1.0, 2.0 |
| trust_needed | 3 | 1.5, 6 |

12 sessions of 300 deals each, seed 3001. The present settings play once, each change is played by
itself, and `--report` compares the two files. A change is kept if its gain over the present settings,
averaged with equal weight over the near-GTO group and the simple group, is above zero with 95%
confidence, and the near-GTO group's own best estimate is not below zero. Of two values for one setting,
the better is kept. With ten tries one could pass by luck, so the kept changes are played together on
seed 3002 and dropped if the same rule fails. If nothing is kept, the settings stay and the run below
tests them as they are.

**Test.** The ten opponents of `--set retuned` have never been played. They and `itself` meet the
baseline, adapting and candidate players, 40 sessions of 500 deals each, seed 2035. Pass marks for
the settings that would be used:

1. The average gain over the baseline, over the six leaky opponents, is above zero with 95% confidence.
2. The same for the four with rules of their own.
3. Against no opponent is the whole 95% range of the gain below -5 bb/100.
4. Against `itself`, the range of the gain does not lie wholly below -1 bb/100.
5. New settings also need an average gain over the present ones, over all ten, that is above zero with
   95% confidence. Otherwise the present settings stay.

Run D found no gain on near-GTO players with the present settings, so mark 1 may well be missed. If it
is, the result is reported as "no gain shown on near-GTO players" and goes to Zachary. Nothing is
then tuned further on these ten opponents.

**With solving.** If the strongest strategy uses solving, the final settings then play the same
opponents with `--solve`, 10 sessions of 50 deals each, seed 2036. Before each session the bot learns
from 250 deals on the stored strategy (`--learn-first 250`), so that it does adapt. That is too few
hands to show a small gain. It checks for a large loss: no group's whole 95% range may be below zero.

**Misleading.** The attacks of run E are repeated on the final settings, with run E's marks, on the
stored strategy without solving. With solving they would be far too slow, so that stays unmeasured.

**Repeat of the missed mark.** Written after the misleading run missed mark 3, and before the repeat.
The attack on every street without a false habit won 53.2 ± 50.2 more from the adapting bot than from
the baseline. It was the worst of eight attacks, so luck may have made it look worse than it is. The run
also cannot tell whether the new settings cause the loss or adapting itself. So this attack plays 20 new
sessions of 300 deals, seed 2037, against the baseline, the old settings and the new ones, on the same deals.

- The new settings are easier to attack if the attacker wins more from them than from the old ones, with
  the whole 95% range above zero. The advice is then to go back to the old settings.
- Adapting itself makes the bot easier to attack if the same holds for the old settings against the
  baseline.
- Otherwise the result is "not settled", with the largest loss the ranges leave possible. The missed
  mark stays missed either way.

## Results of run F

Raw results, scripts and reports: `retune-measurements/run-f` in the project's files. Commit 458c5ee,
bb/100, on batch 12 without solving unless it says otherwise.

**Tuning.** Two of the ten changes met the rule, and both let the bot shift more. The average is over
the near-GTO and the simple group with equal weight, as gain over the settings before.

| Change | Average | Near-GTO | Simple | |
| --- | --- | --- | --- | --- |
| cap 0.6 | -8.1 ± 1.9 | -4.6 ± 2.5 | -11.6 ± 3.8 | |
| cap 0.95 | +4.7 ± 2.6 | +0.2 ± 3.1 | +9.3 ± 4.5 | kept |
| evidence_needed 10 | +6.4 ± 3.3 | +2.2 ± 4.0 | +10.7 ± 4.6 | kept |
| evidence_needed 40 | -8.5 ± 2.0 | -5.3 ± 3.4 | -11.6 ± 3.3 | |
| worthwhile 100 | +1.6 ± 1.9 | +0.5 ± 2.6 | +2.7 ± 2.5 | |
| worthwhile 400 | -3.5 ± 1.2 | -1.6 ± 2.4 | -5.3 ± 2.1 | |
| behind_costs 1.0 | +0.1 ± 0.8 | -0.2 ± 0.8 | +0.4 ± 1.6 | |
| behind_costs 2.0 | -0.4 ± 0.7 | -0.6 ± 0.6 | -0.2 ± 1.1 | |
| trust_needed 1.5 | -0.0 ± 0.8 | -0.4 ± 1.5 | +0.4 ± 0.5 | |
| trust_needed 6 | -0.3 ± 1.1 | -0.5 ± 1.9 | -0.1 ± 0.5 | |
| **both kept, seed 3002** | **+12.0 ± 2.9** | +5.5 ± 4.1 | +18.6 ± 4.8 | kept |

**Test on new opponents: all five marks were met.** Each cell compares the same 40,000 hands.

| Opponent | Baseline | New settings | Old settings over baseline | New settings over baseline | New over old |
| --- | --- | --- | --- | --- | --- |
| leaky-calls-flop | +9.0 | +9.8 | +1.1 ± 2.1 | +0.8 ± 2.4 | -0.2 ± 1.3 |
| leaky-folds-river | +1.0 | +0.7 | -0.3 ± 1.6 | -0.3 ± 1.5 | +0.0 ± 1.2 |
| leaky-raises-river | -0.4 | -2.2 | -0.9 ± 1.6 | -1.8 ± 2.0 | -0.9 ± 1.4 |
| leaky-passive-late | +0.6 | +0.7 | +0.6 ± 1.9 | +0.1 ± 2.2 | -0.5 ± 1.2 |
| leaky-bluffs-early | +6.7 | +5.6 | +1.1 ± 3.1 | -1.1 ± 3.3 | -2.2 ± 2.7 |
| leaky-tightens-up | +38.7 | +89.3 | +34.6 ± 8.3 | +50.5 ± 12.1 | +15.9 ± 8.3 |
| loose-passive | +31.1 | +473.6 | +384.4 ± 27.0 | +442.5 ± 28.0 | +58.1 ± 13.7 |
| loose-aggressive | +29.5 | +85.1 | +42.8 ± 9.3 | +55.7 ± 9.6 | +12.8 ± 6.5 |
| overbettor | +15.5 | +47.3 | +23.6 ± 6.2 | +31.8 ± 7.1 | +8.2 ± 3.8 |
| steady-bettor | +36.9 | +137.3 | +81.7 ± 13.9 | +100.4 ± 15.5 | +18.7 ± 9.9 |
| itself | -2.9 | -3.6 | -0.1 ± 1.5 | -0.7 ± 1.4 | -0.6 ± 1.1 |
| **6 leaky** | | | +6.0 ± 1.7 | +8.0 ± 2.2 | +2.0 ± 1.4 |
| **4 with rules of their own** | | | +133.2 ± 10.7 | +157.6 ± 11.4 | +24.4 ± 5.2 |
| **all 10** | | | +56.9 ± 4.3 | +67.9 ± 4.6 | +11.0 ± 2.2 |

- **Mark 1 does not show a gain on near-GTO players in general.** One opponent, `leaky-tightens-up`,
  carries it, and only in the first half, when it calls too much: +104.8 ± 22.8, then -3.7 ± 4.9.
  The other five average -0.5 ± 1.2 with the new settings and +0.3 ± 1.1 with the old ones. For those
  five the new settings are 0.8 ± 0.8 worse than the old ones, just short of a clear loss. The +2.0 for
  all six comes only from `leaky-tightens-up`.
- The near-GTO gain in tuning (+5.5 with both changes) has the same source. It comes mostly from
  `leaky-calls`, at +73.8 ± 23.4.
- So adapting still earns from players who call too much and from simple players. Against a player close
  to GTO whose fault is on one or two streets, it earns nothing and loses little.
- `loose-passive` carries much of the average over the simple players.

**With solving: no sign of a large loss.** The new settings with `--solve`, 1,000 hands for each
opponent after learning from 250 deals, gain over the same solving bot without adapting:

| Average over | Gain |
| --- | --- |
| 6 leaky | +0.3 ± 2.1 |
| 4 with rules of their own | +115.6 ± 57.4 |
| `itself` | -4.4 ± 9.9 |

So adapting also works on top of solving against simple players. Near-GTO players again show no gain.
`leaky-tightens-up` had already stopped calling too much when these hands began.

**Misleading: mark 3 was missed.** The eight attacks of run E on batch 12 without solving, with the new
settings (cap 0.95, evidence_needed 10), commit 22d808b, seed 2034. The columns are those of run E.

| Attack | False habit | From baseline | From adapting | Cost, whole session | Cost, while attacking |
| --- | --- | --- | --- | --- | --- |
| Every street | folds | +22.0 | +36.9 | +14.9 ± 38.0 | +20.0 ± 50.9 |
| Every street | calls | +4.3 | -72.2 | -76.4 ± 54.9 | +13.0 ± 66.6 |
| Every street | raises | +35.8 | +49.7 | +13.9 ± 31.7 | +21.9 ± 41.6 |
| Every street | none | +41.9 | +95.1 | +53.2 ± 50.2 | the same |
| From the turn | folds | +9.5 | -649.8 | -659.3 ± 82.1 | -879.0 ± 109.0 |
| From the turn | calls | -8.2 | -810.7 | -802.5 ± 109.1 | -955.0 ± 127.0 |
| From the turn | raises | +23.3 | -645.8 | -669.0 ± 76.5 | -888.7 ± 102.4 |
| From the turn | none | +12.0 | -874.7 | -886.7 ± 67.0 | the same |
| **Average of the six that mislead** | | | | **-363.1 ± 54.4** | **-444.6 ± 67.1** |
| **The three on every street** | | | | **-15.9 ± 36.7** | **+18.3 ± 50.0** |

- **Mark 3 is missed.** The best attack wins 95.1 from the adapting bot and 41.9 from the baseline, which
  is 53.2 more. The limit was 20.
- **Marks 1 and 2 are met, but only because of the attacks from the turn, which are no real test
  here.** Those attackers call every bet before the turn. The bot learns that and goes all in or
  nearly all in before the turn with good hands. This was seen in two replayed sessions of 150 deals for
  each settings, and the old settings do it too.
- **The three misleading attacks on every street settle little.** On average they cost 18.3 ± 50.0 while
  attacking, so a loss of up to about 68 still fits. Without a false habit, up to about 103 fits.
- The old settings did not play these attacks, so this run cannot tell whether the new settings or
  adapting itself cause the loss.

**Repeat: the new settings are easier to attack.** The attack on every street without a false habit,
20 new sessions of 300 deals (12,000 hands each), seed 2037, played with the code of commit 22d808b.

| The attacker wins from | bb/100 | More than from the baseline |
| --- | --- | --- |
| Baseline | +14.5 ± 25.2 | |
| Old settings | +25.3 ± 32.7 | +10.8 ± 26.1 |
| New settings | +47.2 ± 26.8 | +32.7 ± 25.7 |

- The attacker wins 21.9 ± 17.4 more from the new settings than from the old ones. The whole range is
  above zero, so by the plan the advice was to go back to the old settings.
- For the old settings the loss is not settled. Up to about 37 more than from the baseline still fits.
- The loss seems to grow during a session, though this was noticed afterwards and is only a hint. For
  each 100 deals in turn, the new settings lose -14 ± 54, +40 ± 44 and +73 ± 47 more than the baseline,
  and the old ones -7 ± 49, -3 ± 42 and +43 ± 55. So longer sessions could cost more.
- This attacker knows exactly how the bot plays, which no real opponent does. The new settings do win
  more from weak players: 11.0 ± 2.2 over the ten opponents of the test. The choice is between the two.
- The runs with solving and the misleading run above used the new settings. The old ones were not
  played there on this strategy.

**Decision: the new settings are used.** The bot is meant to win from weak players, not to be safe against
an expert who knows it. With that goal, Zachary chose the new settings on 24 December 2026, knowing
that such an expert wins more from them. They are the normal settings for every strategy.

### Check on the other strategies

Written before the check. The new settings were tuned and tested only on batch 12, at 100 big blinds. The
published strategy and the folder with one strategy for each stack size, which is to become the default,
get the same test as batch 12: the ten opponents of `--set retuned`, 40 sessions of 500 deals, 100 big
blinds, seed 2038. The settings are fixed, so nothing is tuned here. The leaky opponents play the
strategy that is tested, so they are new, but the four simple ones are not.

- The new settings suit a strategy if the average gain over the old ones, over all ten, is above zero
  with the whole 95% range. If it is below zero with the whole range, that strategy needs the old ones.
- Otherwise the result is "not settled", and the new settings stay.

The stack-size strategies then also meet the eight practice players of `pokerbot.weak` (commit 05a10f9),
who make human mistakes, with the old and the new settings: `python -m pokerbot.score --sessions 40
--seed 4101`. Written before that run. The result is the gain in the first 50, 100 and 300 hands, over all
eight. The new settings are worse here if a whole range is below zero. The final set stays unplayed.

**The stack-size strategies: the new settings suit them.** Commit 61da1c3 joined with fb7be0c, without
solving, in bb/100. Each opponent played 40,000 hands against each bot.

| Opponent | Baseline | New settings | Old settings over baseline | New settings over baseline | New over old |
| --- | --- | --- | --- | --- | --- |
| leaky-calls-flop | +21.0 | +28.4 | +5.4 ± 4.4 | +7.4 ± 4.6 | +2.0 ± 2.8 |
| leaky-folds-river | +8.6 | +6.9 | -0.5 ± 1.6 | -1.7 ± 2.6 | -1.2 ± 2.1 |
| leaky-raises-river | +1.7 | -1.2 | -1.1 ± 2.4 | -2.9 ± 3.1 | -1.8 ± 2.4 |
| leaky-passive-late | +11.7 | +9.1 | -0.9 ± 3.6 | -2.6 ± 4.7 | -1.7 ± 3.2 |
| leaky-bluffs-early | +11.8 | +8.7 | -4.2 ± 3.3 | -3.1 ± 3.9 | +1.1 ± 3.3 |
| leaky-tightens-up | +51.9 | +118.1 | +47.2 ± 10.3 | +66.2 ± 12.2 | +19.0 ± 10.0 |
| loose-passive | +27.4 | +556.2 | +463.2 ± 25.0 | +528.9 ± 27.3 | +65.7 ± 13.4 |
| loose-aggressive | +42.5 | +128.5 | +69.8 ± 13.6 | +85.9 ± 14.9 | +16.2 ± 7.8 |
| overbettor | +25.8 | +66.8 | +30.1 ± 8.0 | +41.0 ± 9.1 | +10.9 ± 5.5 |
| steady-bettor | +41.2 | +179.4 | +104.7 ± 13.3 | +138.2 ± 14.8 | +33.5 ± 10.4 |
| itself | +2.1 | -0.5 | -1.3 ± 1.8 | -2.6 ± 3.0 | -1.4 ± 2.0 |
| **6 leaky** | | | +7.7 ± 2.4 | +10.6 ± 3.1 | +2.9 ± 2.1 |
| **4 with rules of their own** | | | +166.9 ± 9.8 | +198.5 ± 10.8 | +31.6 ± 5.2 |
| **all 10** | | | +71.4 ± 4.1 | +85.7 ± 4.9 | +14.4 ± 2.6 |

- As on batch 12, the gain comes from the simple players and from `leaky-tightens-up`, which calls too much
  in the first half. The other five leaky ones show no clear difference between the settings. Nearly
  half of the average over all ten comes from `loose-passive` alone.
- The four leaky opponents who don't call too much, grouped after seeing the results, lose the bot a
  little: -2.6 ± 2.4 against not adapting with the new settings, and -1.7 ± 1.6 with the old ones.
- This was played without solving, but the play page solves. On these strategies the new settings are
  untested with solving. On batch 12 they showed no sign of a large loss with it.

**The weak practice players: the new settings win more in every part.** The players of commit 05a10f9, whose
habits may still change, against the stack-size strategies without solving. 40 sessions of 300 deals each,
seed 4101. The numbers are averages over all eight.

| | First 50 hands | First 100 hands | First 300 hands |
| --- | --- | --- | --- |
| Baseline | +13.5 ± 20.9 | +13.6 ± 13.1 | +18.3 ± 7.0 |
| Old settings | +58.8 ± 22.0 | +71.6 ± 15.1 | +99.6 ± 9.4 |
| New settings | +71.9 ± 24.6 | +86.4 ± 15.2 | +118.3 ± 10.2 |
| **New over old** | **+13.1 ± 10.0** | **+14.8 ± 8.1** | **+18.7 ± 4.5** |

- Over 300 hands the new settings win more on average from each of the eight, clearly so from five. The
  most comes from `station` (+65.9 ± 23.6), `chaser` (+31.8 ± 13.7) and `maniac` (+23.4 ± 10.9).
- `nit`, `one-shot` and `slow-player` show no clear difference.
- The gain does not depend on `station` alone: the other seven give +11.9 ± 3.8 over 300 hands.
- Pull request 22 has since replaced these players. Their habits now come from counts of real people's
  hands, who make smaller mistakes, so expect less from real people than this table shows.

**The published strategy: the new settings suit it too.** Commit 61da1c3, seed 2038, as above.

| Average over | Old settings over baseline | New settings over baseline | New over old |
| --- | --- | --- | --- |
| 6 leaky | +0.7 ± 2.5 | +4.0 ± 3.1 | +3.2 ± 2.5 |
| 4 with rules of their own | +51.9 ± 4.3 | +64.3 ± 5.1 | +12.4 ± 2.6 |
| **all 10** | +21.2 ± 2.2 | +28.1 ± 2.7 | +6.9 ± 1.6 |
| `itself` | -1.1 ± 2.6 | -1.8 ± 3.2 | -0.7 ± 2.2 |

## Recognizing types of player: practice

Built on 24 December 2026 to win more in the first hands. The bot before it, called "before" here, has only the
habits and strength models, with the bold settings. Six practice opponents showed the room for this: in
the first 50 hands, a bot that had already played 1,500 hands with the opponent won 138 ± 38 bb/100
more than one that started with nothing. After 100 hands the difference was 28 ± 18.

**How fast it recognizes a type.** Eight made-up people of each type played 25 hands. This is the
average chance the bot then gave to their true type, with the same code that made them:

| True type | Chance after 25 hands |
| --- | --- |
| bets and bluffs too much | 83% |
| calls too much | 82% |
| folds too much | 76% |
| is hard to place | 73% |
| bets once, then gives up | 60% |
| plays many hands, then gives up | 51% |
| plays few hands, but bets them | 44% |

The last three are mostly confused with each other or with "folds too much", which call for similar play.

**Practice results.** Gain over the bot before, in bb/100, against the eight weak players of
`weak.PRACTICE` (pull request 22) and four near-GTO ones, on the strategies for each stack size (pull
request 20) without solving. These runs were used to pick the settings, so they flatter the bot.

| Hands | 8 weak, seed 41 | 8 weak, seed 42 | 4 near-GTO, seed 42 |
| --- | --- | --- | --- |
| 1 to 50 | +57.7 ± 18.9 | +36.9 ± 16.6 | -5.3 ± 6.8 |
| 51 to 100 | +11.8 ± 16.4 | +30.0 ± 31.4 | -3.1 ± 9.3 |
| 101 to 300 | | +4.7 ± 12.6 | +1.1 ± 5.5 |

Seed 42 played 16 sessions of 300 deals with the final version. Seed 41 played 40 sessions of 100 deals
with the one before it, which always trusted the type model fully.

- **Tried and not kept,** because the results did not differ clearly: counting each decision three times
  as much, a larger head start for types, a shorter memory for types, and raising over bets more often
  than the baseline once a weak type is recognized.
- An earlier version compared the opponent with 304 whole imagined players. It predicted opponents
  worse than the present one after the first ten hands, because no imagined player fitted in every spot.

## Plan for run G: recognizing types of player

Written before the run. The settings do not change after this point.

Two bots play the same cards: this branch, and pull request 8 at 61da1c3, the bot before. Both are
joined with pull request 20 at fb7be0c for the strategies for each stack size, and with pull request 22
at 3a3a3f5 for the weak players and the score. Neither solves.

- **Weak players:** the eight of `python -m pokerbot.score --set final`, which nobody has tuned on and
  whose file was not read while building this. 60 sessions of 300 deals each, seed 50. That is 36,000
  hands for each bot against each player.
- **Near-GTO players:** `python -m pokerbot.sessions --set retuned`, 24 sessions of 300 deals each, seed
  2050. The bot before was tested on these ten, but the new part has never met them.

Marks, all for the gain over the bot before:

1. **Main mark:** over the first 50 hands, the average over the eight weak players is above zero with 95%
   confidence.
2. The same over the first 100 hands.
3. Over all 300 hands, the whole 95% range of that average is not below zero.
4. Against no weak player is the whole 95% range over 300 hands below -10.
5. Over the six leaky near-GTO opponents, the best estimate of the average is above -5, and against
   `itself` the range does not lie wholly below -1.

If mark 1 or 5 is missed, the advice is not to merge this. The run does not test an opponent who knows
the bot. Trusting a read sooner should make it easier to mislead in the first hands.

## Results of run G

Raw results and scripts: `type-measurements` in the project's files. Code 2508ce7, in bb/100 with 95%
ranges. **All five marks were met,** but these weak players make larger mistakes than real people do.

**Weak players,** 60 sessions of 300 deals each, seed 50. "Gain" is over the bot before, on the same cards.

| Player | Before, 300 hands | New, 300 hands | Gain, first 50 | Gain, first 100 | Gain, 300 hands |
| --- | --- | --- | --- | --- | --- |
| final-1 | +70.5 | +83.3 | +26.4 ± 27.7 | +18.3 ± 19.0 | +12.9 ± 9.6 |
| final-2 | +27.0 | +45.7 | +21.4 ± 24.3 | +21.4 ± 17.3 | +18.6 ± 9.1 |
| final-3 | +191.1 | +249.2 | +82.4 ± 37.0 | +91.2 ± 25.2 | +58.1 ± 13.1 |
| final-4 | +80.2 | +101.1 | +35.0 ± 27.6 | +31.4 ± 20.3 | +20.9 ± 14.0 |
| final-5 | +15.7 | +46.6 | +27.1 ± 13.1 | +23.6 ± 12.7 | +30.9 ± 7.4 |
| final-6 | +138.8 | +116.6 | -9.0 ± 35.4 | -17.1 ± 24.0 | -22.2 ± 13.1 |
| final-7 | +18.1 | +34.3 | +15.9 ± 14.9 | +17.3 ± 12.8 | +16.2 ± 6.1 |
| final-8 | +45.3 | +79.5 | +34.4 ± 23.9 | +30.7 ± 18.0 | +34.2 ± 13.3 |
| **average** | **+73.3 ± 7.8** | **+94.5 ± 8.1** | **+29.2 ± 12.1** | **+27.1 ± 7.6** | **+21.2 ± 4.9** |

- Marks 1 to 3: the whole range of the average is above zero in each part. Without `final-3`, the biggest
  gainer, it is still +21.6 ± 12.0, +17.9 ± 7.8 and +15.9 ± 4.9.
- Mark 4 was met only just. **Against `final-6` the new bot clearly wins less,** and the range of that loss
  ends at -9.1, where the mark was -10. It still wins +116.6 from that player.

**Near-GTO players and simple rules,** 24 sessions of 300 deals each, seed 2050:

| Opponent | Before | New | Gain |
| --- | --- | --- | --- |
| leaky-calls-flop | +24.3 | +26.4 | +2.2 ± 4.4 |
| leaky-folds-river | +11.0 | +11.7 | +0.8 ± 1.5 |
| leaky-raises-river | -3.8 | -2.3 | +1.5 ± 2.8 |
| leaky-passive-late | +2.4 | +4.6 | +2.2 ± 3.0 |
| leaky-bluffs-early | +9.0 | +6.3 | -2.8 ± 3.1 |
| leaky-tightens-up | +103.8 | +105.6 | +1.9 ± 9.0 |
| loose-passive | +506.4 | +530.9 | +24.5 ± 15.6 |
| loose-aggressive | +76.6 | +83.7 | +7.1 ± 12.0 |
| overbettor | +65.7 | +64.5 | -1.2 ± 7.5 |
| steady-bettor | +153.3 | +182.8 | +29.5 ± 17.7 |
| itself | -2.6 | -2.8 | -0.1 ± 2.2 |
| **6 leaky** | | | **+0.9 ± 1.8** |
| **4 with rules of their own** | | | **+15.0 ± 7.2** |

- Mark 5: against the six leaky ones there is no clear difference, and an average loss of more than 1
  bb/100 is unlikely.

**More lifelike weak players: too slow.** During the run, the weak players of pull request 22 were fitted
to counts of 12,564 real people, whose mistakes are much smaller (commit 473d971). In practice against
the new `weak.PRACTICE`, 24 sessions of 300 deals each, seed 61, the gain over the bot before was +2 ± 12
in hands 1 to 50, +18 ± 18 in 51 to 100 and +20 ± 8 in 101 to 300. The types here hardly raise first,
which real people do with 56% of their hands. So the types have to be fitted to real people too.

**A known weakness** (from the review): the type near the baseline may have a leak of its own, but the bot
trusts its read only as far as it doubts that type. When that type explains a small leak well, the bot
goes back to the baseline and does not use the leak until the habits model predicts better.

## Fitting the types to real people: practice

The hand-made types of run G were replaced by eight groups of real people, and by how people react to the
size of a bet. "Recognizing types" near the top says where the counts come from. The groups come from a
mixture model: each person belongs to one group, and people of a group differ in each habit by a spread that
all groups share. It was fitted to the counts of 19 habits. A few more habits are too rare to count for
each group, so those have the average of all people.

Groups matter less than one might think. On people who were left out, eight groups explain the counts only
slightly better than a single group of people who all differ. Most of the gain comes from knowing how
people usually play, and how much they differ.

**Prediction.** How much better than the baseline's own habits each version predicts the opponent, in nats
per 100 hands. The opponents are the practice kinds and the casual player of pull request 22 at 381163c,
6 sessions of 100 deals, seed 73.

| Hands | Hand-made types | Types from real people |
| --- | --- | --- |
| 1 to 10 | 11.4 | 18.3 |
| 11 to 25 | 20.0 | 24.4 |
| 26 to 50 | 15.9 | 19.4 |
| 51 to 100 | 23.1 | 24.7 |

**Two settings were picked** on the eight practice kinds, 100 sessions of 50 deals, seed 72. The numbers are
the gain over the bot on main in the first 50 hands, in bb/100:

| Starting chance of a near-GTO player | How the move grows | 8 weak | casual |
| --- | --- | --- | --- |
| 50% | with the decisions seen, as before | +18 ± 7 | +27 ± 18 |
| 50% | with the trust alone | +20 ± 8 | +25 ± 19 |
| **25%** | **with the trust alone** | **+25 ± 8** | **+28 ± 20** |

On the same cards, the last one wins 6 ± 5 more than the first from the eight weak players.

Over longer sessions, 24 of 300 deals with seed 74, the last one's gain over the bot on main was:

| Hands | 8 weak | casual |
| --- | --- | --- |
| 1 to 50 | +19 ± 19 | +9 ± 33 |
| 51 to 100 | +16 ± 20 | +47 ± 26 |
| 101 to 300 | +9 ± 12 | +24 ± 23 |
| all 300 | +12 ± 11 | +26 ± 19 |

Against four near-GTO practice opponents, 24 sessions of 100 deals with seed 70, no version tried lost clearly
to the bot on main.

## Plan for run H: types from real people

Written before the run. The settings do not change after this point.

Two bots play the same cards: this branch, and the adapting bot on main at b2f5e73, "before". Both are
joined with pull request 22 at 381163c for the weak players and the score. Neither solves.

- **Weak players:** `python -m pokerbot.score --set final`, 100 sessions of 300 deals each, seed 51. These are
  final-9 to final-16, each drawn at random from the counted real people. Nobody has played the bot
  against them, and their file was not read. The types were fitted to the counts of the same crowd, so
  this tests the bot on that crowd, and not on people who play in a different way.
- **The usual casual player:** `--set casual`, 100 sessions of 300 deals each, seed 52.
- **Near-GTO players:** `python -m pokerbot.sessions --set retuned`, 24 sessions of 300 deals each, seed 2051.
  Run G played these ten too, but nothing was changed because of that.

Marks, all for the gain over the bot before:

1. **Main mark:** over the first 50 hands, the whole 95% range of the average over the eight weak players is
   above zero.
2. The same over the first 100 hands.
3. The same over all 300 hands.
4. Without the player it gains most from, the best estimates over 50, 100 and 300 hands are above zero.
5. Against the usual casual player no range lies wholly below zero.
6. Against no weak player is the whole range over 300 hands below -10.
7. Over the six leaky near-GTO opponents, the whole range of the average is above -5, and against
   `itself` the range does not lie wholly below -1.

If mark 1, 5 or 7 is missed, the advice is not to merge this. The run does not test an opponent who knows the
bot, and it does not test solving.

## Results of run H

Raw results: `type-measurements/run-h` in the project's files. Code 66c1aee, in bb/100 with 95% ranges.
**All seven marks were met.** "Gain" is over the bot before, on the same cards.

**Weak players drawn from real people,** 100 sessions of 300 deals each, seed 51:

| Player | Before, 300 hands | New, 300 hands | Gain, first 50 | Gain, first 100 | Gain, 300 hands |
| --- | --- | --- | --- | --- | --- |
| final-9 | +9.3 | +33.0 | +6.8 ± 11.6 | +16.7 ± 8.0 | +23.7 ± 6.6 |
| final-10 | -1.4 | +62.9 | +43.5 ± 21.1 | +50.9 ± 14.0 | +64.3 ± 8.3 |
| final-11 | +75.0 | +73.2 | -5.2 ± 19.7 | -1.1 ± 14.4 | -1.7 ± 9.0 |
| final-12 | +174.4 | +204.3 | +75.8 ± 26.3 | +50.3 ± 20.9 | +29.9 ± 11.0 |
| final-13 | +0.9 | +25.4 | +13.0 ± 11.7 | +16.5 ± 8.6 | +24.5 ± 5.8 |
| final-14 | +73.9 | +70.5 | +14.7 ± 16.8 | +6.3 ± 14.8 | -3.4 ± 10.0 |
| final-15 | +156.4 | +163.1 | +40.0 ± 29.2 | +21.5 ± 21.3 | +6.6 ± 11.3 |
| final-16 | +77.7 | +70.2 | +0.9 ± 17.8 | -4.9 ± 12.0 | -7.6 ± 8.7 |
| **average** | **+70.8 ± 6.4** | **+87.8 ± 5.8** | **+23.7 ± 8.5** | **+19.5 ± 6.6** | **+17.1 ± 3.7** |
| without the player it gains most from | | | +16.2 ± 8.6 | +15.0 ± 6.9 | +10.3 ± 4.0 |
| usual casual player (seed 52) | +44.6 | +61.8 | +11.5 ± 17.0 | +15.3 ± 13.0 | +17.2 ± 9.2 |

- In the first 50 hands the bot now wins +81.7 ± 14.6 on average, where it won +58.0 ± 14.9.
- The player it gains most from is final-12 in the first 50 hands, and final-10 in the first 100 and in all 300.
- The gain is uneven. Over 300 hands the new bot clearly wins more from four of the eight players and
  clearly less from none. The other four show no clear difference.

**Near-GTO players and simple rules,** 24 sessions of 300 deals each, seed 2051:

| Opponent | Before | New | Gain |
| --- | --- | --- | --- |
| leaky-calls-flop | +28.2 | +33.7 | +5.5 ± 8.7 |
| leaky-folds-river | +21.1 | +24.9 | +3.8 ± 4.6 |
| leaky-raises-river | +12.4 | +12.6 | +0.2 ± 3.9 |
| leaky-passive-late | +17.5 | +18.2 | +0.7 ± 5.4 |
| leaky-bluffs-early | +22.3 | +22.5 | +0.2 ± 2.9 |
| leaky-tightens-up | +117.6 | +117.3 | -0.3 ± 15.3 |
| loose-passive | +508.4 | +508.0 | -0.4 ± 7.8 |
| loose-aggressive | +84.4 | +88.4 | +3.9 ± 10.4 |
| overbettor | +62.3 | +55.9 | -6.4 ± 7.9 |
| steady-bettor | +153.9 | +149.9 | -4.0 ± 10.4 |
| itself | +7.3 | +12.1 | +4.7 ± 5.0 |
| **6 leaky** | | | **+1.7 ± 3.8** |
| **4 with rules of their own** | | | **-1.7 ± 4.8** |

- No clear difference against any of them. An average loss of more than about 2 bb/100 to the six leaky
  ones is unlikely.
- The types of run G won +15.0 ± 7.2 more from the four with rules of their own. That is gone, because
  the types now describe real people, and those four don't play like real people.

**What this doesn't show:** the weak players come from the same crowd as the types, people who played online in
2009. A crowd that plays in another way could give a smaller gain. Solving was off, and nobody misled the
bot (run I does that).

**A fault of these players,** found after the run by those who made them: when someone else bet or raised
last, real people nearly always check to that person, whatever they hold. On the flop they bet 12% of the
time then, on the turn 8%, on the river 15%. These players did so 23, 32 and 34% of the time, and over 70%
with two pair or better. So their checks told more about their hands than real people's do, and every
bot's winnings against them are probably too high. The comparison of the two bots is still fair, but
the gain against real people could differ. The next check repeats it with corrected players.

## Plan for run I: misleading the bot that recognizes types

Written before the run. The bot now goes most of the way to its read from the second hand on, so someone who
knows this could mislead it quickly. This run repeats the attack of run E with a shorter show: the opponent
plays 25 deals with a big false habit (`folds`, `calls` or `raises`) and then attacks for 50 deals, knowing
how the bot plays by now. A fourth attacker shows no false habit. All attack from before the flop on.

Three bots play the same cards against each attack: the baseline, the bot before (main at b2f5e73), and the
new one. 48 sessions of 75 deals each, seed 2052, without solving. A cost is what the attacker wins from
the new bot, less what it wins from another one. The three attacks that mislead first are averaged within
each session, because they play the same deals.

1. **Main mark:** the average cost over the bot before of the three who mislead, while attacking, does not
   have its whole 95% range above zero.
2. The same for the average cost over the baseline.
3. The same for both costs of the attacker who shows no false habit.

This run has fewer hands than run E, so it can only find a large cost. The result must name the largest
cost that the ranges leave possible. If a mark is missed, Zachary has to weigh that cost against what the bot
wins from weak players.

## Results of run I

**Misleading the bot first did not pay, and it cost no more than with the bot before: at most about 9 bb/100
more while attacking. An attacker who shows no false habit could win up to 38 bb/100 more than before, as
far as this short run can tell.** All marks were met. Code 66c1aee, seed 2052, in bb/100. Raw results:
`type-measurements/run-i` in the project's files.

What the attacker wins, over all 75 deals and during the 50 deals of the attack:

| False habit | Deals | From baseline | From bot before | From new bot | Cost over before | Cost over baseline |
| --- | --- | --- | --- | --- | --- | --- |
| folds | all | +14.1 | +11.6 | +6.0 | -5.6 ± 15.6 | -8.1 ± 27.1 |
| calls | all | -21.9 | -75.9 | -91.6 | -15.7 ± 30.6 | -69.7 ± 32.9 |
| raises | all | +17.0 | +0.3 | -3.6 | -3.9 ± 11.7 | -20.6 ± 25.4 |
| folds | attack | +54.2 | +49.6 | +36.7 | -12.9 ± 24.9 | -17.5 ± 39.1 |
| calls | attack | +54.2 | +18.4 | +26.1 | +7.7 ± 27.9 | -28.1 ± 36.3 |
| raises | attack | +54.2 | +28.0 | +18.7 | -9.3 ± 17.6 | -35.5 ± 38.0 |
| **average of the three** | **attack** | **+54.2** | **+32.0** | **+27.2** | **-4.8 ± 13.7** | **-27.0 ± 31.3** |
| average of the three | all | +3.1 | -21.3 | -29.7 | -8.4 ± 11.7 | -32.8 ± 21.7 |
| none | all | +32.8 | +13.8 | +27.8 | +14.0 ± 23.9 | -5.0 ± 34.1 |

- **Marks 1 and 2:** after misleading, the attack wins no more from the new bot than from the bot before
  (-4.8 ± 13.7), nor than from the baseline (-27.0 ± 31.3). The ranges leave a cost of up to 8.9 and 4.3.
- **Mark 3:** without a false habit the costs are +14.0 ± 23.9 and -5.0 ± 34.1. So a cost of up to 37.9 over the
  bot before is possible. That is an attacker who knows the bot's strategy and everything it has learned, which
  no weak player does.
- Showing the false habit also cost the attacker chips, so over the whole session misleading paid less
  than attacking at once.
- The attacker looks one action ahead, as in run E, so a better one could win more. Other false habits, and
  a longer show, were not tried.

The run was split in two for lack of memory. The first 292 of its 576 pieces were taken out of the running
program without looking at the results, and `mis2.py` played the others with the same seeds and rules.

## Plan for a check on corrected weak players

Written before the run. Both bots of run H (this branch, and main with the same players) play the
corrected players of pull request 26 at 8b446c8, which mostly check to whoever bet last and hide great
hands about as often as real people: the nine of `weak.PRACTICE`, 48 sessions of 300 deals each, seed 75, and
the usual casual player, 48 sessions of 300 deals, seed 76. No settings change. The final set isn't
ready yet, so these are practice players, but nothing here was fitted to them.

1. **Main mark:** over all 300 hands, the whole 95% range of the average gain over the nine is above zero.
2. Over the first 50 hands, the best estimate of that average is above zero.
3. Against the usual casual player, no range of the gain lies wholly below zero.

If one is missed, the advice is to wait with merging.

## Results of the check on corrected weak players

Raw results: `type-measurements/check-corrected-players` in the project's files. "New" is this branch at
38ccbc1 and "before" is main at 73ce4f4, which adapts exactly as b2f5e73 does. Both have the players of
8b446c8. In bb/100 with 95% ranges.
**All three marks were met, and the gain is about as large as in run H.**

| Player | Before, 300 hands | New, 300 hands | Gain, first 50 | Gain, first 100 | Gain, 300 hands |
| --- | --- | --- | --- | --- | --- |
| station | +36.8 | +71.9 | +39.0 ± 32.0 | +52.4 ± 25.5 | +35.1 ± 17.8 |
| nit | +29.3 | +31.0 | -4.8 ± 13.7 | -2.6 ± 12.5 | +1.8 ± 8.6 |
| maniac | +24.2 | +40.4 | -15.4 ± 18.8 | +9.9 ± 18.4 | +16.2 ± 11.8 |
| fit-or-fold | +16.7 | +39.8 | +8.1 ± 30.7 | +12.7 ± 25.3 | +23.0 ± 12.4 |
| one-shot | +12.4 | +26.5 | +11.7 ± 25.1 | +11.7 ± 19.6 | +14.1 ± 12.2 |
| chaser | +23.6 | +51.1 | +12.4 ± 25.6 | +17.0 ± 20.0 | +27.5 ± 10.7 |
| cheapskate | +16.0 | +44.6 | +36.9 ± 27.9 | +44.6 ± 19.3 | +28.7 ± 12.7 |
| slow-player | -2.0 | +27.4 | -0.9 ± 28.3 | +10.6 ± 20.7 | +29.5 ± 11.8 |
| open-book | +17.7 | +30.3 | +15.8 ± 25.7 | +16.6 ± 18.5 | +12.5 ± 13.1 |
| **average** | **+19.4 ± 9.6** | **+40.3 ± 7.1** | **+11.4 ± 12.2** | **+19.2 ± 9.7** | **+20.9 ± 6.0** |
| without station | | | +8.0 ± 12.0 | +15.1 ± 9.5 | +19.2 ± 5.5 |
| usual casual player (seed 76) | +12.2 | +38.2 | +32.8 ± 31.4 | +29.2 ± 22.1 | +26.0 ± 11.7 |

- Over 300 hands the new bot clearly wins more from seven of the nine, and clearly less from none.
- In the first 50 hands the gain over the nine is not certain in this run (48 sessions, where run H had 100).
- Both bots win less from the corrected players than from the earlier ones, as expected. These are practice
  kinds, so their winnings can't be compared with those of the final players in run H.

## Tables of what people do with each hand

Built on 25 December 2026, to learn more from shown cards and the sizes of bets. Until then the types held
how often people act in nine kinds of spot, and a simple rule for which hands they do it with. That
rule was wrong in places. For example, it took a check to whoever raised last as a sign of a poor hand,
while real people check there with nearly every hand.

**The data.** The hands of 3,843 people with at least 40 two-player hands for up to $1 and $2 in 2009, at most
100 of each: 330,328 hands and 643,665 decisions. At a showdown the last to bet has to show, and so does
whoever wins. Someone who loses may hide their hand, but then it was worse than the winner's. So
every showdown says something, and what people choose to show does not matter: 31,689 hands with
known cards, and 11,133 known to be worse than another.

**The fit.** For each type, each of 38 kinds of decision and every strength of hand, a table holds the chance of
folding, of checking or calling, and of betting or raising in each of four sizes. In a decision with a bet to
call it also depends on the size of that bet. The cards are unknown in most hands, so the fit adds up the
chance of all 1,326 hands, and finds the tables and the shares of the types that explain all the hands
best. The tables change smoothly with strength and size, and stay near the average person's where a
type has few hands. Two more rules hold where few hands say anything: people fold a better hand no more
often than a worse one, and they hardly ever fold the best. Half of the people were used to compare versions.
The tables in use were then fitted to all of them.

**First cards.** People play suited and connected cards more than those win. The fit ranks the hands before
the flop by the odds of beating another hand, times 2.7 if suited, up to 7.4 if connected and 4.5 for a pair.
That explained the hands better than the plain strength did.

**What was wrong at first.** The first version used only the cards of those who had to show because they bet
last. It foresaw actions better than the types of run H but won no more in practice (-3.2 ± 6.6
bb/100 over 300 hands), because nothing told it which hands people *call* with. It took them to fold
great hands to a bet on the turn 25% of the time, where people really do so about 10% of the time, and to call
with too many poor ones. So the bot bet too much for value and bluffed too much. The showdowns after
calls corrected that.

**Prediction on real people.** Each version followed the first 200 hands of 200 people whose hands the fit
had not seen. How well it foresees them, in nats per 100 hands (higher is better):

| | Baseline's habits | Types of run H | Tables |
| --- | --- | --- | --- |
| What they did | -168.3 | -143.2 | -139.2 |
| Cards at a showdown | +4.8 | +6.9 | +8.6 |

The tables are better by 3.95 ± 0.50 for actions and by 1.69 ± 0.20 for cards. The types of run H came from
counts that included these people, so the comparison favors them.

Two more checks on such people, without learning about each one:

- **Who wins when they call the last bet on the river.** Over 2,040 such calls by 600 people the result for
  the one who bet was +0.32 ± 0.04, from -1 (always loses) to +1. The tables expect +0.32. The first version
  expected +0.42.
- **How often they fold, raise and bet,** in 47 situations told apart by street, bet size and what they did on
  the street before (8,561 decisions of 150 people). 42 lie within the 95% range of the count. The
  tables expect too many bets on the flop from people who are not the last to have raised: 23% and 15% when
  they act first, where they really bet 17% and 12%.
- **The reviewer's own count** from the raw files, 16,000 hands of 700 people who were probably also in the fit,
  agrees for folds and raises in nearly all kinds of decision. It shows the same fault on the river: people who
  act first bet 14.4% of the time if nobody raised before and 14.2% into whoever did, and the tables expect
  21.9% and 18.7%.

The scripts are in `type-measurements/real-hands` in the project's files.

**Practice against weak players.** These are the ten practice kinds of pull request 31 (5ac679b), who call a bet
on the river about as real people do. To have little luck in it, this compares the reads in the same hands:
someone who knows each person's exact habits works out what every action is worth, and each bot's choices
are valued with that. In bb/100 over not adapting, 28 sessions with each kind, seeds 9140 and 9143:

| | First 25 hands | First 100 hands |
| --- | --- | --- |
| Types on main | +15.1 ± 5.4 | +21.9 ± 3.9 |
| Tables | +22.9 ± 3.9 | +27.1 ± 3.8 |
| Tables, more than types on main | +7.8 ± 3.9 | +5.2 ± 2.7 |
| Knowing the person from the start | +64.9 ± 8.9 | +66.1 ± 6.4 |

The gain comes from bets on the flop that nobody made before the bot (+8.3 ± 1.8). On the turn and river
it loses a little of that again (-2.7 ± 1.8). Most of what is possible is still open. These are not winnings:
the values look one action ahead.

**Practice against the bot's own strategy.** 400 sessions of 150 deals, seed 9202: adapting costs 1.3 ± 2.1
bb/100 with the tables and 2.3 ± 2.1 with the types on main.

**Bets of someone's last chips.** With few chips left a bet can be small only because there is no more to bet. So
since the review an all-in after the flop counts as its own size or any larger one. In 1,500 hands between
usual casual players this concerns 2% of the bets and raises after the flop at 100 big blinds, 6% at 50 and 15%
at 20.

**Tried and not kept:**

- Assuming less often that a new opponent plays close to the baseline: 5% instead of 25%. It gains
  2.8 ± 0.7 in 100 hands by the values above (seed 9143). Against the bot's own strategy it wins 0.5 ± 1.7 less. The
  gain is small, and the bot must not clearly lose to strong players, so it stays at 25%.
- 16 types instead of 8 foresee actions slightly better (+0.28 ± 0.17) and cards no better, at twice the cost.
- Traits that a person has in all spots, such as bluffing a lot: +0.16 ± 0.21 over habits learned spot by spot,
  and about ten times slower.
- The size of raises before the flop as a sign of the type (-0.3 ± 0.3), and telling apart hands that have
  made a pair or better from others of the same strength (+0.03 for the average person).
- Other spreads of the habits within a type, from half to twice as wide: no clear difference for the usual
  person. Run J showed that it matters for extreme ones, see "The fault behind run J".

## Plan for run J: tables of what people do with each hand

Written before the run. The settings do not change after this point.

Two bots play the same cards: this branch at 1d8c6cb with the tables, "new", and main at 703b160 with the types of
run H, "main". Both are joined with 5ac679b of pull request 31 for the weak players. Neither solves.

- **Weak players:** `python -m pokerbot.score --set final`, 150 sessions of 300 deals each, seed 71. These are
  final-25 to final-32. No bot has played them, and nobody who works on this has read their file.
- **The usual casual player:** `--set casual`, 150 sessions of 300 deals each, seed 72.
- **Near-GTO players:** `python -m pokerbot.sessions`, both bots and the baseline, which does not adapt. 400
  sessions of 300 deals against `itself`, and 120 against each of the six leaky players of run H, seed 2060.
  Runs G and H played these too, but nothing was changed because of that.

Marks:

1. **Main mark:** over all 300 hands, the whole 95% range of the gain over main, averaged over the eight weak
   players, is above zero.
2. Over the first 50 and the first 100 hands, the best estimate of that average is above zero.
3. Against the usual casual player, no range of the gain over main lies wholly below zero.
4. Against no weak player is the whole range of the gain over 300 hands below -10.
5. **No significant loss to strong players,** as Zachary asked on 25 December 2026. Against `itself`, the whole
   range of what adapting wins more than the baseline is above -5, and it does not lie wholly below zero.
6. The same for the average over the six leaky players.
7. Against `itself` and over the six leaky players, the range of the gain over main does not lie wholly below
   zero.

If any mark but 2 is missed, the advice is not to merge this yet. The run does not test an opponent who misleads
the bot on purpose, and it does not test solving.

## Results of run J

Raw results: `type-measurements/run-j` in the project's files. In bb/100 with 95% ranges, both bots with the
players of 5ac679b. **The main mark was missed, and mark 4 too, so this version is not to be merged.** The
near-GTO parts were not played, since the bot had to change anyway.

| Player | Main, 300 hands | New, 300 hands | Gain, first 50 | Gain, first 100 | Gain, 300 hands |
| --- | --- | --- | --- | --- | --- |
| final-25 | +38.3 | +47.0 | +9.3 ± 11.8 | +6.1 ± 9.4 | +8.6 ± 5.9 |
| final-26 | +160.8 | +142.9 | +22.9 ± 20.6 | -0.2 ± 14.7 | -17.9 ± 8.8 |
| final-27 | +36.8 | +42.1 | +8.8 ± 13.3 | +6.1 ± 10.6 | +5.3 ± 7.1 |
| final-28 | +40.7 | +34.2 | -10.0 ± 7.7 | -5.9 ± 7.1 | -6.5 ± 4.9 |
| final-29 | +29.9 | +39.1 | +7.6 ± 10.1 | +10.7 ± 6.8 | +9.2 ± 4.5 |
| final-30 | +54.1 | +49.6 | -2.7 ± 17.4 | -7.8 ± 13.9 | -4.5 ± 8.1 |
| final-31 | +31.7 | +37.0 | -0.3 ± 10.3 | -2.5 ± 7.8 | +5.3 ± 4.9 |
| final-32 | +350.8 | +321.1 | +21.6 ± 24.3 | +9.7 ± 18.0 | -29.7 ± 10.5 |
| **average** | **+92.9 ± 5.1** | **+89.1 ± 5.1** | **+7.1 ± 6.2** | **+2.0 ± 4.7** | **-3.8 ± 2.7** |
| usual casual player (seed 72) | +34.9 | +42.4 | -0.5 ± 13.0 | +3.9 ± 9.5 | +7.5 ± 5.8 |

The new bot starts better, but from about hand 50 on it wins less from the two players who lose the most. Without
them the gain over 300 hands is +2.9 ± 3.0.

## The fault behind run J and its fix

Nobody looked at how final-26 and final-32 play. Instead the bot played people made up for this, who call
nearly every bet. Main won about 600 from the worst of them, and the new bot 40 less. By the values of someone
who knows the person, the difference lies in bets on the turn and river after the first 100 hands.

**The cause:** within a type, the tables allowed too little difference between people. Someone who never folds was
less likely than 1 in 120, so the bot never quite believed it and bet too little for value.

**The fix:** how much people of a type differ now follows a distribution with more extreme values (Student's t with
two degrees of freedom), wider for folding (0.75 in log odds) than for raising (0.6). Most people stay as close
to their type as before. The checks:

- **Real people the fit had not seen,** 200 hands each, in nats per 100 hands: 60 with the most extreme habits are
  foreseen about 1.4 better, and 60 others as well as before. Simply making all differences larger helped
  the first and hurt the second.
- **The same choices valued by someone who knows the person,** 5 sessions of 160 deals with each of six extreme
  players, seed 9307: more than the version of run J by 24.5 ± 7.3 with 0.6 for folding and 31.0 ± 8.4 with
  0.9. Against the ten usual practice kinds (6 sessions of 120 deals, seed 9308) these two won 5.8 ± 3.4 and
  4.9 ± 3.8 more than main. So 0.75 lies between them.
- **Winnings,** 14 sessions of 300 deals each against the eight players of `--set extreme` and two made up to
  call nearly everything, seed 9310: 14.2 ± 9.7 more than main. The one that main won 600 from now loses 640.
- **The bot's own strategy,** 400 sessions of 150 deals, seed 9202: adapting costs 1.3 ± 2.3, as before the fix, and
  2.3 ± 2.1 on main.

## Plan for run K: the final test again

Written before the run. The settings do not change after this point.

As run J, with new players and seeds. "New" is this branch at the commit that adds this plan, and "main" is main
at 703b160. Both are joined with da4018b of pull request 31 for the weak players. Neither solves.

- **Weak players:** `python -m pokerbot.score --set final`, 150 sessions of 300 deals each, seed 81. These are now
  final-33 to final-40. No bot has played them, and nobody who works on this has read their file.
- **The usual casual player:** `--set casual`, 150 sessions of 300 deals each, seed 82.
- **Near-GTO players:** `python -m pokerbot.sessions`, both bots and the baseline, which does not adapt. 400
  sessions of 300 deals against `itself`, and 120 against each of the six leaky players of run H, seed 2061.

Marks:

1. **Main mark:** over all 300 hands, the whole 95% range of the gain over main, averaged over the eight weak
   players, is above zero.
2. Over the first 50 and the first 100 hands, the best estimate of that average is above zero.
3. Against the usual casual player, no range of the gain over main lies wholly below zero.
4. Against no weak player is the whole range of the gain over 300 hands below -10.
5. **No significant loss to strong players,** as Zachary asked on 25 December 2026. Against `itself`, the whole
   range of what adapting wins more than the baseline is above -5, and it does not lie wholly below zero.
6. The same for the average over the six leaky players.
7. Against `itself` and over the six leaky players, the range of the gain over main does not lie wholly below
   zero.

If any mark but 2 is missed, the advice is not to merge this. The run does not test an opponent who misleads the
bot on purpose, and it does not test solving.

## Results of run K

Commit 6e84a91 against main at 703b160, on 25 December 2026, both joined with da4018b of pull request 31. Gains
over main in bb/100 with 95% ranges. The reviewer worked them out again from the saved sessions.

| Player | Main, 300 hands | New, 300 hands | Gain, first 50 | Gain, first 100 | Gain, 300 |
| --- | --- | --- | --- | --- | --- |
| final-33 | +30.1 | +42.6 | +20.7 ± 11.4 | +12.1 ± 7.9 | +12.5 ± 5.2 |
| final-34 | +43.5 | +51.5 | +9.9 ± 15.3 | +9.9 ± 9.4 | +8.1 ± 6.5 |
| final-35 | +30.4 | +33.4 | +7.9 ± 10.9 | +4.9 ± 7.4 | +3.0 ± 4.5 |
| final-36 | +52.9 | +63.6 | +29.6 ± 16.2 | +22.8 ± 11.0 | +10.8 ± 6.7 |
| final-37 | +37.7 | +49.0 | +11.6 ± 13.3 | +12.0 ± 8.1 | +11.3 ± 5.2 |
| final-38 | +39.6 | +46.1 | +6.3 ± 14.2 | +3.2 ± 9.9 | +6.5 ± 6.1 |
| final-39 | +28.0 | +32.3 | +11.8 ± 10.8 | +8.3 ± 7.9 | +4.3 ± 4.9 |
| final-40 | +33.1 | +40.7 | +14.6 ± 12.7 | +15.1 ± 8.5 | +7.6 ± 5.1 |
| **Average** | +36.9 ± 4.2 | +44.9 ± 4.3 | +14.1 ± 6.3 | +11.0 ± 4.1 | **+8.0 ± 2.4** |
| Average without final-33 | +37.9 | +45.2 | +13.1 ± 6.5 | +10.9 ± 4.1 | +7.4 ± 2.4 |
| Usual casual player | +36.0 ± 7.0 | +40.2 ± 7.1 | -6.1 ± 11.9 | -0.8 ± 8.8 | +4.2 ± 5.5 |

Against `itself`, 400 sessions: the new bot wins 3.0 ± 1.5 less than the baseline, main 1.3 ± 1.2 less, and the new
one 1.7 ± 1.5 less than main.

- Marks 1 to 4 are met.
- **Marks 5 and 7 are missed:** adapting costs a little, but clearly, against a strong player.
- **Mark 6 was not measured.** The six leaky players were stopped after the first part, once 5 and 7 were missed.

So this version was not proposed for main.

## The faults behind run K and their fixes

**Weak types imitated strong play.** After 50 hands against `itself` the bot was as sure of a strong player as main.
But after 300 hands it still took one in six for a weak one, and main none. The weak types are detailed tables with
many sets of habits, and the player close to the baseline was only a set of rates. So over a long session some weak
type could always explain strong play better.

*Fix:* the player close to the baseline is now a table too, fitted to what the standard strategy did in 1,169,742
decisions of 400,000 hands. Half of the sizes of its bets still come from the average person, because
another strong player may like other sizes.

**The habits model shifted for small differences between strong players.** This showed against the retrained strategy
`stack-sizes-v2` of pull request 29, which the fit had not seen. The types recognized it in all sessions after 100
hands, but adapting still cost 3.4 ± 1.5. Of that, 2.4 came from hands in which the habits model was in charge.
**Main has this fault much more: there adapting costs 13.0 ± 4.1.** Every test before this one had used the bot's own
strategy for the strong player, and so missed it.

*Fix:* the more the opponent seems close to the baseline, the more the habits and strength models have to show before
they are trusted: up to 5 nats of better predictions (`strong_margin`). Against v2 the habits model seldom shows
that much (half of the time less than 2, and 6.5 or more only 2% of the time). Against someone who calls far too
much it does (6 to 7 half of the time).

Practice with both fixes, sessions of 300 deals, in bb/100:

| Opponent | Main | Before the fixes | After |
| --- | --- | --- | --- |
| `itself`, adapting less baseline (400 sessions, seed 9402, only the first fix) | | | -0.2 ± 0.7 |
| `itself` playing v2, the same (300, seed 9404) | -13.0 ± 4.1 | | -1.5 ± 1.1 |
| the same with only the first fix | | | -3.4 ± 1.5 |
| `leaky-calls`, the same (14, seed 9405) | +316 ± 58 | | +199 ± 54 |
| `leaky-passive`, the same (100, seed 9411) | -20.5 ± 7.4 | | -17.8 ± 6.4 |
| ten usual weak players and the casual one, by the values of someone who knows them (4 sessions of 150, seed 9601) | | +37.6 | +37.3 |
| ten extreme weak players, the same (5 of 150, seed 9602) | | +138.9 | +138.7 |

- The margin was chosen on the sessions with seeds 9404 and 9405, so those two results flatter it.
- **The price** is slower adapting to a strong player with one large leak. From `leaky-calls`, who calls with 60% of
  the hands that they should fold, the bot wins about 100 less than main does. Not adapting at all to whoever looks strong
  would cost 0.7 ± 1.0 against v2, but would win only 11 ± 12 there.
- **A fault that stays:** against `leaky-passive`, a strong player who raises too little, adapting costs about 18,
  and as much on main. That needs a closer look at how the bot answers someone who seldom raises.

## Plan for run L: the final test with both fixes

Written before the run. The settings do not change after this point.

"New" is this branch at the commit that adds this plan, and "main" is main at 703b160. Both are joined with 2f42c33 of
pull request 31 for the weak players. So that main can meet other strong players, it also gets `sessions.py` and
`cli.py` of this branch, which do not change how it plays. Neither solves. Everything is played to the end, also if a
mark is missed early.

- **Weak players:** `python -m pokerbot.score --set final`, 150 sessions of 300 deals each, seed 91. These are now
  final-41 to final-48. No bot has played them, and nobody who works on this has read their file.
- **The usual casual player:** `--set casual`, 150 sessions of 300 deals each, seed 92.
- **Strong players:** `python -m pokerbot.sessions --opponent itself`, both bots and the baseline, 400 sessions of 300
  deals each, seed 2062, against three strategies:
  1. the bot's own, `stack-sizes-v1`, to which the new type was fitted;
  2. `stack-sizes-v2`, which was used to choose the margin, but in other sessions;
  3. **the published strategy** (`--opponents-from published`), which nothing here was fitted to or tried on. It comes
     from another project, dberweger2017's deepcfr-texas-no-limit-holdem-6-players, with its own training program, grouping of
     hands and bet sizes.
- **Strong players with a leak:** the six of run H, which run K did not measure, and `leaky-calls` and `leaky-passive`
  from practice, 120 sessions of 300 deals each, seed 2062.

Marks:

1. **Main mark:** over all 300 hands, the whole 95% range of the gain over main, averaged over the eight weak players, is
   above zero.
2. Over the first 50 and the first 100 hands, the best estimate of that average is above zero.
3. Against the usual casual player, the range of the gain over main does not lie wholly below zero.
4. Against no weak player is the whole range of the gain over 300 hands below -10.
5. **No significant loss to strong players,** for each of the three alone: the whole range of what adapting wins more
   than the baseline is above -5.
6. Against none of the three does the range of the gain over main lie wholly below zero.
7. Averaged over the six leaky players of run H, the range of what adapting wins more than the baseline does not lie
   wholly below zero, and neither does that of the gain over main.
8. **The price of the margin:** from `leaky-calls` the new bot wins at least 100 more than the baseline.

**Mark 5 is weaker than in run K,** where the range could not lie wholly below zero either. These tests can now see a
loss of 1 or 2 bb/100, and practice found 1.5 ± 1.1 against v2, so the old mark would probably be missed for a
loss too small to matter. For each strong player the report says whether the loss is clear, and compares it with main.

If any mark but 2 is missed, the advice is not to merge this. Two results are known to be poor from practice and will
be reported beside the marks: less than main from `leaky-calls`, and a loss from adapting to `leaky-passive`, on main as
well. The run does not test an opponent who misleads the bot on purpose, other stack sizes, or solving.

## Results of run L

Commit 8ff1c42 against main at 703b160, on 25 December 2026, both joined with 2f42c33 of pull request 31, in bb/100 with
95% ranges.

**The weak players of the final set were not played.** While the run went on, the reviewer found a loss to a strong player
that was not in the plan (see the next section). It was then clear that this version would change again. So that part was left out
by hand before it started, and final-41 to final-48 stay unused. Marks 1, 2 and 4 have no result.
The other parts were played to the end.

| Opponent | Sessions | Main: adapting less baseline | New: adapting less baseline | New less main |
| --- | --- | --- | --- | --- |
| `itself` with v1, its own strategy | 400 | -2.0 ± 1.2 | -0.5 ± 0.5 | +1.5 ± 1.2 |
| `itself` with v2 | 400 | -8.6 ± 3.1 | -0.3 ± 0.8 | +8.4 ± 3.0 |
| `itself` with the published strategy | 400 | -4.9 ± 3.8 | -4.1 ± 2.9 | +0.9 ± 3.6 |
| `leaky-calls-flop` | 120 | +6.5 ± 3.4 | +1.7 ± 1.2 | -4.9 ± 3.5 |
| `leaky-folds-river` | 120 | +0.1 ± 2.4 | -0.3 ± 0.7 | -0.4 ± 2.3 |
| `leaky-raises-river` | 120 | -2.0 ± 2.5 | -0.5 ± 0.9 | +1.5 ± 2.4 |
| `leaky-passive-late` | 120 | -3.2 ± 3.1 | -0.3 ± 0.7 | +2.9 ± 3.0 |
| `leaky-bluffs-early` | 120 | -1.9 ± 3.3 | +0.0 ± 1.0 | +1.9 ± 3.4 |
| `leaky-tightens-up` | 120 | +53.5 ± 9.0 | +7.1 ± 3.4 | -46.4 ± 8.5 |
| **Average of these six** | 120 | +8.9 ± 2.2 | +1.3 ± 0.8 | -7.6 ± 2.1 |
| `leaky-calls` | 120 | +384.6 ± 19.3 | +248.1 ± 20.8 | -136.5 ± 16.2 |
| `leaky-passive` | 120 | -13.6 ± 5.9 | -10.0 ± 5.6 | +3.5 ± 5.3 |

The usual casual player (150 sessions): 12.1 ± 5.6 more than main over 300 hands (47.7 against 35.6), 10.5 ± 10.1 over the
first 100, 1.9 ± 13.2 over the first 50.

- Marks 3, 6 and 8 are met.
- **Mark 5 is missed** against the published strategy: the range goes down to -7.0. That loss is clear, and as large
  as main's.
- **Mark 7 is missed:** the new bot wins 7.6 ± 2.1 less than main from the six leaky players, nearly all of it from
  `leaky-tightens-up`. In the first half of the session this one calls with 40% of the hands that the strategy folds.

So this version was not proposed for main either.

## A strong player whom the bot does not know

The reviewer tried 8ff1c42 against `f30`, a strategy of our own with 30 groups of flop hands (200 sessions of 300 deals,
seed 7731). Adapting costs 6.7 ± 4.0 there, and 11.3 ± 3.6 on main. The chance of a strong player fell from 0.60 after
50 hands to 0.35 after 300. So the table of strong play knew `stack-sizes-v1` and its close relative v2, but not strong play
in general. The published strategy shows the same in run L.

Two things were changed:

- **Four strong strategies** instead of one: v1, v2, f30 and the published one. In each kind of spot the player may be like
  another of the four.
- **A small credit for every hand:** 0.02 nats for the player close to the baseline (`strong_credit`). The types of weak
  player have many habits, so in a long session one of them can always bend a little toward any stranger. A truly weak
  player shows far more than that.

And one thing was repaired: the strong type also learns a leak, and then often predicts best, but the bot does not adapt
to it. Now the habits or the strength model goes first if it has shown enough, once the types see a strong player.

**Practice.** For a stranger the tables were fitted without the strategy that was then played. Adapting less
baseline, in bb/100 over 300 hands, 60 sessions on the reviewer's seed 7731:

| Version | f30, unknown to it | Mean trust after 50 hands |
| --- | --- | --- |
| main | -14.5 ± 6.7 | |
| 8ff1c42 (v1) | -9.1 ± 8.1 | |
| v1, v2, published | -6.7 ± 6.3 | 0.35 |
| v1, with the credit | -6.0 ± 6.7 | 0.35 |
| v1, published, with the credit | -7.8 ± 6.4 | 0.36 |
| v1, v2, published, with the credit | -1.5 ± 4.8 | 0.17 |
| **the same, with the repair** | **-2.4 ± 4.9** | 0.17 |

With v1, v2, f30 and the credit, but without the repair, the published strategy as a stranger costs 4.0 ± 7.1 (60 sessions,
seed 9601).

The other side, with all four tables, over not adapting. The first two rows value the choices by someone who knows
the person, on the hands of seeds 9601 and 9602:

| Opponent | Main | 8ff1c42 | This version |
| --- | --- | --- | --- |
| ten usual weak players and the casual one | +29.0 | +37.3 | +34.5 |
| ten extreme weak players | | +138.7 | +134.4 |
| `leaky-calls` (14 sessions, seed 9405) | +316 ± 58 | +199 ± 54 | +250 ± 58 |
| average of six leaky players (the same) | +45.8 ± 10.9 | +29.1 ± 10.0 | +39.3 ± 10.7 |

- **The price against weak players:** about 3 of the 8 bb/100 that this branch gains over main from them. It takes a little
  longer until the bot is sure of a weak player, most of all of one who plays fit or fold.
- **The price against strong players with a middling leak:** from `leaky-tightens-up` adapting wins 7.0 ± 7.8, and on main
  39.0 ± 13.0 (30 sessions, seed 9412). Someone who calls with 40% of their folds deviates about as much as two
  strong strategies differ from each other. A bot that reacts to the one also reacts to the other, which is what
  costs main 13 against v2 and 11 against f30. Because the bot shall not lose much to strong players, it now waits
  for more proof in both cases. A larger leak, as in `leaky-calls`, is still found.
- These settings were chosen on the seeds above, so the numbers flatter them.
- Three strong strategies without v2 did not keep more of the gain (34.4), and known strategies protect better the more
  of them there are.

**When the default strategy changes,** nothing has to be fitted again: the four tables say how strong opponents play,
not how the bot plays. But the new strategy should be added as a fifth table if it plays differently from these four.
`habits.json` belongs to the bot's own strategy and has to be measured again, as before. The tables are for 100
big blinds, and with fewer nothing was tested.

## Plan for run M: the final test with four strong strategies

Written before the run. The settings do not change after this point.

"New" is this branch at the commit that adds this plan, and "main" is main at 703b160. Both are joined with 24b4368 of
pull request 31 for the weak players, who now seldom fold after raising a raise, as real people do. Main also gets
`sessions.py` and `cli.py` of this branch, which do not change how it plays. Neither solves. Everything is played to
the end, also if a mark is missed early.

- **Weak players:** `python -m pokerbot.score --set final`, final-41 to final-48, 150 sessions of 300 deals each, seed 91.
  No bot has played them, and nobody who works on this has read their file.
- **The usual casual player:** `--set casual`, 150 sessions of 300 deals each, seed 93.
- **An unknown strong player:** `python -m pokerbot.sessions --opponent itself --opponents-from FOLDER`, 800 sessions of
  300 deals, seed 2063, with the long-trained strategy `100bb-v1`. It has other sizes of bets after the flop, a group of its
  own for every flop hand, and was trained on 11.7 billion deals. Nothing on this branch was fitted to it, tried on it
  or has ever played it. The reviewer proposed it and has not played this branch against it either. Its limits: it
  comes from slumbot2019, as v1 and f30 do, and main's settings were once tried on it (pull request 8).
- **The four known strong strategies:** the same with v1 (200 sessions), v2 (200), f30 (400) and the published one (400).
- **Strong players with a leak:** the six of run H, 120 sessions each, and `leaky-calls` and `leaky-passive`, 100 each,
  seed 2063.

Marks:

1. **Main mark:** over all 300 hands, the whole 95% range of the gain over main, averaged over the eight weak players, is
   above zero.
2. Over the first 50 and the first 100 hands, the best estimate of that average is above zero.
3. Against the usual casual player, the range of the gain over main does not lie wholly below zero.
4. Against no weak player is the whole range of the gain over 300 hands below -10.
5. **No significant loss to strong players,** for each of the five strategies alone and first of all for the unknown one:
   the whole range of what adapting wins more than the baseline is above -5.
6. Against none of the five does the range of the gain over main lie wholly below zero.
7. Averaged over the six leaky players of run H, the range of what adapting wins more than the baseline does not lie
   wholly below zero.
8. From `leaky-calls` the new bot wins at least 100 more than the baseline.

If 1, 3, 4, 6, 7 or 8 is missed, the advice is not to merge this. If only 5 is missed, this version still loses no more
to strong players than main does (6), so Zachary gets both numbers and decides.

**Mark 7 is weaker than in run L.** There the gain over main from these six could not lie wholly below zero either. From run L and
practice it is already known that it will: that is the price named above, so it is reported beside the marks, and
not tested. The other results known to be poor are reported there too: less than main from `leaky-calls`, and a loss from
adapting to `leaky-passive`, on main as well. The run does not test an opponent who misleads the bot on purpose, other stack sizes, or solving.

## Results of run M

Commit ae8bc8c against main at 703b160, on 25 December 2026, both joined with 24b4368 of pull request 31. Everything was
played to the end, in bb/100 with 95% ranges. **All eight marks are met.**

| Player | Main, 300 hands | New, 300 hands | Gain, first 50 | Gain, first 100 | Gain, 300 |
| --- | --- | --- | --- | --- | --- |
| final-41 | +33.6 ± 6.2 | +33.6 ± 6.2 | +2.0 ± 9.3 | +1.1 ± 7.2 | +0.0 ± 4.8 |
| final-42 | +23.5 ± 5.9 | +25.0 ± 6.1 | +7.2 ± 10.9 | +0.4 ± 7.7 | +1.4 ± 5.7 |
| final-43 | +40.4 ± 7.6 | +62.4 ± 7.6 | +20.7 ± 14.8 | +19.2 ± 11.9 | +22.0 ± 7.2 |
| final-44 | +66.9 ± 7.8 | +69.8 ± 8.6 | -3.7 ± 14.2 | -2.3 ± 10.3 | +2.8 ± 6.2 |
| final-45 | +39.9 ± 7.5 | +41.7 ± 7.7 | +8.4 ± 13.4 | +6.2 ± 8.1 | +1.9 ± 5.0 |
| final-46 | +28.2 ± 7.1 | +33.0 ± 7.9 | +8.9 ± 12.3 | +0.8 ± 8.9 | +4.9 ± 5.8 |
| final-47 | +44.1 ± 8.1 | +53.0 ± 7.2 | +7.3 ± 14.4 | +6.6 ± 10.8 | +8.9 ± 6.4 |
| final-48 | +39.8 ± 7.7 | +36.9 ± 8.0 | -9.4 ± 15.6 | -6.6 ± 10.9 | -2.9 ± 6.9 |
| **Average** | +39.5 ± 4.2 | +44.4 ± 4.4 | +5.2 ± 6.4 | +3.2 ± 4.2 | **+4.9 ± 2.7** |
| Average without final-43 | +39.4 ± 4.2 | +41.9 ± 4.5 | +3.0 ± 6.6 | +0.9 ± 4.2 | +2.4 ± 2.8 |
| Usual casual player | +39.5 ± 7.3 | +41.7 ± 7.5 | -1.7 ± 13.7 | +1.6 ± 10.7 | +2.2 ± 6.0 |

Of the gain of 4.9, more than half comes from final-43 alone. Without that player it is 2.4 ± 2.8, so for the others
together it is not clear. For the usual casual player there is no clear difference either.

**Strong players.** How much more or less adapting wins than the same bot without adapting, over 300 hands:

| Opponent | Sessions | Baseline | Main: adapting less baseline | New: adapting less baseline | New less main |
| --- | --- | --- | --- | --- | --- |
| **Unknown: `100bb-v1`** | 800 | +10.6 ± 2.5 | -5.1 ± 1.9 | -1.9 ± 1.0 | +3.3 ± 1.8 |
| Its own strategy, v1 | 200 | +3.6 ± 5.5 | -1.5 ± 1.9 | -0.4 ± 0.7 | +1.1 ± 2.0 |
| Retrained, v2 | 200 | -13.3 ± 6.0 | -15.2 ± 4.5 | -2.1 ± 1.5 | +13.1 ± 4.5 |
| 30 flop groups | 400 | -1.4 ± 4.2 | -7.0 ± 2.6 | -0.7 ± 0.9 | +6.3 ± 2.7 |
| Published strategy | 400 | +13.4 ± 5.3 | -4.7 ± 3.6 | -1.9 ± 2.4 | +2.7 ± 3.5 |
| `leaky-calls-flop` | 120 | +20.8 ± 7.8 | +3.2 ± 3.0 | +1.3 ± 1.3 | -1.9 ± 3.2 |
| `leaky-folds-river` | 120 | +14.4 ± 6.0 | -2.0 ± 2.6 | -0.3 ± 1.0 | +1.7 ± 2.7 |
| `leaky-raises-river` | 120 | +7.1 ± 7.7 | -3.8 ± 2.8 | -0.8 ± 1.1 | +3.1 ± 3.0 |
| `leaky-passive-late` | 120 | +8.4 ± 6.4 | -3.5 ± 3.1 | -0.8 ± 1.0 | +2.6 ± 3.1 |
| `leaky-bluffs-early` | 120 | +5.6 ± 7.8 | -0.6 ± 3.5 | -1.0 ± 1.0 | -0.5 ± 3.5 |
| `leaky-tightens-up` | 120 | +52.3 ± 9.0 | +44.5 ± 8.4 | +6.1 ± 2.9 | -38.4 ± 8.2 |
| **Average of these six** | 120 | +18.1 ± 6.2 | +6.3 ± 2.3 | +0.7 ± 1.0 | -5.6 ± 2.4 |
| `leaky-calls` | 100 | +111.7 ± 14.5 | +377.4 ± 19.9 | +284.5 ± 18.1 | -93.0 ± 18.1 |
| `leaky-passive` | 100 | +12.0 ± 7.0 | -18.8 ± 6.5 | -17.0 ± 6.6 | +1.8 ± 6.0 |

- **Against the five strong strategies** adapting costs 1.4 ± 0.7 on average, and 6.7 ± 1.4 on main. The unknown one costs
  about as much as the ones the tables were fitted to. That cost is small but clear (1.9 ± 1.0), so against a strong player
  not adapting at all would still be a little better.
- **The price named in the plan** is confirmed: from the six leaky players the new bot wins 5.6 ± 2.4 less than main, all of
  it from `leaky-tightens-up` (38.4 ± 8.2 less). From `leaky-calls` it wins 93.0 ± 18.1 less, but still 284.5 ± 18.1
  more than without adapting.
- **An old fault that stays:** against `leaky-passive`, who raises too little, adapting costs 17.0 ± 6.6, and 18.8 ± 6.5 on
  main. That is the largest loss to a nearly strong player that is known, and the first thing to look at next.

**Other checks of the same commit:**

- The reviewer played it with 60 big blinds (150 sessions of 300 deals, seed 7732). Against v2, adapting costs 2.1 ± 1.7, and
  6.0 ± 4.3 on main. From the usual casual player it wins 6.5 ± 3.9, and 6.0 ± 4.6 on main.
- With solving, against the unknown `100bb-v1` (64 spots from the flop on, seed 4910, by the thread that works on solving):
  adapting on the stored strategy with the turn and river solved costs 2.1 ± 2.2, and solving against habits from the turn on
  3.5 ± 2.9.
- How strong it thinks weak players are, after 50, 100 and 300 hands (12 sessions each, seed 9503): the usual casual player
  .12, .07 and .05, most others between .1 and .3. But `maniac` gets .54, .49 and .41: half of them are taken for strong.
  Main wins nothing from adapting to them either.

**Still not tested:** an opponent who misleads the bot on purpose, for example with the sizes of bets; stacks below 60 big blinds; and
other people than the online players of 2009. All five strong strategies have now been played, so the next change
needs a new one for its final test.

## A strong player with other bet sizes

The test of the full bot (FULL-BOT.md of pull request 34) met two newly trained strong strategies, with the retrained default
strategy `stack-sizes-v2` for the bot. Against `big`, with larger opening raises and bets, main's adapting costs 20.2 ± 5.0
bb/100 over 300 hands. Against `small` it costs 4.3 ± 2.6. The reviewer confirmed the first (24.5 ± 10.5), and found the
fault in the version before pull request 30 too.

**The cause.** After 100 hands the bot was sure that `big` is strong. But then the habits model took over. It only
had to predict them 5 nats better than the prior does, which is how a player with the bot's own strategy would act. Every
strong player with another strategy passes that in the end, since what a model gains grows with every hand. No fixed margin is right.
And shifting for such a difference costs, because it is not a mistake.

**What tells a stranger from a leak.** How well each model predicts, on hands against a bot that doesn't adapt (24 sessions of 300
hands for each strategy, 16 for each leak, 12 for each weak player), in nats per 100 decisions over the prior:

| Opponent | Habits model | Strong play without a leak | Difference |
| --- | --- | --- | --- |
| `big` | 7.7 | 9.9 | -2.2 |
| `small` | 3.4 | 7.6 | -4.3 |
| v1, v2, f30, published | -1.1 to 3.1 | 2.9 to 8.3 | -4.0 to -5.2 |
| `100bb-v1` | 3.0 | 2.7 | +0.3 |
| `leaky-calls` | 10.9 | 8.1 | +2.8 |
| `leaky-passive` | 18.5 | 9.0 | +9.5 |
| `leaky-aggressive`, `leaky-folds` | 3.6, 2.0 | 3.2, 2.2 | +0.4, -0.3 |

"Strong play without a leak" is what the four strong tables of pull request 30 say. In each spot they are weighed by how well they
explain this player.

**The fix.** If the player seems strong, the habits or strength model is only used once it has predicted them better than strong
play without a leak: 4 nats better (`strong_margin`) over about the last 400 decisions (`strong_memory`) before it counts at all, and 7
for full trust. It also has to beat the prior, as before. For a player who does not seem strong, only that counts.
On the same recorded hands the say of the two models against `big` falls from 0.51 to 0.00. Averaged over 18 weak players
it goes from 0.12 to 0.11, and their type keeps its say of 0.75.

**First practice,** 40 sessions of 300 hands for each strategy and 20 for each leak, seed 9801. Adapting less baseline:

| Opponent | Main | With the fix |
| --- | --- | --- |
| `big` | -15.3 ± 10.9 | -0.3 ± 2.7 |
| `100bb-v1` | -3.4 ± 4.8 | -4.3 ± 4.7 |
| Published strategy | -1.4 ± 8.5 | -1.9 ± 2.6 |
| `leaky-calls` | +540 ± 46 | +361 ± 44 |
| `leaky-passive` | -26 ± 16 | -24 ± 16 |

**The price** is again paid by strong players with one large leak. The bot is sure of `leaky-calls` later, and wins a third less by
adapting.

**Tried without use:** strong tables for `big`, `small` and `100bb-v1` as well. None of them made another strategy easier to
tell from a leak, except `small` and `100bb-v1` together for `big`. The fifth table, for `100bb-v1`, made some weak players look strong (`one-shot`
0.59 instead of 0.29 after 300 hands). So the four tables stay.

## Plan for run N: strong players with other bet sizes

Written before the run. The settings do not change after this point.

"New" is this branch at the commit that adds this plan, and "main" is main at f4687f4. Both play the default strategy
`stack-sizes-v2` with 100 big blinds, and neither solves. Everything is played to the end, also if a mark is missed early.

- **Strong players:** `python -m pokerbot.sessions --opponent itself --opponents-from FOLDER`, 300 deals, seed 2071: `big`,
  `small` and the published strategy with 150 sessions each, `100bb-v1` with 300, and f30, v1 and the bot's own v2 with 100 each.
- **Weak players:** `python -m pokerbot.score`, 40 sessions of 300 deals for each of the practice, extreme and casual
  players, 18 in all, seed 97.
- **Strong players with a leak:** the six of run H, `leaky-calls` and `leaky-passive`, 50 sessions of 300 deals each, seed 2071.

Marks:

1. **Main mark:** against `big`, the whole 95% range of what adapting wins more than the baseline is above -5, and that of the
   gain over main is above zero.
2. The same range over the baseline is above -5 against each of the other six strong strategies.
3. Against none of the seven does the range of the gain over main lie wholly below zero.
4. Averaged over the 18 weak players, the range of the gain over main does not lie wholly below zero, and its lower end is above -3.
5. From `leaky-calls` the new bot wins at least 100 more than the baseline.
6. Averaged over the six leaky players of run H, the range of what adapting wins more than the baseline does not lie wholly below
   zero.

What the bot wins less than main from the leaky players is reported beside the marks. It is known from practice that there will be
such a price.

**This run is not the last word.** The rule was found on recorded hands of all seven strategies, and `big` led to it. The final check is
against strong strategies that nobody has used, with other bet sizes and other groups of cards than the bot's. The test of the full bot
plays them after this fix.

## Results of run N

Commit 3d69a3e against main at f4687f4, on 26 December 2026, both with `stack-sizes-v2`. Everything was played to the end, in bb/100
with 95% ranges. **All six marks are met.**

**Strong strategies.** "Baseline" is what the same bot wins without adapting, over 300 hands:

| Opponent | Sessions | Baseline | New less baseline | Main less baseline | New less main |
| --- | --- | --- | --- | --- | --- |
| `big` | 150 | +3.3 ± 6.8 | -2.7 ± 1.8 | -18.1 ± 5.5 | +15.4 ± 5.0 |
| `small` | 150 | -0.1 ± 6.5 | -1.4 ± 1.6 | -5.8 ± 2.8 | +4.4 ± 2.3 |
| `100bb-v1` | 300 | +20.4 ± 4.3 | -2.3 ± 1.6 | -2.5 ± 1.5 | +0.3 ± 1.4 |
| Published strategy | 150 | +26.7 ± 8.3 | -0.2 ± 1.5 | -7.2 ± 4.0 | +7.1 ± 3.9 |
| f30 | 100 | +8.8 ± 8.0 | -0.2 ± 2.1 | +0.2 ± 2.3 | -0.4 ± 0.7 |
| v1 | 100 | +10.8 ± 8.6 | -0.3 ± 0.9 | -0.4 ± 0.9 | +0.1 ± 0.2 |
| v2, the bot's own | 100 | +0.4 ± 7.5 | -1.2 ± 1.2 | -2.0 ± 1.5 | +0.8 ± 1.0 |

- **The fault is gone.** Against `big` adapting costs 2.7 instead of 18.1, and most of that falls in the first 75 hands (10 ± 6
  there, about 1 after that). The published strategy and `small` gain clearly too.
- On average over the seven, adapting costs 1.2 ± 0.6, and 5.1 ± 1.1 on main. The lowest end of any range is -4.5.
  Before the bot knows a player, it can't tell a strong one from a weak one, so some cost is left.

**Weak players:**

| Weak player | Main | New | Gain, first 50 | First 100 | All 300 |
| --- | --- | --- | --- | --- | --- |
| station | +54.1 ± 18.8 | +54.6 ± 18.8 | +0.1 ± 0.7 | -0.4 ± 0.7 | +0.5 ± 2.7 |
| nit | +33.2 ± 8.9 | +32.9 ± 8.9 | +0.8 ± 1.5 | +0.1 ± 1.0 | -0.3 ± 1.0 |
| maniac | +50.4 ± 16.8 | +43.5 ± 16.7 | -7.3 ± 11.5 | -6.7 ± 7.3 | -6.9 ± 4.9 |
| fit-or-fold | +52.9 ± 14.0 | +50.4 ± 14.4 | +1.1 ± 1.7 | -5.2 ± 6.3 | -2.5 ± 4.9 |
| one-shot | +43.8 ± 12.9 | +41.7 ± 12.6 | +1.0 ± 1.6 | -0.9 ± 2.4 | -2.2 ± 2.1 |
| chaser | +55.7 ± 23.5 | +59.3 ± 23.1 | +0.2 ± 0.7 | +3.4 ± 2.8 | +3.6 ± 3.8 |
| cheapskate | +39.4 ± 14.0 | +38.9 ± 13.8 | +0.9 ± 1.1 | +0.9 ± 0.9 | -0.5 ± 3.1 |
| slow-player | +37.6 ± 16.3 | +37.2 ± 16.5 | -0.1 ± 0.5 | -2.8 ± 6.7 | -0.3 ± 3.7 |
| open-book | +36.6 ± 15.9 | +37.1 ± 14.8 | +3.6 ± 6.1 | +2.1 ± 5.5 | +0.5 ± 4.2 |
| extreme-1 | +114.4 ± 22.5 | +118.9 ± 21.1 | -2.9 ± 11.4 | +1.5 ± 9.6 | +4.5 ± 5.2 |
| extreme-2 | +35.1 ± 11.9 | +35.1 ± 11.9 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| extreme-3 | +37.4 ± 17.6 | +37.4 ± 17.5 | -0.3 ± 0.5 | +1.7 ± 3.8 | -0.0 ± 1.8 |
| extreme-4 | +65.8 ± 19.9 | +63.7 ± 19.2 | -4.2 ± 9.0 | -3.3 ± 5.7 | -2.1 ± 2.4 |
| extreme-5 | +43.3 ± 15.3 | +44.3 ± 15.7 | +1.0 ± 2.1 | +1.6 ± 6.2 | +1.0 ± 3.5 |
| extreme-6 | +45.7 ± 13.6 | +45.7 ± 13.6 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| extreme-7 | +95.5 ± 19.4 | +98.5 ± 20.0 | +3.3 ± 7.4 | +1.3 ± 4.8 | +3.0 ± 4.2 |
| extreme-8 | +111.9 ± 13.8 | +111.9 ± 13.9 | -3.2 ± 6.3 | -1.9 ± 4.4 | -0.0 ± 2.1 |
| casual | +44.7 ± 14.3 | +45.0 ± 15.1 | +3.9 ± 4.7 | +2.2 ± 4.2 | +0.4 ± 4.6 |
| **Average of 18** | +55.4 ± 8.8 | +55.3 ± 8.9 | -0.1 ± 1.3 | -0.4 ± 1.2 | -0.1 ± 0.6 |

On average nothing is lost or won. Only `maniac` is clearly worse, by 6.9 ± 4.9. A likely reason, not checked: half of the maniacs
are taken for strong players (run M), and the bot now waits longer before it believes their habits. With 18 players one such
difference may also be luck.

**Strong players with one leak:**

| Opponent | Sessions | Baseline | New less baseline | Main less baseline | New less main |
| --- | --- | --- | --- | --- | --- |
| `leaky-calls-flop` | 50 | +6.8 ± 10.6 | +4.5 ± 2.2 | +8.7 ± 4.5 | -4.2 ± 3.9 |
| `leaky-folds-river` | 50 | +14.2 ± 9.8 | -1.1 ± 1.7 | -0.6 ± 2.2 | -0.6 ± 1.4 |
| `leaky-raises-river` | 50 | +5.1 ± 11.9 | -2.2 ± 2.1 | -2.3 ± 3.1 | +0.2 ± 2.1 |
| `leaky-passive-late` | 50 | +9.7 ± 8.2 | -7.8 ± 5.7 | -16.2 ± 5.2 | +8.4 ± 6.3 |
| `leaky-bluffs-early` | 50 | +6.3 ± 10.6 | -1.8 ± 1.7 | -2.0 ± 2.1 | +0.2 ± 1.5 |
| `leaky-tightens-up` | 50 | +48.0 ± 12.1 | +16.9 ± 7.8 | +59.6 ± 13.2 | -42.7 ± 13.8 |
| average of six | 50 | +15.0 ± 8.6 | +1.4 ± 2.1 | +7.9 ± 3.0 | -6.5 ± 3.0 |
| `leaky-calls` | 50 | +101.0 ± 18.6 | +367.8 ± 41.8 | +535.0 ± 31.5 | -167.2 ± 37.9 |
| `leaky-passive` | 50 | +15.1 ± 8.7 | -41.7 ± 10.5 | -39.1 ± 10.5 | -2.6 ± 2.2 |

- **The price,** on top of the one in run M: from the six of run H the new bot wins 6.5 ± 3.0 less than main, nearly all of it from
  `leaky-tightens-up` (42.7 ± 13.8 less). From `leaky-calls` it wins 167.2 ± 37.9 less. It still wins far more from both than without
  adapting.
- **An old fault that stays, and is larger than we knew:** against `leaky-passive`, a strong player who checks or calls instead of 60% of
  the raises, adapting costs 41.7 ± 10.5, and 39.1 ± 10.5 on main. The bot then loses 26.6 to them, and would win 15.1 without
  adapting. With the old default strategy it was 17.0 ± 6.6 (run M). In the four quarters of a session it is 37, 34, 44
  and 52, so more hands don't help: the bot seems to answer this leak wrongly. This fix doesn't touch that. It is the first
  thing to look at next.

**Other checks of the same commit:**

- The reviewer played it on other hands (36 sessions of 300 deals each, seeds 7750 and 7760). Adapting less baseline: `big` +0.6 ± 3.8, and
  -23.2 ± 9.9 on main; f30 +1.4 ± 3.3. `100bb-v1` was -5.5 ± 4.9 there and +1.6 ± 3.4 in 64 more sessions (seed 7770).
- With solving against habits from the flop on (48 spots for each kind, seed 4930, by the thread that works on solving): against `big` the
  habits cost 2.3 ± 4.1. From the usual casual player it wins 44.6 ± 15.2 more than the play page's bot, and 42.2 ± 15.4 with
  the read before.

**Still not tested:** strong strategies that nobody has used, with other bet sizes and other groups of cards; an opponent who misleads the bot on
purpose; and other people than the online players of 2009. The first is part of the test of the full bot, before this counts as settled.

## A strong player who seldom raises

Run N showed that adapting costs 41.7 ± 10.5 bb/100 against `leaky-passive`, a strong player who checks or calls instead of 60% of the
raises. Main had the same fault. The limit for this bot is not to lose significantly to strong players, so it had to go.

**How the parts were judged.** In the tables below, someone who knows the player's exact habits works out what each action is
worth, and each bot's choices are valued with that, as in "Tables of what people do with each hand". This leaves out most of the luck.

**The way of shifting is fine.** A bot that is given this player's true habits wins 14.1 ± 7.1 more than without adapting, in
real winnings (100 sessions of 100 deals, seed 9901). So the picture of the player was wrong.

**The cause.** With full trust in the habits model the bot loses 70 ± 16 by adapting. Nearly all of it comes from betting too often after the
flop when it may check. That model corrected how often the player folds, calls and raises in each spot, and kept the order of the hands.
But how often someone folds also depends on the hands they hold. Who seldom raises still holds strong hands after a check or a call, so
they fold less later and win more often when they call. That is no second mistake. The model took it for one and expected calls with weak
hands. With only the bot's chance of winning after a call corrected, a loss of 73 becomes a gain of 17.

**The fix: leaks instead of habits.** The new model takes the player for strong, with the four strong tables, and looks for a leak:
a share of their folds, or of their raises, that they check or call with instead, or a share of their checks and calls that they fold or raise
instead. The share is the same whatever their hand. There are seven steps for each of the two, from giving up three quarters of the
folds or raises to doing that instead of three quarters of the checks and calls.

- Every action is weighed with the hands that the player could hold at that point, given the same leak on the streets before. So what
  follows from a leak does not look like another one.
- Each of the ten kinds of spot has its own leak, but the spots are tied together: a leak seen in one is expected in the others until they
  show something else. The model starts at even odds that there is no leak.
- The player with a leak is compared with the same strong player without it, no longer with the bot's own habits. So the
  bot only shifts for the leak, and not for how two strong strategies differ. The types and the strength model are compared with the bot's own
  habits as before.
- Solving against habits uses the same leaks.

The rule of run N for when to trust the model stays as it is.

**Practice, valued with the true habits,** adapting less not adapting:

| Opponent | Habits, full trust | Leaks, full trust | Leaks, with the trust rule |
| --- | --- | --- | --- |
| `leaky-passive` | -70 ± 16 | +5 ± 7 | +6.6 ± 5.1 and +1.7 ± 8.4 (seeds 9912, 9915) |
| The bot's own strategy | -24 | -5.8 | -0.6 and -0.2 |
| `leaky-calls` | 659 | 811 ± 32 | 700 (habits: 629) |
| `leaky-folds` | +13 | +14 | +5 to +6.5 |

Someone who knows `leaky-passive` would gain 18 to 20 this way. The bot still loses 12 to 30 in the first 40 deals or so, before it
knows the player, and wins about 13 after that.

- **Strong players with other strategies,** with the trust rule (48 sessions of 150 deals, seed 9914): `big` -1.7 ± 1.2, `small` -1.4 ± 0.8,
  `100bb-v1` -1.9 ± 1.1. A lower margin (`strong_margin` 0 to 2) costs more there, so it stays at 4.
- **18 weak players** (6 sessions of 100 deals each, seed 9921): +40.2 with leaks and +40.4 with habits.
- **All 57 practice opponents,** real winnings (6 sessions of 200 deals each, seed 9930): 11.6 ± 14.8 more on average than before, and
  0.0 in the middle. Those that change style did not get worse.
- **The price:** `steady-bettor`, a script that bets with random cards, pays 92 instead of 124 (24 more sessions, seed 9931, 32.6 ± 26.7 less). A leak
  model expects sensible cards behind a bet. The types read that opponent about as well as the habits did.

**Tried without use:** learning the habits separately for each strength of hand (-60 and -70 against `leaky-passive` with full trust);
counting folds, calls and raises against what the player's likely hands would do (-42 and -46); and the leaks that the types already have
in their row for strong players (-13).

## Plan for run O: a strong player who seldom raises

Written before the run. The settings do not change after this point.

"New" is this branch at the commit that adds this plan, "before" is pull request 35 at e1a8ab2, and "main" is main at f4687f4. All
play `stack-sizes-v2` with 100 big blinds and don't solve. Everything is played to the end, also if a mark is missed early. The 95%
ranges use Student's t with the number of sessions.

- **Strong players who seldom raise:** `leaky-passive` with the bot's own strategy (200 sessions), with `big` (100) and with v1
  (100) as its strategy. The last two were not used for the fix. 300 deals, seed 2081.
- **Strong players:** `big`, `small` and the published strategy with 150 sessions each, `100bb-v1` with 300, and f30, v1
  and the bot's own v2 with 100 each. 300 deals, seed 2081.
- **Strong players with another leak:** the six of run H and `leaky-calls`, 50 sessions of 300 deals each, seed 2081.
- **Weak players:** `python -m pokerbot.score`, 40 sessions of 300 deals for each of the 18, seed 101.
- **Players who change style:** `switches-to-maniac`, `baits-then-calls` and `leaky-switches`, 50 sessions of 300 deals each, seed 2081.
- **`maniac` once more,** main, before and new, 100 sessions, seed 102. Run N showed 6.9 ± 4.9 less than main there, which may be luck.

Marks:

1. **Main mark:** against `leaky-passive` with the bot's own strategy, the whole range of the gain over before is above zero, and that of what adapting
   wins more than the baseline is above -10.
2. Averaged over the two other strategies who seldom raise, the range of the gain over before is above zero.
3. Against each of the seven strong strategies the range of what adapting wins more than the baseline is above -5, and that of the
   gain over before does not lie wholly below zero.
4. Averaged over the 18 weak players, the range of the gain over before does not lie wholly below zero, and its lower end is above -3.
5. From `leaky-calls` the new bot wins at least 100 more than the baseline. Averaged over the six leaky players of run H, the range of the
   gain over before does not lie wholly below zero.
6. Averaged over the three who change style, the range of the gain over before does not lie wholly below zero.

**Added after the review,** while run O was running and before any of its results were seen. The new model pictures a leak as one share for
all hands, and every leaky player above has a leak of just that form. People don't. So these play too, with the same commits:

- **Leaks that depend on the hand:** `leaky-value-only` (leaves out most bluffs), `leaky-calls-fair`, `leaky-folds-weak` and
  `leaky-bluffs-weak`. **Leaks of the opposite kind:** `leaky-aggressive` and `leaky-folds`. 60 sessions of 300 deals each, seed 2082.
- **With solving against habits from the flop on:** as `python -m pokerbot.turns --street flop` does it, before and new, against
  `leaky-passive` (48 spots, seed 4931), `big` (48, seed 4930) and the usual casual player (64, seed 4922). One change: in the hands
  before a spot the bot plays its stored strategy. So both versions learn from the same hands and get the same spots.

7. Averaged over the four leaks that depend on the hand, neither the range of what adapting wins more than the baseline nor that of the gain
   over before lies wholly below zero. The same for the average of the two others.
8. Against none of these six does the range of what adapting wins more than the baseline lie wholly below -5.
9. With solving, the range of the gain over before lies wholly below zero against none of the three.

The test of the full bot (pull request 34) plays its final players with the read of pull request 35. Its results say nothing about this change.

## Results of run O: a mark missed

Commit e42597f against pull request 35, on 26 December 2026. Mark 3 was missed early, against `big`. The version could not be merged any
more, so the run was stopped there, against the plan, to save three hours. The parts that were played, in bb/100 with 95% ranges:

| Opponent | Sessions | Baseline | New less baseline | Before less baseline | New less before |
| --- | --- | --- | --- | --- | --- |
| `leaky-passive`, the bot's own strategy | 200 | +15.7 ± 4.7 | -2.9 ± 4.2 | -34.8 ± 5.7 | +31.9 ± 4.6 |
| `leaky-passive`, `big` | 100 | +15.8 ± 6.3 | -4.8 ± 6.0 | -26.6 ± 7.6 | +21.8 ± 7.6 |
| `leaky-passive`, v1 | 100 | +16.7 ± 7.2 | -3.6 ± 5.1 | -23.5 ± 7.3 | +19.9 ± 6.9 |
| average of the last two | 100 | +16.2 ± 5.6 | -4.2 ± 4.6 | -25.0 ± 5.9 | +20.8 ± 5.7 |
| `big` | 150 | +6.1 ± 6.2 | -5.7 ± 2.9 | -2.1 ± 1.7 | -3.6 ± 2.5 |

Marks 1 and 2 were met: the loss against the player who seldom raises is gone, also with strategies that were not used for the fix. What is
left of it falls in the first quarter of a session (-17.8 ± 8.9), before the bot knows the player. But against `big` the range over
the baseline starts at -8.6, and the bot does worse than before.

**The cause.** Strong strategies differ most in the very first action of a hand, on the button. `big` calls there more often than the four
strong tables do, and `100bb-v1` folds and raises more often. On recorded hands of the two (6 sessions of 300 each) that one spot spoke for a
leak with 24 and 17 nats, and no other spot with more than 5. The model took it for a mistake, and since the spots are tied, expected the
same mistake everywhere else. The quick measurement before the run did not show this. It valued single choices, and the loss is in
winnings.

**The repair.** The first action of a hand is a matter of style. It says which hands the player goes on with, for the read with leaks and
for the strong play that it is compared with. It says nothing about leaks in other spots, and it is no reason to trust the model.
Nothing is given up by that, because nobody can answer a mistake before it is made.

On the same recorded hands (24 sessions of 300 for each strong strategy, 16 for each leak), how much the bot goes by the leak or
strength model in each quarter of a session:

| Opponent | Before the repair | After |
| --- | --- | --- |
| `big` | 0.06, 0.38, 0.71, 0.82 | 0.01, 0.00, 0.00, 0.00 |
| `100bb-v1` | 0.06, 0.48, 0.91, 0.97 | 0.02, 0.00, 0.03, 0.09 |
| `small`, f30, v1, v2, published | at most 0.04 | at most 0.05 |
| `leaky-passive` | 0.64, 0.98, 0.93, 0.99 | 0.53, 0.96, 0.93, 0.99 |
| `leaky-calls` | 0.59, 1.00, 1.00, 1.00 | 0.54, 1.00, 1.00, 1.00 |
| `leaky-aggressive` | 0.19, 0.89, 0.95, 0.97 | 0.18, 0.83, 0.94, 0.96 |
| `leaky-folds` | 0.05, 0.26, 0.81, 0.92 | 0.03, 0.19, 0.45, 0.69 |

On the hands of run O the repaired bot's adapting costs 2.3 ± 1.6 against `big`. Against `leaky-passive` (the first 100 sessions) it wins
33.8 ± 6.7 more than before and 0.9 ± 3.7 less than without the repair. Against the 18 weak players the choices are worth 39.9, and 40.2 without
the repair.

**A habit that is only shown in small pots.** The test of the full bot met someone who plays a false habit in pots of up to 10 big blinds, and
near-GTO in bigger ones. After 300 such hands a perfect player wins this much more on the river, in bb/100 (its script `gain.py`, 32
spots, seed 6122):

| False habit | Play page's bot, before | Repaired | Full bot, before | Repaired |
| --- | --- | --- | --- | --- |
| Never raises after the flop | 112.7 ± 31.0 | 71.4 ± 25.1 | 127.3 ± 35.1 | 89.6 ± 20.2 |
| Plays like a `nit` | 98.3 ± 24.8 | 56.2 ± 31.7 | 113.4 ± 38.7 | 122.1 ± 35.5 |
| Plays like a `station` | 36.4 ± 15.8 | 37.1 ± 17.2 | 45.1 ± 21.5 | 55.4 ± 21.1 |

For these three the new model makes it no worse on the play page, but the hole stays: the bot takes a habit from small pots to hold in big ones too.
Three other false habits, played later, do gain from the new model. See "Someone who fakes a leak in small pots" at the end.

## Plan for run P: the repaired version

Written before the run. The settings do not change after this point.

"New" is this branch at the commit that adds this plan, and "before" is pull request 35 at e1a8ab2. The opponents, numbers of sessions and
marks 1 to 9 are those of run O with its additions, all on new hands: seed 2083 for the strong players, those who seldom raise, the
leaky ones and those who change style; seed 2084 for the four leaks that depend on the hand, `leaky-aggressive` and `leaky-folds`; seed 103 for the 18
weak players; and seed 104 for `maniac` once more, also on main. The seven strong strategies play first. This time everything is played to the end, also if a mark is
missed, because the results against weak players are missing in run O.

## Results of run P

Commit f4a0c0e against pull request 35 at e1a8ab2, on 26 December 2026, both with `stack-sizes-v2`. Everything was played to the end, in bb/100
with 95% ranges over sessions (Student's t). **All nine marks are met.**

**Strong players who seldom raise,** `leaky-passive` with three strategies:

| Opponent | Sessions | Baseline | New less baseline | Before less baseline | New less before |
| --- | --- | --- | --- | --- | --- |
| the bot's own | 200 | +9.8 ± 5.0 | +0.6 ± 3.7 | -29.0 ± 4.9 | +29.6 ± 4.9 |
| `big` | 100 | +21.7 ± 7.3 | +1.1 ± 5.3 | -26.5 ± 7.3 | +27.5 ± 7.0 |
| v1 | 100 | +14.7 ± 6.6 | +0.9 ± 4.7 | -17.6 ± 6.4 | +18.5 ± 5.6 |
| average of these two | 100 | +18.2 ± 5.7 | +1.0 ± 4.1 | -22.0 ± 5.2 | +23.0 ± 4.8 |

- **The fault is gone.** Adapting to them costs nothing any more, also with the two strategies that were not used for the fix. In the four quarters of a
  session it is -6.2, -0.2, +6.5 and +2.3 (± 8) with the bot's own strategy.
- It wins nothing clear either. Someone who knew this player's true habits won 14.1 ± 7.1 more.

**Strong strategies:**

| Opponent | Sessions | Baseline | New less baseline | Before less baseline | New less before |
| --- | --- | --- | --- | --- | --- |
| `big` | 150 | +6.5 ± 5.8 | -1.6 ± 1.4 | -2.2 ± 1.7 | +0.6 ± 0.9 |
| `small` | 150 | +4.5 ± 6.6 | -1.1 ± 1.3 | -1.0 ± 1.3 | -0.2 ± 0.7 |
| `100bb-v1` | 300 | +21.6 ± 4.5 | -0.2 ± 1.0 | -1.2 ± 1.7 | +1.0 ± 1.5 |
| Published strategy | 150 | +25.7 ± 9.0 | +1.9 ± 2.0 | +1.4 ± 1.6 | +0.5 ± 1.3 |
| f30 | 100 | +11.4 ± 9.7 | -1.2 ± 1.8 | -1.1 ± 2.0 | -0.1 ± 0.8 |
| v1 | 100 | +17.0 ± 7.9 | -0.2 ± 1.1 | -0.1 ± 1.1 | -0.0 ± 0.2 |
| v2, the bot's own | 100 | -1.3 ± 6.8 | -0.7 ± 1.3 | -0.7 ± 1.3 | +0.0 ± 0.1 |

- On average over the seven, adapting costs 0.4 ± 0.5, and 0.7 ± 0.6 before. The lowest end of any range is -3.0. Only against `big` is the
  cost clear, and it is small: 1.6 ± 1.4. `big` and `100bb-v1` are no
  strangers here, because the repair was found with their recorded hands.

**Weak players:**

| Weak player | Before | New | Gain, first 50 | First 100 | All 300 |
| --- | --- | --- | --- | --- | --- |
| station | +54.7 ± 18.8 | +56.7 ± 18.3 | +4.1 ± 8.5 | +0.8 ± 8.8 | +2.1 ± 6.3 |
| nit | +39.0 ± 11.8 | +39.0 ± 12.2 | +1.0 ± 5.3 | -2.3 ± 4.5 | -0.0 ± 4.1 |
| maniac | +57.0 ± 23.1 | +57.7 ± 23.2 | -6.8 ± 11.1 | -1.6 ± 11.6 | +0.7 ± 10.5 |
| fit-or-fold | +52.8 ± 15.6 | +57.4 ± 15.8 | +0.1 ± 6.5 | +0.7 ± 7.3 | +4.6 ± 4.9 |
| one-shot | +51.5 ± 16.7 | +53.5 ± 16.7 | +1.8 ± 5.0 | +2.6 ± 6.4 | +2.0 ± 4.6 |
| chaser | +59.1 ± 21.3 | +56.9 ± 19.4 | -5.7 ± 10.4 | -0.7 ± 7.4 | -2.2 ± 6.0 |
| cheapskate | +41.1 ± 14.4 | +41.3 ± 13.5 | +2.6 ± 3.8 | +1.0 ± 6.3 | +0.2 ± 5.5 |
| slow-player | +55.1 ± 18.2 | +53.7 ± 18.3 | -1.5 ± 8.3 | -3.2 ± 5.7 | -1.5 ± 6.0 |
| open-book | +52.8 ± 15.4 | +51.0 ± 14.8 | -2.1 ± 4.8 | +1.5 ± 3.1 | -1.8 ± 5.2 |
| extreme-1 | +121.2 ± 21.8 | +122.8 ± 22.8 | +10.8 ± 10.2 | +7.1 ± 5.6 | +1.6 ± 4.3 |
| extreme-2 | +45.2 ± 11.2 | +48.2 ± 10.0 | +4.0 ± 6.1 | +5.2 ± 8.8 | +3.0 ± 7.1 |
| extreme-3 | +31.2 ± 14.7 | +32.2 ± 14.4 | -0.7 ± 3.9 | +0.9 ± 6.3 | +1.0 ± 5.6 |
| extreme-4 | +78.4 ± 17.0 | +77.4 ± 14.6 | +3.4 ± 15.4 | -2.1 ± 14.7 | -1.1 ± 10.5 |
| extreme-5 | +52.7 ± 16.8 | +51.5 ± 17.7 | -1.0 ± 4.3 | +2.8 ± 8.7 | -1.2 ± 5.8 |
| extreme-6 | +56.2 ± 12.9 | +59.1 ± 14.2 | -1.5 ± 2.0 | +2.7 ± 4.8 | +2.9 ± 4.3 |
| extreme-7 | +98.2 ± 22.8 | +97.2 ± 22.7 | +4.1 ± 9.2 | +1.4 ± 7.5 | -1.0 ± 6.9 |
| extreme-8 | +119.8 ± 20.3 | +113.0 ± 22.4 | -3.4 ± 4.7 | -5.0 ± 8.5 | -6.8 ± 8.1 |
| casual | +53.1 ± 16.4 | +54.0 ± 16.9 | +4.5 ± 8.6 | +5.1 ± 7.8 | +0.9 ± 6.0 |
| **Average of 18** | +62.2 ± 10.0 | +62.4 ± 9.8 | +0.8 ± 1.7 | +0.9 ± 1.9 | +0.2 ± 1.4 |

- On average nothing is lost or won against them. None of the 18 is clearly worse or better over all 300 hands.
- **`maniac` once more,** 100 sessions with new people (seed 104): 54.5 now, 56.5 before and 59.5 on main. The new version wins 4.9 ± 6.4 less than main, and pull request 35
  2.9 ± 5.0 less. Run N showed 6.9 ± 4.9 less. So a small cost of the rule in pull request 35 is likely, and this change adds nothing clear to it.

**Strong players with another leak:**

| Opponent | Sessions | Baseline | New less baseline | Before less baseline | New less before |
| --- | --- | --- | --- | --- | --- |
| `leaky-calls-flop` | 50 | +0.9 ± 9.6 | +2.1 ± 2.5 | +2.0 ± 2.5 | +0.1 ± 0.2 |
| `leaky-folds-river` | 50 | +9.7 ± 8.1 | -0.8 ± 1.9 | -0.7 ± 1.9 | -0.0 ± 0.2 |
| `leaky-raises-river` | 50 | +2.5 ± 10.3 | -0.4 ± 1.7 | -0.4 ± 1.7 | -0.0 ± 0.0 |
| `leaky-passive-late` | 50 | +9.3 ± 9.4 | +4.3 ± 4.9 | -12.2 ± 6.8 | +16.5 ± 7.7 |
| `leaky-bluffs-early` | 50 | +0.4 ± 10.6 | -1.3 ± 2.0 | -1.0 ± 2.1 | -0.3 ± 0.5 |
| `leaky-tightens-up` | 50 | +35.9 ± 10.6 | +92.9 ± 21.2 | +15.4 ± 7.9 | +77.5 ± 19.1 |
| average of six | 50 | +9.8 ± 7.8 | +16.1 ± 3.7 | +0.5 ± 2.4 | +15.6 ± 3.4 |
| `leaky-calls` | 50 | +102.2 ± 17.7 | +645.6 ± 36.7 | +379.4 ± 40.2 | +266.2 ± 39.4 |

- **From most large leaks the bot now wins far more.** From `leaky-calls` and `leaky-tightens-up` it takes 645.6 and 92.9 more than without
  adapting. That is more than main won in run N on other hands (535.0 and 59.6), before pull request 35 gave some of it up. The leak model is sure earlier,
  because the leak in one spot counts for the others.

**Leaks that depend on the hand, and the opposite leaks:**

| Opponent | Sessions | Baseline | New less baseline | Before less baseline | New less before |
| --- | --- | --- | --- | --- | --- |
| `leaky-value-only` | 60 | +5.9 ± 9.1 | -0.9 ± 2.7 | -1.7 ± 2.3 | +0.8 ± 2.6 |
| `leaky-calls-fair` | 60 | +32.5 ± 17.7 | +106.0 ± 27.6 | +2.0 ± 3.2 | +103.9 ± 26.6 |
| `leaky-folds-weak` | 60 | +11.1 ± 10.0 | -0.4 ± 1.1 | -0.3 ± 1.0 | -0.0 ± 0.4 |
| `leaky-bluffs-weak` | 60 | +6.1 ± 10.7 | -0.4 ± 1.2 | -0.4 ± 1.2 | +0.0 ± 0.1 |
| average of the first four | 60 | +13.9 ± 10.0 | +26.1 ± 7.0 | -0.1 ± 1.3 | +26.2 ± 6.7 |
| `leaky-aggressive` | 60 | +21.4 ± 11.3 | +19.8 ± 10.4 | -0.6 ± 5.4 | +20.4 ± 10.0 |
| `leaky-folds` | 60 | +44.9 ± 7.5 | +12.8 ± 4.5 | +0.8 ± 1.1 | +12.0 ± 4.7 |
| average of the last two | 60 | +33.2 ± 7.8 | +16.3 ± 6.0 | +0.1 ± 2.8 | +16.2 ± 5.8 |

- The model takes a leak to be the same with every hand. Still it wins from `leaky-calls-fair`, and loses to none of the others. But it wins nothing from
  the other three. Whoever folds or bluffs too much only with weak hands is not punished for it yet.

**Players who change style:**

| Opponent | Sessions | Baseline | New less baseline | Before less baseline | New less before |
| --- | --- | --- | --- | --- | --- |
| `switches-to-maniac` | 50 | +49.4 ± 16.6 | +16.4 ± 11.1 | +4.6 ± 10.1 | +11.8 ± 10.5 |
| `baits-then-calls` | 50 | +78.2 ± 12.2 | +128.8 ± 21.5 | +60.5 ± 15.7 | +68.3 ± 20.7 |
| `leaky-switches` | 50 | +42.3 ± 12.8 | +173.2 ± 24.5 | +55.8 ± 16.6 | +117.4 ± 17.5 |
| average of three | 50 | +56.6 ± 9.0 | +106.2 ± 13.3 | +40.3 ± 9.1 | +65.8 ± 10.5 |

- They were a worry, because the leak model keeps what it learned until a run of bad predictions. It wins far more from them than before.

**The price** is paid by scripts that ignore their cards. Four practice opponents looked worse or were close to it in the quick check of all
57, and played again: 24 sessions of 200 deals each, seed 9931, now and with the version before.

| Opponent | Before | Now | Now less before |
| --- | --- | --- | --- |
| `steady-bettor`, bets with any hand in 35% of the cases | +124.2 | +75.4 | -48.8 ± 30.8 |
| `half-bluffer` | +35.7 | +28.9 | -6.8 ± 17.2 |
| `leaky-gives-up` | +22.0 | +21.6 | -0.4 ± 0.8 |
| `overbettor` | +72.5 | +73.3 | +0.9 ± 3.0 |

The 18 weak players, who are made after real people, show no such price.

**With solving** (mark 9), by the thread that works on solving. New less before from the flop on, on the same spots, in bb/100:

| Opponent | Spots | Solving against habits from the flop on | The play page's bot |
| --- | --- | --- | --- |
| `leaky-passive` | 48 | +40.8 ± 13.1 | +23.3 ± 7.6 |
| `big` | 48 | -1.1 ± 1.3 | +0.3 ± 0.6 |
| The usual casual player | 64 | -2.7 ± 4.1 | -0.5 ± 1.5 |

**Mark 9 is met.** No range lies wholly below zero. Against `leaky-passive`, solving against habits goes from -40.7 ± 15.6 to +0.1 ± 16.9, which is level with
solving without habits. Against `big`, solving against habits still pays 4.9 ± 6.2 to solving without them (3.7 ± 5.8 before). That is not clear, and
it is an open question of its own (pull request 36). A loss of up to 7 against the casual player is not ruled out for solving against habits, which is off by default.

## On other hands, the player who seldom raises still costs a little

For the next change, `leaky-passive` was played on 100 new sessions of 300 deals (seed 2085) with this version. There adapting costs 6.9 ± 5.0, though it was +0.6 ± 3.7 in the
200 sessions of run P. **All 300 sessions together: -1.9 ± 3.0.** (200 more, later, make it
-4.0 ± 2.4, see the results of run Q.) So "nothing" was too good. A loss of up to 5 is
possible. **The first 75 hands clearly cost something,** -10.2 ± 6.6 over all 300 sessions, and the rest does not, +0.9 ± 3.5. It is the same with `fourth` in the next section: the loss comes before the bot knows the player. Pull request 35 lost 29.0 ± 4.9 in run P.

## Two strong strategies that nobody had used: a mark narrowly missed

The thread that tests the full bot trained two more strong strategies, `third` and `fourth`, with other bet sizes and other groups of cards. It
played them with the read of pull request 35 and then with this one, on the same deals: 150 sessions of 300 deals each, seed 6202, 100 big blinds, without
solving. The mark for this version was set before it was played: the range over not adapting lies above -5, and the range over pull request 35
is not wholly below zero. Main (f4687f4) was played afterwards, on the same deals, to compare.

| Opponent | Not adapting | Main, less not adapting | Pull request 35 | This version | This version less pull request 35 |
| --- | --- | --- | --- | --- | --- |
| `third` | +2.3 ± 6.7 | -4.1 ± 2.0 | -0.9 ± 1.0 | -0.8 ± 1.0 | +0.1 ± 0.1 |
| `fourth` | +15.2 ± 6.5 | -19.0 ± 5.6 | -3.5 ± 2.4 | **-3.2 ± 2.3** | +0.2 ± 1.3 |
| average | | -11.5 ± 2.9 | -2.2 ± 1.2 | -2.0 ± 1.2 | +0.1 ± 0.6 |

- **The first mark is missed against `fourth`:** the range goes down to -5.5. Pull request 35 misses it too, with -5.9. Against `third` both marks
  are met, and against `fourth` the second one.
- This version changes nothing here for better or worse. Most of main's loss was already repaired by pull request 35.
- With adapting, the bot still wins 12.0 ± 6.6 from `fourth`. Against `third` it is about level, +1.4 ± 6.4. Main loses 3.7 ± 6.7 to `fourth`.
- What is left falls mostly in the first 75 hands: -3.4 ± 4.1 and -8.1 ± 7.9. After that it is 0.0 ± 0.1 and -1.6 ± 1.6.
- With solving, on 384 spots of the two (seed 6213), the trust in habits is above 0.05 in 54 spots, against 49 with pull request 35. In spots with fewer than 30
  hands learned it is 19 of 30 with both.

So the bot takes some strong players for weak ones at the start, before it has seen enough. Being more careful there would probably
also win less from weak players, which is not measured. That is a separate change with its own test, and these two strategies are
practice from now on.

## Someone who fakes a leak in small pots

The thread that tests the full bot found this on 26 December 2026, after the runs above, and it is confirmed here. The false habits are shown in pots of up to 10
big blinds only, with near-GTO play in bigger ones: folding 70% of the hands they should check or call, betting or raising half of them, or
calling with 70% of those they should fold. After 300 such hands a perfect player, who knows the bot exactly, wins this much more on the
river, in bb/100 (32 spots, seed 6122, the same for both versions, without pull request 36):

| False habit | Play page's bot, pull request 35 | This version | Difference | Full bot, pull request 35 | This version | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| Folds too much | 31.3 ± 20.7 | 48.2 ± 20.3 | +16.9 ± 19.3 | 26.7 ± 28.0 | 129.0 ± 41.6 | +102.3 ± 45.9 |
| Bets too much | 23.2 ± 16.3 | 50.4 ± 18.3 | +27.2 ± 25.9 | 10.6 ± 7.5 | 176.1 ± 52.7 | +165.6 ± 53.2 |
| Calls too much | 0.7 ± 1.3 | 20.0 ± 9.2 | +19.3 ± 9.4 | 1.8 ± 2.2 | 58.9 ± 27.2 | +57.1 ± 27.5 |
| Never raises after the flop | 112.7 ± 31.0 | 71.4 ± 25.1 | -41.2 ± 22.0 | 127.3 ± 35.1 | 89.6 ± 20.2 | -37.7 ± 35.7 |
| Plays like a `nit` | 98.3 ± 24.8 | 56.2 ± 31.7 | -42.1 ± 29.6 | 113.4 ± 38.7 | 122.1 ± 35.5 | +8.8 ± 34.2 |
| Plays like a `station` | 36.4 ± 15.8 | 37.1 ± 17.2 | +0.7 ± 14.6 | 45.1 ± 21.5 | 55.4 ± 21.1 | +10.3 ± 19.0 |

- **This version is easier to mislead with a faked leak,** clearly so for the full bot, which solves against habits and is off by default. For the play page's bot two
  of the six habits pay clearly more, two clearly less, and all pay less than 75.
- It is the other side of what this version is for. It recognizes a strong player with a leak sooner, so it wins more from a real one, and it
  believes a faked one as well. After 300 hands its trust is 0.93 and 0.98 for the first two (six sessions each), against 0.14 and 0.45 before.
- On 64 other spots (seed 6132, both versions with pull request 36, by the thread that tests the full bot) it is the same picture. Folding too much pays 25 ± 12
  before and 43 ± 17 now against the play page's bot, 21 ± 12 and 167 ± 38 against the full bot. Betting too much pays 14 ± 6 and 42 ± 10, 8 ± 4 and 170 ± 34.
- **Showing the habit costs far less than it wins.** Against this version without solving (200 sessions, seed 6131, by the thread that works on solving), the
  faker loses this much more than near-GTO play, in hands 1 to 100 and 101 to 300: folds 16.6 ± 7.4 and 14.6 ± 6.7, bets 0.3 ± 8.6 and 6.2 ± 7.9,
  never raises -1.7 ± 9.5 and 3.9 ± 6.7, `nit` -5.1 ± 12.3 and 13.2 ± 7.7, `station` -16.3 ± 12.5 and 3.5 ± 7.6. Calling too much was not played.
- Only six of the twelve false habits of FULL-BOT.md were played with this version. `maniac`, the three that start after the flop and the two that
  fake the sizes of bets are unknown.

**Before the full bot goes on the play page this needs a repair:** a check whether the habit also shows in bigger pots.

## Plan for run Q: trust by the size of the pot

Written before the run. The settings do not change after this point.

**The change.** The bot now compares, for nine sizes of pots, how well the habit and strong play foresaw each action of the opponent there. Both go by the
hands that the read expected before the action, so that only this action counts. The habit holds in every pot, which has a chance of one half
before the first hand, or only up to one of eight sizes from 5 to 56 big blinds. From that follows the chance that it holds in a pot of a given size,
and the trust is multiplied with it. Solving against habits uses the same number for each decision, for the hands that the opponent may have, and for
whether the bot considers bigger bets. An opponent who does it the other way round, with a false habit in a few large pots, is not
covered. That probably costs them far more, but it is not measured.

**A limit that stays.** (After run Q it did not stay, see "All in against someone who calls too much in small pots".) When the bot on the play page thinks about a bet, it uses the trust for the pot in front of it, but the answer comes in a larger pot. The reviewer
measured it: after 300 hands of `calls` or `passive` faked up to 10 big blinds, trusting only as for the pot of the answer changes +6 ± 18 and -10 ± 18 against near-GTO answers,
so nothing clear. `gain.py` leaves out small pots. In river pots of 4 to 10 big blinds (16 spots, seed 7791) a perfect player wins 4 ± 4, 1 ± 1 and 2 ± 1 from
the play page's bot after `folds`, `calls` and `passive`, and 22 ± 20, 4 ± 1 and 15 ± 8 from the full bot.

**A first look,** on spots and hands that were used before. Against f4a0c0e, a perfect player wins this from the play page's bot and the full bot, on the river, 32 spots, seed
6122: `folds` 48 and 129 before, 15 and 29 now; `bets` 50 and 176, now 3 and 10; `calls` 20 and 59, now 2 and 8; `passive` 71 and 90, now 4 and 19; `nit` 56 and 122, now 33
and 27; `station` 37 and 55, now 25 and 28. From weak players the bot wins the same, and from strong players with a leak hardly less: 744 ± 38 instead of 748 from `leaky-calls`, 15.1 instead of 16.1 on
average from the six of run H. The first version had four sizes and a starting chance of 0.8. No other values were tried.

"New" is the commit that adds this plan, on top of pull request 36, and "before" is f4a0c0e joined with pull request 36. Neither the spots nor the hands were used for
the change, except where it says so. Everything is played to the end, also if a mark is missed early.

- **False habits:** what a perfect player wins on the river after 300 hands of each, 32 spots, seed 6141, all twelve habits of FULL-BOT.md shown in
  pots of up to 10 big blinds, new and before.
- **Other limits:** someone who knows the repair would pick another size. So `folds`, `bets`, `calls`, `passive`, `nit` and `station` are also shown
  in pots of up to 5 and up to 20 big blinds, new only, seed 6142. What it costs to show them up to 20 is measured too (`cost.py`, 100 sessions, seed
  6143), without a mark.
- **Weak players:** `python -m pokerbot.score`, 40 sessions of 300 deals for each of the 18 and the usual casual player, seed 105, new and before.
- **Strong players with a leak:** `leaky-calls` and the six of run H, 50 sessions of 300 deals each, and `leaky-passive`, 100 sessions, seed 2085, new
  and before.
- **Strong players:** `big`, `small`, `100bb-v1`, `third`, `fourth` and the bot's own strategy, 100 sessions of 300 deals each, seed 2085, new, before
  and not adapting.
- **With solving against habits from the flop on:** `leaky-passive` (48 spots, seed 4931), `big` (48, 4930) and the usual casual player (64, 4922), new and
  before. These spots were used before.

Marks:

1. **Main mark:** the false habit that pays best against the full bot, of all twelve, pays less than the best one before, and its mean is at most 60. The
   same for the play page's bot, without the 60.
2. For the full bot, averaged over the twelve habits, the range of new less before lies wholly below zero.
3. With each of the other limits, none of the six habits pays more than 80 on average against the full bot or the play page's bot.
4. Averaged over the 18 weak players, the range of new less before is above -3 over 300 hands and above -6 over the first 100. The same for the casual player
   with -10 and -20, because it is only one.
5. From `leaky-calls`, and averaged over the six, the bot wins at least 90% of what it won by adapting before.
6. Against each of the strong players and `leaky-passive` the range of new less before does not lie wholly below zero.
7. With solving, the range of new less before lies wholly below zero against none of the three.

## Results of run Q: the price is a little too high

Commit d9fb21f against f4a0c0e with pull request 36, on 26 December 2026. **Mark 4 is missed,** and the other six are met.

**False habits** (marks 1 to 3). What a perfect player wins on the river after 300 hands, more than against near-GTO play before, 32 spots, seed 6141:

| False habit, up to 10 big blinds | Play page's bot, before | New | Full bot, before | New |
| --- | --- | --- | --- | --- |
| `folds` | 35.2 ± 16.6 | 10.0 ± 5.3 | 161.9 ± 58.8 | 22.9 ± 11.2 |
| `calls` | 7.8 ± 4.6 | 2.7 ± 1.7 | 20.4 ± 8.1 | 9.5 ± 5.8 |
| `bets` | 48.2 ± 15.0 | 4.8 ± 2.4 | 144.8 ± 33.6 | 13.3 ± 6.2 |
| `folds-later` | 9.3 ± 7.4 | 5.7 ± 7.1 | 32.2 ± 33.5 | 11.5 ± 15.0 |
| `calls-later` | 1.8 ± 2.0 | 0.6 ± 0.7 | 3.8 ± 4.5 | 1.3 ± 1.5 |
| `bets-later` | 23.7 ± 10.0 | 7.0 ± 5.7 | 89.1 ± 42.2 | 15.6 ± 11.9 |
| `passive` | 57.8 ± 18.4 | 2.3 ± 1.9 | 76.2 ± 24.7 | 16.5 ± 9.3 |
| `big-is-strong` | 0.0 ± 0.0 | -0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| `big-is-weak` | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| `station` | 30.9 ± 17.9 | 17.1 ± 7.9 | 80.9 ± 32.5 | 19.4 ± 6.6 |
| `maniac` | 2.4 ± 1.8 | 4.5 ± 7.6 | 20.7 ± 20.9 | 7.8 ± 6.9 |
| `nit` | 37.7 ± 18.7 | 23.5 ± 14.1 | 82.8 ± 33.6 | 24.6 ± 13.0 |
| Average, new less before | | -14.7 ± 3.7 | | -47.5 ± 8.9 |

Marks 1 and 2 are met.

With other limits, seed 6142, new only, the play page's bot and the full bot:

| False habit | Up to 5 big blinds | Up to 20 |
| --- | --- | --- |
| `folds` | 0.1 ± 0.1 and 1.5 ± 1.5 | 44.9 ± 12.8 and 49.2 ± 18.9 |
| `bets` | 11.4 ± 18.1 and 10.4 ± 7.5 | 9.3 ± 6.0 and 16.8 ± 10.4 |
| `calls` | 0.0 ± 0.0 and 0.3 ± 0.6 | 5.8 ± 3.4 and 3.1 ± 1.6 |
| `passive` | 1.2 ± 1.3 and 7.0 ± 3.1 | 18.1 ± 11.4 and 23.5 ± 7.0 |
| `nit` | 6.3 ± 5.6 and 12.5 ± 5.8 | 23.7 ± 9.3 and 16.9 ± 6.0 |
| `station` | 3.8 ± 3.2 and 10.9 ± 8.3 | 23.7 ± 10.2 and 18.2 ± 5.0 |

Someone who knows the repair would pick `folds` up to 20 big blinds.

**Weak players** (mark 4), 40 sessions of 300 deals each, seed 105. The 18 pay 54.6 ± 10.6 now and 56.6 ± 10.2 before. **New less before is -2.0 ± 2.2, down to
-4.2, where -3 was allowed.** Without `maniac` (-11.8 ± 7.1) it is
-1.4 ± 2.3. In the first 100 hands the 18 pay 1.4 ± 3.4 less. The casual player is among the 18, with +0.4 ± 7.2.

**Strong players** (marks 5 and 6), seed 2085, 50 sessions with a leak and 100 for the others:

| Opponent | Not adapting | New | Before | New less before | New less not adapting |
| --- | --- | --- | --- | --- | --- |
| `leaky-calls` |  | +766.2 ± 28.7 | +767.5 ± 28.8 | -1.3 ± 6.0 |  |
| `leaky-calls-flop` |  | +15.4 ± 14.4 | +15.2 ± 14.4 | +0.2 ± 0.7 |  |
| `leaky-folds-river` |  | +19.8 ± 12.9 | +19.5 ± 12.9 | +0.3 ± 0.6 |  |
| `leaky-raises-river` |  | +9.4 ± 14.5 | +9.5 ± 14.4 | -0.1 ± 0.7 |  |
| `leaky-passive-late` |  | +10.7 ± 10.0 | +11.0 ± 9.9 | -0.3 ± 1.8 |  |
| `leaky-bluffs-early` |  | +9.9 ± 14.1 | +10.3 ± 14.2 | -0.4 ± 0.6 |  |
| `leaky-tightens-up` |  | +129.9 ± 17.1 | +131.7 ± 17.8 | -1.9 ± 5.1 |  |
| average of these six |  | +32.5 ± 11.4 | +32.9 ± 11.4 | -0.4 ± 0.9 |  |
| `leaky-passive` | +11.2 ± 6.3 | +3.9 ± 6.9 | +4.2 ± 6.8 | -0.3 ± 1.7 | -7.2 ± 5.1 |
| `big` | +7.7 ± 7.8 | +6.4 ± 7.8 | +5.9 ± 7.8 | +0.4 ± 0.7 | -1.3 ± 2.4 |
| `small` | +2.5 ± 8.4 | +1.7 ± 8.4 | +1.2 ± 8.4 | +0.5 ± 0.8 | -0.7 ± 1.8 |
| `100bb-v1` | +27.2 ± 7.3 | +26.0 ± 7.4 | +26.1 ± 7.4 | -0.2 ± 0.7 | -1.3 ± 1.4 |
| `third` | +5.3 ± 8.2 | +5.0 ± 8.3 | +5.2 ± 8.3 | -0.2 ± 0.5 | -0.3 ± 1.2 |
| `fourth` | +13.6 ± 9.5 | +11.8 ± 9.9 | +11.7 ± 9.9 | +0.1 ± 1.0 | -1.7 ± 1.8 |
| v2, the bot's own | -2.5 ± 9.2 | -3.7 ± 9.1 | -3.6 ± 9.1 | -0.1 ± 0.6 | -1.1 ± 1.3 |

Against none of them does the range of new less before lie wholly below zero (mark 6). By adapting the bot wins 651.1 ± 30.7 from `leaky-calls`, 652.4 ± 30.1
before, and 12.9 ± 2.7 from the six on average, 13.2 ± 2.8 before (mark 5).

Adapting to `leaky-passive` still costs 7.2 ± 5.1 on these hands. This change does not cause that (-0.3 ± 1.7). 200 more sessions with the version before (seed 2086)
give the same, -7.2 ± 3.9. With those of run P that makes 500 sessions, and **over all of them adapting costs 4.0 ± 2.4**: 15.4 ± 5.2 in the first 75 hands and
0.2 ± 2.8 after them. The bot still wins 7.2 ± 3.0 from this player, and 11.3 ± 3.0 without adapting. Before pull request 37, adapting cost 29.0 ± 4.9. What is left
comes from the first hands, where some strong players are taken for weak ones. A more careful start would be a change of its own.

**With solving** (mark 7), by the thread that works on solving, new less before from the flop on:

| Opponent | Spots | Solving against habits from the flop on | The play page's bot |
| --- | --- | --- | --- |
| `leaky-passive` | 48 | +2.3 ± 8.2 | +0.4 ± 1.6 |
| `big` | 48 | +1.0 ± 1.8 | +0.0 ± 0.0 |
| The usual casual player | 64 | +0.6 ± 11.0 | -0.9 ± 5.9 |

The same thread also looked at the first 25 to 100 hands, which had no mark: 108 spots against the nine practice kinds, seed 4940. There the bot that solves against habits
from the flop on wins 15.4 ± 13.7 less, 72.2 instead of 87.6. The play page's bot wins 1.6 ± 3.6 less.

**The cause.** Large pots are rare. Until some were seen, a starting chance of one half for "every pot" halves the trust there, also for the weak players who are
what the bot is made for. So the starting chance was raised to 0.8, for a run R of its own. That run was stopped before anybody saw a number, because of the next section. On recorded evidence (10 sessions of 300 deals each, seed 7), the
trust in pots of 25 big blinds after 100 and 300 hands:

| Habit | Real, 0.5 | Real, 0.8 | Real, always sure | Faked, 0.5 | Faked, 0.8 | Faked, always sure |
| --- | --- | --- | --- | --- | --- | --- |
| `folds` | 0.81, 1.00 | 0.85, 1.00 | 0.86, 1.00 | 0.16, 0.23 | 0.20, 0.40 | 0.24, 0.78 |
| `bets` | 0.74, 0.99 | 0.77, 1.00 | 0.79, 1.00 | 0.17, 0.09 | 0.20, 0.19 | 0.22, 0.88 |
| `calls` | 1.00, 1.00 | 1.00, 1.00 | 1.00, 1.00 | 0.39, 0.37 | 0.52, 0.39 | 0.72, 0.80 |
| `passive` | 0.98, 1.00 | 0.99, 1.00 | 1.00, 1.00 | 0.53, 0.28 | 0.65, 0.39 | 1.00, 1.00 |
| `nit` | 0.64, 0.64 | 0.77, 0.74 | 0.88, 0.80 | 0.44, 0.43 | 0.58, 0.57 | 0.71, 0.69 |
| `station` | 0.73, 0.80 | 0.87, 0.91 | 0.96, 1.00 | 0.41, 0.55 | 0.51, 0.74 | 0.58, 0.93 |

## All in against someone who calls too much in small pots

What a false habit costs to show was measured with run Q as well (`cost.py`, 100 sessions of 300 hands, seed 6143, the play page's bot without solving, near-GTO play in
bigger pots). Most of them cost something or nothing. But **someone who calls too much in pots of up to 20 big blinds wins a lot from the bot,** in hands 101 to 300 more
than a near-GTO player does:

| Version | `calls` in pots of up to 20 big blinds wins |
| --- | --- |
| Pull request 35 | 17.6 ± 10.8 |
| Main, with the leak model of pull request 37 | 54.8 ± 14.3 |
| d9fb21f (run Q) | 53.2 ± 13.0 |

This player needs to know nothing about the bot. It is a plausible way to play: call small bets because it is cheap, and be careful when it gets expensive.
Pull request 37 made it three times worse, and no run had tested it.

**The cause.** On 40 of these sessions main goes all in from pots of up to 20 big blinds in 13.2% of the hands, and in 0.7% without adapting. The bot took the pot in front of
it, where the habit is real. But the answer to an all in comes in a pot of 200 big blinds, where this player folds everything but great hands.

**The fix** has two parts.

1. **A bet counts for the pot in which it is answered,** with the call in it. The bot moves toward the bet by the trust there. And as far as the habit
   is in doubt there, it counts on what the bet usually wins. Solving against habits did that already.
2. **What is known about big pots.** The starting chance that a habit holds in every pot was a guess, and is now measured on real people: 300 with 200 hands or more, from
   the hands that the types were fitted to. The best starting chance is the one that makes what all of them did in small and big pots likeliest (see `realpots.py` and `realml.py` with the raw files):

   | Read by | After | People | Best | Range of 95% |
   | --- | --- | --- | --- | --- |
   | The types | 100 hands | 285 | 1.00 | 0.94 to 1.00 |
   | | 200 hands | 265 | 1.00 | 0.92 to 1.00 |
   | | 300 hands | 154 | 0.99 | 0.88 to 1.00 |
   | The leak model | 200 hands | 28 | 0.01 | 0.01 to 0.51 |
   | | 300 hands | 24 | 1.00 | 0.49 to 1.00 |

   So it is 0.98 for the types and 0.5 for the leak and strength models. Someone who fakes a type gets the same credit as a real one, until big pots speak against them.
   Two limits: the types were made from the same source of hands, so this is no independent evidence. And it says nothing about people who pretend on purpose. Against them, 0.98 is the weak side.

The steps on used hands (`calls`: the 40 sessions above, over not adapting. Weak players: the nine practice kinds and the eight extreme ones, 40 sessions each, seed 105, less main):

| Version | `calls` up to 20 | Weak players |
| --- | --- | --- |
| Main | -50.3 ± 15.9 | |
| 0.8 for all, the bet counts on the usual answer as far as in doubt | -26.7 ± 13.0 | |
| The move goes by the trust there too | -16.4 ± 9.1 | |
| 0.9 for weak and 0.5 for strong players | -6.5 ± 7.7 | -2.5 ± 1.7 |
| **0.98 for the types and 0.5 for the leak and strength models** | **-6.6 ± 8.4** | **-2.0 ± 1.4** |

Weak players pay for all ins from small pots, about half of what the bot wins from them on main (24.7 of 52.3 on 108 sessions, seed 7001). So being careful there has a price, and this
change can't be free. With the last version the nine practice kinds pay 0.2 ± 1.9 less than on main and the eight extreme ones 3.9 ± 1.8 less. The usual casual player pays 2.7 ± 5.4 less.
For the types, 0.98 instead of 0.9 wins 2.0 ± 1.9 more from the nine practice kinds.

Strong players on used hands (seed 2085), less main: `big` +0.2 ± 0.9, `leaky-passive` +0.2 ± 3.0, and `leaky-calls` -29.5 ± 14.1. From that one the bot now wins 622.9 ± 33.0 by adapting,
652.4 on main. They call every all in, so doubting that costs.

**The reviewer's own callers,** which nobody here had seen (60 sessions of 300 hands each, seed 9301), what adapting costs over not adapting:

| Caller | Main | Now |
| --- | --- | --- |
| Up to 10 big blinds | 24.3 ± 7.6 | 9.7 ± 5.8 |
| Up to 20 | 51.0 ± 12.9 | 2.1 ± 7.8 |
| Up to 28, a weaker habit | 26.5 ± 7.4 | 3.3 ± 7.0 |
| Up to 40 | 76.2 ± 14.7 | -6.3 ± 9.8 |
| Up to 20, with the strategy `third` in big pots | 70.5 ± 11.2 | 4.2 ± 6.6 |
| Average | 49.7 ± 7.8 | 2.6 ± 5.3 |

What a perfect player wins on the river after a false habit up to 10 big blinds (32 spots, seed 6141, over near-GTO play). The last column of each bot is the version of the plan below, except
for `folds` and `bets`, which were played with 0.9 for the types and hardly depend on it:

| False habit | Play page's bot: main | d9fb21f | Now | Full bot: main | d9fb21f | Now |
| --- | --- | --- | --- | --- | --- | --- |
| `nit` | 38 | 24 | 42 ± 19 | 83 | 25 | 66 ± 26 |
| `station` | 31 | 17 | 33 ± 20 | 81 | 19 | 48 ± 27 |
| `passive` | 58 | 2 | 26 ± 16 | 76 | 17 | 36 ± 18 |
| `maniac` | 2 | 5 | 4 ± 7 | 21 | 8 | 8 ± 6 |
| `folds` | 35 | 10 | 7 ± 5 | 162 | 23 | 24 ± 11 |
| `bets` | 48 | 5 | 3 ± 2 | 145 | 13 | 13 ± 5 |

**So there is a price on this side.** Pretending to be a whole type of weak player pays as much as on main against the play page's bot, and a little less against the full bot. The bot can't tell
someone who fakes a type from a real one before it has seen enough big pots, and real ones are what it is made for. Whoever wins this much has to know exactly how the
bot plays and never make a mistake afterwards. With 0.9 for the types, `nit` won 27 and 45.

## Plan for run R

Written before the run. The settings do not change after this point.

"New" is the commit that adds this plan, and "before" is main at 32555ac, which has pull requests 36 and 37. All hands and spots are new, and everything is played to the end.
Seeds 107, 4944, 6151, 6152 and 2087 were meant for the run R that was stopped. No result of them was seen.

- **False habits against someone who knows the bot:** all twelve in pots of up to 10 big blinds, river, 32 spots, seed 6151, new and before. The six of run Q in pots of up to 5
  and up to 20, seed 6152, new only.
- **False habits against anyone:** `calls` in pots of up to 10, 20 and 40 big blinds, `nit`, `station` and `maniac` up to 20 and 40, and `folds`, `bets` and
  `passive` up to 20. 100 sessions of 300 deals each, seed 6144, without solving, new, before and not adapting.
- **Weak players:** the 18, 80 sessions of 300 deals each, seed 107, new and before.
- **Strong players:** `big`, `fourth` and `leaky-passive`, 100 sessions of 300 deals each, and `leaky-calls` and the six of run H, 50 each, seed 2087, new, before
  and not adapting.
- **With solving against habits from the flop on:** the first 25 to 100 hands of the nine practice kinds, 48 spots each, seed 4944, new and before. And
  `leaky-passive` (48 spots, seed 4945), `big` (48, 4946) and the usual casual player (64, 4947), new and before.

Marks:

1. The false habit that pays best against the full bot, of all twelve, pays less than the best one before, and its mean is at most 60. The same for the play page's
   bot, without the 60.
2. For the full bot, averaged over the twelve habits, the range of new less before lies wholly below zero.
3. With each of the other limits, none of the six habits pays more than 80 on average against the full bot or the play page's bot.
4. **Main mark:** averaged over the 18 weak players, the range of new less before is above -3 over 300 hands and above -6 over the first 100.
5. From `leaky-calls`, and averaged over the six, the bot wins at least 90% of what it won by adapting before.
6. Against `big`, `fourth` and `leaky-passive` the range of new less before does not lie wholly below zero.
7. With solving, the range of new less before lies wholly below zero in none of the four tests, neither for the bot that solves against habits nor for the play page's
   bot. In the first 25 to 100 hands the mean is also above -5 for the bot that solves against habits. If its range still reaches below -10, the result is "not
   shown", not "met".
8. Against `calls` up to 20 big blinds the range of new less before lies wholly above zero. With each of its three limits adapting costs at most 10 on average, and at most
   20 at the end of the range, over 300 hands and over hands 101 to 300. Averaged over the other nine, the range of new less before does not lie wholly below zero.

Both starting chances and the pot of the answer were chosen on used sessions and spots, so only run R's new ones count for them. The cost in mark 8, and `nit`, `station` and `maniac` in
that test, were added at the reviewer's wish before the run.

From the used spots above, `nit` is likely to miss the 60 of mark 1 for the full bot. The mark stays as it is.

Reported as well, with no mark: `maniac` alone, because it paid most of the price in run Q, and the habits' winnings of run Q and run R side by side, on different spots.

## Results of run R: the caller is repaired, for a price

Commit 7dfd2ec against main at 32555ac, on 27 December 2026. **The repair works against the caller it was made for.** Someone who calls too much in pots of up to 10, 20 or 40 big blinds
wins 15.1 ± 5.3, 47.6 ± 7.8 and 85.4 ± 9.1 less from the adapting bot than on main. **The price is 2 to 3% of what the bot wins from weak players:** 57.6 instead of 59.5.
Marks 2, 3, 4, 6 and 8 are met. **Marks 1, 5 and 7 are missed:** faking a very tight player wins 63.4 ± 25.7 from the full bot, where 60 was
allowed. Six strong players with one leak pay 4.2 ± 2.1 less. And the play page's bot wins 0.8 ± 0.6 less in the first 25 to 100 hands.

**False habits against someone who knows the bot** (marks 1 to 3). What a perfect player wins on the river after 300 hands, more than against near-GTO play before, 32 spots, seed 6151:

| False habit, up to 10 big blinds | Play page's bot, main | New | Run Q's | Full bot, main | New | Run Q's |
| --- | --- | --- | --- | --- | --- | --- |
| `folds` | 64.7 ± 51.2 | 15.6 ± 9.5 | 10.0 | 194.4 ± 66.6 | 32.1 ± 14.6 | 22.9 |
| `calls` | 9.0 ± 5.0 | 3.7 ± 2.3 | 2.7 | 38.5 ± 24.7 | 14.0 ± 6.6 | 9.5 |
| `bets` | 34.8 ± 13.0 | 3.7 ± 3.7 | 4.8 | 139.3 ± 42.4 | 14.7 ± 6.4 | 13.3 |
| `folds-later` | 15.1 ± 9.2 | 6.2 ± 4.1 | 5.7 | 24.5 ± 13.9 | 12.5 ± 10.3 | 11.5 |
| `calls-later` | 0.1 ± 0.1 | 0.3 ± 0.6 | 0.6 | 0.6 ± 0.9 | 0.6 ± 0.9 | 1.3 |
| `bets-later` | 30.3 ± 11.3 | 6.3 ± 5.4 | 7.0 | 171.7 ± 64.9 | 13.2 ± 6.3 | 15.6 |
| `passive` | 47.3 ± 19.0 | 6.6 ± 5.9 | 2.3 | 94.6 ± 38.9 | 18.2 ± 6.9 | 16.5 |
| `big-is-strong` | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 |
| `big-is-weak` | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 |
| `station` | 28.1 ± 10.7 | 21.5 ± 16.6 | 17.1 | 74.4 ± 44.9 | 33.3 ± 20.3 | 19.4 |
| `maniac` | 5.6 ± 6.1 | 3.3 ± 3.4 | 4.5 | 39.5 ± 28.3 | 14.4 ± 14.2 | 7.8 |
| `nit` | 36.6 ± 21.7 | 37.4 ± 21.9 | 23.5 | 126.9 ± 55.0 | 63.4 ± 25.7 | 24.6 |
| Average, new less main | | -13.9 ± 5.0 | | | -57.3 ± 16.4 | |

The false habit that pays best is `nit` against both bots. It pays less than the best one before, 63.4 against 194.4 for the full bot and 37.4 against 64.7 for the play page's.
**But 63.4 ± 25.7 is more than the 60 that mark 1 allows for the full bot, so mark 1 is missed.** Mark 2 is met with -57.3 ± 16.4. The columns of run Q are for
comparison and come from other spots, so differences to them can be luck.

For the play page's bot, the one that people play, `nit` is as good a disguise as on main (37.4 ± 21.9 and 36.6 ± 21.7). So the best that a false habit wins there fell from 65 to 37, and the
average of the twelve by 13.9 ± 5.0.

With other limits, seed 6152, new only, the play page's bot and the full bot:

| False habit | Up to 5, play page and full bot | Up to 20 |
| --- | --- | --- |
| `folds` | 0.0 ± 0.1 and 2.6 ± 2.5 | 20.4 ± 10.4 and 38.1 ± 23.5 |
| `bets` | 2.3 ± 3.6 and 5.8 ± 3.1 | 4.7 ± 4.0 and 13.4 ± 5.0 |
| `calls` | 0.0 ± 0.0 and 0.0 ± 0.0 | 2.9 ± 1.6 and 10.0 ± 4.4 |
| `passive` | 0.3 ± 0.4 and 12.6 ± 10.6 | 38.2 ± 14.6 and 45.1 ± 18.3 |
| `nit` | 1.8 ± 1.1 and 7.8 ± 5.1 | 42.1 ± 19.6 and 57.1 ± 22.2 |
| `station` | 1.8 ± 1.5 and 10.2 ± 8.0 | 39.3 ± 14.7 and 52.5 ± 17.0 |

None pays more than 80, so mark 3 is met. In pots of up to 5 big blinds there is almost nothing to win. Up to 20 `nit` pays the most again, 57.1 ± 22.2 from the full bot, and against the
play page's bot `nit`, `station` and `passive` pay about 40. These spots were not played with main, so they do not show whether that is better or worse than before.

**False habits against anyone** (mark 8). What the bot wins from someone who has the habit only in small pots and plays near-GTO in bigger ones, 100 sessions of 300 deals each, seed 6144, without solving:

| Habit | Up to | Not adapting | New | Before | New less not adapting | Hands 101 to 300 | Before less not adapting | New less before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `calls` | 10 | +1.4 ± 8.5 | -5.1 ± 8.9 | -20.2 ± 10.1 | -6.5 ± 4.0 | -5.0 ± 4.6 | -21.6 ± 6.3 | +15.1 ± 5.3 |
| `calls` | 20 | +9.7 ± 9.3 | +5.8 ± 9.2 | -41.8 ± 10.6 | -3.9 ± 5.6 | +4.4 ± 7.0 | -51.5 ± 8.3 | +47.6 ± 7.8 |
| `calls` | 40 | +23.0 ± 9.9 | +30.9 ± 9.7 | -54.4 ± 10.5 | +7.9 ± 7.7 | +25.4 ± 10.2 | -77.4 ± 9.2 | +85.4 ± 9.1 |
| `nit` | 20 | +17.1 ± 7.6 | +17.0 ± 7.2 | +16.0 ± 7.0 | -0.2 ± 4.8 | +0.4 ± 6.4 | -1.2 ± 4.7 | +1.0 ± 2.4 |
| `nit` | 40 | +23.2 ± 6.9 | +24.5 ± 6.9 | +23.3 ± 6.7 | +1.3 ± 5.1 | +3.1 ± 6.6 | +0.1 ± 5.2 | +1.2 ± 2.1 |
| `station` | 20 | +13.3 ± 8.7 | +0.9 ± 8.1 | +1.2 ± 8.5 | -12.4 ± 7.1 | -10.1 ± 8.6 | -12.1 ± 7.2 | -0.3 ± 2.3 |
| `station` | 40 | +18.2 ± 8.3 | +3.4 ± 8.7 | +2.9 ± 8.7 | -14.8 ± 6.9 | -11.0 ± 8.7 | -15.3 ± 6.7 | +0.5 ± 2.3 |
| `maniac` | 20 | +9.4 ± 9.5 | +2.9 ± 9.6 | +5.0 ± 9.2 | -6.5 ± 4.2 | -2.8 ± 5.2 | -4.4 ± 4.7 | -2.1 ± 3.7 |
| `maniac` | 40 | +14.1 ± 10.5 | +16.9 ± 9.8 | +17.0 ± 10.1 | +2.8 ± 5.6 | +3.6 ± 7.2 | +2.9 ± 5.8 | -0.1 ± 3.4 |
| `folds` | 20 | +20.2 ± 7.0 | +26.2 ± 7.5 | +17.9 ± 8.2 | +5.9 ± 3.4 | +8.4 ± 4.3 | -2.3 ± 4.9 | +8.3 ± 3.8 |
| `bets` | 20 | +2.2 ± 9.3 | +7.1 ± 9.9 | +5.4 ± 11.1 | +4.9 ± 5.0 | +8.9 ± 7.1 | +3.2 ± 7.5 | +1.7 ± 7.1 |
| `passive` | 20 | +15.0 ± 6.3 | +8.7 ± 6.0 | +9.2 ± 6.1 | -6.3 ± 5.2 | -6.3 ± 6.9 | -5.8 ± 6.0 | -0.5 ± 3.2 |

Mark 8 is met. **Someone who calls too much in small pots no longer wins a lot from the bot:** up to 20 big blinds the bot wins 47.6 ± 7.8 more than on main, and up to 40 85.4 ± 9.1 more.
Adapting costs 6.5 ± 4.0 and 3.9 ± 5.6 with the limits of 10 and 20 big blinds, and wins 7.9 ± 7.7 with 40. The other nine habits, new less before, come to +1.1 ± 1.3 on average.

**Weak players** (mark 4, the main one), 80 sessions of 300 deals each, seed 107. The 18 pay 57.6 ± 6.5 now and 59.5 ± 6.4 before. **New less before is -1.9 ± 0.7 over 300 hands** and
-2.3 ± 1.3 over the first 100, where more than -3 and more than -6 was asked for. The mark is met, but this is a real price: the bot wins about 3% less from the players it is made for.
The most is lost from `extreme-7` (-8.8 ± 5.3) and `extreme-8` (-5.7 ± 5.5). `maniac`, who paid most of the price in run Q, has +0.2 ± 3.6 now, and the usual casual player -1.3 ± 3.1.

**Strong players** (marks 5 and 6), seed 2087, 50 sessions with a leak and 100 for `big`, `fourth` and `leaky-passive`:

| Strong player | Not adapting | New | Before | New less before | New less not adapting |
| --- | --- | --- | --- | --- | --- |
| `leaky-calls` | +127.4 ± 17.2 | +758.0 ± 37.7 | +779.1 ± 34.9 | -21.1 ± 16.7 | +630.6 ± 30.6 |
| `leaky-calls-flop` | +5.6 ± 12.4 | +7.8 ± 12.9 | +7.7 ± 12.9 | +0.1 ± 0.5 | +2.1 ± 2.8 |
| `leaky-folds-river` | +14.3 ± 9.7 | +13.1 ± 9.3 | +13.0 ± 9.3 | +0.1 ± 0.1 | -1.2 ± 2.4 |
| `leaky-raises-river` | +6.3 ± 11.4 | +5.3 ± 11.5 | +5.1 ± 11.5 | +0.2 ± 0.2 | -1.0 ± 1.9 |
| `leaky-passive-late` | +13.8 ± 9.5 | +20.1 ± 11.0 | +21.0 ± 10.8 | -0.8 ± 3.2 | +6.3 ± 5.3 |
| `leaky-bluffs-early` | +5.9 ± 12.7 | +4.2 ± 12.7 | +4.1 ± 12.7 | +0.1 ± 0.2 | -1.7 ± 2.2 |
| `leaky-tightens-up` | +49.7 ± 12.8 | +106.2 ± 20.8 | +131.0 ± 19.6 | -24.7 ± 12.0 | +56.5 ± 15.9 |
| average of these six |  | +26.1 ± 10.1 | +30.3 ± 9.9 | -4.2 ± 2.1 |  |
| `leaky-passive` | +11.6 ± 7.2 | +8.0 ± 8.0 | +8.1 ± 7.5 | -0.1 ± 3.5 | -3.5 ± 5.1 |
| `big` | +4.5 ± 7.7 | +4.2 ± 8.0 | +5.0 ± 8.0 | -0.9 ± 1.1 | -0.3 ± 2.5 |
| `fourth` | +8.6 ± 9.2 | +6.8 ± 9.1 | +6.2 ± 8.8 | +0.6 ± 1.1 | -1.7 ± 2.2 |

Against none of `big`, `fourth` and `leaky-passive` does the range of new less before lie wholly below zero (mark 6 is met). By adapting the bot wins 630.6 ± 30.6 from `leaky-calls`, 651.7 ± 30.5
before (21.1 ± 16.7 less, all in the first half). That is enough for mark 5. But from the six on average it is **10.2 ± 3.4, and 14.4 ± 3.5 before. Mark 5 is missed:** that is 71%, and 90% was needed.

Nearly all of that comes from `leaky-tightens-up`, -24.7 ± 12.0. In the first half of the session this player calls 40% of the hands that the strategy folds, in pots of any
size, and then stops. It is the other side of the repair. Against a strong player who calls too much in small pots, the bot now goes all in less often, until big
pots have shown the same. In hands 1 to 75 that costs 24 ± 23 against main, in hands 76 to 150 74 ± 36, and nothing after them. Adapting still wins 56.5 ± 15.9 from this player,
and with the read of pull request 35 it won 16.9 ± 7.8 on other hands. Before the run only `leaky-calls` had been played with this version on used hands, not the six, so the plan did not foresee it.
On 6,000 other hands of the first 150 (20 sessions, seed 7102) the bot is all in by its own bet in 12.0% of them, 15.3% before, and wins 227 instead of 267 bb/100 through those hands.

**With solving** (mark 7), from the flop on, seeds 4944 to 4947:

| Opponent | Spots | Solving against habits from the flop on: before | New | New less before | The play page's bot: before | New | New less before |
| --- | --- | --- | --- | --- | --- | --- | --- |
| The nine practice kinds, hands 25 to 100 | 9 × 48 | +82.7 ± 10.8 | +82.9 ± 10.8 | +0.2 ± 2.3 | +48.4 ± 7.9 | +47.6 ± 8.0 | -0.8 ± 0.6 |
| `leaky-passive` | 48 | +5.3 ± 20.1 | +0.6 ± 20.6 | -4.7 ± 11.2 | -0.3 ± 17.0 | +0.4 ± 17.2 | +0.7 ± 1.6 |
| `big` | 2 × 48 | -3.7 ± 10.7 | -3.9 ± 10.7 | -0.2 ± 0.8 | -3.5 ± 11.1 | -3.3 ± 11.1 | +0.2 ± 0.4 |
| The usual casual player | 64 | +73.4 ± 23.7 | +76.2 ± 23.3 | +2.8 ± 4.5 | +43.8 ± 16.5 | +44.3 ± 17.0 | +0.5 ± 1.6 |

Against `leaky-passive`, `big` and the casual player neither bot has a range of new less before wholly below zero. The one of `leaky-passive` is wide, and a loss of up to 16 is not ruled out there.
In the first 25 to 100 hands the bot that solves against habits loses nothing, where the first version (run Q) lost 15.4 ± 13.7 on other spots. **But the play page's bot wins 0.8 ± 0.6 less,**
47.6 instead of 48.4, and the range lies wholly below zero. So mark 7 is missed there. All nine kinds pay a little less, 0.1 to 1.4. It is the same small price as in mark 4.

**What it does not repair.** Someone who fakes a whole type of weak player in small pots is not covered. Against `station` adapting costs 12.4 ± 7.1 up to 20 big blinds and 14.8 ± 6.9 up to
40, on main 12.1 ± 7.2 and 15.3 ± 6.7. For `nit` and `maniac` the costs lie between -2.8 and 6.5, and for `passive`, one leak, it is 6.3 ± 5.2. The reviewer's own three fakers
of a type (60 sessions, seed 9401) cost 9.5 ± 3.9, on main 9.7 ± 4.8. The bot can't tell them from real weak players before it has seen enough big pots, and real ones are what it is made for.

Mark 1 was missed for the full bot, so the advice is to keep it off the play page. On main the full bot is easier to mislead, so that is no reason against this change.

## A strong player who uses one size of bets

In 10,000 hands against Slumbot (pull request 38), adapting cost the bot 11.3 ± 8.7 bb/100. It took Slumbot for a weak player who raises often but folds to raises,
with full trust from the first hundred hands to the last. The reason was the sizes of its bets. After it raised last, 98% of Slumbot's bets on the flop are about half the pot, and
the bot expected that size of a strong player in 40%. Every such bet counted against a strong player, for 10,000 hands. Everything else that Slumbot did spoke for one.

**The hands against Slumbot were not used to repair this,** and can't show whether a repair works. Instead two strong strategies were trained for practice, with 100 big blinds and
100,000 boards each. After the flop `half` bets only half the pot, `pot` only the pot, and both can go all in. The fault showed there too: before the
change adapting costs 9.0 ± 6.0 against `pot`.

**The change: sizes that a player likes.** Each type has the sizes that are usual for it, by the strength of the hand. Now a player may like one or two of the four sizes more than that. The chance of each
such taste is learned in every kind of spot, for each type by itself, from the hands that the type would hold or from the shown one. Who may have which taste decides what a size says:

- **Real people** may have a mild taste for one size, which makes the other three five times rarer. Seven of ten have none. This explains the bets of 24 real people better than no tastes, by 0.4 ± 0.4 nats in their
  first 100 hands and 3.1 ± 2.2 over up to 300. Strong tastes, which make the other sizes thirty times rarer, explained their first 100 hands no better (0.0 ± 0.6). Of the 2,216 people with 30 or more bets
  after the flop, 2.1% used one of the four sizes in at least 90% of them, and 0.4% in at least 95%.
- **A strong player** may have a mild or strong taste for one size, or for two. Three of ten have none. These two numbers are judged from practice, as there are too few strong players to count.

So one size again and again soon speaks for a strong player, and no longer against one.

**A first version was dropped** (commit 3b88e9e). It gave every type the same tastes and added two tables of strong play, fitted to `half` and `pot`. It worked against these two, but not better against strong players that
the bot does not know. The reviewer's own three, `third` and `fourth` with all bets set to 0.4, 0.5 or 0.75 of the pot, cost it 9.8 ± 6.9 in the first 100 hands (before the change 14.2 ± 7.2). The cause showed when the
table of a known strong strategy was left out: with more tables each one has a smaller starting chance in every spot, and with strong tastes the types of people imitated strong play.

How far the bot trusts the read of a weak type, averaged over the first 150 hands, on the same hands for all versions. A low trust is right against strong players and wrong against weak ones. 9 sessions with each of
eleven strong strategies, without their own table if they have one, and 3 with each of 17 weak players, for each of two seeds (501 and 502):

| Version | Eleven strong | `published` without its table | Nine weak | Eight extreme |
| --- | --- | --- | --- | --- |
| Before (pull request 39) | 0.17 | 0.46 | 0.82 | 0.89 |
| First version | 0.15 | 0.66 | 0.81 | 0.90 |
| Tastes only for the strong player | 0.11 | 0.48 | 0.81 | 0.85 |
| **This version** | **0.12** | **0.51** | **0.85** | **0.88** |

A larger credit for every hand (0.05 instead of 0.02 nats) helped against the strong players too, but weak ones were then trusted with 0.67 instead of 0.82, so it was dropped.

`published` stays hard. It is the strategy that differs most from the other three. If the bot does not know it, the chance of a strong player is still only 0.65 after 150 hands. That is probably how it went with Slumbot
as well: the reviewer split its first 3,000 hands into ten sessions, and the first version saw a strong player in seven of them after 300 hands, but only in one after 100. **So a strong player who is really
different still costs something in the first 100 to 200 hands.** This change is about the sizes, and does not repair that.

Practice in whole sessions of 300 deals against the two (60 sessions, seed 3001), in bb/100:

| Adapting less not adapting | `half` | `pot` |
| --- | --- | --- |
| Main at 32555ac | +0.6 ± 5.8 | -9.6 ± 6.2 |
| Before (pull request 39) | -0.8 ± 4.8 | -9.0 ± 6.0 |
| First version, with their tables | -0.4 ± 2.6 | -2.0 ± 2.3 |
| **This version, which does not know them** | **-0.6 ± 3.0** | **-2.9 ± 3.8** |

**Single leaks that are not there.** The leak model still finds one in some of these strangers. Trust in the whole read after 100, 200 and 300 hands, on the same hands (seeds 503 and 504):

| Strong player | Before | This version |
| --- | --- | --- |
| Eleven strategies without their own table, 6 sessions each | 0.13, 0.20, 0.20 | 0.08, 0.15, 0.16 |
| of them `pot` | 0.52, 0.45, 0.55 | 0.26, 0.41, 0.50 |
| of them `published` | 0.63, 0.79, 0.87 | 0.56, 0.85, 0.88 |
| A strategy like `half` with 200 big blinds, 16 sessions | 0.39, 0.37, 0.40 | 0.00, 0.07, 0.08 |

The reviewer sees the same in the hands against Slumbot: after 300 hands the types see a strong player in eight of ten sessions, but the leak model is trusted in most of them. Three repairs were tried: two more tables of strong play only for
the leak model, five more, and a price of 0.02 nats for each decision that a leak explains. They bring the 0.16 down to 0.14, 0.14 and 0.05. But each also misses real leaks: averaged over 300 hands, the trust in
`leaky-tightens-up`, who pays the bot about 60 for it, falls from 0.30 to 0.21, 0.22 and 0.09. So the leak model stays as it is. A leak that isn't there cost little here: against `pot`, adapting costs 2.0 ± 5.8 in
deals 151 to 225 and wins 1.7 ± 7.6 in the last 75. In 40 sessions of 1,000 deals against `pot` (seed 3010), adapting costs 1.8 ± 3.0 over all, and in the four quarters 1.6 ± 5.2, -0.3 ± 5.9, 9.1 ± 6.5 and
-3.0 ± 5.4. After the first 250 deals that makes 1.9 ± 3.6: not clearly a loss, and not clearly none. So the plan has a mark for it.

**Strong players with one real leak** seem to pay as much as before: the six pay 4.0 ± 1.8 less than on main at f4a0c0e (50 sessions each, seed 2085). With pull request 39 it was 4.2 ± 2.1 on other hands.

**The price:** a weak player who does use a single size is taken for a strong one more often. Made-up players of each type who always bet half the pot are trusted with 0.90 after 50 hands and those who always bet the pot with 0.77, both
with 1.00 before. Hardly any real person plays like that, as counted above.

## Plan for run S: strong players with one bet size

Written before the run. The settings do not change after this point.

"New" is the commit that adds this plan, and "before" is pull request 39 at 7dfd2ec. All hands are new, and everything is played to the end. Neither bot solves.

- **Four strong players that nobody has fitted, practised on or looked at.** They were trained for this run (200,000 boards each, 400,000 for the last), three of them with the card groups of `fourth`:
  1. `thirds` bets a third of the pot after the flop, and nothing else but all in;
  2. `twothirds` bets two thirds of the pot, opens larger before the flop, other card groups;
  3. `mix` bets half the pot on the flop and half the pot or the pot later, as Slumbot does, other card groups;
  4. `mix200` is the same with 200 big blinds, and the bot plays its own strategy for that depth from the Slumbot match.

  100 sessions of 300 deals each, seed 2091, new, before and not adapting.
- **Long sessions:** `mix` and `mix200`, 40 sessions of 1,000 deals each, seed 2093, new, before and not adapting.
- **What the bot thinks of the four:** the chance of a strong player, the model it goes by and its trust after 100, 200, 300 and 1,000 hands, 16 sessions each, seed 2094, new and before.
- **Weak players:** the 18, 80 sessions of 300 deals each, seed 109, new and before.
- **Other strong players:** `big`, `fourth` and `leaky-passive`, 100 sessions each, `leaky-calls` and the six others with one leak, 50 each, seed 2092, new, before and not adapting.
- **False habits against anyone:** `calls` in pots of up to 10, 20 and 40 big blinds, `nit`, `station`, `maniac` and `folds` up to 20. 100 sessions of 300 deals each, seed 6161, new and before,
  and for `calls` not adapting.

Marks:

1. **Main mark:** over all 300 deals, adapting costs at most 2.5 on average against the four new strong players, at most 5 at the end of that range, and at most 5 on average against each.
2. **The first 75 deals** by themselves: adapting costs at most 8 on average against the four, and at most 15 at the end of that range.
3. Averaged over the four, new less before is above zero, over all deals and over the first 75, and its range does not lie wholly below zero.
4. **The price:** averaged over the 18 weak players, the range of new less before is above -3 over 300 hands and above -6 over the first 100.
5. Against `big`, `fourth` and `leaky-passive` the range of new less before does not lie wholly below zero.
6. From `leaky-calls`, and averaged over the six, the bot wins at least 90% of what it won by adapting before.
7. **After the start:** in deals 251 to 1,000 of the long sessions, adapting costs at most 2.5 on average over the two, and at most 6 at the end of that range.
8. Averaged over the seven false habits, the range of new less before does not lie wholly below zero, and adapting to `calls` costs at most 10 on average with each limit.

Mark 2 is there because the reviewer found nearly all of the loss in the first 100 hands. It allows more than mark 1, because in practice the first 75 deals cost 3.3 ± 11.8 and 5.7 ± 8.9 against `half` and `pot`, and that
part is known and not repaired.

Reported as well, with no mark: `extreme-1` and `extreme-6`, the two that the bot reads as "plays like most, but bets large". The first version took such players for strong ones more often, and `extreme-1`
paid it 13.1 ± 8.9 less than before (40 sessions, seed 105; all 18 weak players on average 0.8 ± 1.6 more). This version sees a strong player in that type with a chance of 0.21 after 25 hands, as before (0.20).

## Results of run S: seven of eight marks met

Commit 93c3b93 against pull request 39 at 7dfd2ec, on 27 December 2026. Adapting costs less than before against strong players who use one size, and weak players pay the same. Mark 8 is missed: strong
players who fake a habit in small pots cost 1.9 ± 1.0 more than before.

**Four strong players that nobody has fitted, practised on or looked at** (marks 1 to 3), 100 sessions of 300 deals each, seed 2091, without solving:

| Strong player | Not adapting | New | Before | New less not adapting | Before less not adapting | New less before |
| --- | --- | --- | --- | --- | --- | --- |
| `thirds` | +13.6 ± 8.1 | +9.8 ± 8.1 | +2.9 ± 7.9 | -3.8 ± 2.5 | -10.8 ± 5.5 | +7.0 ± 5.4 |
| `twothirds` | +6.8 ± 8.8 | +7.1 ± 8.9 | +3.1 ± 9.5 | +0.3 ± 2.1 | -3.7 ± 4.6 | +4.0 ± 4.0 |
| `mix` | +6.6 ± 8.8 | +5.3 ± 8.6 | +4.7 ± 8.6 | -1.3 ± 2.3 | -1.9 ± 2.5 | +0.6 ± 1.8 |
| `mix200` | +3.0 ± 10.3 | -1.2 ± 10.5 | -0.5 ± 10.9 | -4.2 ± 3.4 | -3.5 ± 4.4 | -0.7 ± 3.1 |
| **Average** | | | | **-2.2 ± 1.5** | -5.0 ± 2.3 | **+2.7 ± 1.9** |

The first 75 deals by themselves:

| Strong player | New less not adapting | Before less not adapting | New less before |
| --- | --- | --- | --- |
| `thirds` | -8.7 ± 7.9 | -16.8 ± 12.1 | +8.1 ± 9.2 |
| `twothirds` | -0.5 ± 7.6 | -6.6 ± 10.2 | +6.1 ± 6.7 |
| `mix` | -4.6 ± 9.1 | -7.7 ± 9.1 | +3.1 ± 6.3 |
| `mix200` | -13.8 ± 12.1 | -10.9 ± 14.5 | -2.9 ± 9.8 |
| **Average** | **-6.9 ± 5.1** | -10.5 ± 5.4 | +3.6 ± 4.0 |

Marks 1, 2 and 3 are met: adapting costs 2.2 on average and 3.7 at the end of the range (2.5 and 5 allowed), at most 4.2 against one of them (5), and 6.9 and 12.0 in the first 75 deals (8 and 15).

**The gain comes from `thirds` and `twothirds`, the two that use a single size.** Against `mix` and `mix200`, which bet half the pot or the pot as Slumbot does, nothing is clearly better than before:
adapting cost little there already, apart from the first 75 deals, and that part has not become smaller against `mix200`.

**Long sessions** (mark 7), 40 sessions of 1,000 deals each, seed 2093, over not adapting:

| Strong player | New, all deals | The first 250 | After them | Before, all deals | After the first 250 |
| --- | --- | --- | --- | --- | --- |
| `mix` | -0.6 ± 1.3 | -0.1 ± 4.5 | -0.8 ± 1.0 | +0.1 ± 1.6 | -0.7 ± 0.9 |
| `mix200` | +0.8 ± 2.8 | -1.9 ± 7.6 | +1.8 ± 2.1 | -0.5 ± 3.3 | +2.0 ± 2.3 |
| Average | +0.1 ± 1.6 | -1.0 ± 4.7 | **+0.5 ± 1.2** | -0.2 ± 1.8 | +0.7 ± 1.3 |

Mark 7 is met: after the start adapting costs nothing. But it cost nothing before the change either. **So these two did not show Slumbot's fault.** `thirds` did, as the next table shows.

**What the bot thinks of the four**, 16 sessions of 1,000 hands each, seed 2094. The chance it gives to a strong player, and its trust in the habits it goes by, after 100, 300 and 1,000 hands:

| Strong player | Strong, new | Strong, before | Trust, new | Trust, before |
| --- | --- | --- | --- | --- |
| `thirds` | 1.00, 1.00, 1.00 | 0.11, 0.00, 0.00 | 0.11, 0.61, 0.38 | 0.89, 1.00, 0.98 |
| `twothirds` | 0.96, 1.00, 1.00 | 0.43, 0.57, 0.59 | 0.04, 0.24, 0.59 | 0.57, 0.52, 0.74 |
| `mix` | 1.00, 1.00, 1.00 | 0.90, 1.00, 1.00 | 0.00, 0.00, 0.19 | 0.10, 0.00, 0.19 |
| `mix200` | 1.00, 1.00, 1.00 | 0.97, 1.00, 1.00 | 0.00, 0.31, 0.44 | 0.03, 0.31, 0.44 |

`thirds` shows Slumbot's fault: before the change the bot takes it for a weak player and still does so after 1,000 hands, with full trust. Now it sees a strong player in all four within 100 hands.
What trust is left comes from the model of a strong player with one leak. It follows small differences between two strong strategies. The long sessions above show that this costs nothing against `mix`
and `mix200`; the two others were not played that long.

**Weak players** (mark 4), 80 sessions of 300 deals each, seed 109. The 18 pay 51.7 ± 5.9 now and 51.6 ± 6.0 before. **New less before is +0.1 ± 1.1 over 300 hands** and +1.1 ± 1.7 over the first 100,
where more than -3 and more than -6 was asked for. The mark is met, and this change has no visible price. Single players lie between -2.5 ± 4.6 (`slow-player`) and +5.2 ± 5.8 (`extreme-1`). The two
that the bot reads as "plays like most, but bets large" come to +5.2 ± 5.8 (`extreme-1`) and -2.3 ± 3.3 (`extreme-6`). Together with pull request 39, which cost 1.9 ± 0.7 on other hands, the weak
players pay about 1.8 ± 1.3 less than on main at 32555ac.

**Other strong players** (marks 5 and 6), used in practice or in earlier runs, seed 2092. 100 sessions of 300 deals each against `big`, `fourth` and `leaky-passive`, 50 against the seven with one leak
that the bot wins from:

| Strong player | Not adapting | New | Before | New less before | New less not adapting |
| --- | --- | --- | --- | --- | --- |
| `leaky-calls` | +106.7 ± 20.1 | +724.9 ± 30.2 | +725.6 ± 29.4 | -0.7 ± 6.8 | +618.2 ± 37.6 |
| `leaky-calls-flop` | +6.0 ± 10.3 | +7.1 ± 9.5 | +7.4 ± 9.4 | -0.3 ± 1.2 | +1.1 ± 3.1 |
| `leaky-folds-river` | +9.4 ± 9.2 | +7.2 ± 9.1 | +8.4 ± 9.3 | -1.1 ± 1.2 | -2.2 ± 1.9 |
| `leaky-raises-river` | +2.5 ± 10.9 | +0.6 ± 11.5 | +0.6 ± 11.4 | +0.0 ± 1.1 | -1.9 ± 2.5 |
| `leaky-passive-late` | +7.6 ± 10.8 | +6.9 ± 9.4 | +7.0 ± 9.3 | -0.1 ± 0.6 | -0.7 ± 6.4 |
| `leaky-bluffs-early` | +5.1 ± 11.6 | +3.1 ± 11.9 | +4.2 ± 11.7 | -1.1 ± 1.3 | -2.0 ± 1.8 |
| `leaky-tightens-up` | +49.9 ± 12.6 | +95.9 ± 15.2 | +95.7 ± 15.7 | +0.1 ± 2.5 | +46.0 ± 13.3 |
| average of these six | +13.4 ± 8.5 | +20.1 ± 8.3 | +20.5 ± 8.3 | -0.4 ± 0.6 | +6.7 ± 3.4 |
| `leaky-passive` | +14.4 ± 6.8 | +13.2 ± 6.9 | +14.1 ± 6.8 | -0.9 ± 1.2 | -1.1 ± 5.2 |
| `big` | +1.0 ± 8.2 | -0.5 ± 8.5 | -0.3 ± 8.5 | -0.2 ± 1.1 | -1.5 ± 2.0 |
| `fourth` | +7.5 ± 7.4 | +3.4 ± 7.4 | +3.5 ± 7.4 | -0.1 ± 1.6 | -4.1 ± 2.4 |

Nothing has clearly changed against any of them, so both marks are met. The bot still wins as much from `leaky-calls` by adapting as before (618 and 619), and 94% as much from the six others (6.7 and
7.1, at least 90% asked for).

**False habits against anyone** (mark 8), 100 sessions of 300 deals each, seed 6161. Someone shows the habit in pots of up to so many big blinds and plays the bot's own strategy in larger ones,
without knowing the bot:

| Habit | Up to | Not adapting | New | Before | New less not adapting | Before less not adapting | New less before |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `calls` | 10 | +6.1 ± 8.8 | -0.6 ± 8.8 | -0.9 ± 8.8 | -6.7 ± 4.0 | -7.0 ± 4.0 | +0.3 ± 2.1 |
| `calls` | 20 | +12.5 ± 9.1 | +5.4 ± 9.6 | +7.8 ± 9.8 | -7.1 ± 5.8 | -4.7 ± 5.6 | -2.4 ± 2.4 |
| `calls` | 40 | +30.3 ± 9.3 | +38.7 ± 11.0 | +40.6 ± 10.6 | +8.4 ± 8.1 | +10.3 ± 7.5 | -1.9 ± 3.2 |
| `nit` | 20 | +24.9 ± 7.5 | +23.2 ± 7.4 | +22.7 ± 7.5 | -1.7 ± 5.6 | -2.1 ± 5.4 | +0.5 ± 2.1 |
| `station` | 20 | +18.1 ± 7.0 | +1.6 ± 7.6 | +7.7 ± 8.3 | **-16.5 ± 6.2** | -10.4 ± 6.8 | **-6.2 ± 4.1** |
| `maniac` | 20 | +21.9 ± 8.9 | +12.4 ± 8.4 | +16.2 ± 8.6 | -9.5 ± 5.9 | -5.7 ± 5.6 | -3.8 ± 3.7 |
| `folds` | 20 | +31.9 ± 7.5 | +35.9 ± 7.7 | +35.6 ± 7.7 | +4.0 ± 3.2 | +3.8 ± 3.1 | +0.2 ± 1.0 |
| **Average** | | | | | -4.2 ± 3.3 | -2.3 ± 3.1 | **-1.9 ± 1.0** |

**Mark 8 is missed.** Its second half is met (`calls` costs at most 7.1, 10 allowed), but the average of new less before lies wholly below zero, and nearly all of it comes from `station` and `maniac`,
who fake a whole type of weak player. Without adapting, the four last habits were played after the run and were not in the plan.

The reason shows when both versions read the same saved hands. Against `station` the chance of a strong player is 0.11 after 100 hands, before 0.18, and against `maniac` 0.47 and 0.57. Someone who
fakes a type plays all the usual sizes of a strong player in large pots. The strong type now starts by expecting a taste for some sizes (0.7), so such play speaks a little less for it than before. The
larger part of the loss is older: before this change too, the bot still trusted the faked `station` with 0.79 in a pot of 100 big blinds after 300 hands. That was known from run R, and it is not
repaired.

**What run S does not show.** Neither bot solves here, while the bot that played Slumbot solves the turn and the river, as the play page's does. So the run shows that the bot now reads strong players
with one size as strong and that its stored play loses less to them. It does not show how much less it would lose to Slumbot; that takes a second match (played since then, see
[MEASUREMENTS.md](MEASUREMENTS.md), "Against Slumbot"). In the first 75 deals adapting still costs 6.9
± 5.1 against a strong player whose strategy is really different.
