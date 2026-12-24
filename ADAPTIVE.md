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
| `pokerbot/opponent_model.py` | Learns how one opponent plays. |
| `pokerbot/adaptive.py` | Turns the model into a shift away from the baseline. |
| `pokerbot/practice.py` | Opponents with a planted leak, and ones that change style. |
| `pokerbot/sessions.py` | Plays whole sessions and measures the gain. |
| `pokerbot/mislead.py` | Misleads the bot on purpose and then attacks it. |

**Learning.** After each hand the bot learns from the public betting, its own cards, and cards shown
at a showdown. It never sees folded cards. Two models learn side by side. One starts from the
baseline's habits and corrects how often the opponent folds, calls and raises. The other looks for
the hand strengths at which the opponent folds and raises. The one that has predicted this opponent
better is used, and only while it predicts better than the baseline's own habits do. Old evidence
fades, and a run of bad predictions wipes most of it.

**Deciding.** For each action the bot estimates the winnings against the opponent as learned, and
against a player with the baseline's habits. It moves toward the action that gains most from
the difference, if that action also looks better in itself.
The move grows with the evidence and the expected gain, and never passes 80% of the way.
It never raises more often than the baseline when there are chips to call. That includes the button's
first raise before the flop.

**Limits.** The estimate looks one action ahead and then assumes both players check and call. It does
not search the rest of the hand. A player who knows the strategy wins a lot from it, as from the
baseline, and run E rules out only a large extra loss from being misled. The strength model's
rules look like the scripted opponents' own rules, which makes those easier to read than a real player. The leaky opponents play the baseline with one planted
fault, so they are the fairer test.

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
