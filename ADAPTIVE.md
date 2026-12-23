# Adapting to the opponent

The adapting bot starts every opponent on the baseline strategy. It keeps a model of how that player
plays, and shifts its betting only as far as the evidence supports. With nothing learned it plays
the baseline exactly.

```sh
python -m pokerbot.calibrate                 # once, and again whenever the baseline changes
python -m pokerbot.sessions --set tuning     # compare it with the baseline over whole sessions
python -m pokerbot.sessions --opponent maniac --sessions 8 --hands 300   # a quick look
```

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

**Limits.** The estimate looks one action ahead and then assumes both players check and call. It does
not search the rest of the hand. How much a player who knows the method could win
from it has not been measured. The strength model's rules look like the scripted opponents' own rules, which makes
those easier to read than a real player. The leaky opponents play the baseline with one planted
fault, so they are the fairer test.

## How it is measured

A session is many hands in a row against one opponent. Each session is played twice with the cards
swapped, by two separate copies of the bot, so neither sees a deal twice. All players get the same
cards. The 95% ranges are worked out over sessions. Three comparisons separate adapting from luck
and from faults of the baseline:

- **baseline:** the same bot without adapting.
- **wrong-model:** does not learn, and uses a model of a different opponent.
- **average-model:** does not learn, and uses one model of all the tuning opponents together.

The baseline has known faults, so a gain over it alone could be a repair that has nothing to do with
the opponent. A gain over the other two shows that reading the right player matters.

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
