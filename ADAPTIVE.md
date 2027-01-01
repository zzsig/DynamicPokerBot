# Adapting to the opponent

The adapting bot starts every opponent on the baseline strategy. It keeps a model of how that player
plays, and shifts its betting only as far as the evidence supports. With nothing learned it plays
the baseline exactly.

```sh
python -m pokerbot.sessions --set tuning     # compare it with the baseline over whole sessions
python -m pokerbot.sessions --opponent maniac --sessions 8 --hands 300   # a quick look
python -m pokerbot.sessions --try cap=0.6 worthwhile=100   # compare changed settings
python -m pokerbot match --adapt             # play the scripted opponents
python -m pokerbot watch --adapt --hands 20 --opponent maniac   # see what it does
python -m pokerbot attack --adapt            # try to mislead it, then attack it
```

All results are in big blinds won per 100 hands (bb/100) with 95% ranges, at 100 big blinds and without
solving unless they say otherwise. This file keeps what was learned. The plans, pass marks and full tables of
every run are in [the long version of this file](https://github.com/zzsig/DynamicPokerBot/blob/d8d1e11/ADAPTIVE.md).

## How it works

| File | What it does |
| --- | --- |
| `pokerbot/game/public.py` | Follows the public betting and names the kind of decision a player faces. |
| `pokerbot/game/boards.py` | Strengths and showdown results for every possible hand on a board. |
| `pokerbot/adapting/calibrate.py` | Measures the baseline's own habits, where every opponent model starts. |
| `pokerbot/adapting/player_types.py` | Describes the common types of real player, from the numbers in `people.npz`. |
| `pokerbot/adapting/type_model.py` | Learns which of these types an opponent is, and which habits they have. |
| `pokerbot/adapting/leak_model.py` | Looks for a leak in otherwise strong play. |
| `pokerbot/adapting/strength_model.py` | Looks for the hand strengths at which an opponent folds and raises. |
| `pokerbot/adapting/opponent_model.py` | Uses the one of these three that predicts the opponent best. |
| `pokerbot/adapting/adaptive.py` | Turns the model into a shift away from the baseline. |
| `pokerbot/opponents/practice.py` | Opponents with a planted leak, and ones that change style. |
| `pokerbot/measuring/sessions.py` | Plays whole sessions and measures the gain. |
| `pokerbot/measuring/mislead.py` | Misleads the bot on purpose and then attacks it. |

**Learning.** After each hand the bot learns from the public betting, its own cards, and cards shown
at a showdown. It never sees folded cards. Three models learn side by side:

- **Types** compares the opponent with eight types that are common among real people, such as "raises
  often, but folds to raises", and with a strong player close to the baseline.
- **Leaks** takes the opponent for a strong player and looks for a leak: a share of their folds or raises
  that they check or call with instead, or the other way round. A leak seen in one kind of spot is
  expected in the others until they show something else. The first action of a hand is a matter of style, so
  it never counts as a leak.
- **Strength** looks for the hand strengths at which the opponent folds and raises.

The model that has predicted this opponent best is used. Types has a head start, because only it knows
something after a few hands. The other two count only while they predict better than the baseline's own
habits do. Against someone who seems strong they also have to beat strong play without a leak, because
strong players differ from each other too, and shifting for that only costs. Old evidence fades, and a run
of bad predictions wipes most of it.

**Recognizing types.** Before the first hand the opponent is close to the baseline with a chance of 25%,
and otherwise of each type as often as real people are. After every hand each type's chance grows or shrinks
by how well it explains what the opponent did, with which bet sizes, and with which cards if they were shown.

- An unknown weak player is expected to play as people usually do, and a type speaks for spots not seen yet.
  That is worth the most in the first hands.
- Each type stands for 120 sets of habits in each of ten kinds of spot. What the opponent does there shifts
  the weight between them, so the read becomes that of this one player.
- Each type is a table of how often its people fold, check or call, and bet or raise in four sizes, for 38 kinds of
  decision and every strength of hand. The tables were fitted to 330,328 hands of 3,843 real people, who
  played for small money in 2009, in Juho Kim's
  [Dataset of Poker Hand Histories](https://doi.org/10.5281/zenodo.24632964) (CC BY 4.0). Cards are unknown in most
  hands, so the fit adds up the chance of all 1,326 and finds the tables that explain all the hands best. They change smoothly
  with strength and size, and stay near the average person's where a type has few hands. People who were left out of the fit
  are foreseen better with them than with plain rates for each type (by 4.0 ± 0.5 nats per 100 hands).
  The scripts are in `type-measurements/real-hands` in the project's files.
- The strong player is described by four tables of the same form, fitted to the strategies v1 and v2 for each stack
  size, `f30` (30 groups of flop hands) and the published one. In each kind of spot they may play like any of them,
  perhaps with a leak.
- Everybody may like some bet sizes more than others. Real people have mild tastes, and hardly any uses a
  single size. A strong player may well do that, so always the same size soon speaks for a strong player.

**Trust.** The bot trusts this read as far as it doubts that the opponent is strong. Before the first hand it
does not use it at all. In large pots the trust can be lower, because someone may show a habit only while it is
cheap: for nine sizes of pots the bot compares how well the habit and strong play foresaw what the opponent did
there. A bet counts for the pot with the call in it, so an all in from a small pot is a decision about a large one.

**Deciding.** For each action the bot estimates the winnings against the opponent as learned, and against a player
with the baseline's habits (for a leak: the same strong player without it). It moves toward the action that
gains most from the difference, if that action also looks better in itself. The move grows with the trust and
the expected gain, and never passes 95% of the way. The bot never raises more often than the baseline when there
are chips to call, which includes the button's first raise.

## Settings

They are in `AdaptSettings` (`adaptive.py`), `LearningSettings` (`beliefs.py`) and `EVERY_POT`
(`opponent_model.py`). Why they are as they are:

| Setting | Why |
| --- | --- |
| `cap` 0.95, `evidence_needed` 10 | The bold settings of run F, chosen by Zachary to win more from weak players. To play the cautious ones in `pokerbot.sessions`, add `--try cap=0.8 evidence_needed=20`. |
| never more raises over a bet | Looking one action ahead overrates such raises. Without the rule the bot lost 23.3 ± 12.8 to `leaky-aggressive` (runs A to D). |
| `near_baseline` 0.25 | 0.05 would win 2.8 ± 0.7 more from weak players in 100 hands, which is too little to risk more against strong ones. |
| `strong_margin` 4, `strong_memory` 400 | A lower margin costs more against strong strategies that the bot doesn't know. No fixed margin over the baseline's own habits is enough, because every other strategy passes it in the end (run N). |
| `strong_credit` 0.02 | In a long session one of the many weak types can always bend toward a strong stranger. With 0.05 weak players were trusted with 0.67 instead of 0.82. |
| `EVERY_POT` 0.98 for the types | The chance that a habit holds in pots of every size. Real people's habits do: among 300 of them the best value was 1, and below about 0.9 did not fit (run R). |
| `EVERY_POT` 0.5 for the others | Someone who otherwise plays well may stop pretending when it gets expensive. There were too few strong players to count. |

## Running it on another strategy

```sh
python -m pokerbot.calibrate --trained FOLDER     # once for each strategy and training stage
python -m pokerbot match --adapt --trained FOLDER
python -m pokerbot match --adapt --trained FOLDER --solve
python -m pokerbot.sessions --trained FOLDER --opponents-from published
```

- The bot's own strategy comes with its habits already measured. For any other, such as `--published`, and
  whenever the code that plays the strategy changes, run `pokerbot.calibrate` first. The bot refuses to start
  if the strategy has changed since. The types and the strong tables need no new fit.
- With `--solve`, opponent models start from the habits of the stored strategy below the solving, because
  measuring a bot that solves would take hours. The solver takes both players to have reached the turn by playing
  the stored strategy, and knows neither the bot's shift nor what it has learned.
- Opponents with a planted leak play the bot's own stored strategy. So results on two strategies are only
  comparable if both use `--opponents-from published`.
- Always test against strong players with another strategy too, with `--opponents-from FOLDER`. The bot
  knows its own strategy best, so `itself` is the easiest strong player to recognize.

## How it is measured

A session is many hands in a row against one opponent. Each session is played twice with the cards swapped, by two
separate copies of the bot. All versions of the bot get the same cards, and the ranges are worked out over sessions.
"Adapting wins" or "costs" always means against the same bot without adapting.

Settings and pass marks are written down before a run, and a run needs opponents and seeds that nobody has used.
All sets in `practice.py` and all strong strategies named here are used up, so a new setting needs new ones.

## Where it stands

The present bot, over 300 hands:

| Opponent | What adapting does | From |
| --- | --- | --- |
| The usual casual player | wins 6.7 ± 4.0 more (33.6 instead of 26.9) | [WEAK-PLAYERS.md](WEAK-PLAYERS.md) |
| Nine kinds of weak player | wins 9.1 ± 4.7 more (39.7 instead of 30.6) | the same |
| Eight people with unusual habits | wins 23.6 ± 7.5 more (62.7 instead of 39.1) | the same |
| Four strong players it had never met | costs 2.2 ± 1.5, and 6.9 ± 5.1 in the first 75 deals | run S |
| Two of those, after the first 250 deals | costs nothing (+0.5 ± 1.2) | run S |
| `leaky-calls`, a strong player who calls too much | wins 618 ± 38 more | run S |
| Six strong players with a smaller leak | wins 6.7 ± 3.4 more, nearly all from `leaky-tightens-up` | run S |
| `leaky-passive`, a strong player who seldom raises | costs 1.1 ± 5.2, and 4.0 ± 2.4 over 500 sessions of earlier versions | runs P to S |
| Slumbot, 10,000 hands | costs 2.0 ± 4.2 | [MEASUREMENTS.md](MEASUREMENTS.md) |

The weak players' rows were measured with the types of run H. The tables of run M then won 4.9 ± 2.7 more from new
weak players, runs N, P and S changed nothing there that could be seen, and run R cost 1.9 ± 0.7.

## Known weaknesses

- **A strong stranger costs something at first.** Before it has seen enough, the bot can't tell a strong player from a weak
  one. It costs most if the stranger's strategy is really different from the four tables.
- **Faked types.** Someone who plays like a whole type of weak player in small pots and well in big ones is believed.
  A faked `station` in pots of up to 20 big blinds costs 16.5 ± 6.2, the largest known hole, and needs no knowledge of
  the bot. Someone who only calls too much in small pots costs at most 7.1 ± 5.8, where it was 22 to 77 before run R.
- **An attacker who knows the bot exactly** and never makes a mistake wins up to 37 ± 22 more on the river after
  showing a false habit (`nit`, in pots of up to 10 big blinds), and 63 ± 26 from the bot that solves against habits
  (run R, with the habits of [FULL-BOT.md](FULL-BOT.md)). Runs E and I, whose attackers look one action ahead, saw no cost.
- **Leaks that depend on the hand** are found only if they are large. Whoever folds or bluffs too much only with weak hands
  is not punished.
- **Scripts that ignore their cards** pay less than they could, because the leak model expects sensible cards
  behind a bet. People modelled on real ones show no such price.
- The estimate looks one action ahead and then takes both players to check and call.
- Half of the very aggressive weak players (`maniac`) were taken for strong in run M.
- Everything about types comes from online players of 2009 with about 100 big blinds.

## The runs

Runs A to F shaped how the bot shifts its play, G to K how it recognizes weak players, and L to S how it avoids
losing to strong players and to faked habits.

| Run | What it tried | Result |
| --- | --- | --- |
| A, B | The first version, 12 opponents | +105.0 ± 7.5 on average, but lost 23.3 ± 12.8 to `leaky-aggressive`, who raises too much. |
| C | No extra raises over a bet | All marks met: +6.0 ± 3.9 from seven strong players with one leak, +31.7 ± 3.2 from all eleven. |
| D | Letting the button open more hands | Won nothing (-0.4 ± 0.9), so the rule covers that raise too. Adapting gained -2.3 ± 3.3 on six other near-GTO players, so run C's gain on them was not confirmed. |
| E | Misleading the bot for 75 deals, then attacking it | Average cost -6.0 ± 35.6, so only a large loss is ruled out. |
| F | Bolder settings | +11.0 ± 2.2 over the old ones, +14.4 ± 2.6 on the strategies for each stack size and +6.9 ± 1.6 on the published one, nearly all from simple players. An attacker who knows the bot wins 21.9 ± 17.4 more. |
| G | Eight hand-made types of weak player | +21.2 ± 4.9 over the version before, and +29.2 ± 12.1 in the first 50 hands. |
| H | Types counted from real people | +17.1 ± 3.7 over the version before the types, and +17.2 ± 9.2 from the casual player. On corrected test players +20.9 ± 6.0. |
| I | Misleading the bot with types | Cost no more than before (-4.8 ± 13.7). |
| J | Tables of what people do with each hand | Missed: -3.8 ± 2.7. They foresee people better, but allowed too little spread for unusual ones. |
| K | Wider spread | +8.0 ± 2.4 from weak players, but missed: cost 3.0 ± 1.5 against the bot's own strategy. Detailed weak types imitated strong play better than the rates that stood for it. |
| L | A table for the strong player too, `strong_margin` | Missed: cost 4.1 ± 2.9 against the published strategy, which it did not know. |
| M | Four strong tables, `strong_credit` | All marks met: +4.9 ± 2.7 from weak players, and five strong strategies cost 1.4 ± 0.7 instead of 6.7 ± 1.4. |
| N | A model has to beat strong play without a leak | `big`, with larger bets, costs 2.7 ± 1.8 instead of 18.1 ± 5.5. Price: 167 ± 38 less from `leaky-calls`. |
| O | Leaks instead of habits | Missed against `big` (-5.7 ± 2.9): the first action of a hand looked like a leak. |
| P | That action counts as style | All marks met: `leaky-passive` +0.6 ± 3.7 instead of -29.0 ± 4.9, seven strong strategies cost 0.4 ± 0.5, and adapting wins 646 ± 37 more from `leaky-calls`. Two strong strategies that nobody had used cost 0.8 ± 1.0 and 3.2 ± 2.3. |
| Q | Trust by the size of the pot | Repaired faked leaks, but missed: 2.0 ± 2.2 less from weak players, and all ins from small pots stayed wrong. |
| R | A bet counts for the pot in which it is answered, 0.98 for the types | Faked calling in pots up to 20 and 40 big blinds is 47.6 ± 7.8 and 85.4 ± 9.1 better. Weak players pay 1.9 ± 0.7 less. Three smaller marks missed. |
| S | Tastes for bet sizes | Slumbot had been taken for a weak player because it nearly always bets half the pot. Four unseen strong players cost 2.2 ± 1.5 instead of 5.0 ± 2.3, weak players pay the same. Faked types cost 1.9 ± 1.0 more, so one mark was missed. |

**Lessons**

- Test against several strong strategies that the bot doesn't know. Playing only its own hid losses of 5 to 20.
- How often someone folds or calls depends on the hands they still hold. Correcting those rates street by street takes one
  habit for several mistakes, and then shifts the wrong way (`leaky-passive` before run P).
- A read that finds more real leaks also believes more faked ones, so test it against false habits with several pot
  limits before it is merged.

**Tried and not kept**

- Sixteen types instead of eight (+0.28 ± 0.17 nats per 100 hands, at twice the cost); traits that a person has in all spots
  (+0.16 ± 0.21, ten times slower); the size of raises before the flop as a sign of the type (-0.3 ± 0.3).
- Counting each decision three times, a larger head start or shorter memory for types, and raising over bets more often
  once a weak type is recognized: no clear difference.
- More strong tables, for `big`, `small`, `100bb-v1` or strategies with one bet size: other strangers were hardly
  recognized better, and some weak players then looked strong.
- Learning the rates separately for each strength of hand, or against what the player's likely hands would do: still lost 40 to
  70 to `leaky-passive`.
- More tables, or a price for each explained decision, in the leak model: fewer false leaks, but real ones are missed too.
