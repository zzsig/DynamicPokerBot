# Measuring the bot

bb/100 means big blinds won per 100 hands. Every result is reported, good or bad.

Two things have changed since the first two rounds. The `strong` and `call` settings of `--thin-raises` were
removed, so repeating their runs needs commit 52d04b4. And all-ins with one or two cards to come are
now averaged over every possible board instead of 500 random ones, which moves results for the same
seed by a little, but not on average.

## Our own strategy, the default since 24 December 2026

The bot now plays a strategy that we trained ourselves (11.7 billion deals) and works out the turn and
river while playing. The parts of this file below are about the published strategy, which was the default
before and which `--published` still plays.

**The change is mostly about safety.** Looked up without solving, ours is about as good as the published
one head to head, and much harder to attack from the turn on. With solving, that attacker found no way to
win at 20, 50, 75 or 100 big blinds ([SOLVING.md](SOLVING.md)). The attacker who starts before the flop
with shared sizes wins a lot from both, and no difference shows.

| Measured without solving, bb/100 | Ours | Published |
| --- | --- | --- |
| Head to head, 100 bb each, two runs | +4.2 ± 3.8 and +3.2 ± 2.7 | |
| Head to head, 75 bb each | -2.0 ± 7.9 | |
| Head to head, 50 bb each | -3.4 ± 6.1 | |
| Head to head, 20 bb each | -0.5 ± 3.0 | |
| Attacker from the turn wins | 52.6 ± 22.6 | 309.1 ± 24.1 |
| Attacker from the turn wins, shared sizes | 101.9 ± 37.6 | 371.1 ± 62 |
| Attacker from before the flop wins | 12.1 ± 15.7 | 49.5 ± 20.0 |
| Attacker from before the flop wins, shared sizes | 86.0 ± 28.9 | 102.8, on fewer hands (change on the same deals +0.7 ± 53.7) |

Ours beat all 12 scripted opponents, where the published one lost to three. It won 95 more from
`calls-too-much` but 153 less from `random` and 109 less from `maniac`, and on average no more than the
published one (-1.1 ± 3.4). Winning more from weak players is the job of the adapting part.

The runs at 100 big blinds used seeds 2026, 2027 and 3101, and are kept with the project's files in
`slumbot-run2`. The ones with shorter stacks used seed 2037, 80,000 hands each, on commit 14c2f7e, and are
in `default-strategy/short-stacks`.

## Verdict on the published strategy

**The bot plays correctly, but it is not close to unbeatable.** The default version (`keep`) missed its
pass mark: over 100,000 hands each, it beat 7 of 12 scripted opponents, lost to 3 and was too close to
call against 2. An attacker that knows its strategy wins 309 ± 24 bb/100, about four times
what folding every hand would lose.

`keep` stays the default, because neither candidate met the rule set before round two. The rule's
limits were not all useful, though. See "What decided it" below.

The bot is usable as the starting strategy for building and testing the adaptive part. It is not a
safe strategy to fall back on, so gains there should be measured against this bot, not assumed.

## First round

These ran on commit 5840515 with seed 2026. "Rule off" is today's `--thin-raises keep`. "Rule on" is
nearly today's `call`, but left rows borrowed from similar hands or sizes alone. The rule and its
limit of 3,000 visits were chosen after seeing results against some of these same opponents.

| Opponent | Rule off | Rule on | Change on the same deals |
| --- | --- | --- | --- |
| always-all-in | +193.0 ± 7.6 | +193.0 ± 7.6 | 0 |
| random | +344.8 ± 14.4 | +334.8 ± 14.5 | -9.9 ± 4.1 |
| always-calls | +256.7 ± 9.5 | +256.7 ± 9.5 | 0 |
| calls-too-much | **-69.6 ± 8.7** | +9.7 ± 6.8 | +79.3 ± 6.4 |
| folds-too-much | +15.3 ± 3.7 | +29.1 ± 2.9 | +13.8 ± 3.2 |
| tight-aggressive | **-7.9 ± 6.6** | +5.4 ± 6.0 | +13.3 ± 5.6 |
| maniac | +161.5 ± 11.7 | +127.7 ± 12.8 | -33.8 ± 12.9 |
| the published original | +8.4 ± 6.2 | +7.5 ± 5.6 | -0.8 ± 6.9 |
| rule on against rule off | | -1.5 ± 5.6 | |

That is 100,000 hands for each scripted opponent and 200,000 for each of the last two rows. The bot
missed its pass mark, which was to beat every scripted opponent with the whole 95% range above zero.

## Plan for the second round

This section was written before any of these runs. The rule almost stops the bot from raising over bets on the turn
and river, so `strong`, a narrower version, is now a second candidate.

- **New opponents:** 100,000 hands against each of `bets-often`, `traps`, `bets-big`, `bets-small`
  and `solid`, with `keep`, `strong` and `call`, seed 2027. The bot has never played them.
- **Earlier opponents:** `strong` on the same hands as the first round, seed 2026.
- **Head to head:** 200,000 hands of `strong` against `keep`, seed 2027.
- **Attacker:** 20,000 hands on every street for all three, and from the turn for `keep` and
  `strong`, seed 2027. With bet sizes the strategy does not know, 3,000 hands for `keep` and
  `strong`. It is slow, and its range of about ± 60 can only show a large weakness. The result is a
  lower bound on what the bot can lose. Folding every hand would lose 75 bb/100.

`keep` stays the default unless a candidate meets all of these, on the same deals as `keep`:

1. Its average change over the five new opponents is above zero with 95% confidence.
2. It is not clearly worse in any test, the attacker's and the earlier opponents included. Clearly
   worse means the whole 95% range of the change is below -5 bb/100.
3. The attacker does not win over 20 bb/100 more against it, by the best estimate, on every street.

If both meet them, the one with the larger average change wins.

## Second round

These ran on commit 52d04b4. "Change" compares with `keep` on the same deals.

### New opponents (seed 2027, 100,000 hands each)

| Opponent | `keep` | `strong` | Change | `call` | Change |
| --- | --- | --- | --- | --- | --- |
| bets-often | +38.4 ± 4.8 | +30.7 ± 3.9 | -7.7 ± 4.1 | +29.1 ± 3.5 | -9.3 ± 4.3 |
| traps | **-24.2 ± 5.6** | -2.4 ± 4.9 | +21.7 ± 2.8 | +1.7 ± 4.7 | +25.9 ± 3.2 |
| bets-big | +11.1 ± 6.7 | +26.7 ± 6.7 | +15.6 ± 6.0 | +15.5 ± 6.5 | +4.4 ± 6.4 |
| bets-small | +6.8 ± 10.5 | +112.6 ± 8.3 | +105.8 ± 10.2 | +15.6 ± 6.0 | +8.8 ± 10.3 |
| solid | -2.4 ± 9.5 | +70.5 ± 8.5 | +72.9 ± 8.7 | +18.6 ± 7.3 | +21.0 ± 9.1 |
| Average change | | | +41.7 ± 3.8 | | +10.1 ± 3.8 |

Four of these five use the same simple style as the earlier opponents with other settings, so they are
only partly new.

### Earlier opponents (seed 2026, 100,000 hands each, 200,000 for the original)

| Opponent | `keep` | `strong` | Change |
| --- | --- | --- | --- |
| always-all-in | +193.0 ± 7.6 | +193.0 ± 7.6 | 0 |
| random | +344.8 ± 14.4 | +292.7 ± 14.5 | **-52.1 ± 7.9** |
| always-calls | +256.7 ± 9.5 | +256.7 ± 9.5 | 0 |
| calls-too-much | **-69.6 ± 8.7** | +20.9 ± 6.9 | +90.5 ± 6.0 |
| folds-too-much | +15.3 ± 3.7 | +35.6 ± 3.0 | +20.2 ± 3.2 |
| tight-aggressive | **-7.9 ± 6.6** | +30.3 ± 6.0 | +38.2 ± 5.9 |
| maniac | +161.5 ± 11.7 | +170.2 ± 13.0 | +8.7 ± 12.3 |
| the published original | +8.4 ± 6.2 | +31.3 ± 5.7 | +23.0 ± 6.5 |

Head to head, `strong` beat `keep` by 25.4 ± 5.6 over 200,000 hands (seed 2027).

### Attacker (seed 2027)

These are the attacker's winnings, so lower is better for the bot.

| Attack | `keep` | `strong` | Change | `call` | Change |
| --- | --- | --- | --- | --- | --- |
| On every street, 20,000 hands | 49.5 ± 20.0 | 192.6 ± 18.7 | **+143.0 ± 23.0** | 180.5 ± 16.8 | **+130.9 ± 21.8** |
| From the turn, 20,000 hands | 309.1 ± 24.1 | 280.2 ± 21.4 | -28.9 ± 20.5 | | |
| Unknown sizes, 3,000 hands | 97.2 ± 51.6 | 258.2 ± 47.9 | **+161.0 ± 59.9** | | |

### What decided it

- **`strong`** met the first condition but failed the other two. It is clearly worse against `random`
  and against two of the three attacks, and the attack on every street won 143 bb/100 more.
- **`call`** met the first condition and failed the other two on the attack on every street. The first
  version of this rule was also clearly worse against `maniac` in round one.

One caution about the rule itself: what the bot can lose is at least what the *best* attack wins. That
is the attack from the turn, where `strong` did slightly better than `keep` (280 against 309). So these
runs do not show that `keep` is safer overall. `strong` did better in most matches, but it is easier
for some attacks to read, probably because it no longer bluffs when it raises in those spots.

## Shorter stacks and whole games

These ran on commit 5149ff8 with seed 2051. The runs at 75 big blinds were added after the review, on
commit df900ad with the changes that became bfd6c67. The raw results are in the project's shared
folder `stack-measurements`, with the commands in `run.sh`.

**The bot can play every stack from 1 to 100 big blinds, but above 10 and below 100 it uses a
stopgap.** The strategy never trained for those stacks. With 25 to 75 big blinds each, the bot clearly
loses to `solid`, to `bets-small` at 25, to `traps` at 50 and 75, and to `calls-too-much` at 75. In whole games it did better than even
against 11 of 12 scripted opponents, and it was too close to call against `bets-big`.

| Opponent | 10 bb each | 25 bb each | 50 bb each | 75 bb each | Games won | Half of the games within |
| --- | --- | --- | --- | --- | --- | --- |
| always-all-in | +33.4 ± 2.1 | +21.1 ± 5.2 | +58.3 ± 9.1 | +94.5 ± 12.6 | 63.5% ± 6.6 | 9 |
| random | +52.3 ± 3.1 | +140.4 ± 9.7 | +173.7 ± 16.9 | +265.3 ± 24.2 | 78.0% ± 4.4 | 18 |
| always-calls | +63.4 ± 5.2 | +176.5 ± 12.3 | +291.0 ± 20.8 | +327.5 ± 26.1 | 83.5% ± 5.2 | 9 |
| calls-too-much | -3.2 ± 3.6 | -7.1 ± 8.8 | -8.6 ± 14.0 | **-32.9 ± 18.3** | 66.5% ± 7.3 | 30 |
| folds-too-much | +34.7 ± 1.3 | +34.7 ± 2.8 | +28.1 ± 4.7 | +21.4 ± 6.6 | 91.0% ± 3.7 | 221 |
| tight-aggressive | +13.9 ± 2.0 | +13.1 ± 4.5 | +4.3 ± 7.7 | -5.0 ± 10.8 | 65.0% ± 6.8 | 57 |
| bets-often | +32.8 ± 2.6 | +33.2 ± 5.3 | +30.2 ± 7.9 | +30.2 ± 9.7 | 70.0% ± 5.3 | 114 |
| traps | -0.1 ± 2.8 | -5.5 ± 6.7 | **-10.8 ± 9.9** | **-21.7 ± 12.3** | 67.5% ± 5.2 | 68 |
| bets-big | +14.0 ± 2.1 | +16.5 ± 5.2 | +15.6 ± 8.4 | +12.1 ± 11.3 | 55.5% ± 6.5 | 46 |
| bets-small | -0.7 ± 2.3 | **-7.0 ± 6.3** | +1.0 ± 11.4 | +7.8 ± 16.8 | 56.5% ± 6.1 | 18 |
| solid | +0.1 ± 2.5 | **-9.3 ± 6.4** | **-18.1 ± 11.1** | **-29.2 ± 16.0** | 57.5% ± 7.2 | 23 |
| maniac | -2.2 ± 2.5 | -0.5 ± 7.4 | +50.1 ± 13.4 | +93.3 ± 18.9 | 59.5% ± 6.9 | 12 |
| itself | +0.0 ± 0.1 | +1.5 ± 5.9 | +3.6 ± 10.7 | +2.4 ± 14.6 | 50.0% ± 6.9 | 23 |
| the published original | +0.0 ± 0.1 | +15.8 ± 6.4 | +33.0 ± 11.6 | +20.1 ± 14.9 |  |  |

The first four columns are bb/100 over 20,000 hands without adapting. Bold means that the bot clearly
loses. The whole games start with 100 big blinds each and use the adapting bot, in 40 sessions of 5
games. The last column is in hands. An equally good player would win 50%.

In those games 64 to 84% of the hands were played with more than 50 big blinds at stake, depending
on the opponent. At most 8% were played with 10 or fewer.

An attacker that knows the strategy wins this much, over 2,000 hands each:

| Stack | Attacking from before the flop | Attacking from the turn |
| --- | --- | --- |
| 5 bb | +4.2 ± 4.6 | |
| 10 bb | +25.5 ± 7.5 | |
| 20 bb | +49.4 ± 15.6 | +61.1 ± 23.1 |
| 35 bb | +27.0 ± 24.3 | +133.1 ± 34.0 |
| 50 bb | +31.4 ± 30.3 | +184.5 ± 41.6 |
| 75 bb | | +205.3 ± 53.3 |

At 100 big blinds the attack from the turn wins 309 ± 24. So the weakness of the strategy itself is
still there with shorter stacks, but less can be lost to it.

### How the settings were chosen

On seed 7, all in or fold was better than the fitted strategy at 3 and 6 big blinds (by 12.8 ± 0.6 and
10.8 ± 1.1) and at 10 (3.7 ± 1.7), and made no clear difference at 15 and 20. Turning a bet into an
all-in at 40% of the stack did better than at 70% below 15 big blinds and was not clearly different
from 25%. A first run on seed 2050 then showed a loss of 6.4 ± 5.0 to `always-all-in` at 25 big blinds.
So the big blind now answers an all-in with the solved range at any stack below 100. On the new hands
above, the bot wins 21.1 ± 5.2 there.

That the bot learns and adapts only with at least 50 big blinds at stake is a judgement. Other limits
were not tested.
