# Measuring the bot

bb/100 means big blinds won per 100 hands. Every result is reported, good or bad.

Two things have changed since the first two rounds. The `strong` and `call` settings of `--thin-raises` were
removed, so repeating their runs needs commit 52d04b4. And all-ins with one or two cards to come are
now averaged over every possible board instead of 500 random ones, which moves results for the same
seed by a little, but not on average.

## The default since 24 December 2026

The bot now plays strategies that we trained ourselves, one for each of eleven stack sizes from 3 to 100 big
blinds, and works out the turn and river while playing. On the page for playing, chips carry over, so hands
are played for any stack. Each hand uses the nearest size.

Since 25 December they are `stack-sizes-v2`, the same sizes trained again with a faster way of training (see
"Every stack size trained again" below). The results in this section are from the first ones, `stack-sizes-v1`.

They were chosen over two others that were trained for 100 big blinds only and fitted to smaller stacks: the
long-trained strategy of the next section, and one with 30 groups of hands on every flop. Head to head,
with solving for both, the stack sizes win this much in bb/100:

| Stack | Against the long-trained strategy | Against the 30 groups |
| --- | --- | --- |
| 20 bb | +17.0 ± 6.0 | +9.4 ± 6.2 |
| 50 bb | +25.6 ± 10.7 | -0.8 ± 12.7 |
| 75 bb | +9.1 ± 14.2 | +10.2 ± 15.7 |
| 100 bb | +18.7 ± 16.5 | +8.3 ± 18.9 |

Against the 30 groups only the win at 20 big blinds is clear. Without solving, the stack sizes also win clearly
at 50 and 75.

With solving, an attacker from before the flop who knows the bot's play did not win against them at any of
these stacks. It won against both others at 20 big blinds, and against the long-trained one at 50 as well. All
results of the stack sizes, also against the published strategy that was the default before, are in
"Strategies trained for each stack size" below. The comparison with the 30 groups is kept with the project's
files, in `better-start-research/solving-test`.

**Weak spots stay.** Looked up without solving, the attacker from the turn wins 83 ± 46 from them at 100 big
blinds, and an opponent who is perfect from the flop on wins 106. With solving, the attacker from the turn did
not win at 20, 50, 75 or 100 big blinds ([SOLVING.md](SOLVING.md)). Mistakes on the flop stay.

## Against Slumbot, next to GTO Wizard

GTO Wizard's public test closed on 18 December 2026, so the bot could not play it. Both have played
[Slumbot](https://slumbot.com), a strong bot and the 2018 champion of the yearly computer poker competition. The
bot played two matches of 10,000 hands there, with 200 big blinds and stacks that start over in every hand. Both
lengths were fixed before the first hand. Between the matches came pull requests 39 (trust by the size of the pot) and
40 (strong players who like one size of bets). The second one repairs what the first match had shown.

| Against Slumbot, bb/100 | First match, 27 December 2026 | Second match, 31 December 2026 |
| --- | --- | --- |
| **This bot**, as on the page for playing (turn and river solved, adapting) | -13.9 ± 10.9 | **-1.0 ± 10.0** |
| This bot, if it had not adapted (from the same hands) | -2.7 ± 9.6 | +1.0 ± 9.3 |
| What the adapting changed | -11.3 ± 8.7 | -2.0 ± 4.2 |
| Chips alone | -20.0 ± 32.5 | -14.2 ± 33.4 |

GTO Wizard's AI won 19.4 from Slumbot in 2022, with a standard deviation of 4.1, over 150,000 hands
([paper](https://arxiv.org/abs/2603.23660)). The first three rows have most of the luck taken out (`pokerbot/aivat.py`),
and all ranges are 95%.

**The second match has no clear winner, but a loss of up to 11 is still possible, and it is not proven that the
repair did it.** The plan had two marks, and neither is decided:

1. *Adapting costs less than 5.* It cost 2.0, but its range goes down to 6.1.
2. *The repair helps against Slumbot.* This compares both bots on the same hands of the first match, each hand counted
   by how much more or less often the new bot would have bet that way. The new bot would have won 8.0 ± 8.0 more. The
   range starts at -0.02, and all of it had to be above 0. The fault was also found on those hands, so they are not
   independent. The plain difference of the matches is +13.0 ± 14.8.

The old bot on the hands of the *second* match would have won 12.6 ± 6.3 less than the new one. That does not count for
the mark. The old bot sometimes goes all in into a tiny pot and the new one hardly ever does, so such hands are missing
there. That probably favours the new bot a little: in the first match, the 187 hands with a bet above eight times the
pot added 1.8 ± 4.1 bb/100 to the old bot's result.

The second mark was changed for this reason on the reviewer's advice, after 284 hands and before any score of the second
match had been looked at. But the reviewer had already seen how the new bot does on 658 hands of the first match, +24 ±
32 over the old one, when proposing it.

**What the bot takes Slumbot for.** In the first match it was a weak player who "raises often, but folds to raises",
from about hand 30 to the end. The reason was the size of Slumbot's bets: when it raised last before the flop and then
bets on it, it bets about half the pot in 98% of the cases. The bot expected strong players to choose that size in about
40%, and this type of weak player in 76 to 90%. In the second match it still starts with that mistake, but after about
400 hands it sees a strong player, and keeps to that. It then adapts to single habits in which Slumbot differs from the
bot's own strategy, and they are real: Slumbot folds 20% of its hands to a raise before the flop, not 29%, and it raises
90% when it acts first before the flop, not 69%. In the first 100 hands adapting cost 124 ± 87, and in the last 9,000 it
cost 1.6 ± 3.0. These two were looked at afterwards, and the first is a single start.

**What this does not say.** The distance to GTO Wizard is about 20 bb/100 now, after 33, but results against the same
opponent don't add up exactly, so this is not what the bot would lose against GTO Wizard. Slumbot may also have changed
since 2022. And the strategy for 200 big blinds was trained for these matches (400,000 boards). It is not part of the
default download, which ends at 100.

"If it had not adapted" counts each hand by how much more or less often plain play would have bet that way. These counts
have to be 1 on average. They are 0.999 ± 0.005 in the first match and 1.000 ± 0.002 in the second, 1.000 ± 0.004 for
the new bot on the first match's hands, and 0.998 ± 0.008 for the old bot on the second's. In the first match this way
of looking at the hands was added after 97 of them.

In blocks of 1,000 hands:

| | Score | What the adapting changed |
| --- | --- | --- |
| First match | +1, -40, +10, -17, +3, -28, -8, -4, -39, -18 | -1, -15, 0, -24, -2, +7, -31, -7, -24, -17 |
| Second match | -2, +5, +4, -14, 0, +7, -14, +16, -5, -6 | -5, +1, +3, 0, -6, -1, -16, +1, +3, +2 |

The first match was played by commits 9e1f527 (93 hands) and 19c36cb, with the bot of main 32555ac, and scored by
c155a18. One more hand was cut off when the machine restarted. The second was played and scored by 334fcaa, and no hand
was cut off. The hands, scores and both plans, written before each match, are kept with the project's files in
`slumbot-match`.

## Our long-trained strategy for 100 big blinds

This one is not the default, but later results are compared with it. It was trained for 100 big blinds only,
on 11.7 billion deals. "Published" is the strategy that others published, which was the default before and
which `--published` still plays.

**Its gain over the published one is mostly safety.** Looked up without solving, it is about as good head to
head, and much harder to attack from the turn on. With solving, that attacker found no way to win at 20, 50,
75 or 100 big blinds ([SOLVING.md](SOLVING.md)). The attacker who starts before the flop with shared sizes
wins a lot from both, and no difference shows.

| Measured without solving, bb/100 | Long-trained | Published |
| --- | --- | --- |
| Head to head, 100 bb each, two runs | +4.2 ± 3.8 and +3.2 ± 2.7 | |
| Head to head, 75 bb each | -2.0 ± 7.9 | |
| Head to head, 50 bb each | -3.4 ± 6.1 | |
| Head to head, 20 bb each | -0.5 ± 3.0 | |
| Attacker from the turn wins | 52.6 ± 22.6 | 309.1 ± 24.1 |
| Attacker from the turn wins, shared sizes | 101.9 ± 37.6 | 371.1 ± 62 |
| Attacker from before the flop wins | 12.1 ± 15.7 | 49.5 ± 20.0 |
| Attacker from before the flop wins, shared sizes | 86.0 ± 28.9 | 102.8, on fewer hands (change on the same deals +0.7 ± 53.7) |

It beat all 12 scripted opponents, where the published one lost to three. It won 95 more from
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

## Strategies trained for each stack size

These tests compare strategies that were trained for 3, 5, 7, 10, 14, 20, 28, 40, 60, 75 and 100 big
blinds (`pokerbot/depths.py`) with the stopgap above, which fits the published strategy to a shorter
stack. Each hand uses the nearest size. The tests ran on commit 0c2c633 with seeds from 4000 on, which
were not used while the training was set up. The strategies, raw results and scripts are in the
project's shared folder `stack-sizes`.

**The trained sizes beat the stopgap at every tested stack from 6 to 87 big blinds, and from 20 big
blinds on the attack from the turn wins much less from them.** At 5 big blinds or less there is no
difference, and at 100 it is not clear. Against scripted opponents they are not clearly better on
average.

Head to head, in bb/100 over 40,000 hands for each stack:

| Stack | Trained sizes win | Stack | Trained sizes win |
| --- | --- | --- | --- |
| 3.5 bb | +0.0 ± 0.0 | 24 bb | +17.1 ± 4.3 |
| 5 bb | -0.0 ± 0.1 | 28 bb | +10.2 ± 4.9 |
| 6 bb | +1.1 ± 0.6 | 34 bb | +9.7 ± 5.7 |
| 7 bb | +2.3 ± 0.7 | 40 bb | +18.5 ± 6.3 |
| 8.5 bb | +4.5 ± 1.3 | 49 bb | +18.0 ± 7.4 |
| 10 bb | +6.8 ± 1.4 | 60 bb | +14.6 ± 8.7 |
| 12 bb | +15.9 ± 2.4 | 67 bb | +23.6 ± 9.6 |
| 14 bb | +14.6 ± 2.8 | 75 bb | +10.5 ± 10.0 |
| 17 bb | +15.9 ± 3.4 | 87 bb | +12.8 ± 11.1 |
| 20 bb | +16.6 ± 3.8 | 100 bb | +9.9 ± 12.6 |

In whole games against the stopgap, 3,000 for each start:

| Start | Trained sizes win | An equal player would win |
| --- | --- | --- |
| 100 bb each | 55.6% ± 1.8 | 50% |
| 50 bb each | 52.8% ± 1.8 | 50% |
| 30 bb against 170 | 18.7% ± 1.4 | 15% |
| 170 bb against 30 | 87.0% ± 1.2 | 85% |

An attacker that knows the strategy wins this much, over 2,000 hands against the stopgap and 4,000
against the trained sizes. Below zero, this attack found no way to win:

| Stack | Before the flop: stopgap | Trained | From the turn: stopgap | Trained |
| --- | --- | --- | --- | --- |
| 10 bb | +12.2 ± 7.9 | -5.5 ± 5.8 | -19.0 ± 11.3 | -27.3 ± 8.6 |
| 20 bb | +22.0 ± 16.4 | -14.3 ± 10.8 | +24.8 ± 23.7 | -20.5 ± 16.3 |
| 28 bb | +33.2 ± 20.8 | +2.4 ± 13.9 | +107.9 ± 26.9 | -8.7 ± 21.4 |
| 40 bb | +2.5 ± 26.4 | -4.9 ± 20.1 | +104.3 ± 36.4 | +6.4 ± 27.2 |
| 60 bb | +13.5 ± 33.7 | +0.1 ± 29.6 | +138.1 ± 44.1 | +29.3 ± 36.9 |
| 75 bb | -17.3 ± 41.6 | -14.5 ± 35.1 | +233.8 ± 54.9 | +37.9 ± 40.6 |
| 100 bb | +46.9 ± 69.9 | -10.4 ± 44.1 | +341.7 ± 79.9 | +82.8 ± 46.2 |

Against scripted opponents, over 10,000 hands each. "Change" compares with the stopgap on the same cards:

| Opponent | 20 bb | Change | 40 bb | Change | 75 bb | Change |
| --- | --- | --- | --- | --- | --- | --- |
| always-all-in | +36.2 ± 6.1 | +16.1 ± 4.8 | +71.3 ± 10.9 | +38.8 ± 6.8 | +145.3 ± 19.6 | +56.6 ± 12.2 |
| random | +75.2 ± 11.3 | -28.1 ± 14.0 | +131.2 ± 19.8 | -3.3 ± 23.4 | +152.2 ± 31.1 | -92.5 ± 38.6 |
| always-calls | +131.5 ± 12.6 | -23.4 ± 16.5 | +191.8 ± 22.1 | -91.2 ± 27.8 | +215.9 ± 31.8 | -112.3 ± 38.8 |
| calls-too-much | +17.1 ± 9.2 | +17.4 ± 11.5 | +16.0 ± 16.0 | -1.7 ± 19.0 | -7.7 ± 22.8 | +1.3 ± 28.9 |
| folds-too-much | +38.3 ± 3.9 | +1.5 ± 4.1 | +34.6 ± 5.7 | +5.0 ± 6.0 | +44.5 ± 8.2 | +28.1 ± 10.4 |
| tight-aggressive | +19.0 ± 6.3 | +4.3 ± 7.0 | +8.3 ± 10.1 | +4.3 ± 11.2 | +13.8 ± 14.7 | +5.8 ± 18.8 |
| bets-often | +29.8 ± 6.9 | -3.8 ± 8.5 | +34.9 ± 9.8 | -8.2 ± 12.2 | +29.6 ± 12.8 | -1.8 ± 15.5 |
| traps | +11.7 ± 7.4 | +7.0 ± 8.6 | +12.4 ± 11.7 | +19.4 ± 13.1 | +8.1 ± 16.1 | +19.8 ± 18.5 |
| bets-big | +22.3 ± 6.8 | +4.8 ± 7.8 | +20.5 ± 10.9 | +8.3 ± 12.3 | +27.5 ± 15.3 | +7.1 ± 18.8 |
| bets-small | +2.4 ± 7.5 | +12.4 ± 9.5 | +7.8 ± 13.0 | +13.3 ± 16.3 | +10.4 ± 20.4 | +7.7 ± 27.2 |
| solid | +3.9 ± 7.5 | +9.2 ± 9.4 | +1.5 ± 13.4 | +8.9 ± 16.2 | +26.6 ± 20.9 | +17.7 ± 27.3 |
| maniac | +15.8 ± 8.9 | +10.8 ± 11.0 | +24.5 ± 16.4 | -2.6 ± 20.1 | +52.9 ± 27.8 | -50.4 ± 32.5 |

The average change over all twelve is +2.4 ± 4.5, -0.7 ± 6.8 and -9.4 ± 10.2. The trained sizes win
clearly less from `always-calls`, and at 75 big blinds also from `random` and `maniac`.

At most 0.9% of the flop decisions in the head to head matches found no trained row and used the simple
rule (0.9% at 5 big blinds, at most 0.3% elsewhere).

### Against our long-trained strategy

These tests play the trained sizes against "Our long-trained strategy for 100 big blinds" above, fitted to
shorter stacks, over 60,000 hands without solving. The next column is what solving for both adds, over 2,500
deals played in both positions, and the last is the sum. Seeds are 4500 to 4503, and the code is 1029814 with
`depths.py`, `trained.py` and `stacks.py` from here.

| Stack | Trained sizes win, no solving | Change from solving | With solving |
| --- | --- | --- | --- |
| 20 bb | +21.2 ± 2.8 | -4.2 ± 5.2 | +17.0 ± 6.0 |
| 50 bb | +18.7 ± 5.1 | +7.0 ± 9.4 | +25.6 ± 10.7 |
| 75 bb | +12.3 ± 6.4 | -3.2 ± 12.6 | +9.1 ± 14.2 |
| 100 bb | +17.1 ± 7.5 | +1.7 ± 14.7 | +18.7 ± 16.5 |

So they win at every tested stack without solving. With solving they win at 20, 50 and 100 big blinds, and
at 75 it is not clear.

An attacker from before the flop that knows the strategy wins this much when the bot solves, over 6,000 hands
against each, dealt from the same seeds:

| Stack | From the long-trained strategy | From the trained sizes | Difference |
| --- | --- | --- | --- |
| 20 bb | +14.3 ± 8.2 | -24.9 ± 9.4 | -39.2 ± 9.9 |
| 50 bb | +45.6 ± 17.7 | -6.4 ± 22.4 | -51.9 ± 20.8 |
| 75 bb | -2.2 ± 25.4 | -12.8 ± 28.3 | -10.6 ± 27.1 |
| 100 bb | -4.9 ± 28.9 | -19.3 ± 33.7 | -14.4 ± 33.6 |

### How the sizes were trained

The method is that of slumbot2019, with 0.3 to 1.9 billion deals for each size. A first set treated every
hand on every flop separately. With 20 big blinds each it folded the big blind 46% of the time against a
raise to 2 big blinds, because rarely played hands got too little practice. Sorting the hands on each flop
into at most 100 groups brought that down to 31%. The new set beats the first one by 8.0 ± 1.8 at 20 big
blinds, 10.0 ± 3.1 at 40, 7.2 ± 5.5 at 75 and 13.9 ± 6.1 at 100, where the first set had up to three times
as much training.

It has a price with deep stacks. An opponent who knows the strategy and plays perfectly wins this much, on
the same 8 flops:

| Stack | New set | First set | Difference |
| --- | --- | --- | --- |
| 20 bb | 41 | 43 | -1.5 ± 5.5 |
| 75 bb | 145 | 119 | +26.7 ± 4.3 |
| 100 bb | 182 | 146 | +35.5 ± 8.2 |

The flop is where it loses this. When the opponent plays perfectly only from the flop on:

| Stack | New set | First set | Difference |
| --- | --- | --- | --- |
| 20 bb | 27 | 15 | +11.2 ± 1.6 |
| 75 bb | 91 | 47 | +44.6 ± 4.0 |
| 100 bb | 106 | 48 | +57.4 ± 7.4 |

The new set was kept because it wins more head to head.

With 4 big blinds or less the bot goes all in or folds before the flop, as solved exactly. That was better
than the trained sizes at 2 and 4 big blinds (by 1.8 ± 0.1 and 0.5 ± 0.2). Doing the same with more made no
real difference at 5 and 6 big blinds and lost 0.5 ± 0.4 at 7 and 2.1 ± 0.9 at 10.

## Two ways of training

These ran on a cloud computer with 4 cores (Intel Xeon, 2.3 GHz), at 100 big blinds. "Old" is
`pokerbot.train` and "new" is `pokerbot.all_hands`, in the version of the commit that added this text. The
plan, scores, matches and scripts are in the project's shared folder `fast-training`. All results are in
bb/100.

**At 100 big blinds, 10 minutes of the new training beat the default bot's strategy, whose training took
at most 38 minutes.** With 30 groups of hands on each flop, 4 minutes of it are about as good as 20
minutes of the old one. Both hold when the bots solve the turn and river while they play, as the default
bot does.

### Against the default bot's strategy

This is the 100 big blind part of `stack-sizes-v1`, trained with 1.9 billion deals. The new training got
its bets and card groups (100 groups on each flop, 7,818 on the turn and 1,950 on the river). No setting
was chosen with this match.

| New training | Time | Match | Match, both solving |
| --- | --- | --- | --- |
| 25,000 boards | 2.6 min | +4.0 ± 0.3 | |
| 50,000 boards | 5.3 min | +7.4 ± 0.3 | |
| 100,000 boards | 10.3 min | +9.8 ± 0.3 | +6.8 ± 4.1 |

The reviewer repeated it with training seed 77 and other cards, and got +4.1 ± 0.3 after 25,000 boards and
+10.0 ± 0.3 after 100,000. "Solving" means on the turn and river, calculated on 12 random flops (seed 7).
The matches without solving are from `pokerbot.exact --against` with two rounds.

Without solving, a perfect opponent wins 144.1 ± 25.6 from the strategy of 10.3 minutes and 185.8 ± 28.9
from the default one, so 41.7 ± 10.1 less on the same flops. From the flop on there is no clear difference
(+7.1 ± 7.6). With the reviewer's training run it is 45.6 ± 9.4 less.

**With solving, such an opponent wins 35.0 ± 6.4 from the new one and 40.2 ± 10.0 from the default one,
which is no clear difference** (-5.3 ± 6.9). From the flop on it wins 8.5 ± 4.1 more from the new one. An
opponent who is perfect only before the flop wins 9.3 ± 6.9 and 15.6 ± 9.1 (-6.4 ± 9.1). "Against a
perfect opponent" below says what these scores can show.

At 20 big blinds the gain is mostly in time. The default's part was trained with 1.6 billion deals in at
most 23 minutes. The new training wins -1.1 ± 0.1 from it after 36 seconds, +0.1 ± 0.1 after 75 seconds
and +1.1 ± 0.1 after 2.7 minutes, all without solving.

### Every stack size trained again

On 24 December 2026 all eleven stack sizes were trained again with the new training, with the same bets
and card groups. That took 37 minutes: 100,000 boards for 3, 5, 40, 60, 75 and 100 big blinds, 200,000
for 20 and 28, and 300,000 for 7, 10 and 14. "Current" is `stack-sizes-v1` and "new" is `stack-sizes-v2`.

**The new strategies win head to head from 7 big blinds on, and about as much from weak players.** At 3 and 5
big blinds they are slightly worse, so the new set keeps the current ones there.

| Stack | New against current | Stack | New against current |
| --- | --- | --- | --- |
| 3 bb | -0.07 ± 0.01 | 28 bb | +4.5 ± 0.2 |
| 5 bb | -0.15 ± 0.02 | 40 bb | +5.4 ± 0.2 |
| 7 bb | +0.30 ± 0.03 | 60 bb | +7.0 ± 0.2 |
| 10 bb | +1.4 ± 0.1 | 75 bb | +6.4 ± 0.2 |
| 14 bb | +3.2 ± 0.2 | 100 bb | +9.9 ± 0.3 |
| 20 bb | +1.8 ± 0.1 | | |

Nobody solves in these matches, which are from `pokerbot.exact --against` with two rounds.

**A perfect opponent wins less from the new ones, except on the later streets.** It uses the same bet
sizes as the bot. This is what it wins from each, and the difference:

| Stack | Perfect from | Bot | From the new ones | From the current ones | Difference |
| --- | --- | --- | --- | --- | --- |
| 20 bb | the first bet | solves the turn and river | 7.6 ± 9.7 | 9.3 ± 9.1 | -1.8 ± 1.7 |
| 40 bb | the first bet | solves the turn and river | 17.1 ± 9.6 | 19.4 ± 11.2 | -2.4 ± 2.1 |
| 100 bb | the first bet | solves the turn and river | 35.0 ± 6.4 | 40.2 ± 10.0 | -5.3 ± 6.9 |
| 20 bb | the first bet | looks everything up | 35.3 ± 9.4 | 43.6 ± 7.6 | -8.3 ± 4.0 |
| 40 bb | the first bet | looks everything up | 76.2 ± 11.4 | 91.6 ± 12.2 | -15.3 ± 5.7 |
| 100 bb | the first bet | looks everything up | 144.1 ± 25.6 | 185.8 ± 28.9 | -41.7 ± 10.1 |
| 20 bb | the turn | looks everything up | 22.3 ± 1.0 | 17.9 ± 0.7 | |
| 40 bb | the turn | looks everything up | 44.7 ± 2.6 | 32.7 ± 1.5 | |
| 100 bb | the turn | looks everything up | 86.3 ± 4.2 | 69.8 ± 3.0 | |

If the bot solves the turn and river, the part that such an opponent wins from the flop on is still 1.9 ± 0.3
larger with the new ones at 20 big blinds, 5.3 ± 0.9 at 40 and 8.5 ± 4.1 at 100. What it loses before the flop
makes up for that. The first six rows are from 12 flops (seed 79, and seed 7 at 100 big blinds, with that
strategy as trained for the section above). The reviewer measured the last three on 16 flops (seed 78).

Against one near-perfect player, who plays the current 100 big blind strategy and never adapts, the reviewer
got +9.8 ± 5.1 for the new ones and -1.0 ± 4.5 for the current ones, both adapting and without solving
(seed 7701, 300 sessions of 300 hands). Adapting costs the new ones 2.8 ± 1.7 there.

Against the weak players of [WEAK-PLAYERS.md](WEAK-PLAYERS.md) the marks were set before the first result:
no clear loss to the current strategies, and a loss of more than 10 ruled out, for the usual casual player
and for the average of the nine practice kinds. **Both are met.** These tests at 100 big blinds
decided it. The bot adapts in both, and the players are in their version of commit 5ac679b:

| Test | New | Current | Difference |
| --- | --- | --- | --- |
| Casual player, no solving | +39.7 ± 5.5 | +34.6 ± 5.0 | +5.2 ± 5.8 |
| Nine practice kinds, solving the turn and river | +52.6 ± 14.9 | +47.0 ± 11.9 | +5.6 ± 13.0 |
| Casual player, solving the turn and river | +43.3 ± 34.4 | +42.0 ± 31.6 | +1.3 ± 23.6 |

The first row is from `pokerbot.score` with 300 sessions of 300 hands (seed 5313). The tests with solving
follow one way of betting per hand with all pairs of hands at once (1,600 ways, seed 5307), and the bot
already knows 150 hands of the person. A few boards make up most of their range, so for the casual
player they say little.

The same tests came before with the players of commit 7428baa, who called too few good bets on the river, and
with them the smaller stacks:

| Test | New | Current | Difference |
| --- | --- | --- | --- |
| Casual player, no solving (seed 8) | +30.1 ± 4.9 | +24.6 ± 5.2 | +5.5 ± 5.8 |
| Nine practice kinds, solving (seed 5306) | +55.9 ± 19.8 | +57.8 ± 17.9 | -2.0 ± 7.2 |
| Casual player, solving (seed 5306) | +39.5 ± 36.8 | +34.2 ± 22.8 | +5.2 ± 22.4 |
| Nine practice kinds at 75 bb, not adapting, no solving | +22.2 ± 10.4 | +16.0 ± 10.7 | +6.1 ± 10.3 |
| The same at 40 bb | +22.1 ± 8.2 | +21.4 ± 7.8 | +0.7 ± 8.0 |
| 20 bb | +16.1 ± 5.4 | +20.0 ± 5.0 | -3.9 ± 4.5 |
| 10 bb | +16.9 ± 3.0 | +17.6 ± 2.4 | -0.7 ± 2.8 |
| 7 bb | +17.8 ± 2.0 | +18.4 ± 1.7 | -0.6 ± 1.5 |

The smaller stacks have 6,000 deals per kind (seed 5305).

**A new strategy needs a test with adapting.** The bot used to expect unknown people to play like its own
strategy (`habits.json`). The new strategy folds 23% to a usual first raise, the current one 40% and real
casual people 44%, so ordinary people looked unusual to it, and adapting to them cost money. These earlier
tests at 100 big blinds, without solving, show the difference to the current strategies. They had an older
version of the weak players.

| Bot | Usual casual player | Nine practice kinds |
| --- | --- | --- |
| Not adapting | +7.0 ± 5.9 | +4.2 ± 6.9 |
| Adapting, before it knew types of real players | -4.8 ± 6.3 | -5.3 ± 6.7 |
| The same, with the current strategies' `habits.json` | +4.9 ± 6.2 | +3.3 ± 6.5 |
| Adapting as today, with that file | -2.1 ± 5.4 | |
| Adapting as today, with its own file | -0.2 ± 5.7 | |

The first three rows have seeds 5302 and 5301, the others 5312. As the bot adapts today, the file makes no
clear difference (+1.9 ± 3.2). The new set has the current strategies' file.

The plan, all scores and the scripts are in `fast-training/retrain` in the project's shared folder.

### With 30 groups for the hands on each flop

The betting tree is the small one here, with 1,927 groups on the turn. All matches are against the old
training with 2.7 billion deals, which takes 20 minutes.

| Training | Time | Match | Match, both solving |
| --- | --- | --- | --- |
| Old, 540 million deals | 5.2 min | -15.5 ± 0.2 | |
| New, 25,000 boards | 63 s | -2.1 ± 0.2 | |
| New, 50,000 boards | 2.1 min | +1.0 ± 0.2 | |
| New, 100,000 boards | 4.1 min | +3.2 ± 0.2 | +2.2 ± 2.0 |

A second run with training seed 2 gave -2.2, +0.8 and +3.2 without solving. With solving it won 1.4 ± 1.3,
calculated on 24 other flops (seed 8).

The settings were chosen by about 25 matches against that same strategy, without solving and after 25,000
to 100,000 boards, so a part of these wins could be a fit to it.

### Against a perfect opponent

The opponents know the strategy and use the same bet sizes. Lower is better. They are measured on the 12
flops of seed 7 with all turns and rivers. What they do before the flop is chosen on the other 11 flops,
so it cannot fit the luck of one.

| 30 groups on each flop | Perfect everywhere, no solving | Perfect before the flop, bot solves | Perfect everywhere, bot solves |
| --- | --- | --- | --- |
| Old, 2.7 billion deals | 206.1 ± 20.7 | 9.8 ± 7.2 | 34.2 ± 6.5 |
| New, 100,000 boards | 151.6 ± 18.3 | 9.3 ± 7.8 | 35.8 ± 6.7 |
| Difference on the same flops | -54.5 ± 6.5 | -0.5 ± 5.4 | +1.7 ± 3.9 |

**The three columns are three different opponents, so they don't show how much solving gains.** In the
second one, the opponent plays the solver's own reply after the flop, so the solver is its own judge. In
the third one it also plays the turn and river as well as possible against the solver's first plan. That
is too much, because the bot solves again on the river. In both, the bot's later play knows how this
opponent plays the flop, so both are a little too good for the bot.

### With all flop hands apart

| Training | Time | Perfect everywhere, no solving | From the flop on | Match |
| --- | --- | --- | --- | --- |
| Old, 675 million deals | 4 min | 284.0 ± 33.4 | 54.2 ± 4.4 | |
| Old, 1.35 billion deals | 8 min | 246.2 ± 34.4 | 45.3 ± 4.4 | |
| Old, 2.7 billion deals | 14 to 16 min | 212.8 ± 31.1 | 41.7 ± 4.4 | |
| New, 25,000 boards | 72 s | 140.3 ± 12.3 | 115.0 ± 6.9 | +31.2 ± 0.5 |
| New, 100,000 boards | 4.8 min | 149.1 ± 17.5 | 118.7 ± 11.8 | +31.4 ± 0.5 |

Nobody solves here. The matches are against the 2.7 billion deals. "From the flop on" counts only what the
perfect opponent wins by playing better from there. That is more than with the old way, partly because
more money gets to the flop. With fewer than 15,000 boards, most flops are not trained yet.

### How the settings were chosen

The first version (commit 82b8d42) set every regret below zero to zero, counted later boards more in the
regrets, and had 10,000 first boards. Now a regret below zero keeps 90% at each update, all boards count
the same in the regrets, later boards count much more in the averages, and there are 15,000 first boards.
What the flops learn from those counts little in the averages, like 5 visits of a flop.

| 30 groups on each flop, 100,000 boards | First version | This version |
| --- | --- | --- |
| Match | -7.4 ± 0.1 | +3.2 ± 0.2 |
| Match, both solving | -2.7 ± 1.7 | +2.2 ± 2.0 |
| Perfect before the flop, bot solves | 8.5 ± 5.4 | 9.3 ± 7.8 |
| Perfect everywhere, bot solves | 30.3 ± 4.1 | 35.8 ± 6.7 |
| Perfect everywhere, no solving | 96.2 ± 10.7 | 151.6 ± 18.3 |

**So the settings have a price.** They win 4.9 ± 1.1 more in the match with solving, on the same flops. But
an opponent who is perfect everywhere wins 55.4 ± 8.9 more from them without solving, and 5.5 ± 4.6 more with it.
Against one who is perfect only before the flop there is no clear difference (+0.8 ± 5.5).

Two things were seen with the first version only:

- **The first boards:** if all flops come up from the start, 25,000 boards give 174.8 ± 43.0 against the
  perfect opponent instead of 95.9 ± 8.0, with all flop hands apart and no solving.
- **After the flop:** with all flop hands apart, the pot on the flop is 4.2 big blinds on average over all
  hands after 25,000 boards, and 1.9 with the old way.

**Not tested in choosing them:** stacks other than 100 and 20 big blinds, and the attack in real play that
knows how the bot solves.

### With a larger betting tree

The reviewer of the first version trained it on the tree and card groups of the strategy that took 7.5
hours (11.7 billion deals, with bets of 0.33, 0.75 and 1.5 pots after the flop). These runs are from
commit b709045 with training seed 77. The perfect opponent is measured on 12 other flops (seed 31), and
nobody solves during play.

| Training | Perfect opponent | From the flop on | Match against the 7.5 hours |
| --- | --- | --- | --- |
| Old, 11.7 billion deals, 7.5 hours | 236.1 ± 37.9 | 53.4 ± 7.0 | |
| New, 25,000 boards, 96 s | 115.7 ± 24.0 | 79.4 ± 10.2 | -0.2 ± 0.3 |
| New, 100,000 boards | 126.8 ± 28.8 | 86.7 ± 11.6 | +8.9 ± 0.3 |

On the same flops, a perfect opponent wins 120.4 ± 17.8 less from the strategy of 96 seconds than from the
one of 7.5 hours. From the flop on, it wins 26.0 ± 4.6 more. The files are in `fast-training/reviewer`.
