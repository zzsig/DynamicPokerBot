# Measuring the bot

bb/100 means big blinds won per 100 hands, and all ranges are 95%. This page has the results that still matter.
The full tables, the plans written before each test, the seeds and the older rounds are in
[its longer version](https://github.com/zzsig/DynamicPokerBot/blob/be588dd/MEASUREMENTS.md).

## Against Slumbot, next to GTO Wizard

GTO Wizard's public test closed on 18 December 2026, so the bot could not play it. Both have played
[Slumbot](https://slumbot.com), a strong bot and the 2018 champion of the yearly computer poker competition. The
bot played two matches of 10,000 hands there, with 200 big blinds and stacks that start over in every hand. Both
lengths were fixed before the first hand. Between them came pull requests 39 (trust by the size of the pot) and 40
(strong players who like one size of bets), which repairs what the first match had shown.

| Against Slumbot, bb/100 | First match, 27 December 2026 | Second match, 31 December 2026 |
| --- | --- | --- |
| **This bot**, as on the page for playing (turn and river solved, adapting) | -13.9 ± 10.9 | **-1.0 ± 10.0** |
| This bot, if it had not adapted (from the same hands) | -2.7 ± 9.6 | +1.0 ± 9.3 |
| What the adapting changed | -11.3 ± 8.7 | -2.0 ± 4.2 |
| Chips alone | -20.0 ± 32.5 | -14.2 ± 33.4 |

GTO Wizard's AI won 19.4 from Slumbot in 2022, with a standard deviation of 4.1, over 150,000 hands
([paper](https://arxiv.org/abs/2603.23660)). The first three rows have most of the luck taken out
(`pokerbot/measuring/aivat.py`).

**The second match has no clear winner, but a loss of up to 11 is still possible, and it is not proven that the
repair did it.** The plan had two marks, and neither is decided:

1. *Adapting costs less than 5.* It cost 2.0, but its range goes down to 6.1.
2. *The repair helps against Slumbot.* On the hands of the first match, the new bot would have won 8.0 ± 8.0 more.
   The range starts at -0.02, and all of it had to be above 0. The fault was also found on those hands. This mark
   was changed after 284 hands, before any score of the second match had been looked at. The plain difference of the
   matches is +13.0 ± 14.8.

**What the bot takes Slumbot for.** In the first match it was a weak player who "raises often, but folds to raises",
to the end. The reason was the size of Slumbot's bets: about half the pot in 98% of its flop bets after raising last.
In the second match the bot starts with the same mistake, but sees a strong player after about 400 hands. It then
adapts to real differences: Slumbot folds 20% of its hands to a raise before the flop, not 29%, and raises 90% when
it acts first there, not 69%.

**What this does not say.** Results against the same opponent don't add up exactly, so the distance of about 20 is
not what the bot would lose against GTO Wizard. Slumbot may also have changed since 2022. And the strategy for 200
big blinds was trained for these matches. It is not part of the default download, which ends at 100.

The first match was played by commits 9e1f527 (93 hands) and 19c36cb and scored by c155a18. The second was played and
scored by 334fcaa. The hands, scores and plans are kept with the project's files in `slumbot-match`.

## The strategies that the bot plays

There is one for each of eleven stack sizes from 3 to 100 big blinds, and each hand uses the nearest size. Since 25
December 2026 they are `stack-sizes-v2`, trained with `pokerbot.all_hands`. The first ones, `stack-sizes-v1`, were
trained with slumbot2019's method.

**The sizes were chosen over two strategies for 100 big blinds only.** Head to head, with solving for both,
`stack-sizes-v1` won this much from them:

| Stack | Against one trained for 7.5 hours | Against one with 30 groups of hands per flop |
| --- | --- | --- |
| 20 bb | +17.0 ± 6.0 | +9.4 ± 6.2 |
| 50 bb | +25.6 ± 10.7 | -0.8 ± 12.7 |
| 75 bb | +9.1 ± 14.2 | +10.2 ± 15.7 |
| 100 bb | +18.7 ± 16.5 | +8.3 ± 18.9 |

Without them, a strategy for 100 big blinds has to be fitted to shorter stacks (`pokerbot/strategies/stacks.py`). The trained
sizes beat the published strategy fitted that way at every tested stack from 6 to 87 big blinds, by 1.1 ± 0.6 at 6
and about 10 to 24 from 12 on.

**The second training is better head to head from 7 big blinds on, and about as good against weak players.** At 3 and
5 big blinds the new set keeps the old ones. Without solving, the new ones win:

| Stack | New against old | Stack | New against old |
| --- | --- | --- | --- |
| 3 bb | -0.07 ± 0.01 | 28 bb | +4.5 ± 0.2 |
| 5 bb | -0.15 ± 0.02 | 40 bb | +5.4 ± 0.2 |
| 7 bb | +0.30 ± 0.03 | 60 bb | +7.0 ± 0.2 |
| 10 bb | +1.4 ± 0.1 | 75 bb | +6.4 ± 0.2 |
| 14 bb | +3.2 ± 0.2 | 100 bb | +9.9 ± 0.3 |
| 20 bb | +1.8 ± 0.1 | | |

| Against weak players, adapting, 100 big blinds | New | Old | Difference |
| --- | --- | --- | --- |
| Casual player, no solving | +39.7 ± 5.5 | +34.6 ± 5.0 | +5.2 ± 5.8 |
| Nine practice kinds, solving the turn and river | +52.6 ± 14.9 | +47.0 ± 11.9 | +5.6 ± 13.0 |

**What a perfect opponent wins.** It knows the strategy and uses the same bet sizes:

| Stack | Perfect from | Bot | From the new ones | From the old ones |
| --- | --- | --- | --- | --- |
| 20 bb | the first bet | solves the turn and river | 7.6 ± 9.7 | 9.3 ± 9.1 |
| 40 bb | the first bet | solves the turn and river | 17.1 ± 9.6 | 19.4 ± 11.2 |
| 100 bb | the first bet | solves the turn and river | 35.0 ± 6.4 | 40.2 ± 10.0 |
| 20 bb | the first bet | looks everything up | 35.3 ± 9.4 | 43.6 ± 7.6 |
| 40 bb | the first bet | looks everything up | 76.2 ± 11.4 | 91.6 ± 12.2 |
| 100 bb | the first bet | looks everything up | 144.1 ± 25.6 | 185.8 ± 28.9 |
| 100 bb | the turn | looks everything up | 86.3 ± 4.2 | 69.8 ± 3.0 |

- **The flop is the weak spot that stays.** With solving, the new ones lose 8.5 ± 4.1 more there than the old ones at
  100 big blinds, and less before the flop.
- With solving, an attacker who knows the bot's play found no way to win from `stack-sizes-v1` at 20, 50, 75 or 100
  big blinds, neither from before the flop nor from the turn on ([SOLVING.md](SOLVING.md)).
- **A new strategy needs a test with adapting.** The new one folds 23% to a usual first raise, and real casual people
  44%, so ordinary people first looked unusual to the bot, and adapting to them cost money.
- With 4 big blinds or less the bot goes all in or folds before the flop, as solved exactly. That was better than the
  trained sizes at 2 and 4 big blinds (by 1.8 ± 0.1 and 0.5 ± 0.2), and worse at 7 and 10.

## Two ways of training

"Old" is slumbot2019's method, and "new" is `pokerbot.all_hands`, which draws one board at a time and lets every hand
learn on it. Both ran on a cloud computer with 4 cores, at 100 big blinds.

**10 minutes of the new training beat `stack-sizes-v1`, whose training took at most 38 minutes:**

| New training | Time | Match | Match, both solving |
| --- | --- | --- | --- |
| 25,000 boards | 2.6 min | +4.0 ± 0.3 | |
| 50,000 boards | 5.3 min | +7.4 ± 0.3 | |
| 100,000 boards | 10.3 min | +9.8 ± 0.3 | +6.8 ± 4.1 |

Against the strategy of 7.5 hours, with the same bets and card groups, it is even after 25,000 boards (96 seconds)
and wins 8.9 ± 0.3 after 100,000.

**The settings have a price.** With 30 groups on each flop, they win 4.9 ± 1.1 more in a match with solving than the
first version's, but an opponent who is perfect everywhere wins 5.5 ± 4.6 more from them, and 55.4 ± 8.9 more if the
bot doesn't solve. With fewer than 15,000 boards, most flops are not trained yet.

## The published strategy

The bot first played a strategy that others published, which `--published` still does. It missed its mark, which was
to beat every scripted opponent: over 100,000 hands each, it beat 7 of 12, lost to `calls-too-much` (69.6 ± 8.7),
`traps` (24.2 ± 5.6) and `tight-aggressive` (7.9 ± 6.6), and was too close to call against 2. An attacker from the
turn on won 309 ± 24 from it, about four times what folding every hand would lose. It raises too freely over bets
where it was trained only a little.

Two rules against those raises won more from five new opponents (+41.7 ± 3.8 and +10.1 ± 3.8 on average). They were
removed, because an attacker on every street won 143 ± 23 and 131 ± 22 more from them.

With 100 big blinds the strategy of 7.5 hours was about as good head to head (+4.2 ± 3.8 and +3.2 ± 2.7), but the
attacker from the turn on won only 53 ± 23 from it. It beat all 12 scripted opponents.

## Whole games

On the page for playing, chips carry over until one player has them all. In `pokerbot.games` the adapting bot with the
published strategy, fitted to shorter stacks, won 55 to 91% of such games against the 12 scripted opponents, where an
equal player would win 50%. Only `bets-big` was too close to call. `stack-sizes-v1` then won 55.6 ± 1.8% of 3,000
games against that fitted strategy. That the bot learns and adapts only with at least 50 big blinds at stake is a
judgement. Other limits were not tested.
