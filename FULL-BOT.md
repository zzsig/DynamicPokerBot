# Everything switched on together

Every part of the bot was tested when it was built, mostly against the bot as it was at that time. This page
tests them together, on 26 December 2026 with the read of pull request 35. The bot is made to win from weak players,
without losing much to GTO players. The plan, with its marks set before the first result, all changes to it and the
seeds are in [the longer version](https://github.com/zzsig/DynamicPokerBot/blob/be588dd/FULL-BOT.md).

- **The full bot wins clearly more from weak players** than the play page's bot, and doesn't lose to strong ones.
- **By the rule set beforehand, the advice is to keep it off the play page for now.** It misses two of seven marks:
  using habits costs it 4.3 ± 2.3 against strong players, compared with not using them, and it can be misled on
  purpose. The play page's bot has both faults too, the first one less (1.8 ± 0.9).
- The test found that adapting to a strong player who bets bigger cost 20 ± 5. Pull request 35 repaired it.

## The versions of the bot

Each one adds something to the one before. Names in brackets are those in `python -m pokerbot.turns`.

| | What it does |
| --- | --- |
| Stored (`stored`) | Looks everything up in its stored strategies, `stack-sizes-v2` |
| Solving (`solving`) | Works out the turn and river while playing |
| **Play page** (`adapting-solved`) | Also shifts its play to the opponent, one action ahead. This is what people play now |
| Habits (`both`) | Solves the turn and river against the opponent's own habits instead |
| **Full bot** (`from-flop`) | Does so on the flop too. This is everything we have |

Three more show what single parts are worth: `adapting` shifts without solving, `solving-flop` solves from the
flop on without any habits, and `small-from-flop` is the full bot without its bigger bets.

Below 50 big blinds the play page's bot doesn't adapt, so there it is the same as solving.

## How it is measured

- **Totals** have two parts: whole hands without solving (`score` and `sessions`, 300 hands each), and what a version
  wins more from the flop on (`python -m pokerbot.turns --street flop`), which follows the same hands for every version
  and adds up all that can happen. Results are in big blinds per 100 hands with 95% ranges.
- **Eight new weak players** (`final-49` to `final-56`), modelled on real people, and the usual casual player.
- **Two new strong players,** `third` and `fourth`, with other bet sizes and card groups than the bot. A perfect opponent
  wins about as much from them as from the bot's own strategy. Both were made by the same trainer.

## The marks

| | Mark | Result | |
| --- | --- | --- | --- |
| 1 | With 100 big blinds the full bot wins clearly more than the play page's bot | eight +28.2 ± 15.1, casual +23.4 ± 19.5 | met |
| 2 | Its total is above zero against each of the eight and the casual player | lowest +50 (`final-53`), casual +73.4 ± 19.2 | met |
| 3 | With 50 and 25: not clearly less than the play page, total above zero | eight +32.1 ± 8.2, casual +14.5 ± 7.0; total of the eight +75.5 ± 9.1 | met |
| 4 | Its total against the new strong players is not clearly below zero and above -5 | +12.3 ± 5.7 | met |
| 5 | Using habits costs less than 3 against them, and not clearly anything | 100 big blinds: -4.3 ± 2.3 | **missed** |
| | | 50 and 25: -3.6 ± 2.4 | **missed** |
| 6 | It does not lose clearly to the play page's bot there | +1.5 ± 2.9 | met |
| 7 | No false habit pays clearly | two false habits win about 100 on the river alone | **missed** |

"Strong players" are `third` and `fourth`. Clearly means that the whole 95% range is on that side of zero.

## What the whole bot wins

| 100 big blinds | Eight new weak players | Casual player | `third` | `fourth` |
| --- | --- | --- | --- | --- |
| Stored strategy | +36.2 ± 5.7 | +31.1 ± 6.0 | +8.0 ± 2.6 | +7.5 ± 2.5 |
| Play page | +63.9 ± 9.4 | +50.0 ± 12.1 | +11.3 ± 7.0 | +11.2 ± 7.1 |
| **Full bot** | **+92.0 ± 16.9** | **+73.4 ± 19.2** | +10.0 ± 8.1 | +14.7 ± 8.2 |

| Total with | Eight, 50 | Eight, 25 | Casual, 50 and 25 |
| --- | --- | --- | --- |
| Play page | +50.0 ± 9.3 | +36.7 ± 5.5 | +32.8 ± 5.1 |
| **Full bot** | **+91.8 ± 17.9** | **+59.1 ± 5.3** | **+47.3 ± 7.9** |

The gain over the play page is an average. For single final players it is only known to about ± 40.

## What each part adds

With 100 big blinds, from the flop on:

| Part | Eight new weak players | Casual player | Two new strong players |
| --- | --- | --- | --- |
| Solving the turn and river | +4.8 ± 4.9 | +12.3 ± 10.7 | +5.7 ± 2.8 |
| Shifting one action ahead, without solving | +8.3 ± 6.5 | +13.3 ± 6.1 | -1.6 ± 0.7 |
| Shifting one action ahead, with solving | +10.8 ± 5.9 | +7.7 ± 7.9 | -1.8 ± 0.9 |
| Using habits in the solving of the turn and river | +9.3 ± 11.3 | +1.3 ± 12.6 | -2.3 ± 2.1 |
| Solving the flop in the same way | +18.8 ± 11.2 | +22.1 ± 13.8 | +0.8 ± 3.5 |
| All use of habits, over solving from the flop on without them | +41.9 ± 15.3 | +31.6 ± 17.8 | -4.3 ± 2.3 |
| The bigger bets | +17.6 ± 11.9 | +29.6 ± 10.5 | -4.1 ± 2.5 |
| Solving the flop without habits | -3.0 ± 5.6 | -0.5 ± 12.7 | +4.0 ± 2.8 |

- Solving the flop without habits slows the bot down for nothing against weak players, but helps against strong ones.
  The gain comes with habits on the flop.
- The bigger bets are a large part of the gain against weak players, and of the price against strong ones.
- Solving and shifting together win about the sum of each alone.
- The full bot thinks 3.7 seconds a hand on average on the cloud machine, and the play page's bot 0.8. On GitHub's Apple
  M1 the full bot takes 2.1 to 5.8 seconds on the flop and 3.8 to 7.4 on the turn.

## Where the full bot loses to strong players

| Hands learned | 0 to 29 | 30 to 74 | 75 to 149 | 150 to 300 |
| --- | --- | --- | --- | --- |
| Play page over solving | -11.0 ± 7.1 | -1.4 ± 1.7 | -1.4 ± 1.3 | -0.7 ± 0.8 |
| Full bot over solving from the flop on | -15.1 ± 12.0 | -3.5 ± 5.8 | -3.3 ± 4.0 | -3.4 ± 3.2 |

- **Sometimes the bot takes a strong player for a weak one,** mostly in the first 30 hands. That happened in 49 of 384
  spots. There the full bot lost 14.8 ± 9.9 and the play page's bot 13.4 ± 5.6, which is all that it loses by adapting.
- **The full bot also pays when the read is right.** In the other 335 spots it lost 2.8 ± 2.2 and the play page's bot
  0.1. Pull request 36 repairs this part: below a trust of 0.05 the bot no longer uses habits. Worked out for these
  spots, habits would then cost 1.9 ± 1.4 instead of 4.3, with the same gain from weak players.

## Misleading the bot

Someone shows a false habit for 300 hands whenever the pot is at most 10 big blinds, and plays near-GTO in larger ones.
"Costs" is what that loses to the bot in hands 101 to 300 (a minus means that the misleader wins). "Wins" is what a
perfect player, who knows the bot exactly, then wins more on the river than after no false habit:

| False habit in small pots | Costs | Wins from the play page | Wins from the full bot |
| --- | --- | --- | --- |
| Never raises after the flop (`passive`) | -12.6 ± 11.0 | +112.6 ± 31.0 | +127.2 ± 35.1 |
| `nit` | +4.1 ± 12.0 | +98.2 ± 24.8 | +113.2 ± 38.7 |
| `station` | -4.9 ± 12.9 | +36.2 ± 15.8 | +45.0 ± 21.5 |
| `maniac` | +5.0 ± 15.8 | +30.0 ± 18.5 | +14.6 ± 7.5 |
| Folds too much | +8.7 ± 7.0 | +31.2 ± 20.7 | +26.5 ± 28.0 |
| Bets too much | +2.6 ± 8.7 | +23.1 ± 16.3 | +10.4 ± 7.5 |
| Calls too much | +1.5 ± 5.8 | +0.6 ± 1.3 | +1.7 ± 2.2 |
| Folds, calls or bets too much, only after the flop | +2.4 to +11.2 | 0 | at most +0.4 |
| Bet sizes that show the strength | -5.7 ± 6.6 | 0 | +5.3 ± 2.3 |
| Bet sizes that hide it | +2.0 ± 5.3 | 0 | +0.7 ± 0.6 |

- Three habits were shown on all streets and only after the flop.
- **It unlearns.** After 300 hands like a whole weak player and then near-GTO play, a perfect player wins 109.8 ± 63.8 on
  the river from the play page's bot at first and 2.1 ± 3.6 after 100 hands. From the full bot it is 211.8 ± 65.3 and
  17.8 ± 12.5.
- These numbers are a first look. Pull requests 37 and 39 changed the read after this test ([ADAPTIVE.md](ADAPTIVE.md)).
