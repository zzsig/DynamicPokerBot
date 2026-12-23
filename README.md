# DynamicPokerBot
Creating a Poker Bot that changes play based on others' play. Plays heads-up no Limit Texas Hold'em.

It starts from a fixed, near-GTO strategy. With `--adapt` it also learns how its opponent plays and
shifts its betting to win more from that player. It only plays simulated hands and does not connect
to any poker site.

## Set up

You need Python 3.11 or newer, about 10 GB of free disk space and 3 GB of free memory.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m pokerbot.baseline
python -m pokerbot.calibrate   # only needed for the adapting bot
```

The `baseline` command downloads the strategy (4.6 GB), checks it and converts it for fast lookups.
Converting took about a minute on three processor cores. Files go in `data/`; set `POKERBOT_DATA` to
another folder, for every command, to keep them somewhere else. Afterwards you can delete the three `.gz.part` files in
`data/release-v0.5.3/`, but keep the card tables next to them. The `calibrate` command
measures the strategy's own habits, which took about a minute on four cores.

The tests run on Linux. On Windows, which has not been tried, matches would run on one processor core,
because Windows lacks a feature that sharing the work needs.

## Use

```sh
python -m pokerbot watch --opponent maniac   # print a few hands
python -m pokerbot match                     # play every scripted opponent
python -m pokerbot attack                    # measure how much the bot can lose
python -m pokerbot match --adapt             # the same with the adapting bot
python -m pokerbot attack --adapt            # try to mislead the adapting bot, then attack it
python -m pytest                             # run the tests
```

`--help` after any command lists its options. The same `--seed` always gives the same result.

## The game

Two players, blinds of 50 and 100, no ante and no rake. Both start every hand with 10,000 chips
(100 big blinds), because the strategy was made for exactly that.

## How it works

| File | What it does |
| --- | --- |
| `pokerbot/table.py` | Runs a hand and enforces the rules. Bots only see a `View` of it. |
| `pokerbot/strategy.py` | Turns a `View` into a probability for each action. |
| `pokerbot/baseline.py` | Downloads and converts the published strategy. |
| `pokerbot/opponents.py` | The bot itself and the scripted opponents. |
| `pokerbot/match.py` | Plays matches and works out the result and its 95% range. |
| `pokerbot/cli.py` | What the commands share: choosing the strategy and saving results. |
| `pokerbot/attack.py` | An attacker that knows the strategy, to measure how much the bot can lose. |

The strategy has a row for 97 million situations, but not for all of them. When a row is missing or
was never learned, the bot tries these in order:

1. If the opponent used a bet size the strategy does not know, use the row for the most similar size.
2. Use the row for the most similar hand strength with the same betting.
3. Use a fixed rule: bet very strong hands, check when it is free, and otherwise call only if the
   hand is strong enough for the price.

`--gaps uniform` switches 2 and 3 off and plays such situations at random, as the original does.

The strategy raises too freely over bets where it was trained only a little, which is nearly every
bet it faces on the turn and river. Two repairs were tried and removed, because neither passed its
test. `ADAPTIVE.md` explains the adapting bot.

`MEASUREMENTS.md` says how the bot is measured and what came out.

## Tests

The tests run without the strategy download. Tests of the strategy lookup need the original
project's code, a small download: `python -m pokerbot.baseline --code-only`. Tests that need the
full strategy are skipped until it is there, and `pytest -rs` lists what was skipped.

## Credits and licences

This project has the MIT licence, in `LICENSE`.

The strategy is release v0.5.3 of
[CFR-NLHE-6max](https://github.com/dberweger2017/deepcfr-texas-no-limit-holdem-6-players) by Davide
Berweger Gaillard. Its code is MIT licensed. Nothing from it is copied into this repository. Its
poker engine, `pokers`, has no confirmed licence, so this project does not install or use it.
