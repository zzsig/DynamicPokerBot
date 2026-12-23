# DynamicPokerBot
Creating a Poker Bot that changes play based on others' play. Plays heads-up no Limit Texas Hold'em.

This is the first part: a bot that plays a fixed, near-GTO strategy in simulated hands. It does
not adapt to its opponent yet, and it does not connect to any poker site.

## Set up

You need Python 3.11 or newer, a C compiler (on a Mac, `xcode-select --install`; on Linux, gcc or
clang), about 10 GB of free disk space and 3 GB of free memory.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m pokerbot.baseline
```

The last command downloads the strategy (4.6 GB), checks it and converts it for fast lookups.
Converting took about a minute on three processor cores. Files go in `data/`; set `POKERBOT_DATA` to
keep them somewhere else. Afterwards you can delete the three `.gz.part` files in
`data/release-v0.5.3/`, but keep the card tables next to them.

## Use

```sh
python -m pokerbot watch --opponent maniac   # print a few hands
python -m pokerbot match                     # play every scripted opponent
python -m pokerbot attack                    # measure how much the bot can lose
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
| `pokerbot/search.py` | Works out the turn and river while playing, on top of a stored strategy. |
| `pokerbot/solver.py`, `_solver.c` | Finds a near-equilibrium strategy for one exact turn or river. |
| `pokerbot/trained.py` | Reads strategies that we train ourselves. |
| `pokerbot/baseline.py` | Downloads and converts the published strategy. |
| `pokerbot/opponents.py` | The bot itself and the scripted opponents. |
| `pokerbot/match.py` | Plays matches and works out the result and its 95% range. |
| `pokerbot/attack.py` | An attacker that knows the strategy, to measure how much the bot can lose. |

The strategy has a row for 97 million situations, but not for all of them. When a row is missing or
was never learned, the bot tries these in order:

1. If the opponent used a bet size the strategy does not know, use the row for the most similar size.
2. Use the row for the most similar hand strength with the same betting.
3. Use a fixed rule: bet very strong hands, check when it is free, and otherwise call only if the
   hand is strong enough for the price.

`--gaps uniform` switches 2 and 3 off and plays such situations at random, as the original does.

The strategy also raises too freely over bets in situations it was trained on only a little (under
3,000 visits). That is nearly every bet it faces on the turn and river. `--thin-raises` picks what
to do there: `keep` plays the strategy's raises and is the default, `strong` raises only very strong
hands, and `call` always calls. With `call` the bot almost never raises over a bet on the turn or
river, even with the best hand. None of these rules looks at how the opponent plays.

`MEASUREMENTS.md` says how the bot is measured and what came out.

## Solving while playing

`--solve` makes the bot work out the turn and river during the hand, with the real board, pot and
bets, instead of looking them up. It still uses the stored strategy before the turn. It is off by
default because it takes seconds per hand. `--trained FOLDER` uses a strategy that we trained
instead of the published one. Both work with `match`, `attack` and `watch`:

```sh
python -m pokerbot watch --solve --opponent maniac
```

`pokerbot/search.py` explains the method, and [SOLVING.md](SOLVING.md) has the measurements.

## Tests

The tests run without the strategy download. Tests of the strategy lookup need the original
project's code, a small download: `python -m pokerbot.baseline --code-only`. Tests that need the
full strategy are skipped until it is there, and `pytest -rs` lists what was skipped.

## Credits and licences

The strategy is release v0.5.3 of
[CFR-NLHE-6max](https://github.com/dberweger2017/deepcfr-texas-no-limit-holdem-6-players) by Davide
Berweger Gaillard. Its code is MIT licensed. Nothing from it is copied into this repository. Its
poker engine, `pokers`, has no confirmed licence, so this project does not install or use it.
