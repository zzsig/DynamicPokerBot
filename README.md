# DynamicPokerBot
Creating a Poker Bot that changes play based on others' play. Plays heads-up no Limit Texas Hold'em.

The bot starts from a fixed, near-GTO strategy and shifts its betting to the player it faces. You can
play against it in your browser. It does not connect to any poker site. The commands for measuring
it play the fixed strategy unless you add `--adapt`.

## Set up

You need Python 3.11 or newer, about 10 GB of free disk space and 3 GB of free memory.
Solving the turn and river while playing, exact scoring and training also need a C compiler.
Everything else works without one.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m pokerbot.baseline
```

The `baseline` command downloads the strategy (4.6 GB), checks it and converts it for fast lookups.
Converting took about a minute on three processor cores. Files go in `data/`; set `POKERBOT_DATA` to
another folder, for every command, to keep them somewhere else. Afterwards you can delete the three
`.gz.part` files in `data/release-v0.5.3/`, but keep the card tables next to them.

The tests run on Linux. On Windows, which has not been tried, matches would run on one processor core,
because Windows lacks a feature that sharing the work needs.

### On a Mac with an M1 or newer

Use Python 3.12. One of the libraries (`eval7`) has no ready-made version for newer Pythons on a Mac.
8 GB of memory is enough. With [Homebrew](https://brew.sh) installed (or skip the first line if you
have Git and Python 3.12 from python.org):

```sh
brew install python@3.12 git
git clone https://github.com/zzsig/DynamicPokerBot.git
cd DynamicPokerBot
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m pokerbot.baseline
python -m pokerbot.calibrate --workers 1
python -m pokerbot.play
```

`--workers 1` keeps the third step in one process, because macOS does not reliably support the way
the others are started. Run the steps in this order, and wait for each to finish before the next.

From then on, open the `DynamicPokerBot` folder in Finder and double-click `Play Poker.command`. A
Terminal window opens, and then the table in your browser. Keep that window open while you play, and
close it to stop the bot. If you closed only the browser page, double-click the file again.

The file has to stay in that folder. To start from your desktop, right-click it, choose **Make Alias**
and move the alias there. If you downloaded the project as a ZIP file instead of with `git clone`,
macOS blocks the file the first time: allow it in System Settings, under Privacy & Security, with
**Open Anyway**.

If it says that port 8000 cannot be used and the bot is not running, another program has that port. Quit
that program, or start the bot on another port from the `DynamicPokerBot` folder in Terminal:
`.venv/bin/python -m pokerbot.play --port 8001`.

If the download stops with a message about certificates, your Python is from python.org and has not
been given any. Open `Python 3.12` in Applications, double-click `Install Certificates.command`, and
run `python -m pokerbot.baseline` again.

## Play against it

```sh
python -m pokerbot.calibrate   # once, a few minutes at most
python -m pokerbot.play        # opens the table in your browser
```

You and the bot both start every hand with 10,000 chips and take turns on the button. The page shows
your result, how you play compared with the bot's standard strategy, and how far the bot has
moved its play because of you. After a hand you can look at the bot's cards and at how it changed its play for you.

Only this computer can open the page. Finished hands are kept in `data/play/hands.jsonl`, so the bot
still knows you the next time. **Start over** makes it forget you and keeps the old hands in a file
next to it.

Poker swings a lot, so next to the chips you won the page shows your result without the luck of the
flop, turn and river cards. The luck of the starting cards, and of the bot's choices where it mixes
its play, stays in. Over 6,000 hands each from five computer players against the standard bot, results
swung 14 to 41% less, so the same certainty would take 26 to 65% fewer hands. The number changes only
when a hand is over, because it uses the bot's cards. `pokerbot/luck.py` explains why it is fair.

## Use

```sh
python -m pokerbot watch --opponent maniac   # print a few hands
python -m pokerbot match                     # play every scripted opponent
python -m pokerbot attack                    # measure how much the bot can lose
python -m pokerbot.calibrate                 # once, before using --adapt
python -m pokerbot match --adapt             # play every opponent with the adapting bot
python -m pokerbot attack --adapt            # try to mislead the adapting bot, then attack it
python -m pokerbot attack --stack 20         # the same with 20 big blinds each
python -m pokerbot.games                     # play whole games until one player has all the chips
python -m pytest                             # run the tests
```

To use a strategy you trained yourself with
[slumbot2019](https://github.com/ericgjackson/slumbot2019) instead of the published one, prepare its
folder once and add `--trained` to any of these commands except `pytest`. `pokerbot/trained.py`
says which files the folder needs. This project does not include such a strategy yet.

```sh
python -m pokerbot.trained FOLDER
python -m pokerbot match --trained FOLDER
```

A trained strategy can also be scored without playing hands, which is far quicker and leaves out the
luck of the cards. The first line below gives what it wins against another one with the same bet
sizes, the second what a perfect opponent wins from the turn on:

```sh
python -m pokerbot.exact FOLDER --against OTHER_FOLDER
python -m pokerbot.exact FOLDER --worst-case turn
```

This cannot score the adapting bot or `--solve`, because they do not play a stored strategy, or a
player with other bet sizes.

You can also train here instead of with slumbot2019's own `run_tcfr`. It follows the same rules, uses
the same files and is several times faster. The folder needs the betting tree and the card groups up to
the turn, which slumbot2019 prepares. Each run goes on from the last stage in the folder:

```sh
python -m pokerbot.train FOLDER --deals 500 --stages 3   # millions of deals in each stage
```

`pokerbot.all_hands` trains the same kind of strategy in another way, which gets strong much sooner. It
draws one board at a time and lets every hand learn on it, in every betting situation:

```sh
python -m pokerbot.all_hands FOLDER --boards 25 --stages 2   # thousands of boards in each stage
```

25 thousand boards take about a minute on 4 cores. Below 15 thousand, only 175 of the 1,755 flops have been
trained. Its strategies are made for a bot that solves the turn and river while it plays, and then 100
thousand boards with 30 card groups on each flop are the best so far (`MEASUREMENTS.md`).

It needs card groups that keep the flops apart, and a folder of its own, because the two ways of
training cannot go on from each other's work.

Scoring and training have C parts, built by `pip install`. If there was no compiler then, install one
(on a Mac, `xcode-select --install`) and run `pip install -e .` again.

`--help` after any command lists its options. The same `--seed` always gives the same result.

## The game

Two players, blinds of 50 and 100 that never rise, no ante and no rake.

On the page for playing the bot, chips carry over from hand to hand, and a game ends when one player
has them all. You choose what each player starts with, up to 200 big blinds together. That keeps every
hand at 100 big blinds or less, because only as many chips as the shorter stack can be lost in a hand,
and the bot has no strategy for more than 100.

The strategy was made for exactly 100 big blinds each. With less at stake the bot goes all in or folds
when stacks are very short, and otherwise fits its usual play to the smaller stack. That is a stopgap:
`MEASUREMENTS.md` says how good it is. Strategies trained for each stack size do better. Give their folder
to `--trained` to play them. This project does not include them yet. The commands for measuring the bot
start every hand with 100 big blinds unless you add `--stack`.

## How it works

| File | What it does |
| --- | --- |
| `pokerbot/table.py` | Runs a hand and enforces the rules. Bots only see a `View` of it. |
| `pokerbot/strategy.py` | Turns a `View` into a probability for each action. |
| `pokerbot/search.py` | Works out the turn and river while playing, on top of a stored strategy. |
| `pokerbot/solver.py`, `_solver.c` | Finds a near-equilibrium strategy for one exact turn or river. |
| `pokerbot/stacks.py` | Lets the strategy play stacks below 100 big blinds. |
| `pokerbot/pushfold.py`, `allin.npy` | Solves all in or fold for very short stacks. |
| `pokerbot/games.py` | Plays whole games, in which chips carry over. |
| `pokerbot/baseline.py` | Downloads and converts the published strategy. |
| `pokerbot/trained.py` | Plays a strategy we trained ourselves, only when asked with `--trained FOLDER`. |
| `pokerbot/depths.py` | Plays strategies trained for other stack sizes, each hand with the nearest size. |
| `pokerbot/exact.py`, `_exact.c` | Scores a trained strategy over all starting hands at once, without playing. |
| `pokerbot/train.py`, `_train.c` | Trains such a strategy, with slumbot2019's rules and files. |
| `pokerbot/all_hands.py`, `_all_hands.c` | Trains one much faster, with all hands at once on each board. |
| `pokerbot/opponents.py` | The bot itself and the scripted opponents. |
| `pokerbot/match.py` | Plays matches and works out the result and its 95% range. |
| `pokerbot/cli.py` | What the commands share: choosing the strategy and saving results. |
| `pokerbot/play.py`, `play.html` | The table for playing against the bot in a browser. |
| `pokerbot/luck.py` | Takes the luck of the board cards out of a finished hand. |
| `Play Poker.command` | Starts that table with a double-click on a Mac. |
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

## Solving while playing

`--solve` makes the bot work out the turn and river during the hand, with the real board, pot and
bets, instead of looking them up. It still uses the stored strategy before the turn. It is off by
default because it takes seconds per hand, and the page for playing does not use it yet. It works
with `match`, `attack` and `watch`, and together with `--trained`, but not with `--stack`, because it
takes both players to have 100 big blinds:

```sh
python -m pokerbot watch --solve --opponent maniac
```

On a Mac, add `--workers 1` to `match` and `attack`, because macOS does not start the workers reliably.

Its C part is built by `pip install`. If there was no compiler then, install one (on a Mac,
`xcode-select --install`) and run `pip install -e .` again. [SOLVING.md](SOLVING.md) has the limits
and the measurements.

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
