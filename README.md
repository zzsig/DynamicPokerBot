# DynamicPokerBot
Creating a Poker Bot that changes play based on others' play. Plays heads-up no Limit Texas Hold'em.

The bot starts from a near-GTO strategy that we trained ourselves, works out the turn and river while
it plays, and shifts its betting to the player it faces. You can play against it in your browser. It
does not connect to any poker site. Only one command, which you have to start yourself, goes online to
play another bot, [Slumbot](https://slumbot.com), for play money. The commands for measuring it play the
stored strategy alone unless you add `--solve` and `--adapt`.

## Set up

You need Python 3.11.4 or newer, about 2 GB of free disk space, 1 GB of free memory and a C compiler.
Without a compiler you can still play with `--no-solve`, but exact scoring and training do not work.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m pokerbot.download
```

The `download` command fetches the strategy (364 MB), checks it and unpacks it to 1 GB. Files go in
`data/`; set `POKERBOT_DATA` to another folder, for every command, to keep them somewhere else. If you
already have the file `stack-sizes-v2.tar.xz`, put it in `data/` first, and it is not downloaded again.

The bot used to play a strategy that others published. You only need that one to compare with it, or
for `--published`: `python -m pokerbot.baseline` downloads 4.6 GB, checks it and converts it, which
takes about 10 GB of disk space and 3 GB of memory. Afterwards you can delete the three `.gz.part`
files in `data/release-v0.5.3/`, but keep the card tables next to them.

The tests run on Linux. On Windows, which has not been tried, matches would run on one processor core,
because Windows lacks a feature that sharing the work needs.

### On a Mac with an M1 or newer

Use Python 3.12. One of the libraries (`eval7`) has no ready-made version for newer Pythons on a Mac.
8 GB of memory is enough. With [Homebrew](https://brew.sh) installed (or skip the first line if you
have Git and Python 3.12 from python.org). Git and Homebrew both bring Apple's C compiler along:

```sh
brew install python@3.12 git
git clone https://github.com/zzsig/DynamicPokerBot.git
cd DynamicPokerBot
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m pokerbot.play
```

Run the steps in this order, and wait for each to finish before the next. The last one downloads the
strategy the first time.

From then on, open the `DynamicPokerBot` folder in Finder and double-click `Play Poker.command`. A
Terminal window opens, and then the table in your browser. Keep that window open while you play, and
close it to stop the bot. If you closed only the browser page, double-click the file again.

To update the bot, run `git pull` in that folder and double-click the file again. It builds what is new
and fetches a new strategy if there is one. Your saved hands stay. If you set the bot up before it had
a strategy of its own, `data/strategy-v0.5.3` and `data/release-v0.5.3` are no longer needed, and
deleting them frees several GB.

The file has to stay in that folder. To start from your desktop, right-click it, choose **Make Alias**
and move the alias there. If you downloaded the project as a ZIP file instead of with `git clone`,
macOS blocks the file the first time: allow it in System Settings, under Privacy & Security, with
**Open Anyway**.

If it says that port 8000 cannot be used and the bot is not running, another program has that port. Quit
that program, or start the bot on another port from the `DynamicPokerBot` folder in Terminal:
`.venv/bin/python -m pokerbot.play --port 8001`.

If the download stops with a message about certificates, your Python is from python.org and has not
been given any. Open `Python 3.12` in Applications, double-click `Install Certificates.command`, and
start the bot again.

## Play against it

```sh
python -m pokerbot.play        # opens the table in your browser
```

The bot plays before the flop and on the flop from its stored strategy. On the turn and river it works
out its play for the exact cards, bets and stacks, which takes a few seconds on the turn. With
`--no-solve` it looks those up as well, and `--published` plays the earlier strategy.

Under "The bot's read on you" there is a switch, **Use my habits from the flop on**. With it the bot works out the
flop, turn and river against the way you play, instead of shifting its standard play a little. In tests that
won clearly more from weak players. It takes a few seconds more on the flop and turn, and someone who knows
the bot well can mislead it more easily ([EXPLOITING.md](EXPLOITING.md)). It is off whenever you start the bot.

You and the bot both start with 10,000 chips and take turns on the button. The page shows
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
python -m pokerbot match --opponent published   # play the strategy that the bot used before
python -m pokerbot attack                    # measure how much the bot can lose
python -m pokerbot match --adapt             # play every opponent with the adapting bot
python -m pokerbot attack --adapt            # try to mislead the adapting bot, then attack it
python -m pokerbot attack --stack 20         # the same with 20 big blinds each
python -m pokerbot.games                     # play whole games until one player has all the chips
python -m pytest                             # run the tests
```

To use another strategy that you trained with
[slumbot2019](https://github.com/ericgjackson/slumbot2019), prepare its folder once and add
`--trained` to any of these commands except `pytest`. `pokerbot/trained.py` says which files the
folder needs, and `pokerbot/download.py` how to make it the one the bot plays by default. Before you use
`--adapt` with it, or with `--published`, run `python -m pokerbot.calibrate` once with the same option.

```sh
python -m pokerbot.trained FOLDER
python -m pokerbot match --trained FOLDER
```

That strategy is for 100 big blinds, and the bot fits it to smaller stacks. Strategies trained for several
stack sizes do better: `pokerbot/depths.py` says how to put them in one folder.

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

25 thousand boards take one to three minutes on 4 cores, depending on the bet sizes. Below 15 thousand,
only 175 of the 1,755 flops have been trained. Its strategies are made for a bot that solves the turn and
river while it plays. With 100 thousand boards (10 minutes) they beat the default one at 100 big blinds
(`MEASUREMENTS.md`).

It needs card groups that keep the flops apart, and a folder of its own, because the two ways of
training cannot go on from each other's work.

Scoring and training have C parts, built by `pip install`. If there was no compiler then, install one
(on a Mac, `xcode-select --install`) and run `pip install -e .` again.

To see how the bot does against a strong bot that we did not make, let it play Slumbot over the internet:

```sh
python -m pokerbot.slumbot results/slumbot.jsonl --hands 1000 --solve --adapt --trained FOLDER
python -m pokerbot.slumbot results/slumbot.jsonl --score --workers 4 --solve --adapt --trained FOLDER
```

Slumbot plays with 200 big blinds, so FOLDER needs a strategy for that size as well, and the default one
has none. The site is free and shared by everyone, so the bot plays one hand at a time and waits between
its requests. The first command plays and counts the chips won. The second one plays nothing: it takes most
of the luck out of these hands, which `pokerbot/aivat.py` explains, and also tells what the bot would have won
without adapting. It needs the same options as the first, and can run while the match is still going on.
`MEASUREMENTS.md` has the result of 10,000 hands: the bot lost 13.9 ± 10.9 big blinds per 100 hands.

`--help` after any command lists its options. The same `--seed` always gives the same result.

## The game

Two players, blinds of 50 and 100 that never rise, no ante and no rake.

On the page for playing the bot, chips carry over from hand to hand, and a game ends when one player
has them all. You choose what each player starts with, up to 200 big blinds together. That keeps every
hand at 100 big blinds or less, because only as many chips as the shorter stack can be lost in a hand,
and the bot has no strategy for more than 100.

The bot has a strategy for each of eleven stack sizes from 3 to 100 big blinds, and plays every hand with
the one that fits its stack best. With 4 big blinds or less it goes all in or folds before the flop.
Solving on the turn and river uses the real stack. The commands for measuring the bot start every hand
with 100 big blinds unless you add `--stack`.

## How it works

| File | What it does |
| --- | --- |
| `pokerbot/table.py` | Runs a hand and enforces the rules. Bots only see a `View` of it. |
| `pokerbot/strategy.py` | Turns a `View` into a probability for each action. |
| `pokerbot/search.py` | Works out the later streets while playing, on top of a stored strategy. |
| `pokerbot/solver.py`, `_solver.c` | Finds a near-equilibrium strategy for one exact turn or river. |
| `pokerbot/flop.py`, `_flop.c` | Does the same for the betting on one exact flop. |
| `pokerbot/stacks.py` | Lets the strategy play stacks below 100 big blinds. |
| `pokerbot/pushfold.py`, `allin.npy` | Solves all in or fold for very short stacks. |
| `pokerbot/games.py` | Plays whole games, in which chips carry over. |
| `pokerbot/download.py` | Downloads the strategy that the bot plays by default. |
| `pokerbot/trained.py` | Plays a strategy we trained ourselves, such as that one. |
| `pokerbot/baseline.py` | Downloads and converts the published strategy, for `--published`. |
| `pokerbot/depths.py` | Plays strategies trained for several stack sizes, each hand with the nearest size. |
| `pokerbot/exact.py`, `_exact.c` | Scores a trained strategy over all starting hands at once, without playing. |
| `pokerbot/train.py`, `_train.c` | Trains such a strategy, with slumbot2019's rules and files. |
| `pokerbot/all_hands.py`, `_all_hands.c` | Trains one much faster, with all hands at once on each board. |
| `pokerbot/opponents.py` | The bot itself and the scripted opponents. |
| `pokerbot/match.py` | Plays matches and works out the result and its 95% range. |
| `pokerbot/cli.py` | What the commands share: choosing the strategy and saving results. |
| `pokerbot/play.py`, `play.html` | The table for playing against the bot in a browser. |
| `pokerbot/luck.py` | Takes the luck of the board cards out of a finished hand. |
| `pokerbot/slumbot.py` | Plays the bot against Slumbot, a strong bot on the internet. |
| `pokerbot/aivat.py` | Takes most of the luck out of the hands of such a match. |
| `Play Poker.command` | Starts that table with a double-click on a Mac. |
| `pokerbot/attack.py` | An attacker that knows the strategy, to measure how much the bot can lose. |

A bet size that our strategy was not trained on is read as a mix of the two nearest ones
(`pokerbot/trained.py`).

The published strategy, which `--published` plays, has a row for 97 million situations, but not for all
of them. When a row is missing or was never learned, the bot tries these in order:

1. If the opponent used a bet size the strategy does not know, use the row for the most similar size.
2. Use the row for the most similar hand strength with the same betting.
3. Use a fixed rule: bet very strong hands, check when it is free, and otherwise call only if the
   hand is strong enough for the price.

`--gaps uniform` switches 2 and 3 off and plays such situations at random, as the original does.

The published strategy raises too freely over bets where it was trained only a little, which is nearly
every bet it faces on the turn and river. Two repairs were tried and removed, because neither passed its
test. `ADAPTIVE.md` explains the adapting bot. `WEAK-PLAYERS.md` explains the main score: what the bot
wins from weak players in the first 50, 100 and 300 hands.
[FULL-BOT.md](FULL-BOT.md) tests all parts of the bot together.

`MEASUREMENTS.md` says how the bot is measured and what came out.

## Solving while playing

The bot works out the turn and river during the hand, with the real board, pot, bets and stacks,
instead of looking them up. It still uses the stored strategy before the turn. The page for playing
does this by default. The commands for measuring only do it with `--solve`, because it takes seconds
per hand and they play thousands. It works with `match`, `attack`, `watch` and `pokerbot.games`, with
any strategy and any `--stack`:

```sh
python -m pokerbot watch --solve --opponent maniac
```

`--solve flop` works out the flop as well, which takes some more seconds for each hand that gets there.

On a Mac, add `--workers 1` to `match` and `attack`, because macOS does not start the workers reliably.

Its C parts are built by `pip install`. If there was no compiler then, install one (on a Mac,
`xcode-select --install`) and run `pip install -e .` again. [SOLVING.md](SOLVING.md) has the limits
and the measurements.

## Tests

The tests run without the strategy download. Tests of the strategy lookup need the original
project's code, a small download: `python -m pokerbot.baseline --code-only`. Tests that need the
full strategy are skipped until it is there, and `pytest -rs` lists what was skipped.

## Credits and licences

This project has the MIT licence, in `LICENSE`.

Our own strategy was trained with [slumbot2019](https://github.com/ericgjackson/slumbot2019) by Eric
Jackson, which has the MIT licence. Nothing from it is copied into this repository.

The published strategy is release v0.5.3 of
[CFR-NLHE-6max](https://github.com/dberweger2017/deepcfr-texas-no-limit-holdem-6-players) by Davide
Berweger Gaillard. Its code is MIT licensed. Nothing from it is copied into this repository. Its
poker engine, `pokers`, has no confirmed licence, so this project does not install or use it.
