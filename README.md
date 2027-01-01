# DynamicPokerBot
Creating a Poker Bot that changes play based on others' play. Plays heads-up no Limit Texas Hold'em.

The bot starts from a near-GTO strategy that we trained ourselves, works out the turn and river while it
plays, and shifts its betting to the player it faces. You can play against it in your browser. It does not
connect to any poker site. Only one command, which you have to start yourself, goes online to play another
bot, [Slumbot](https://slumbot.com), for play money.

## Set up

You need Python 3.11.4 or newer, about 2 GB of free disk space, 1 GB of free memory and a C compiler. Without
a compiler you can still play with `--no-solve`. If you install one later, run `pip install -e .` again.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m pokerbot.download
```

The last command fetches the strategy (364 MB), checks it and unpacks it to 1 GB. Files go in `data/`; set
`POKERBOT_DATA` to another folder, for every command, to keep them somewhere else.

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
and fetches a new strategy if there is one. Your saved hands stay. If you set the bot up in December 2026 or
earlier, `data/strategy-v0.5.3` and `data/release-v0.5.3` may still be there. The bot no longer needs them, and
deleting them frees several GB.

If something goes wrong:

- **You want to start it from your desktop.** The file has to stay in its folder, so right-click it, choose
  **Make Alias** and move the alias.
- **macOS blocks the file the first time.** That happens if you downloaded the project as a ZIP file. Allow it
  in System Settings, under Privacy & Security, with **Open Anyway**.
- **It says that port 8000 cannot be used,** and the bot is not running. Another program has that port. Quit
  it, or run `.venv/bin/python -m pokerbot.play --port 8001` in the folder.
- **The download stops with a message about certificates.** Your Python is from python.org and has not been
  given any. Open `Python 3.12` in Applications, double-click `Install Certificates.command`, and start again.

## Play against it

```sh
python -m pokerbot.play        # opens the table in your browser
```

You and the bot both start with 10,000 chips, and the blinds are 50 and 100. Chips carry over from hand to
hand, and a game ends when one player has them all. You can start a game with other stacks, up to 200 big
blinds together. That keeps every hand at 100 big blinds or less, and the bot has no strategy for more.

The bot plays before the flop and on the flop from its stored strategy. On the turn and river it works out its
play for the exact cards, bets and stacks, which takes a few seconds on the turn.

The page shows your result, how you play compared with the bot's standard strategy, and how far the bot has
moved its play because of you. After a hand you can look at the bot's cards and decisions. Poker swings a lot,
so next to the chips you won it also shows your result without the luck of the flop, turn and river cards.
That number needs 26 to 65% fewer hands to be as certain (`pokerbot/measuring/luck.py`).

The switch **Use my habits from the flop on** makes the bot work out the flop, turn and river against the way
you play. In tests that won clearly more from weak players, but it takes a few seconds more, and someone who
knows the bot well can mislead it more easily ([EXPLOITING.md](EXPLOITING.md)). It is off whenever you start
the bot.

Only this computer can open the page. Finished hands are kept in `data/play/hands.jsonl`, so the bot still
knows you the next time. **Start over** makes it forget you and keeps the old hands in a file next to it.

## Measure it

These commands play the stored strategy alone unless you add `--solve` (works out the turn and river, which
takes seconds per hand) or `--adapt` (shifts to the opponent). `--help` after any command lists its options,
and the same `--seed` always gives the same result. On a Mac, add `--workers 1`, because macOS does not start
the workers reliably.

```sh
python -m pokerbot watch --opponent maniac   # print a few hands
python -m pokerbot match                     # play every scripted opponent
python -m pokerbot attack                    # how much an attacker who knows the strategy can win
python -m pokerbot attack --adapt            # try to mislead the adapting bot, then attack it
python -m pokerbot.score                     # the main score: what it wins from weak players
python -m pokerbot.sessions                  # what adapting gains over whole sessions
python -m pokerbot.games                     # play whole games until one player has all the chips
python -m pokerbot.exact FOLDER --against OTHER_FOLDER   # compare two strategies without playing
python -m pytest                             # run the tests
```

`match`, `attack`, `score` and `sessions` take `--stack` for other stacks than 100 big blinds.

The bot can also play Slumbot over the internet. Slumbot plays with 200 big blinds, so FOLDER needs a strategy
for that size, which the default one does not have. The site is free and shared by everyone, so the bot plays
one hand at a time and waits between its requests. The second command plays nothing: it takes most of the luck
out of the hands so far, and tells what the bot would have won without adapting.

```sh
python -m pokerbot.slumbot results/slumbot.jsonl --hands 1000 --solve --adapt --trained FOLDER
python -m pokerbot.slumbot results/slumbot.jsonl --score --solve --adapt --trained FOLDER
```

What came out of all this:

- [MEASUREMENTS.md](MEASUREMENTS.md): the strategies, the training, and two matches against Slumbot
- [WEAK-PLAYERS.md](WEAK-PLAYERS.md): the main score and the players it uses
- [ADAPTIVE.md](ADAPTIVE.md): the adapting bot
- [SOLVING.md](SOLVING.md): working out the later streets while playing
- [EXPLOITING.md](EXPLOITING.md): doing that against the opponent's habits
- [FULL-BOT.md](FULL-BOT.md): all parts of the bot together

## Use other strategies

`--trained FOLDER` plays another strategy of our own with any of these commands. In `pokerbot/strategies`,
`depths.py` says how to put strategies for several stack sizes in one folder, and `download.py` how to make
one the default.
`--published` plays the strategy that others published and that the bot played at first. Get it with
`python -m pokerbot.baseline`, which downloads 4.6 GB and needs about 10 GB of disk space and 3 GB of memory.
Before you use `--adapt` with another strategy, run `python -m pokerbot.calibrate` once with the same option.

To train one, FOLDER needs the betting tree and the card groups up to the turn, which
[slumbot2019](https://github.com/ericgjackson/slumbot2019) prepares:

```sh
python -m pokerbot.all_hands FOLDER --boards 25 --stages 4   # thousands of boards in each stage
```

100 thousand boards take about 10 minutes on 4 cores. Each run goes on from the last stage in the folder. These
strategies are made for a bot that solves the turn and river while it plays.

## How it works

The code is in `pokerbot/`, sorted into folders. Each file says at the top what it does.

| Folder | What is in it | Where to start reading |
| --- | --- | --- |
| `game` | The rules: cards, bets, boards, and what each player can see | `table.py` runs a hand |
| `strategies` | The stored strategies, and how to play them with any stack | `strategy.py`, `depths.py` |
| `solving` | Working out the later streets while playing | `search.py` |
| `adapting` | Learning how someone plays, and shifting the bot's play | `adaptive.py`, `opponent_model.py` |
| `page` | The table in the browser | `game.py` |
| `opponents` | Players to test the bot with | `scripted.py` |
| `measuring` | Matches, scores, attacks, and taking the luck out of hands | `match.py`, `score.py` |
| `training` | Training a strategy, and scoring one without playing | `all_hands.py`, `exact.py` |
| `shared` | What the other folders have in common | `cli.py` has the commands' options |

The files next to these folders only start a command: `pokerbot/play.py` is what `python -m pokerbot.play`
runs. The slowest parts are written in C, in the files that end in `.c` and `.h`.

A bet size that our strategy was not trained on is read as a mix of the two nearest ones. With 4 big blinds or
less the bot goes all in or folds before the flop.

Most tests run without any download. Those of the published strategy need its project's code, a small download:
`python -m pokerbot.baseline --code-only`. `pytest -rs` lists what was skipped. The tests run on Linux and partly
on a Mac. Windows has not been tried.

## Credits and licences

This project has the MIT licence, in `LICENSE`.

Our own strategy was trained with [slumbot2019](https://github.com/ericgjackson/slumbot2019) by Eric
Jackson, which has the MIT licence. Nothing from it is copied into this repository.

The published strategy is release v0.5.3 of
[CFR-NLHE-6max](https://github.com/dberweger2017/deepcfr-texas-no-limit-holdem-6-players) by Davide
Berweger Gaillard. Its code is MIT licensed. Nothing from it is copied into this repository. Its
poker engine, `pokers`, has no confirmed licence, so this project does not install or use it.
