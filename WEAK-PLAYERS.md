# Weak players and the bot's score

The bot is meant to win from poor players, so its main score is what it wins from them in the first
50, 100 and 300 hands. That covers two-player no-limit hold'em with 100 big blinds, in simulation only.

```sh
python -m pokerbot.score --sessions 10                 # a quick look
python -m pokerbot.score --seed 7 --save new.json      # the score, kept for comparing
python -m pokerbot.score --report new.json --over old.json   # two versions, same cards and people
python -m pokerbot.score --reachable 3000              # how much there is to win from each player
python -m pokerbot.score --set final --seed 7          # only for the last test of a change
```

## Who the players are

The older test opponents go by how many hands theirs beats, or play the near-GTO strategy with one
fault. These look at a hand as a beginner does: top pair, a flush draw, two high cards, nothing. Each
has about thirty habits, such as which hands it opens, how much a big bet scares it, and how often it
bluffs the river. Near its limits it goes either way, as people do.

Every session brings a new person of the kind, whose habits all differ a little. So recognizing a kind
helps, but knowing it by heart does not.

| Practice player | Its mistake |
| --- | --- |
| `station` | Plays most hands, calls with any pair or ace, seldom raises |
| `nit` | Waits for good hands and folds to any pressure without one |
| `maniac` | Raises and bets with almost anything |
| `fit-or-fold` | Plays many hands, and gives up on the flop unless it helped |
| `one-shot` | Bets every flop after raising, then stops without a real hand |
| `chaser` | Calls with any draw at any price |
| `cheapskate` | Calls small bets with nearly anything and folds to big ones |
| `slow-player` | Checks great hands and bets poor ones |

The code is in `pokerbot/weak.py`. `Person.decide(view)` gives the exact chance of every action, so a
measurement can take luck out by knowing the opponent's play.

## Rules for the final set

`pokerbot/weak_final.py` holds eight other kinds. They only prove something while nobody tunes the bot
to them, so:

- Whoever works on how the bot plays or adapts does not read that file, and tunes on the practice set.
- Write the settings and the pass marks down first. Then run the final set once, with a seed that
  nobody has used on it.
- The players are called final-1 to final-8. Results may be shared, but not how they play.
- After a final test has been used to change the bot, the next one needs new kinds.

## How the score is worked out

- In a session, two copies of the bot each play one side of the same deals, and start knowing nothing.
  "The first 50 hands" are the first 50 that each copy plays.
- The bot with and without adapting gets the same cards and meets the same people. The gain is the
  difference.
- The average over the players counts each equally. All players of a session share its cards, so the
  95% range is worked out over sessions.
- 40 sessions against all eight players take about 13 minutes on four processor cores. Solving while
  playing (`--solve`) takes far longer.

## The bot's first score

The strategies for each stack size (pull request 20 at fb7be0c), without solving, 40 sessions, seed 7,
in bb/100 with 95% ranges. "Adapting" is the bot with its cautious settings (0.8 and 20).

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- |
| station | +39.0 ± 19.1 | +236.5 ± 66.6 | +304.5 ± 50.2 | +406.1 ± 35.0 | +485.0 ± 56.8 |
| nit | +27.1 ± 6.5 | +30.6 ± 15.5 | +34.4 ± 13.6 | +28.2 ± 6.6 | +123.4 ± 20.7 |
| maniac | +31.4 ± 17.6 | +39.4 ± 45.3 | +34.3 ± 25.4 | +77.3 ± 21.2 | +199.3 ± 60.4 |
| fit-or-fold | +10.9 ± 12.1 | +44.5 ± 35.1 | +45.2 ± 22.8 | +43.8 ± 14.2 | +151.4 ± 37.8 |
| one-shot | +7.3 ± 11.8 | +41.3 ± 34.1 | +22.2 ± 22.5 | +13.2 ± 12.8 | +163.4 ± 45.1 |
| chaser | +16.8 ± 13.5 | +75.0 ± 49.1 | +75.9 ± 31.9 | +117.6 ± 18.7 | +227.1 ± 42.0 |
| cheapskate | +10.8 ± 11.5 | +34.3 ± 37.6 | +30.6 ± 21.7 | +26.1 ± 11.8 | +131.3 ± 34.2 |
| slow-player | +23.4 ± 11.9 | +56.9 ± 31.6 | +44.2 ± 27.1 | +37.9 ± 15.0 | +162.5 ± 35.2 |
| **average** | **+20.8 ± 6.3** | **+69.8 ± 24.2** | **+73.9 ± 17.3** | **+93.8 ± 8.3** | **+205.4 ± 25.5** |

- **Adapting pays:** it wins 34.3 ± 13.5 more over the first 50 hands, 50.2 ± 9.8 over the first 100 and
  72.9 ± 7.6 over 300.
- **Most of that comes from two players** who call too much, `station` and `chaser`. The other six gain
  19.2 ± 5.2 on average over 300 hands.
- **Much is left.** "Reachable" is what someone wins who knows each person's exact habits from the first
  hand (seed 7, 3,000 hands for each player, other cards than the score). That is not perfect play, so
  more may be possible, but no bot that has to learn first can be expected to get there. Against `nit`,
  `one-shot`, `cheapskate` and `slow-player` the bot wins less than a quarter of it.

Raw results: `/mnt/project-files/weak-players/` in the project's shared folder.

## Limits

- The habits come from what poker guides say about weak players, not from records of real hands. No
  two-player statistics of real players have been checked yet.
- A person here never changes because of how the bot plays, except as its habits already say.
