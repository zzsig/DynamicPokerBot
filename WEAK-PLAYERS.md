# Weak players and the bot's score

The bot is meant to win from poor players, so its main score is what it wins from them in the first
50, 100 and 300 hands. That covers two-player no-limit hold'em with 100 big blinds, in simulation only.

```sh
python -m pokerbot.score --sessions 10                 # a quick look
python -m pokerbot.score --seed 7 --save new.json      # the score, kept for comparing
python -m pokerbot.score --report new.json --over old.json   # two versions, same cards and people
python -m pokerbot.score --reachable 3000              # how much there is to win from each player
python -m pokerbot.score --set casual --sessions 100   # the usual casual player
python -m pokerbot.score --set final --seed 7          # only for the last test of a change
```

## Who the players are

The older test opponents go by how many hands theirs beats, or play the near-GTO strategy with one
fault. These look at a hand as a beginner does: top pair, a flush draw, two high cards, nothing. Each
has about thirty habits, such as which hands it opens, how much a big bet scares it, and how often it
bluffs the river. Near its limits it goes either way, as people do.

Every session brings a new person of the kind, whose habits all differ about as much as real people's
do. So recognizing a kind helps, but knowing it by heart does not.

| Practice player | Its mistake |
| --- | --- |
| `station` | Folds too little: calls with any pair, and often with less |
| `nit` | Waits for good hands and folds to pressure without one |
| `maniac` | Raises and bets with almost anything |
| `fit-or-fold` | Plays many hands, and gives up on the flop unless it helped |
| `one-shot` | Bets nearly every flop after raising, then stops without a real hand |
| `chaser` | Calls at nearly any price with a draw |
| `cheapskate` | Calls small bets with nearly anything and folds to big ones |
| `slow-player` | Checks great hands and bets poor ones |

Few real people make one mistake that clearly. So the score also has the usual casual player, with
`--set casual`: the middle of the counted people, varied like the others. It stays out of the average of
the eight, but it says more about whom the bot will mostly meet.

The code is in `pokerbot/weak.py`. `Person.decide(view)` gives the exact chance of every action, so a
measurement can take luck out by knowing the opponent's play.

## Real people behind them

The habits are fitted to what real people did in two-player no-limit games: 12,564 players on poker
sites in 2009, with big blinds of up to $2 and 60 to 160 big blinds each. The hands are in Juho Kim's
[Dataset of Poker Hand Histories](https://doi.org/10.5281/zenodo.24632964) (CC BY 4.0). It is not part
of this repository; only the counts below are.

- "Casual" is everyone who played 100 to 499 of these hands: 3,228 people and 706,051 hands. They lost
  6 ± 3 bb/100 after the site's fee, which took about 7 from each player in these games. This is the
  average player that every kind starts from.
- For each mistake, the people who make it most were picked by one half of their hands, and counted in
  the other half. Counting the same hands would mistake luck for habit.
- Those groups still mix people who make the mistake clearly with others who hardly do. So the kinds
  here make their own mistake more strongly than their group does: 1.7 to 1.9 standard deviations from
  the casual player, where one in about 25 real people goes that far. (For `cheapskate` that was not
  worked out.) In everything else they follow the group.
- `chaser` and `slow-player` are the casual player with that one mistake put in by hand, because folded
  hands are not shown and so these mistakes cannot be counted.

Real people first, then ours, in % of the times that they could. The counts for each person, without
names, and the scripts are in `/mnt/project-files/weak-players/population/` in the project's shared
folder; `groups_table.py` there prints the real numbers from them.

| | casual | station | nit | maniac | fit-or-fold | one-shot | cheapskate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raises first on the button | 56 / 55 | 50 / 51 | 50 / 44 | 76 / 82 | 52 / 52 | 72 / 72 | 60 / 60 |
| Folds to that raise | 44 / 44 | 37 / 38 | 61 / 71 | 48 / 49 | 36 / 36 | 53 / 53 | 47 / 46 |
| Raises it again | 14 / 14 | 12 / 11 | 12 / 12 | 25 / 32 | 13 / 13 | 17 / 17 | 14 / 14 |
| Bets the flop after raising | 63 / 64 | 56 / 56 | 62 / 63 | 76 / 84 | 61 / 60 | 75 / 84 | 65 / 62 |
| Bets the turn after betting | 49 / 47 | 46 / 46 | 46 / 43 | 54 / 70 | 50 / 50 | 43 / 28 | 46 / 48 |
| Bets the flop otherwise | 20 / 22 | 14 / 19 | 14 / 18 | 24 / 45 | 26 / 28 | 16 / 20 | 19 / 22 |
| Folds to a bet on the flop | 45 / 44 | 37 / 30 | 49 / 54 | 44 / 41 | 51 / 59 | 47 / 46 | 47 / 43 |
| on the turn | 42 / 45 | 33 / 28 | 46 / 54 | 44 / 47 | 45 / 54 | 46 / 49 | 40 / 45 |
| on the river | 52 / 53 | 46 / 38 | 54 / 61 | 54 / 56 | 55 / 53 | 55 / 57 | 53 / 54 |
| Folds to small bets (up to 0.4 pot) | 26 / 30 | 21 / 16 | 27 / 28 | 26 / 29 | 27 / 35 | 27 / 29 | 23 / 16 |
| Folds to about the pot | 56 / 56 | 46 / 38 | 66 / 68 | 60 / 57 | 58 / 65 | 63 / 62 | 63 / 62 |
| Raises a bet on the flop | 13 / 14 | 10 / 11 | 15 / 14 | 19 / 25 | 12 / 11 | 17 / 17 | 14 / 13 |
| Shown river bets that were bluffs | 25 / 27 | 26 / 22 | 18 / 25 | 28 / 34 | 25 / 26 | 21 / 15 | 23 / 30 |

## Rules for the final set

`pokerbot/weak_final.py` holds eight other players, each drawn at random from the counted people. They only
prove something while nobody tunes the bot to them, so:

- Whoever works on how the bot plays or adapts does not read that file or `tests/test_weak_final.py`, and
  tunes on the practice set.
- Write the settings and the pass marks down first. Then run the final set once, with a seed that
  nobody has used on it.
- The players are called final-9 to final-16. Results may be shared, but not how they play.
- After a final test has been used to change the bot, the next one needs new players. final-1 to final-8
  were used by run G in pull request 23 on 2026-12-24 and are gone.

## How the score is worked out

- In a session, two copies of the bot each play one side of the same deals, and start knowing nothing.
  "The first 50 hands" are the first 50 that each copy plays.
- The bot with and without adapting gets the same cards and meets the same people. The gain is the
  difference.
- The average over the players counts each equally. All players of a session share its cards, so the
  95% range is worked out over sessions.
- 40 sessions against all eight players take about 7 minutes on four processor cores. Solving while
  playing (`--solve`) takes far longer.

## The bot's score

The default bot for each stack size, without solving, 40 sessions, seed 7, in bb/100 with 95% ranges.
"Adapting" is the bot with its default settings (0.95 and 10). (Code a43b84d.)

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- |
| station | +18.0 ± 18.5 | +39.0 ± 47.2 | +26.5 ± 28.9 | +59.6 ± 21.4 | +171.8 ± 48.9 |
| nit | +18.4 ± 10.9 | +34.2 ± 29.0 | +27.5 ± 20.2 | +29.1 ± 11.7 | +135.0 ± 36.2 |
| maniac | +37.3 ± 16.3 | +36.5 ± 41.8 | +32.3 ± 24.7 | +48.7 ± 18.4 | +214.6 ± 52.2 |
| fit-or-fold | +25.6 ± 11.4 | +51.0 ± 41.1 | +37.7 ± 25.6 | +40.0 ± 16.5 | +179.6 ± 39.3 |
| one-shot | +28.6 ± 11.7 | +40.5 ± 36.4 | +34.4 ± 22.4 | +30.0 ± 11.4 | +173.6 ± 46.8 |
| chaser | +23.4 ± 11.7 | +39.0 ± 45.1 | +49.0 ± 25.6 | +64.4 ± 17.6 | +213.2 ± 45.8 |
| cheapskate | +21.1 ± 12.7 | +46.4 ± 41.4 | +31.6 ± 23.2 | +45.7 ± 16.8 | +206.6 ± 46.4 |
| slow-player | +25.0 ± 13.0 | +34.4 ± 43.7 | +33.8 ± 24.8 | +27.1 ± 17.4 | +210.2 ± 43.5 |
| **average** | **+24.7 ± 7.3** | **+40.1 ± 27.4** | **+34.1 ± 13.2** | **+43.1 ± 7.5** | **+188.1 ± 27.3** |
| casual (100 sessions) | +20.6 ± 8.0 | +47.9 ± 23.2 | +45.4 ± 15.6 | +43.0 ± 9.4 | +175.3 ± 48.2 |

- **The bot wins from every kind**, 43.1 ± 7.5 on average over 300 hands.
- **Adapting adds little so far:** 14.8 ± 11.2 over the first 50 hands, 15.0 ± 7.9 over the first 100 and
  18.4 ± 6.5 over 300. Over 300 hands it clearly wins more from five of the eight, and from none less.
- **The usual casual player is no harder to beat.** There adapting gains 22.3 ± 7.9 over 300 hands, and
  11.4 ± 10.3 over the first 50.
- **Much is left.** "Reachable" is what someone wins who knows each person's exact habits from the first
  hand (seed 7, 3,000 hands for each player, other cards than the score). That is not perfect play, so
  more may be possible, but no bot that has to learn first can be expected to get there. The bot wins
  less than a quarter of it on average: a third from `station`, and an eighth from `slow-player`.
- **The bolder settings help a little.** On the same cards and people, the earlier ones (0.8 and 20) won
  38.7 ± 7.1 over 300 hands. The difference is +2.7 ± 5.3 over the first 50 hands, +1.8 ± 4.3 over the
  first 100 and +4.4 ± 3.5 over 300. Only `chaser` shows it clearly (+19.1 ± 10.9), and without it the
  others average +2.3 ± 3.6.

An earlier version of these players took its habits from poker guides, before any real hands were
counted. Its `station` could be beaten for at least 485 ± 57. With the earlier settings, the same
strategies and the same cards, the bot won +93.8 ± 8.3 from that version over 300 hands, 72.9 ± 7.6 of it
by adapting. From these players that was 14.0 ± 5.3. So results against exaggerated opponents say little
about real ones, and that includes the check on "the weak practice players" in `ADAPTIVE.md`.

Raw results: `/mnt/project-files/weak-players/` in the project's shared folder.

## Limits

- The hands are from 2009, and only from people who chose to play one opponent online for small money.
- What someone holds is only known when it is shown, so which hands they fold is a guess that fits how
  often they fold. The same goes for how well they judge their draws.
- Bet sizes only fit on average. Real casual players bet their middling hands smaller than ours do, and
  the real nits, maniacs and one-shots bet about 0.7 pot more often (51% to 60% of their bets, ours 35%).
- A person here never changes because of how the bot plays, except as its habits already say.
