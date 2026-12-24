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
| Raises first on the button | 56 / 56 | 50 / 51 | 50 / 44 | 76 / 82 | 52 / 52 | 72 / 73 | 60 / 60 |
| Folds to that raise | 44 / 44 | 37 / 38 | 61 / 71 | 48 / 47 | 36 / 36 | 53 / 52 | 47 / 47 |
| Raises it again | 14 / 14 | 12 / 12 | 12 / 12 | 25 / 33 | 13 / 13 | 17 / 18 | 14 / 14 |
| Bets the flop after raising | 63 / 64 | 56 / 56 | 62 / 64 | 76 / 85 | 61 / 60 | 75 / 84 | 65 / 64 |
| Bets the turn after betting | 49 / 49 | 46 / 46 | 46 / 43 | 54 / 70 | 50 / 50 | 43 / 28 | 46 / 47 |
| Bets the flop otherwise | 20 / 22 | 14 / 20 | 14 / 18 | 24 / 46 | 26 / 28 | 16 / 20 | 19 / 22 |
| Folds to a bet on the flop | 45 / 44 | 37 / 31 | 49 / 54 | 44 / 40 | 51 / 58 | 47 / 46 | 47 / 43 |
| on the turn | 42 / 46 | 33 / 28 | 46 / 54 | 44 / 48 | 45 / 52 | 46 / 48 | 40 / 45 |
| on the river | 52 / 53 | 46 / 36 | 54 / 62 | 54 / 56 | 55 / 54 | 55 / 56 | 53 / 52 |
| Folds to small bets (up to 0.4 pot) | 26 / 29 | 21 / 17 | 27 / 31 | 26 / 29 | 27 / 32 | 27 / 30 | 23 / 18 |
| Folds to about the pot | 56 / 55 | 46 / 38 | 66 / 68 | 60 / 58 | 58 / 66 | 63 / 62 | 63 / 61 |
| Raises a bet on the flop | 13 / 14 | 10 / 11 | 15 / 14 | 19 / 26 | 12 / 11 | 17 / 17 | 14 / 14 |
| Folds when its bet is raised after the flop | 39 / 42 | 36 / 36 | 39 / 37 | 43 / 43 | 38 / 39 | 43 / 43 | 36 / 37 |
| Shown river bets that were bluffs | 25 / 28 | 26 / 24 | 18 / 24 | 28 / 33 | 25 / 25 | 21 / 16 | 23 / 29 |

People also react to the size of a bet, and the bot bets other sizes than they do. So the casual player
was also compared with the bot as its opponent, at the sizes that the bot uses (pooled counts of all
1,064,120 hands, regulars included). It folds 38% to a first raise (real people 43%), 17% when raised after
only calling (16%), 42% to a second raise (44%), 46%, 46% and 61% to a bet on the flop, turn and river (48%,
45% and 58%), and 50% when its bet is raised after the flop (54%). Only when a raise is raised again it folds
too often, 52% instead of 39% (69 cases, about one hand in 350).

In pots of 6 big blinds or more, it folds 73% to 84% to bets of two pots and more on the turn and river, as
casual people do (69% to 84%). To a bet of about one pot on the river it folds less than they do, 49% instead
of 60%. The counts by size are in the same folder.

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
- 40 sessions against all eight players take about 8 minutes on four processor cores. Solving while
  playing (`--solve`) takes far longer.

## The bot's score

The default bot for each stack size, without solving, 40 sessions, seed 7, in bb/100 with 95% ranges.
"Adapting" is the bot with its default settings (0.95 and 10). (Code 46860d1.)

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- |
| station | +18.4 ± 20.0 | +70.1 ± 52.3 | +66.7 ± 34.1 | +121.1 ± 30.1 | +238.8 ± 50.7 |
| nit | +16.4 ± 11.1 | +41.8 ± 30.6 | +32.6 ± 17.9 | +30.2 ± 11.5 | +151.5 ± 35.6 |
| maniac | +34.4 ± 16.7 | +36.2 ± 43.5 | +29.7 ± 29.0 | +52.0 ± 19.9 | +233.3 ± 53.3 |
| fit-or-fold | +25.7 ± 12.5 | +50.8 ± 40.1 | +49.3 ± 30.4 | +52.0 ± 19.0 | +207.0 ± 42.6 |
| one-shot | +29.3 ± 12.5 | +42.1 ± 36.5 | +37.1 ± 23.3 | +32.7 ± 12.3 | +171.3 ± 48.1 |
| chaser | +30.7 ± 13.9 | +62.6 ± 50.0 | +68.8 ± 28.7 | +75.5 ± 19.8 | +220.1 ± 47.3 |
| cheapskate | +20.7 ± 14.1 | +43.1 ± 44.7 | +31.4 ± 25.6 | +45.9 ± 18.7 | +204.3 ± 45.5 |
| slow-player | +25.8 ± 14.0 | +33.9 ± 43.4 | +30.7 ± 26.3 | +29.6 ± 16.1 | +224.5 ± 46.1 |
| **average** | **+25.2 ± 8.2** | **+47.6 ± 27.2** | **+43.3 ± 14.6** | **+54.9 ± 8.3** | **+206.3 ± 28.6** |
| casual (100 sessions) | +22.2 ± 8.7 | +55.0 ± 27.3 | +50.4 ± 18.0 | +56.8 ± 11.2 | +231.3 ± 48.6 |

- **The bot wins from every kind**, 54.9 ± 8.3 on average over 300 hands.
- **Adapting adds** 16.7 ± 10.6 over the first 50 hands, 23.2 ± 7.9 over the first 100 and 29.7 ± 7.2 over 300.
  Over 300 hands it clearly wins more from six of the eight, and from none less. `station` alone brings
  much of it: without that player the average gain over 300 hands is 19.3 ± 6.3.
- **The usual casual player is no harder to beat.** There adapting gains 34.7 ± 8.6 over 300 hands, and
  14.9 ± 12.8 over the first 50.
- **Much is left.** "Reachable" is what someone wins who knows each person's exact habits from the first
  hand (seed 7, 3,000 hands for each player, other cards than the score). That is not perfect play, so
  more may be possible, but no bot that has to learn first can be expected to get there. The bot wins
  about a quarter of it on average: 51% from `station`, and 13% from `slow-player`.
- **Results with very big bets are less certain.** `station` calls bets of over 2.5 pots on the river in 3 of
  10 cases. Of the real people in that group, only 53 such decisions were counted.

Two earlier versions of these players gave other results, so scores of different versions can't be
compared. The first took its habits from poker guides and made too big mistakes: with the earlier settings
(0.8 and 20) and the same cards, adapting gained 72.9 ± 7.6 from it over 300 hands, and 14.0 ± 5.3 from the
second, which was fitted to real people. The second folded too often to raises and very big bets. When
raised after only calling before the flop, it folded half the time, and real people fold 16%. On that version
the default settings won 4.4 ± 3.5 more than the earlier ones. The check on "the weak practice players" in
`ADAPTIVE.md` used the first version.

Raw results: `/mnt/project-files/weak-players/` in the project's shared folder.

## Limits

- The hands are from 2009, and only from people who chose to play one opponent online for small money.
- What someone holds is only known when it is shown, so which hands they fold is a guess that fits how
  often they fold. The same goes for how well they judge their draws.
- Bet sizes only fit on average. Real casual players bet their middling hands smaller than ours do, and
  the real nits, maniacs and one-shots bet about 0.7 pot more often (51% to 60% of their bets, ours 35%).
- A person here never changes because of how the bot plays, except as its habits already say.
