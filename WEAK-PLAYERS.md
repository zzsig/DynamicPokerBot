# Weak players and the bot's score

The bot is meant to win from poor players, so its main score is what it wins from them in the first
50, 100 and 300 hands. That covers two-player no-limit hold'em with 100 big blinds, in simulation only.

```sh
python -m pokerbot.score --sessions 10                 # a quick look
python -m pokerbot.score --seed 7 --save new.json      # the score, kept for comparing
python -m pokerbot.score --report new.json --over old.json   # two versions, same cards and people
python -m pokerbot.score --reachable 3000              # how much there is to win from each player
python -m pokerbot.score --set casual --sessions 100   # the usual casual player
python -m pokerbot.score --set extreme                 # real people with unusual habits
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
| `slow-player` | Checks or only calls with great hands, and bets poor ones |
| `open-book` | Bets much with great hands and little with weak ones |

Few real people make one mistake that clearly. So the score also has the usual casual player, with
`--set casual`: the middle of the counted people, varied like the others. It stays out of the average of
the nine, but it says more about whom the bot will mostly meet.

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
- `chaser` is the casual player with that one mistake put in by hand. Folded hands are not shown, so
  it cannot be counted.
- What someone does with great or poor hands only shows in the hands that they had to show: those of the
  winner, and of the last to bet the river. Such a hand came up only a few times for each person. So
  `slow-player` and `open-book` are not fitted to a group. They are 1.8 standard deviations from the
  casual player in their mistake, by how much people differ once the luck of few hands is out, and the
  casual player in everything else.
- The players' own hands were counted by the same rule, because shown hands are not a fair sample: a
  hand that made the other player fold was never shown.

Real people first, then ours, in % of the times that they could. The counts for each person, without
names, and the scripts are in `/mnt/project-files/weak-players/population/` in the project's shared
folder; `groups_table.py` there prints the real numbers from them.

| | casual | station | nit | maniac | fit-or-fold | one-shot | cheapskate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raises first on the button | 56 / 57 | 50 / 50 | 50 / 44 | 76 / 82 | 52 / 52 | 72 / 71 | 60 / 60 |
| Folds to that raise | 44 / 46 | 37 / 38 | 61 / 70 | 48 / 49 | 36 / 37 | 53 / 54 | 47 / 45 |
| Raises it again | 14 / 14 | 12 / 11 | 12 / 13 | 25 / 31 | 13 / 14 | 17 / 17 | 14 / 14 |
| Bets the flop after raising | 63 / 64 | 56 / 57 | 62 / 64 | 76 / 84 | 61 / 64 | 75 / 84 | 65 / 66 |
| Bets the turn after betting | 49 / 50 | 46 / 47 | 46 / 49 | 54 / 69 | 50 / 49 | 43 / 29 | 46 / 46 |
| Bets into whoever bet or raised last | 12 / 11 | 7 / 7 | 9 / 9 | 16 / 24 | 18 / 17 | 7 / 7 | 10 / 12 |
| Bets the flop when the other player seems weak | 31 / 30 | 25 / 28 | 21 / 24 | 36 / 46 | 35 / 31 | 27 / 26 | 26 / 25 |
| Folds to a bet on the flop | 45 / 47 | 37 / 33 | 49 / 58 | 44 / 47 | 51 / 59 | 47 / 50 | 47 / 47 |
| on the turn | 42 / 40 | 33 / 25 | 46 / 53 | 44 / 43 | 45 / 49 | 46 / 44 | 40 / 39 |
| on the river | 52 / 52 | 46 / 40 | 54 / 61 | 54 / 53 | 55 / 56 | 55 / 56 | 53 / 52 |
| Folds to small bets (up to 0.4 pot) | 26 / 27 | 21 / 17 | 27 / 31 | 26 / 29 | 27 / 35 | 27 / 29 | 23 / 18 |
| Folds to about the pot | 56 / 59 | 46 / 42 | 66 / 67 | 60 / 60 | 58 / 67 | 63 / 66 | 63 / 67 |
| Raises a bet on the flop | 13 / 13 | 10 / 10 | 15 / 15 | 19 / 24 | 12 / 12 | 17 / 17 | 14 / 13 |
| Folds when its bet is raised after the flop | 39 / 38 | 36 / 36 | 39 / 39 | 43 / 40 | 38 / 38 | 43 / 44 | 36 / 34 |
| Of shown hands: bets two pair or better | 67 / 66 | 61 / 63 | 69 / 70 | 75 / 77 | 65 / 68 | 71 / 72 | 70 / 69 |
| raises a bet with those | 43 / 43 | 41 / 43 | 45 / 45 | 44 / 45 | 43 / 39 | 41 / 42 | 46 / 45 |
| bets with nothing or a draw | 21 / 27 | 18 / 19 | 17 / 24 | 38 / 58 | 20 / 25 | 24 / 28 | 20 / 23 |
| Shown river bets that were bluffs | 25 / 28 | 26 / 24 | 18 / 19 | 28 / 37 | 25 / 24 | 21 / 16 | 23 / 22 |

The first two cards of the casual player are like real people's too. This is how strong the hands were with
which people did something before the flop, as the share of all hands that each beats against a random one,
real people first (64,237 choices with hands that had to be shown):

| | A tenth are below | A quarter | Half | Three quarters |
| --- | --- | --- | --- | --- |
| Raises first on the button | 26 / 27 | 49 / 48 | 73 / 72 | 88 / 87 |
| Only calls first on the button | 18 / 18 | 35 / 33 | 57 / 54 | 76 / 72 |
| Calls a raise after that | 19 / 19 | 38 / 34 | 62 / 54 | 78 / 73 |
| Raises in the big blind after a call | 42 / 39 | 69 / 66 | 85 / 81 | 93 / 92 |
| Calls a first raise | 24 / 26 | 47 / 44 | 69 / 67 | 83 / 82 |
| Raises a first raise | 54 / 59 | 78 / 75 | 92 / 88 | 97 / 96 |
| Calls a second raise | 28 / 36 | 53 / 64 | 76 / 81 | 89 / 92 |

Who wins when a first bet on the river is called shows what people call with. The bettor has to show, and a
caller who doesn't show was beaten. So every such call counts: 14,701 of the casual people, and 8,434 of the
casual player. This is how often the caller won, by how many of all possible hands the bettor's beats:

| The bettor's hand beats | 15% to 30% | 30% to 45% | 45% to 60% | 60% to 75% | 75% to 90% | 90% to 97% |
| --- | --- | --- | --- | --- | --- | --- |
| Real casual people win the call | 99% | 90% | 67% | 36% | 15% | 4% |
| The casual player here | 94% | 81% | 64% | 37% | 18% | 5% |

From -1 (the bettor always loses) to +1 (always wins), the bettor got +0.28 ± 0.02 from real people and gets
+0.19 ± 0.02 here. The groups behind the kinds lie between +0.12 (`nit`) and +0.29 (`station`), and the kinds
between +0.03 and +0.29, also with `nit` the lowest and `station` the highest. How often a first bet makes them
fold depends on what happened before:

| Folds to a first bet, in % | Real casual people | The casual player here |
| --- | --- | --- |
| On the turn, when nobody bet the flop, acting first / second | 57 / 46 | 53 / 41 |
| On the turn, after calling the flop | 35 / 31 | 35 / 31 |
| On the river, when nobody bet flop and turn | 71 / 61 | 73 / 63 |
| On the river, after calling only the turn | 53 / 46 | 56 / 49 |
| On the river, after calling flop and turn | 44 / 37 | 45 / 39 |

Five things that these hands say, and that the players do too:

- **People choose hands by looks, not only by strength.** They play suited and connected cards far more often
  than equally strong others, and they mix near their limits. They also only call with good hands on the
  button about as often as with middling ones.
- **A check to whoever bet or raised last says nearly nothing.** First to act against that player, real
  people bet 12% of the time on the flop, 8% on the turn and 15% on the river. With two pair or better
  that is 10%, 9% and 26%. So their great hands are nearly all still there after the check.
- **People call early with hands that they give up later.** They are not strict: they also call the flop with
  poor hands, and fold any hand that isn't great now and then. So they reach the river with many weak pairs,
  and call there with nearly any pair or ace. Bets with good hands win much from them.
- **Hiding great hands and betting poor ones seldom go together.** Whoever bets one more also bets the
  other more (correlation 0.31). So people like `slow-player` exist, but they are not a common type.
- **Bet sizes give hands away a little.** At the same spot a great hand bets about 1.4 times as much as a
  weak pair, more so on the later streets. People differ much in this, and for about one in 20 it is the
  other way round.

People also react to the size of a bet, and the bot bets other sizes than they do. So the casual player
was also compared with the bot as its opponent, at the sizes that the bot uses (pooled counts of all
1,064,120 hands, regulars included). It folds 39% to a first raise (real people 44%), 13% when raised after
only calling (17%), 38% to a second raise (44%), 48%, 44% and 58% to a bet on the flop, turn and river (48%,
46% and 58%), and 51% when its bet is raised after the flop (54%).

Whoever raised a raise before the flop and is raised again seldom gives up. So does the casual player. Real
people with 60 to 160 big blinds first (2,101 cases), then the casual player with 100 at the average size:

| The raise is to, in big blinds | up to 12 | 12 to 16 | 16 to 20 | 20 to 25 | 25 to 30 | 30 to 40 |
| --- | --- | --- | --- | --- | --- | --- |
| Folds | 5 / 0 | 11 / 5 | 20 / 17 | 29 / 29 | 39 / 34 | 44 / 41 |
| Raises once more or goes all in | 12 / 23 | 17 / 21 | 18 / 21 | 22 / 20 | 27 / 21 | 27 / 21 |

Those who fold more to a second raise also fold more here: a third of the people fold 17%, 25% or 48%, by how
often they fold to a second raise. If the other player goes all in, 55% fold, and 63% of ours. With 35 to 60 big
blinds real people fold 21% and ours 28%, both to raises that are not all in. The counts are in `third_raises.json`.

In pots of 6 big blinds or more, it folds 71% to 80% to bets of two pots and more on the turn (casual people
69% to 80%), and 76% to 87% on the river (75% to 84%). To a bet of about one pot it folds 52% on the turn
(51%) and 55% on the river (60%). The counts by size, of shown hands, of first cards and of called river bets
are in the same folder.

## People with unusual habits

The practice kinds make one mistake clearly and are much like the casual player otherwise. Some real people
are unusual in many ways at once. `--set extreme` plays eight of them, `extreme-1` to `extreme-8` in
`pokerbot/weak_extreme.py`. They are drawn at random from the tenth of the 3,228 casual people whose habits
are the furthest from the middle person's, over 25 habits together and as far as their hands show. None of
them is in a set for final tests, so anyone may read about them and tune the bot on them.

Someone's few hands hold luck too, so each habit was first drawn from what is likely, given the hands and how
much people differ. This is what was aimed at, then what the player here does, in % of the times that it could:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raises first on the button | 40 / 40 | 73 / 74 | 74 / 75 | 39 / 39 | 75 / 75 | 5 / 5 | 88 / 89 | 55 / 55 |
| Only calls first on the button | 35 / 35 | 1 / 1 | 0 / 0 | 59 / 59 | 0 / 0 | 91 / 91 | 0 / 0 | 27 / 26 |
| Folds to a first raise | 26 / 26 | 60 / 60 | 46 / 47 | 41 / 41 | 61 / 62 | 32 / 33 | 45 / 45 | 19 / 19 |
| Bets the flop after raising | 65 / 65 | 11 / 11 | 74 / 75 | 30 / 31 | 85 / 85 | 60 / 59 | 82 / 82 | 92 / 92 |
| Bets the turn after betting | 48 / 49 | 8 / 10 | 73 / 73 | 19 / 18 | 60 / 58 | 69 / 68 | 53 / 52 | 66 / 65 |
| Bets the flop when the other player seems weak | 33 / 29 | 2 / 4 | 35 / 36 | 20 / 14 | 43 / 39 | 38 / 24 | 30 / 35 | 71 / 59 |
| Folds to a bet on the flop | 22 / 28 | 33 / 36 | 64 / 64 | 30 / 30 | 49 / 51 | 45 / 48 | 40 / 45 | 38 / 37 |
| on the river | 39 / 39 | 41 / 40 | 75 / 76 | 40 / 40 | 62 / 63 | 53 / 53 | 50 / 48 | 52 / 52 |
| Raises a bet on the flop | 26 / 25 | 10 / 11 | 8 / 8 | 13 / 14 | 21 / 22 | 6 / 6 | 33 / 34 | 16 / 16 |
| Of shown hands: bets two pair or better | 53 / 53 | 34 / 35 | 81 / 78 | 23 / 23 | 87 / 88 | 43 / 41 | 80 / 77 | 80 / 81 |
| bets with nothing or a draw | 13 / 23 | 2 / 2 | 27 / 46 | 6 / 10 | 39 / 43 | 3 / 9 | 35 / 45 | 42 / 59 |

Over the 25 habits they are 1.0 to 2.1 standard deviations from the middle person, as was aimed at. A habit
misses its aim by about half a standard deviation, and betting with nothing is mostly too frequent. `extreme-2`
hardly ever bets, and still bets a little more often than that person's hands show.

## With fewer than 60 big blinds

All habits are fitted to hands with 60 to 160 big blinds, and all scores here are with 100. For tests with
fewer, 430,000 more hands of casual people were counted. From about 17 on they fold, bet and raise after the flop
about as often as with more, and so do the players here. What differs is going all in. That was added for fewer
than 60, and nothing changes from 60 on. Real people first, then the casual player:

| Big blinds each | 8 to 12 | 17 to 25 | 35 to 50 |
| --- | --- | --- | --- |
| The button's first raise is all in | 23 / 20 | 4 / 6 | 1 / 1 |
| The big blind's raise of a raise is all in | 74 / 83 | 42 / 42 | 13 / 14 |
| Folds to an all in that is the first raise | 77 / 77 | 82 / 84 | 91 / 93 |
| after raising first | 27 / 36 | 57 / 64 | 80 / 82 |
| after raising a raise | 0 / 8 | 6 / 8 | 22 / 22 |
| A bet after the flop is all in, with 1 to 1.5 pots left | 26 / 26 | 21 / 29 | 21 / 24 |
| Folds to a bet on the flop that is not all in | 57 / 49 | 50 / 47 | 47 / 46 |
| on the river | 56 / 60 | 54 / 54 | 52 / 55 |

Before that, these players never made an all in the first raise. And with 17 to 50 big blinds they folded 70% to
86% instead of 6% to 22% when they had raised a raise and the other player went all in.

**The same person plays a little differently with fewer chips.** Of the people who played both, the habits with 17
to 50 big blinds go together with those at 60 to 160 with a correlation of about 0.9 (0.66 to 0.96 for the 15
habits counted), and those with 8 to 17 of about 0.75 (0.45 to 0.90). So each person's habits here move by 0.6 of the
usual difference between two people below 60 big blinds, and by 0.9 up to 17, always the same way. What the bot
learned about someone at 100 big blinds is then mostly right at 25, and less so at 12.

The counts are in `short_stacks.json` in the folder named above.

## Rules for the final set

`pokerbot/weak_final.py` holds eight other players. Each is a real person of the counts, drawn at random:
about half from everyone, and the others from the tenth of the people who most hide great hands and bet
poor ones, as far as their hands show. They only prove something while nobody tunes the bot to them, so:

- Whoever works on how the bot plays or adapts does not read that file or `tests/test_weak_final.py`, and
  tunes on the practice, casual and extreme sets.
- Write the settings and the pass marks down first. Then run the final set once, with a seed that
  nobody has used on it.
- The players are called final-41 to final-48. Results may be shared, but not how they play.
- The set compares two bots fairly, but its average doesn't say how much the bot would win from real casual
  people, because nearly half of the people were picked for one habit.
- After a final test has been used to change the bot, the next one needs new players. final-1 to final-40
  were used on 2026-12-24 and 25 and are gone.

## How the score is worked out

- In a session, two copies of the bot each play one side of the same deals, and start knowing nothing.
  "The first 50 hands" are the first 50 that each copy plays.
- The bot with and without adapting gets the same cards and meets the same people. The gain is the
  difference.
- The average over the players counts each equally. All players of a session share its cards, so the
  95% range is worked out over sessions.
- 40 sessions against all nine players take about 15 minutes on four processor cores. Solving while
  playing (`--solve`) takes far longer.

## The bot's score

The default bot for each stack size, without solving, 40 sessions, seed 7, in bb/100 with 95% ranges.
"Adapting" is the bot with its default settings (0.95 and 10), which also recognizes types of player. (The
bot is that of main at 703b160.)

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- |
| station | +19.6 ± 15.6 | +95.1 ± 39.4 | +65.8 ± 27.4 | +64.1 ± 16.7 | +102.6 ± 47.9 |
| nit | +31.4 ± 12.0 | +29.0 ± 29.9 | +22.7 ± 22.2 | +29.9 ± 15.7 | +101.0 ± 41.0 |
| maniac | +37.2 ± 21.0 | -8.8 ± 34.2 | +12.8 ± 26.6 | +36.3 ± 21.6 | +129.4 ± 55.9 |
| fit-or-fold | +33.2 ± 13.4 | +87.8 ± 39.5 | +69.1 ± 27.4 | +49.0 ± 16.0 | +178.3 ± 51.8 |
| one-shot | +32.6 ± 11.7 | +35.1 ± 31.6 | +32.9 ± 22.5 | +39.0 ± 11.7 | +154.2 ± 51.6 |
| chaser | +35.6 ± 17.3 | +61.7 ± 26.6 | +47.3 ± 22.1 | +48.8 ± 17.5 | +136.5 ± 50.3 |
| cheapskate | +22.7 ± 14.4 | +26.7 ± 42.1 | +29.3 ± 23.5 | +32.6 ± 12.5 | +155.3 ± 47.0 |
| slow-player | +24.0 ± 12.7 | +40.4 ± 28.9 | +26.9 ± 20.7 | +20.2 ± 13.8 | +136.8 ± 49.1 |
| open-book | +39.6 ± 14.8 | +68.3 ± 33.8 | +51.3 ± 24.6 | +37.3 ± 19.3 | +151.7 ± 49.5 |
| **average** | **+30.6 ± 9.0** | **+48.4 ± 20.0** | **+39.8 ± 13.8** | **+39.7 ± 9.3** | **+138.4 ± 31.0** |
| casual (400 sessions) | +26.9 ± 4.5 | +31.2 ± 11.3 | +31.7 ± 8.2 | +33.6 ± 4.7 | +123.9 ± 50.3 |

- **The bot wins**, 39.7 ± 9.3 on average over 300 hands, and clearly so from each of the nine.
- **About a quarter of that comes from adapting:** 9.1 ± 4.7 over 300 hands. Over the first 50 it is 12.8 ± 12.8
  and over the first 100 it is 12.8 ± 9.7. Over 300 hands it clearly wins more from two of the nine, `station` and
  `fit-or-fold`, and from none less. Much of it is from `station`: without it the average gain over 300 hands is
  4.6 ± 5.0, which may be nothing.
- **Against the usual casual player** adapting clearly gains over 300 hands, 6.7 ± 4.0, and 7.2 ± 6.5 over the first
  100. In the first 50 it is not certain, 5.9 ± 8.6. These are seeds 7 (100 sessions) and 8 (300) together; alone
  they gave 7.2 ± 7.5 and 6.5 ± 4.7 over 300 hands.
- **Much is left.** "Reachable" is what someone wins who knows each person's exact habits from the first
  hand (seed 7, 3,000 hands for each player, other cards than the score). That is not perfect play, so
  more may be possible, but no bot that has to learn first can be expected to get there. The bot wins
  29% of it on average, 62% from `station` and 15% from `slow-player`, and 27% from the casual player.

The same bot against the eight people with unusual habits (seed 7, 40 sessions):

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Gain, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- | --- |
| extreme-1 | +46.3 ± 19.8 | +69.2 ± 42.9 | +81.9 ± 33.0 | +112.6 ± 19.7 | +66.2 ± 20.1 | +138.4 ± 56.4 |
| extreme-2 | +25.4 ± 11.3 | +24.4 ± 34.7 | +27.1 ± 24.3 | +29.3 ± 11.6 | +3.9 ± 9.4 | +128.3 ± 41.7 |
| extreme-3 | +37.6 ± 11.1 | +40.3 ± 20.3 | +34.0 ± 19.7 | +31.4 ± 11.4 | -6.3 ± 10.1 | +209.6 ± 46.0 |
| extreme-4 | +29.0 ± 16.7 | +102.0 ± 33.8 | +70.9 ± 21.9 | +50.6 ± 19.9 | +21.6 ± 18.1 | +90.3 ± 48.2 |
| extreme-5 | +34.4 ± 14.3 | +35.9 ± 35.9 | +17.4 ± 27.2 | +29.2 ± 17.2 | -5.2 ± 11.2 | +86.4 ± 50.7 |
| extreme-6 | +34.4 ± 14.3 | +66.8 ± 34.8 | +69.7 ± 21.3 | +59.4 ± 15.1 | +25.0 ± 12.6 | +165.0 ± 35.1 |
| extreme-7 | +62.7 ± 17.8 | +50.0 ± 49.0 | +52.0 ± 31.4 | +77.4 ± 19.6 | +14.7 ± 16.5 | +217.4 ± 65.1 |
| extreme-8 | +43.2 ± 15.8 | +114.5 ± 43.6 | +103.0 ± 31.1 | +111.7 ± 20.1 | +68.5 ± 17.9 | +213.1 ± 65.5 |
| **average** | **+39.1 ± 9.5** | **+62.9 ± 21.8** | **+57.0 ± 14.9** | **+62.7 ± 9.0** | **+23.6 ± 7.5** | **+156.1 ± 32.1** |

- **Adapting wins more from these people:** 23.6 ± 7.5 over 300 hands, and 17.1 ± 7.4 without `extreme-8`, from
  whom it gains the most. That is 14.5 ± 7.6 more than it gains from the nine practice players with the same
  cards. It clearly wins more from four of the eight and from none less. In the first 50 hands the gain is not
  certain, 9.5 ± 14.3.
- **From `extreme-2`, `extreme-3`, `extreme-5` and `extreme-7` it gains nothing clear.** Much is left there: the bot
  wins 15% of what is reachable from `extreme-3`, and 40% on average.

These are the seventh version of the players. The others gave other results, so scores of different versions
can't be compared:

1. The first took its habits from poker guides and made too big mistakes. With the earlier settings (0.8
   and 20) and the same cards, adapting gained 72.9 ± 7.6 from it over 300 hands, and 14.0 ± 5.3 from the
   second. The check on "the weak practice players" in `ADAPTIVE.md` used the first version.
2. The second was fitted to real people, but folded too often to raises and very big bets, and after only
   calling before the flop.
3. The third (on main from pull request 22) bet great hands into whoever raised last, in 71% to 77% of the
   cases instead of 9% to 26%. So a check told the bot that no great hand was there. From that version it won
   54.9 ± 8.3 adapting and 25.2 ± 8.2 not adapting. So most of what adapting gained there came from that
   fault, or from others that were corrected with it.
4. The fourth (on main from pull request 26) chose its first two cards almost strictly by strength, as all
   before it did, so it held too few suited and connected hands. The bot that didn't recognize types yet won
   25.8 ± 9.1 from it adapting and 15.0 ± 9.5 not adapting, and 15.7 ± 9.6 and 7.9 ± 8.2 from its casual
   player. Today's bolder settings won 1.6 ± 2.7 more from it than the earlier ones, which may be nothing,
   and 5.9 ± 5.0 more from its casual player.
5. The fifth (on main from pull request 27) called bets on the river with too good hands, as all before it did.
   When its call ended the hand, the bettor's result was +0.04 on the scale from -1 to +1, and real people give
   +0.28. So the bot's good hands won too little there. The same bot won 33.2 ± 8.9 from it adapting and
   21.9 ± 8.9 not adapting, and 23.9 ± 4.6 and 14.2 ± 4.4 from its casual player.
6. The sixth (on main from pull request 31) folded 77% instead of 30% when its raise of a raise was raised again, as
   all before it did. That comes up in about one hand in 100. The same bot won 40.7 ± 9.5 from it adapting and
   32.3 ± 8.8 not adapting, and 35.5 ± 4.5 and 30.0 ± 4.4 from its casual player. Much more seemed reachable,
   219 ± 30 instead of 138 ± 31, because someone who knew all habits could raise there with nothing.

**The results against these players in `ADAPTIVE.md`, `EXPLOITING.md` and `SOLVING.md` are all from the first four
versions.** Those players chose their first two cards too strictly and called rivers with too good hands. That
includes run H, the check after it, and both final tests on weak players in `EXPLOITING.md`. The comparisons are
fair, since both bots met the same players, but how much is won may change.

Raw results: `/mnt/project-files/weak-players/` in the project's shared folder.

## Limits

- The hands are from 2009, and only from people who chose to play one opponent online for small money.
- What someone holds is only known when it is shown, so which hands they fold is a guess that fits how
  often they fold. The same goes for how well they judge their draws.
- Bet sizes only fit on average. Real players bet about 0.7 pot more often: 36% of the casual ones' bets
  and 51% to 60% of those of nits, maniacs and one-shots, where ours do about 20%.
- After a bet on the flop, the casual player bets the turn a little too often against whoever made that
  bet: 10% instead of 8% when first to act, and 45% instead of 41% after a check.
- Poor hands are bet a little too often: of those that were shown, 27% instead of 21%. `maniac` bets
  them 58% of the time, much more than its group (38%).
- When a river bet is called, the caller still wins a little too often. The gap is widest for bets over the
  pot: there the bettor gets +0.13 ± 0.09 from the casual player and +0.36 ± 0.07 from real people, on the scale from
  -1 to +1. So the bot's big bets with good hands on the river still win a little less from these players than they
  would from real people.
- Calls of a second raise before the flop are still a little too strict, see the table of first cards. And
  everyone likes suited and close cards about equally, `chaser` aside, because too few hands are shown to
  count that for each person.
- With 8 to 25 big blinds, real opponents call more on the button instead of raising (35% to 39% against 15%). They
  do so with more chips too: other people play with few. A person who is met with 100 first does not start to.
- With 8 to 35 big blinds, people fold 20% to 35% to a second raise that is not all in, and the casual player 33% to
  42%. On the flop its all ins are nothing or a draw a little too often.
- With 17 to 50 big blinds, the casual player folds 26% to 30% to an all in of 0.4 to 0.75 pots on the turn, and real
  people 40%.
- A person here never changes because of how the bot plays, except as its habits already say.
