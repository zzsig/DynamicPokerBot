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
| Raises first on the button | 56 / 57 | 50 / 50 | 50 / 44 | 76 / 82 | 52 / 51 | 72 / 70 | 60 / 60 |
| Folds to that raise | 44 / 45 | 37 / 38 | 61 / 70 | 48 / 48 | 36 / 37 | 53 / 54 | 47 / 46 |
| Raises it again | 14 / 14 | 12 / 12 | 12 / 13 | 25 / 32 | 13 / 14 | 17 / 17 | 14 / 14 |
| Bets the flop after raising | 63 / 64 | 56 / 56 | 62 / 65 | 76 / 84 | 61 / 61 | 75 / 85 | 65 / 63 |
| Bets the turn after betting | 49 / 49 | 46 / 47 | 46 / 47 | 54 / 69 | 50 / 47 | 43 / 32 | 46 / 47 |
| Bets into whoever bet or raised last | 12 / 11 | 7 / 6 | 9 / 9 | 16 / 24 | 18 / 18 | 7 / 7 | 10 / 11 |
| Bets the flop when the other player seems weak | 31 / 29 | 25 / 24 | 21 / 23 | 36 / 47 | 35 / 33 | 27 / 28 | 26 / 27 |
| Folds to a bet on the flop | 45 / 45 | 37 / 29 | 49 / 57 | 44 / 44 | 51 / 56 | 47 / 49 | 47 / 45 |
| on the turn | 42 / 42 | 33 / 29 | 46 / 54 | 44 / 40 | 45 / 51 | 46 / 46 | 40 / 42 |
| on the river | 52 / 54 | 46 / 40 | 54 / 63 | 54 / 53 | 55 / 56 | 55 / 59 | 53 / 50 |
| Folds to small bets (up to 0.4 pot) | 26 / 25 | 21 / 15 | 27 / 32 | 26 / 26 | 27 / 34 | 27 / 28 | 23 / 16 |
| Folds to about the pot | 56 / 57 | 46 / 41 | 66 / 70 | 60 / 59 | 58 / 66 | 63 / 64 | 63 / 66 |
| Raises a bet on the flop | 13 / 13 | 10 / 12 | 15 / 15 | 19 / 24 | 12 / 13 | 17 / 17 | 14 / 14 |
| Folds when its bet is raised after the flop | 39 / 37 | 36 / 36 | 39 / 43 | 43 / 41 | 38 / 36 | 43 / 45 | 36 / 32 |
| Of shown hands: bets two pair or better | 67 / 68 | 61 / 58 | 69 / 70 | 75 / 75 | 65 / 69 | 71 / 72 | 70 / 69 |
| raises a bet with those | 43 / 46 | 41 / 43 | 45 / 47 | 44 / 41 | 43 / 47 | 41 / 46 | 46 / 49 |
| bets with nothing or a draw | 21 / 28 | 18 / 18 | 17 / 27 | 38 / 67 | 20 / 28 | 24 / 32 | 20 / 27 |
| Shown river bets that were bluffs | 25 / 25 | 26 / 25 | 18 / 21 | 28 / 40 | 25 / 24 | 21 / 15 | 23 / 25 |

The first two cards of the casual player are like real people's too. This is how strong the hands were with
which people did something before the flop, as the share of all hands that each beats against a random one,
real people first (64,237 choices with hands that had to be shown):

| | A tenth are below | A quarter | Half | Three quarters |
| --- | --- | --- | --- | --- |
| Raises first on the button | 26 / 27 | 49 / 48 | 73 / 72 | 88 / 88 |
| Only calls first on the button | 18 / 17 | 35 / 32 | 57 / 54 | 76 / 73 |
| Calls a raise after that | 19 / 19 | 38 / 36 | 62 / 56 | 78 / 74 |
| Raises in the big blind after a call | 42 / 47 | 69 / 69 | 85 / 85 | 93 / 94 |
| Calls a first raise | 24 / 26 | 47 / 44 | 69 / 66 | 83 / 82 |
| Raises a first raise | 54 / 58 | 78 / 76 | 92 / 89 | 97 / 96 |
| Calls a second raise | 28 / 38 | 53 / 64 | 76 / 79 | 89 / 92 |

Four things that the shown hands say, and that the players do too:

- **People choose hands by looks, not only by strength.** They play suited and connected cards far more often
  than equally strong others, and they mix near their limits. They also only call with good hands on the
  button about as often as with middling ones.

- **A check to whoever bet or raised last says nearly nothing.** First to act against that player, real
  people bet 12% of the time on the flop, 8% on the turn and 15% on the river. With two pair or better
  that is 10%, 9% and 26%. So their great hands are nearly all still there after the check.
- **Hiding great hands and betting poor ones seldom go together.** Whoever bets one more also bets the
  other more (correlation 0.31). So people like `slow-player` exist, but they are not a common type.
- **Bet sizes give hands away a little.** At the same spot a great hand bets about 1.4 times as much as a
  weak pair, more so on the later streets. People differ much in this, and for about one in 20 it is the
  other way round.

People also react to the size of a bet, and the bot bets other sizes than they do. So the casual player
was also compared with the bot as its opponent, at the sizes that the bot uses (pooled counts of all
1,064,120 hands, regulars included). It folds 39% to a first raise (real people 43%), 13% when raised after
only calling (16%), 41% to a second raise (44%), 48%, 47% and 60% to a bet on the flop, turn and river (48%,
46% and 59%), 49% when its bet is raised after the flop (54%), and 39% when its raise is raised (40%).

In pots of 6 big blinds or more, it folds 72% to 78% to bets of two pots and more on the turn (casual people
69% to 80%), and 77% to 88% on the river (75% to 84%). To a bet of about one pot it folds 54% on the turn
(51%) and 56% on the river (60%). The counts by size, of shown hands and of first cards are in the same
folder.

## Rules for the final set

`pokerbot/weak_final.py` holds eight other players. Each is a real person of the counts, drawn at random:
about half from everyone, and the others from the tenth of the people who most hide great hands and bet
poor ones, as far as their hands show. They only prove something while nobody tunes the bot to them, so:

- Whoever works on how the bot plays or adapts does not read that file or `tests/test_weak_final.py`, and
  tunes on the practice set.
- Write the settings and the pass marks down first. Then run the final set once, with a seed that
  nobody has used on it.
- The players are called final-25 to final-32. Results may be shared, but not how they play.
- The set compares two bots fairly, but its average doesn't say how much the bot would win from real casual
  people, because nearly half of the people were picked for one habit.
- After a final test has been used to change the bot, the next one needs new players. final-1 to final-24
  were used on 2026-12-24 and 25 and are gone.

## How the score is worked out

- In a session, two copies of the bot each play one side of the same deals, and start knowing nothing.
  "The first 50 hands" are the first 50 that each copy plays.
- The bot with and without adapting gets the same cards and meets the same people. The gain is the
  difference.
- The average over the players counts each equally. All players of a session share its cards, so the
  95% range is worked out over sessions.
- 40 sessions against all nine players take about 9 minutes on four processor cores. Solving while
  playing (`--solve`) takes far longer.

## The bot's score

The default bot for each stack size, without solving, 40 sessions, seed 7, in bb/100 with 95% ranges.
"Adapting" is the bot with its default settings (0.95 and 10). (Code 86d34d0.)

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- |
| station | +14.2 ± 14.7 | +50.6 ± 45.3 | +32.6 ± 35.8 | +68.5 ± 20.2 | +182.6 ± 46.9 |
| nit | +20.6 ± 10.7 | +34.1 ± 25.3 | +31.6 ± 16.5 | +29.2 ± 10.9 | +139.2 ± 29.9 |
| maniac | +22.4 ± 15.7 | +32.1 ± 40.2 | +24.8 ± 28.4 | +30.1 ± 20.1 | +158.6 ± 47.5 |
| fit-or-fold | +13.2 ± 14.9 | +35.3 ± 40.5 | +23.8 ± 29.4 | +25.4 ± 17.4 | +196.1 ± 41.3 |
| one-shot | +15.4 ± 13.4 | +35.9 ± 37.9 | +21.8 ± 25.5 | +15.1 ± 13.9 | +137.3 ± 40.5 |
| chaser | +17.3 ± 14.4 | +57.3 ± 43.8 | +35.3 ± 29.8 | +21.8 ± 17.0 | +156.8 ± 46.2 |
| cheapskate | +3.7 ± 16.2 | +22.6 ± 29.4 | +17.3 ± 20.6 | +13.5 ± 16.0 | +180.8 ± 40.2 |
| slow-player | +11.2 ± 14.0 | +26.6 ± 38.6 | +10.6 ± 24.1 | +7.5 ± 14.4 | +162.9 ± 45.4 |
| open-book | +16.7 ± 15.5 | +42.8 ± 42.5 | +27.2 ± 28.1 | +21.3 ± 17.4 | +159.3 ± 48.1 |
| **average** | **+15.0 ± 9.5** | **+37.5 ± 25.0** | **+25.0 ± 16.4** | **+25.8 ± 9.1** | **+163.7 ± 26.5** |
| casual (100 sessions) | +7.9 ± 8.2 | +26.4 ± 23.2 | +32.3 ± 15.2 | +15.7 ± 9.6 | +161.4 ± 43.6 |

- **The bot wins**, 25.8 ± 9.1 on average over 300 hands, and clearly so from seven of the nine. From
  `cheapskate` and `slow-player` a win is not certain.
- **Adapting adds little:** 8.6 ± 9.5 over the first 50 hands, 7.9 ± 7.6 over the first 100 and 10.8 ± 6.0
  over 300. Over 300 hands it clearly wins more from two of the nine, `station` and `cheapskate`, and from
  none less. Without `station` the average gain is 5.4 ± 5.5.
- **Against the usual casual player** adapting gains 7.8 ± 6.3 over 300 hands.
  A longer run with other cards and people (300 sessions, seed 5302, for the comparison of strategies)
  gave only 0.7 ± 4.1. Together that is little or nothing.
- **Much is left.** "Reachable" is what someone wins who knows each person's exact habits from the first
  hand (seed 7, 3,000 hands for each player, other cards than the score). That is not perfect play, so
  more may be possible, but no bot that has to learn first can be expected to get there. The bot wins
  about a sixth of it on average: 38% from `station`, and 5% from `slow-player`.
- **The bolder settings help little.** Over the earlier ones (0.8 and 20), with the same cards, they win
  1.6 ± 2.7 more from the average practice player over 300 hands, which may be nothing, and 5.9 ± 5.0 more
  from the casual player. From no player they win clearly less.

Three earlier versions of these players gave other results, so scores of different versions can't be
compared:

1. The first took its habits from poker guides and made too big mistakes. With the earlier settings (0.8
   and 20) and the same cards, adapting gained 72.9 ± 7.6 from it over 300 hands, and 14.0 ± 5.3 from the
   second. The check on "the weak practice players" in `ADAPTIVE.md` used the first version.
2. The second was fitted to real people, but folded too often to raises and very big bets, and after only
   calling before the flop.
3. The third (on main from pull request 22) bet great hands into whoever raised last, in 71% to 77% of the
   cases instead of 9% to 26%. So a check told the bot that no great hand was there. From that version it won
   54.9 ± 8.3 adapting and 25.2 ± 8.2 not adapting. So most of what adapting gained there came from that
   fault, or from others that were corrected with it.

Raw results: `/mnt/project-files/weak-players/` in the project's shared folder.

## Limits

- The hands are from 2009, and only from people who chose to play one opponent online for small money.
- What someone holds is only known when it is shown, so which hands they fold is a guess that fits how
  often they fold. The same goes for how well they judge their draws.
- Bet sizes only fit on average. Real players bet about 0.7 pot more often: 36% of the casual ones' bets
  and 51% to 60% of those of nits, maniacs and one-shots, where ours do about 20%.
- After a bet on the flop, the casual player bets the turn a little too often against whoever made that
  bet: 12% instead of 8% when first to act, and 50% instead of 41% after a check.
- Poor hands are bet a little too often: of those that were shown, 26% instead of 21%. `maniac` bets
  them 69% of the time, much more than its group (38%).
- A person here never changes because of how the bot plays, except as its habits already say.
