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
- 40 sessions against all nine players take about 15 minutes on four processor cores. Solving while
  playing (`--solve`) takes far longer.

## The bot's score

The default bot for each stack size, without solving, 40 sessions, seed 7, in bb/100 with 95% ranges.
"Adapting" is the bot with its default settings (0.95 and 10), which also recognizes types of player. (Code
92f1052, whose bot is that of main at 78b0a8c.)

| Player | Not adapting, 300 hands | Adapting, first 50 | Adapting, first 100 | Adapting, 300 hands | Reachable |
| --- | --- | --- | --- | --- | --- |
| station | +11.1 ± 15.1 | +97.7 ± 46.3 | +69.8 ± 28.4 | +82.1 ± 20.0 | +215.1 ± 47.5 |
| nit | +32.1 ± 12.1 | +38.0 ± 28.4 | +30.7 ± 21.7 | +30.0 ± 12.6 | +173.9 ± 37.3 |
| maniac | +23.8 ± 17.5 | +7.0 ± 41.0 | +14.4 ± 27.3 | +25.4 ± 18.2 | +243.3 ± 52.0 |
| fit-or-fold | +23.2 ± 13.1 | +67.0 ± 34.2 | +58.3 ± 22.7 | +37.2 ± 15.9 | +233.0 ± 42.0 |
| one-shot | +19.1 ± 11.6 | +28.0 ± 26.2 | +21.5 ± 21.5 | +22.4 ± 12.3 | +224.2 ± 48.4 |
| chaser | +29.6 ± 16.2 | +51.6 ± 28.0 | +45.2 ± 18.1 | +42.6 ± 14.3 | +216.0 ± 44.9 |
| cheapskate | +23.5 ± 14.4 | +28.2 ± 35.5 | +25.0 ± 22.5 | +28.8 ± 11.5 | +223.3 ± 40.5 |
| slow-player | +14.8 ± 15.1 | +29.5 ± 31.1 | +7.0 ± 19.0 | +7.1 ± 16.2 | +193.0 ± 46.8 |
| open-book | +20.0 ± 14.5 | +56.5 ± 36.5 | +36.4 ± 24.9 | +23.4 ± 16.5 | +178.1 ± 48.3 |
| **average** | **+21.9 ± 8.9** | **+44.8 ± 19.5** | **+34.3 ± 12.6** | **+33.2 ± 8.9** | **+211.1 ± 28.7** |
| casual (400 sessions) | +14.2 ± 4.4 | +22.4 ± 11.1 | +22.5 ± 7.8 | +23.9 ± 4.6 | +164.9 ± 44.6 |

- **The bot wins**, 33.2 ± 8.9 on average over 300 hands, and clearly so from eight of the nine. From
  `slow-player` a win is not certain.
- **A third to a half of that comes from adapting:** 16.6 ± 11.1 over the first 50 hands, 16.9 ± 10.2 over
  the first 100 and 11.3 ± 7.0 over 300. Over 300 hands it clearly wins more from two of the nine, `station` and
  `fit-or-fold`, and from none less. Much of it is from `station`: without it the average gain over 300 hands
  is 3.9 ± 7.0, which may be nothing.
- **Against the usual casual player** adapting clearly gains over 300 hands: 9.7 ± 3.9, and 10.0 ± 6.1 over
  the first 100. In the first 50 it is not certain, 7.1 ± 8.1. These are seeds 7 (100 sessions) and 8 (300)
  together; alone they gave 9.4 ± 8.1 and 9.8 ± 4.5 over 300 hands.
- **Much is left.** "Reachable" is what someone wins who knows each person's exact habits from the first
  hand (seed 7, 3,000 hands for each player, other cards than the score). That is not perfect play, so
  more may be possible, but no bot that has to learn first can be expected to get there. The bot wins
  about a sixth of it on average, 38% from `station` and 4% from `slow-player`, and 14% from the casual player.

These are the fifth version of the players. The others gave other results, so scores of different versions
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

**The results against these players in `ADAPTIVE.md`, `EXPLOITING.md` and `SOLVING.md` are all from the first four
versions, so from players who chose their first two cards too strictly.** That includes run H, the check after
it, and both final tests on weak players in `EXPLOITING.md`. The comparisons are fair, since both bots met the
same players, but how much is won may change.

Raw results: `/mnt/project-files/weak-players/` in the project's shared folder.

## Limits

- The hands are from 2009, and only from people who chose to play one opponent online for small money.
- What someone holds is only known when it is shown, so which hands they fold is a guess that fits how
  often they fold. The same goes for how well they judge their draws.
- Bet sizes only fit on average. Real players bet about 0.7 pot more often: 36% of the casual ones' bets
  and 51% to 60% of those of nits, maniacs and one-shots, where ours do about 20%.
- After a bet on the flop, the casual player bets the turn a little too often against whoever made that
  bet: 10% instead of 8% when first to act, and 47% instead of 41% after a check.
- Poor hands are bet a little too often: of those that were shown, 28% instead of 21%. `maniac` bets
  them 67% of the time, much more than its group (38%).
- Calls of a second raise before the flop are still a little too strict, see the table of first cards. And
  everyone likes suited and close cards about equally, `chaser` aside, because too few hands are shown to
  count that for each person.
- A person here never changes because of how the bot plays, except as its habits already say.
