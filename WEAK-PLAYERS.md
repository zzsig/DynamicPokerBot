# Weak players and the bot's score

The bot is meant to win from poor players, so its main score is what it wins from them in the first
50, 100 and 300 hands. That covers two-player no-limit hold'em with 100 big blinds, in simulation only.

```sh
python -m pokerbot.score --sessions 10                 # a quick look
python -m pokerbot.score --seed 7 --save new.json      # the score, kept for comparing
python -m pokerbot.score --report new.json --over old.json   # two versions, same cards and people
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

## Limits

- The habits come from what poker guides say about weak players, not from records of real hands. No
  two-player statistics of real players have been checked yet.
- A person here never changes because of how the bot plays, except as its habits already say.
