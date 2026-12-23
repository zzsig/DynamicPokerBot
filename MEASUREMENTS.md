# Measuring the bot

This plan was written before the final runs. Exploratory runs on other seeds came first, and in
those the bot lost to `calls-too-much`.

## Plan

- **Scripted opponents:** 100,000 hands against each one and against itself, with seed 2026.
  The bot passes if the whole 95% range is above zero against every scripted opponent.
- **Attacker:** 20,000 hands for each of two versions, with seed 2026. One attacks on every street
  and one only checks and calls until the turn. The 95% range should be about ± 20 to 25 bb/100. A
  third version adds bet sizes the strategy does not know. It is slow, so it gets 3,000 hands and
  a range of about ± 60, which can only show a large weakness. There is no pass mark. The result
  is a lower bound on what the bot can lose, and folding every hand would lose 75 bb/100.
- **Gaps:** the bot against `itself-random-gaps`, a copy that plays gaps at random, 200,000 hands
  with seed 2026.

Every result is reported, good or bad. bb/100 means big blinds won per 100 hands.
