# Measuring the bot

bb/100 means big blinds won per 100 hands. Every result is reported, good or bad.

## Plan

This plan was committed before the final runs, but it is not blind:

- Exploratory runs on other seeds came first. In those the bot, without the cautious rule, lost to
  `calls-too-much`.
- The cautious rule and its limit of 3,000 visits were chosen after seeing results against some of
  these same opponents. A gain against them is weaker evidence than a gain against new ones.

Everything below uses seed 2026 and runs twice on the same deals, with the cautious rule on and off.

- **Scripted opponents:** 100,000 hands against each one. The bot passes if the whole 95% range is
  above zero against every scripted opponent.
- **Head to head:** 200,000 hands with the rule on against the rule off, and 200,000 hands of each
  against `original`, the strategy exactly as published.
- **Attacker:** 20,000 hands for each of two versions. One attacks on every street and one only
  checks and calls until the turn. The 95% range should be about ± 20 to 25 bb/100. A third version
  adds bet sizes the strategy does not know. It is slow, so it gets 3,000 hands and a range of about
  ± 60, which can only show a large weakness. There is no pass mark. The result is a lower bound on
  what the bot can lose, and folding every hand would lose 75 bb/100.

The rule stays on by default if the gain against `calls-too-much` holds and no other result gets
clearly worse, the attacker's included.
