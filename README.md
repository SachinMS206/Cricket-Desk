# Cricket Desk

[![tests](https://github.com/SachinMS206/Cricket-Desk/actions/workflows/tests.yml/badge.svg)](https://github.com/SachinMS206/Cricket-Desk/actions/workflows/tests.yml)

I built a trading desk for cricket. It prices a T20 match after every ball, quotes a buy and a sell price, manages the risk, and gets tested on seasons it has never seen.

**[Play: run the desk yourself](https://sachinms206.github.io/Cricket-Desk/play.html)** · **[Replay a match](https://sachinms206.github.io/Cricket-Desk/)** · **[See one shot priced in 3D](https://sachinms206.github.io/Cricket-Desk/replay.html)** · [Technical write-up](DETAILS.md)

![How the desk works: learn each ball, price backwards from the end, quote both sides, test, control risk](media/how-the-desk-works.gif)

## In one minute

- **Real data.** 1,201 IPL matches and 288,978 balls, from 2008 to May 2026.
- **An honest test.** Every choice was made on seasons up to 2024. I then scored the match price once on 140 matches from 2025 and 2026.
- **No edge on accuracy, and I say so.** The engine ties a simple model. What it adds is a consistent price for every possible next ball, which is what quoting and risk control need.
- **Tested on 1,315 more matches.** I wrote the test plan first, then ran the IPL engine unchanged on four other competitions. It still ties the simple model.
- **The best quotes, solved.** A C++ optimiser finds the best bid and ask for every match state and position. It earned 8% to 13% more than hand-tuned rules for the same risk, but lost to them when customers' views were much wider than it assumed.
- **Risk control did the work.** In a market-making simulation, it cut the swing in profit per match by 76%, with little change in income. The cut held between 64% and 81% across nine kinds of customer.
- **Wickets don't come in clusters.** Right after one falls, the next is about 15% *less* likely than the match situation suggests.

## How it works

```mermaid
flowchart LR
    A[Ball-by-ball data<br>18 seasons] --> B[Odds for each ball<br>wicket, dot, 1, 2, 4, 6]
    B --> C[Backward induction<br>a price for every match state]
    P[Player ratings<br>past balls only] --> D
    C --> D[Next-ball scenarios<br>jump risk, one-ball move]
    D --> E[Market maker<br>width, lean, position limit]
    E --> F[P&L explain<br>wickets, runs, balls used]
    C --> G[Test on unseen seasons<br>calibration, benchmark]
```

1. **Learn a ball.** A gradient-boosted model gives the chance of each outcome from the score, balls left and wickets down.
2. **Work backwards.** After the last ball the result is known. Stepping back one ball at a time prices about 800,000 match states, in the same way a tree prices an option.
3. **Quote.** The desk's price widens when a wicket would hurt, and leans against whatever it already holds.
4. **Explain.** Every move in the price splits exactly into wickets, runs, balls used and model reprice.

## Results on seasons it had never seen

| Match price, 140 matches | Brier score (lower is better) |
|---|---|
| **This engine** | **0.1878** |
| Logistic regression benchmark | 0.1884 |
| Coin toss | 0.2500 |

The gap to the benchmark is -0.0006, with a 95% range of -0.0039 to +0.0025. That is a tie, and 140 matches could never settle it: spotting a gap of 0.002 would take about 1,300. So I went and found them.

![Calibration, wicket clustering and desk profit](charts/results.png)

- **What went wrong.** The engine overrated the side batting first. When it said 46%, they won 28% of the time. Most of the miss is 2026, when they won only 37% of matches. Correcting it live from recent results barely helped.
- **Players matter for the ball, not the match.** In the riskiest fifth of batter and bowler match-ups, the model expected 34% more wickets than usual and there were 41% more. The same ratings made no measurable difference to who wins.

## 1,315 matches from other leagues

140 matches were too few to separate the engine from the simple model. So I [wrote down a test plan](PROTOCOL.md), then ran both on the Big Bash, PSL, CPL and men's internationals between full members. Nothing was retrained or tuned.

![Engine against benchmark by league, whether prices move the right amount, and optimal quotes against simple rules](charts/leagues.png)

- **Accuracy is still a tie.** The gap is +0.0005, with a 95% range of -0.0014 to +0.0024. The engine is slightly worse in the PSL, the one league where the range leaves out zero.
- **Its prices pass a harder test.** Honest odds should move, on average, exactly as much as uncertainty falls ([Augenblick and Rabin, 2021](https://ideas.repec.org/a/oup/qjecon/v136y2021i2p933-985..html)). The engine scores 0.97, where 1 is right. The simple model scores 0.72, so its prices are too slow to move.
- **That test caught my own mistake.** I'd added a correction to calm over-confident prices. It gave no accuracy I can prove, and dragged the score down to 0.56. A price that's good for forecasting isn't automatically good for trading.
- **The wicket pattern held up.** Just after a wicket, another was again less likely than later in a partnership.

## The best possible quotes

Leaning against your position is a rule of thumb. [`core.cpp`](cricketdesk/core.cpp) finds the actual best bid and ask for about 700,000 match states and 41 positions, by working back from the end of the match. It takes about 11 seconds. Pricing every state takes 14 milliseconds, 30 times faster than the Python version, with identical answers.

| Customers | Solved quotes against the best rules, at the same risk |
|---|---|
| As the optimiser assumes | **+£7 to +£11 a match** |
| More insiders than it assumes | +£3 to +£26 |
| Half as many customers | +£3 to +£9 |
| Views much closer to fair value | -£5 to +£23 |
| Views much further from fair value | **-£18 to -£12** |

An optimiser is only as good as its picture of the customers. The rules here were picked with hindsight for each crowd, which flatters them.

## Trying to break it

![Which control does the work, whether it survives other customers, and how many matches a real test needs](charts/robustness.png)

- **One control does nearly all the work.** Leaning quotes against the position cuts the swing by 76% on its own. Widening quotes ahead of risky balls cuts it by 11%.
- **I dropped a claim.** I first reported that the controls cost 9% of income. Under other customers it ranges from a small cost to a small gain, so it was noise.
- **No proven edge.** Trading against the simple model as if it were the market made £44 a match on the test seasons, with a 95% range of -£66 to +£163.

## Watch the models run

![Four simulations: a chase played out 5,000 times, two desks trading the same match, all 140 test matches, and 1,000 simulated shots](media/models-running.gif)

[Full-quality video](media/models-running.mp4), filmed from the real code by [`scripts/simulations.py`](scripts/simulations.py):

1. **Monte Carlo against the exact price.** 5,000 simulated finishes of a real chase won 51.1% of the time. Backward induction says 51.4%, inside the sampling error of 0.7 points.
2. **Two desks, one match.** Same prices and customers. One leans its quotes against its position.
3. **All 140 test matches.** The profit or loss of both desks in each.
4. **1,000 simulated shots** fired at the shot model, to check its odds are honest.

## One shot, priced from video

The same idea at a smaller scale: will this ball reach the rope? I tracked a cover drive from two moving TV cameras, rebuilt it in metres, and ran a particle filter that only ever sees the past.

| | |
|---|---|
| ![Thousands of possible futures narrowing as the ball travels](media/how-one-shot-is-priced.gif) | The chance opens at 47%, falls to about 21% when the ball lands and loses pace, and passes 95% 2.1 seconds after contact.<br><br>**Checks left out of the fit**<br>Delivery speed: 143 km/h, 90% range 134 to 152. The TV speed gun read 138.2.<br>One fielder, placed separately by both cameras: 0.2 m apart.<br><br>**Calibration on 1,000 simulated shots**<br>Brier score 0.133, against 0.248 for always quoting the average. |

![The shot rebuilt in 3D](media/one-shot-in-3d.gif)

## Limits

- **No market prices.** Nothing here shows an edge over bookmakers or an exchange. The [Betfair importer](cricketdesk/betfair.py) is written and tested, and waiting for data.
- **Rebuilt data for the other leagues.** The source doesn't mark wides or no-balls, so I worked them out. Against 507 IPL matches with full files, 95% of balls matched exactly, almost none were out by more than one ball, and every result was right.
- **Simulated customers.** Matches and results are real, but the people trading with the desk are not. The income is not evidence of an edge.
- **One tracked shot.** Its calibration test shows the maths is consistent, not that it is right about real cricket.
- **No footage.** The clip is broadcast footage, so it is not included. The tracking code and the tracked positions are.

## Run it

```bash
git clone https://github.com/SachinMS206/Cricket-Desk && cd Cricket-Desk
pip install -e ".[test,charts]"
pytest -q                               # a few seconds, no download needed
python tracking/forecast.py             # price the tracked shot
python scripts/run_all.py               # download the data and rebuild every result, 10 to 20 minutes
python scripts/robustness.py            # try to break the headline results
pip install -e ".[leagues]" && python scripts/other_leagues.py   # the 1,315-match test
python scripts/optimal_desk.py          # solve the best quotes (needs g++), about 15 minutes
python scripts/export_pages.py && python scripts/export_game.py     # rebuild the web page data
python scripts/charts.py && python scripts/videos.py && python scripts/simulations.py
```

<details>
<summary>What is in each file</summary>

```
cricketdesk/
  data.py          Cricsheet JSON to one row per ball
  kernel.py        outcome model and backward induction
  players.py       batter and bowler ratings, player-aware next-ball odds
  marketmaking.py  quoting, position, simulated customers, P&L explain
  evaluate.py      benchmark, calibration, ranges from resampling whole matches
  core.cpp         fast pricing and optimal quotes, in C++
  core.py          compiles and calls it
  optimal.py       optimal quotes against simple rules
  leagues.py       rebuilds match states for other competitions
  betfair.py       score the engine against Betfair Exchange prices
scripts/           rebuild results, pages, charts and videos
tracking/
  camera.py        pan, tilt and zoom camera model
  calibrate.py     find both cameras from the pitch markings
  ball.py          follow the ball
  uncertainty.py   hundreds of re-solves, weighted by gravity
  forecast.py      particle filter and its calibration test
  scan.py          split a long match video into deliveries
  clip.py          everything set by hand for this clip
docs/              the web pages
tests/             14 tests, run on every push
```

</details>

## Credits

Ball-by-ball data from [Cricsheet](https://cricsheet.org) under the Open Data Commons Attribution License, through a [public IPL copy](https://github.com/ritesh-ojha/IPL-DATASET). Other leagues come from [PitchNama](https://github.com/himmatsgrewal/pitchnama)'s table of Cricsheet deliveries (CC BY-SA 4.0), which is downloaded when needed and not copied here. Player detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. I built this with Claude as a coding assistant. The code is under the [MIT License](LICENSE).
