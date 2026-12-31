# Technical write-up

## 1. Odds for one ball

Each delivery ends in one of nine outcomes: a wicket, 0, 1, 2, 3, 4 or 6 runs, or an extra (one run, or five) that does not use up a ball. A LightGBM classifier gives their chances from balls left, wickets down, the scoring rate or required rate, and whether fielding restrictions apply. Recent seasons count for more, with a three-season half-life, because scoring has risen.

Season *Y* is always priced by a model that has only seen seasons before *Y*.

## 2. A price for every state

Let $V(n, b, w)$ be the chance of winning a chase with $n$ runs needed, $b$ balls left and $w$ wickets down. The ends are known: $V = 1$ when $n \le 0$, and $V = 0$ when balls or wickets run out. Scores level counts as one half, for the super over. Then

$$V(n,b,w) = p_W\,V(n,b-1,w+1) + \sum_r p_r\,V(n-r,b-1,w) + p_e\,V(n-1,b,w) + p_{e5}\,V(n-5,b,w)$$

The first innings works the same way and settles into the chase: the value of finishing on $R$ runs is $1 - V(R+1, 120, 0)$.

So today's price is exactly the average of the prices one ball later. The tests check this identity, and check the recursion against brute-force simulation.

A small logistic correction, fitted on earlier seasons' out-of-sample forecasts, then pulls in over-confident prices.

## 3. Risk

Because every state has a price, the effect of any next ball is exact:

| Number | Meaning |
|---|---|
| Wicket move | Price after a wicket, less the price now |
| Dot-ball move | Cost of a ball passing with nothing happening |
| One-ball move | Standard deviation of the price over the next ball |

**P&L explain.** The price change over each ball splits into the ball being used up, then the runs or the wicket, then any reprice by the model. The four parts add up exactly to settlement less the opening price on all 140 published matches, and a test checks it.

## 4. Market making

The desk quotes a contract paying 100 if the side batting first wins. With fair price $m$, position $q$, one-ball variance $\sigma^2$ and expected one-ball move $E|\Delta|$:

$$\text{centre} = m - \gamma q \sigma^2, \qquad \text{half width} = h + \kappa\,E|\Delta|$$

The lean follows the idea in Avellaneda and Stoikov (2008), applied to a contract that settles at 0 or 100, as in [Dalen (2025)](https://arxiv.org/abs/2510.15205). The width term is protection against customers who already know the ball's result.

Two kinds of simulated customer arrive. Ordinary ones have a noisy view around the fair price. A few "courtsiders" see each ball before the desk does. Settings were picked on 2022 to 2024 and then run on 2025 and 2026.

| Per match, 2025 and 2026 | Fixed quotes | With controls |
|---|---|---|
| Average income | £112 | £102 |
| Swing (standard deviation) | £393 | £94 |
| Worst single run | -£1,772 | -£285 |

Ordinary customers trade around the desk's own fair price, so the average is built in by assumption. Only the difference in risk between the two columns means anything, and the gap in average income is within simulation noise.

**Which control matters.** Ten runs per match, 2025 and 2026:

| | Swing | Cut | Worst single run | Peak position |
|---|---|---|---|---|
| Fixed quotes | £403 | | -£1,772 | 10.9 lots |
| Width only | £358 | 11% | -£1,275 | 9.8 lots |
| Lean only | £97 | 76% | -£327 | 6.6 lots |
| Both | £96 | 76% | -£285 | 6.3 lots |

**Other customers.** I varied how often ordinary customers arrive (30%, 60% or 90% of balls) and how often a courtsider does (never, 8% or 20%). The cut ranged from 64% to 81%. Average income moved by no more than £9 a match in either direction, and the gains came where courtsiders were common.

## 5. Testing

- **Ranges resample whole matches.** The 240 balls of a match share one result. Treating them as independent would make every range far too narrow.
- **The benchmark** is one logistic regression per innings on balls left, wickets, runs and required rate. It was slightly ahead on the choice seasons (0.1823 against 0.1834) and slightly behind on the test seasons. Neither gap is meaningful. Judging by how much the gap varies between matches, an 80% chance of detecting a true gap of 0.002 needs about 1,300 matches, and 0.001 needs about 5,300.
- **Trading the gap.** Once an over I compared the two prices and traded one lot against the simple model when they differed by 2 points or more, paying 1 point each time. The threshold was picked on 2021 to 2024, where it made £7 a match (95% range -£120 to +£130). On the test seasons it made £44 (-£66 to +£163). Neither is distinguishable from zero.
- **What I tried and dropped.** Team strength ratings, ground scoring levels, and a chase model that also sees the target as a clue to the pitch. None improved the choice seasons.
- **A second look, disclosed.** The player-aware next-ball odds were built after I had seen the match-price results for 2025 and 2026. They were chosen on earlier seasons and had not been scored on those two before, but they are not as clean a test as the match price.

**Clustering.** Actual wickets divided by the model's expected wickets, by balls since the last one:

| Balls since a wicket | 2017 to 2024 | 2025 and 2026 |
|---|---|---|
| 0 to 2 | 0.86 | 0.82 |
| 3 to 5 | 0.95 | 0.98 |
| 6 to 11 | 1.00 | 0.99 |
| 12 to 23 | 1.08 | 1.05 |
| 24 or more | 1.10 | 1.07 |

New batters probably play safe, and set batters take more risks. The data cannot separate the two.

## 6. Tracking a shot from television

1. **Fix the clock.** Every sixth frame of the clip repeats, so it plays 1.2 times too slowly. The repeats come out first.
2. **Solve the cameras.** Each camera has one position, plus pan, tilt, roll and zoom per frame. The creases have fixed sizes under the Laws of Cricket. Grass texture, matched between frames, carries the solve through the pan.
3. **Avoid a false solve.** At long zoom, distance and focal length trade off. One early solution fitted the pixels with the camera 2.7 m off the ground. Two points seen by both cameras at the cut settled it.
4. **Recover height.** The ball's path along the ground is straight, so each line of sight meets an upright plane at one point.
5. **Weigh by gravity.** Of 400 disturbed solves, those in which the ball falls at the right rate count for more.

The filter then follows 200,000 versions of the shot, each with its own speed, bounce and grass drag. The starting range for drag comes from [ball-roll tests on natural turf](https://core.ac.uk/download/213012619.pdf) and [sports-turf standards](https://store.astm.org/stp25348s.html), not from this clip. Starting from slower or faster grass moves the low point from about 21% to anywhere between 10% and 35%.

With 20,000 versions the low point wandered between 19% and 24% from one random seed to the next. With 200,000 it stays at 21%.

The first version failed its own calibration test. Events it called 1% likely happened 21% of the time, because the filter collapsed onto a few versions. Resampling with the full covariance between speed and drag fixed it.

The camera positions, the ball's direction and the rope come from the whole clip. Only the probability is free of look-ahead.

`scan.py` splits a longer video into shots and picks out deliveries. On two test clips it found all six bowling-end shots among 17, with no false alarms. That is a small sample.

## 7. Betfair prices

`python -m cricketdesk.betfair FOLDER` reads historical Match Odds files. The prices belong to Betfair, so none are included. Cricsheet has no clock times, so the comparison leans on two moments that need no guess about pace: just before play, and the innings break. The ball-by-ball comparison is approximate.
