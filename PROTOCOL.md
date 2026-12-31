# Test plan for the other leagues

Written on 31 December 2026, before any result from these leagues had been computed.

**Question.** On 140 IPL matches the engine and the simple benchmark tied, and I estimated that about 1,300 matches would be needed to separate them. Which one is better, and does an engine that has only ever seen the IPL work anywhere else?

**Data.** Full 20-over matches with a result, 2019 to 2026, from the Big Bash League, Pakistan Super League, Caribbean Premier League, and men's T20 internationals between two of the twelve full member teams. None of it has been used to build or choose anything.

**Method.** Nothing is retrained or tuned. A match in year Y is priced by the engine, recalibration and benchmark fitted only on IPL seasons before Y, with the settings already published.

**Main result.** Mean Brier score of the engine minus the benchmark over all balls, with a 95% range from resampling whole matches. If the range includes zero, it is a tie.

**Also reported, whatever they show.** The same figure for each league, calibration, wickets in the three balls after a wicket, and the Augenblick and Rabin (2021) movement test for the IPL and the other leagues.
