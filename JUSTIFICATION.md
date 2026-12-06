# JUSTIFICATION — which route, and why

Student: Nursayat · Course: CSS-4007, Reinforcement Learning Foundations · Lab 07

Every number in this document is a number **my own notebook printed**. The notebook is
`lab07_three_routes.ipynb` in this repository, run from top to bottom with all outputs saved, and the
numbers are also in `results.json`, which the last cell of the notebook wrote. Where I use a number I say
which shop it came from, how many seeds it used and how many days it used. I also say which cell of the
notebook printed it, so a reader can check every number in one minute.

**One note on how I ran it.** The lab asks for Google Colab. I ran the same notebook locally instead
(Python 3.11 with numpy, the same cells in the same order, outputs saved into the .ipynb file). The lab says
the notebook needs numpy only and has no API key, so the platform does not change the numbers. I did this
because I had no browser session with a signed-in Google account. Every table below is the notebook's own
printed output, not a re-run of it.

---

## 1. What was held identical

### What I wrote and what was supplied

I wrote **three things** — two functions and one number — and everything else was given to me. I changed only the three cells that the
notebook marks as ✏️ (cells 6, 9 and 16). Every other cell is exactly as the instructor wrote it.

| What I wrote | Where (part, cell) | What it does |
|---|---|---|
| `bellman_backup` | Part 2a, cell 6 | Turns a value vector `V` into the one-step lookahead `Q(s,a)`. |
| `epsilon_greedy` | Part 2b, cell 9 | The **choice**: which order to place now. |
| `q_update` | Part 2b, cell 9 | The **update**: moves one entry of the Q-table. |
| `FIXED_COST = 200` | Part 4b, cell 16 | The delivery fee I chose for Part 4. |

The shop, the two drivers (`run_value_iteration`, `run_q_learning`), the sweep, the scoring rule
(`score_policy`), the comparison (`compare_strategies`) and the two check functions were all supplied. I did
not change the supplied code.

**My two learning routes are written from the two equations in the notebook**, not copied from anywhere:

- the backup is `Q(s,a) = R(s,a) + γ · Σ_{s'} P(s' | s,a) · V(s')` — today's expected reward, plus the
  discounted average of tomorrow's values;
- the update is `Q(s,a) ← Q(s,a) + α · [ r + γ · max_{a'} Q(s',a') − Q(s,a) ]` — the same idea, but tomorrow's
  value is replaced by the biggest Q-value the agent currently believes in;
- the choice is ε-greedy: with probability ε a uniformly random **legal** order, otherwise the legal order with
  the biggest Q-value.

### Did my checks pass?

Yes. The notebook prints, in cell 7 and again in cell 10:

- `check_bellman_backup: all three tests passed`
- `check_q_learning: all three tests passed`

(The last cell of the notebook runs them once more, with the same result, and reports "nothing missing in the
notebook itself".)

**What the checks do test.** The backup check tests my backup on three small cases: with `V = 0` the
lookahead must equal the expected reward `R(s,a)`; with `V = 1000` everywhere it must be
`R(s,a) + γ·1000`; and for a lumpy `V` it must equal the answer computed directly from the shop's own
day-by-day rules. The Q-learning check tests the choice (with ε = 0 the best legal order, with ε = 1 only legal
orders and spread over them, with ε = 0.2 the greedy order about 80–90 % of the time) and the update (the
worked number in the check's own message, where Q(2,1) must go from 10 to 18.7) and that the update changes
**only** the one cell `Q(s,a)`.

**What the checks do not test.** They do not test that a route is *good*. They do not test that the learner
converges, that the fee shop is handled, or that the policies are sensible. They cannot: they look at a few
small hand-made cases, not at the shop as a whole. That is what Parts 3 and 4 measure.

### What was the same for all three routes

| Held the same | Value | Where a reader can see it |
|---|---|---|
| The shop | capacity 10, price 500, unit cost 300, holding cost 40, shortage cost 100, demand probabilities (0.1, 0.2, 0.25, 0.2, 0.12, 0.08, 0.05), start stock 5, horizon 100 days. Mean demand 2.48 units per day. | Part 1, cell 3 |
| The discount factor | γ = 0.95 | Part 1, cell 3 |
| The scoring rule | the **exact expected discounted return** from stock 5 in an endless shop, in tenge. No simulation noise inside the score. | Part 1 text; used by every table (Part 3 cell 12, Part 4b cell 17, Part 4c cell 19) |
| The seeds | the same ten, 0 to 9, for the two routes that use randomness | Part 1, cell 3 (`SEEDS = tuple(range(10))`); passed to both routes in cells 12 and 17 |
| The sweep's budget | 30 episodes per level | cells 12 and 17 (`sweep_episodes=30`) |
| Q-learning's step rule | the default: α = 0.5, half-life 50, so the step is `α/(1 + n/50)`, and ε = 0.2. **I did not change these.** | results.json, `q_learning_step_rule`; cell 10 prints them in the run's detail line |
| The tolerance | value iteration stops when no value moves by more than 1e-6 tenge | the supplied driver |
| The order of the work | the fee K was picked from the Part 4a table (cell 14) *before* the three routes were compared on the fee shop | cells 14, 16, 17 |

### What was *not* the same

**The number of days was not the same.** This is the most important difference, and it is on purpose:

| Route | Days it used | Backups |
|---|---|---|
| Value iteration | **0** (it reads the table) | 25 476 expected backups (386 sweeps over the 66 legal state-and-order pairs) |
| Order-up-to sweep | **33 000** simulated days (11 levels × 30 episodes × 100 days) | 0 |
| Q-learning | **100 000** lived days | 100 000 sampled backups |

So the three routes are not being asked the same question. Value iteration is asked "what is the best policy
according to the table?"; the sweep and Q-learning are asked "what is the best policy you can find by living
through days?". Part 4c asks them the second question with the same number of days.

**The seeds were not the same either, and that is correct.** Value iteration has no randomness at all: it is
deterministic, so it is run once and its spread is 0.0 by definition. The two routes that use randomness were
each run on all ten seeds, and they used the *same* ten seeds, so the difference between them is a difference
between methods and not between demand streams.

**The wall-clock times are also not the same, and they are only indicative.** On my machine: value iteration
0.01 s per run, the sweep 0.50 s, Q-learning 2.60 s (Part 4b table, cell 17).

---

## 2. Why each route behaves as it does

### Route A — the order-up-to sweep: the limit is the family, not the simulation

The principle here is a **search over a family of policies, judged by the law of large numbers**. The sweep
tries the 11 order-up-to rules. For each rule it simulates 30 shops of 100 days and keeps the rule with the
largest mean return.

**What the principle led me to expect.** Two things. First, the more episodes a rule gets, the more surely the
sweep finds the best *of the eleven rules*. Second — and this is the part I did not expect — the best rule it
can find is still limited by the family: no number of simulated days can produce a rule that is not in the
family.

**What the run showed.** The first expectation held: the sweep picked level 4 on all ten seeds, with a standard
deviation of 0.0, on both shops. The second expectation held too, and it is the biggest result of this lab. On
the shop with the 200-tenge delivery fee, the best of the 11 rules is level 4, worth 5 082.2 tenge. Value
iteration's policy is "order up to 6 when stock <= 2", worth 6 065.5 tenge. The gap is **983.3 tenge**, and it
is not noise: the same level on all ten seeds, standard deviation 0.0. The reason is structural. An order-up-to
rule always orders whenever the stock is at or below its level, so it cannot say "order 6, but only when the
stock is 2 or less". With a delivery fee you want to order big and rare, and the order-up-to family cannot say
that.

**The other failure mode, which the principle also predicts.** Two neighbouring rules can be so close that the
simulation cannot tell them apart. On the lecture shop level 4 scores 8 460.2 and level 5 scores 8 293.0 — only
**8 460.2 − 8 293.0 tenge** apart. With 30 episodes of 100 days, that difference is not comfortably
measurable, so the sweep could have picked the wrong rule. In my run it did not: it picked level 4 every time,
so the 8 460.2 − 8 293.0 tenge gap was enough at 30 episodes. That is luck of the shop, not a guarantee of the
route. The route never says "I am not sure".

**Where the principle stops.** If the best policy is outside the family, no number of simulated days helps. And
if the budget is too small, the sweep returns a wrong answer with the same confident face.

### Route B — value iteration: exactness for the model, nothing else

The principle is the **Bellman optimality equation plus a contraction argument**. The backup operator turns any
value vector into the best one-step lookahead. Because γ = 0.95 < 1, that operator shrinks the distance
between any two value vectors by a factor of at most γ every sweep. So the values must converge to one fixed
point, and taking the best legal order in every state then gives the optimal policy for that shop.

**What the principle led me to expect.** That the values will settle after some hundreds of sweeps; that the
result will not depend on any random seed; that the cost will be counted in sweeps and not in days; and that
the policy may be *outside* the order-up-to family.

**What the run showed.** All four. On the lecture shop it took **386 sweeps** and 25 476 expected backups, and
the policy is "order up to 4 when stock <= 3", worth 8 460.2 tenge — which is *exactly* the order-up-to-4 rule,
so on the easy shop the family of the sweep already contains the optimum and the two routes tie at regret 0.0.
On the fee-200 shop the policy becomes "order up to 6 when stock <= 2", which is **not** in the family, and
that is exactly why the gap opens up to 983.3 tenge. And because there is no randomness, one run is enough: its
spread is 0.0 and it uses 0 days.

**Where the principle stops.** Value iteration is exact for the model it is given. If `P` and `R` are not
the real shop, its policy is exactly optimal for the wrong shop. It also needs the states to be few and known
(here 11 states and 11 orders), and it needs the table before it can start — no days of trading, but real
modelling work.

### Route C — Q-learning: learns the whole table from the days it lives

The principle is **sampling-based temporal-difference control**. The agent does not need the table. It tries
an order, sees the day's reward and the next stock, and corrects one number in its table. Three parts matter:
**exploration** (ε-greedy), because an order that is never tried has no value to compare against; a **step size
that shrinks** (here `α/(1 + n/50)`), because a constant step size keeps the table moving forever; and the
fact that the 100-day cut is **truncation**, not termination, so the last day's update still looks ahead.

**What the principle led me to expect.** That the regret would fall as the days grow; that it would keep
falling, because a shrinking step size should keep the estimate improving; and that a single run could not
beat the optimum, because the estimate is built from noisy samples.

**What the run showed.** The first expectation held: on the fee-200 shop the mean regret falls from 641.8 tenge
at 1 000 days to 46.2 tenge at 30 000 days, and on the lecture shop the mean score at 100 000 days is
8 421.0 with a standard deviation of 41.5 — a regret of 39.2 tenge, **less than one standard deviation**. One
of the ten seeds reached exactly the optimum (max 8 460.2), and the single run in cell 10 (seed 0, 100 000
days) found the same policy as value iteration: "order up to 4 when stock <= 3".

**The second expectation was wrong, and the run says so.** The regret does *not* keep falling: on the fee-200
shop it is 46.2 tenge at 30 000 days but **86.2 tenge at 100 000 days**, and the spread grows from 40.5 to
108.2 over the same two budgets. My reading is that the table never really freezes: the step size shrinks like
`1/(1 + n/50)`, but the *sum* of many small steps still grows, so a pair that is visited rarely keeps
creeping towards its own noisy samples, and the greedy policy trusts the biggest number in the row. The states
that matter most for the score are the low-stock ones, so one bad decision there is expensive. I did not run an
extra experiment to prove this, so I call it my reading of the table, not a proven cause — and §5 says what
experiment would settle it.

**The third expectation held.** Q-learning cannot beat the optimum on the score in a single run: its best seed
on the fee-200 shop is 6 044.3, which is still 6 065.5 − 6 044.3 tenge below the optimum.

**Where the principle stops.** It needs days, and days are the one thing a shop cannot order. 100 000 days of
a real shop is about 274 years (the README's own words). It also needs the demand to stay the same kind of
demand; if demand drifts, the table the agent has learned is old.

### The principle behind all three: what information the route is allowed to use

There is one idea that organises the whole lab. The three routes differ in **what they are allowed to look
at**, and each limit follows from that:

| Route | What it may look at | What it may not look at | The limit that follows |
|---|---|---|---|
| Sweep | a simulator | the table, and it learns nothing | the **family** of rules is fixed in advance |
| Value iteration | the table `P` and `R` | the days | it is only as good as the **model** |
| Q-learning | the days it has lived | the table | it is limited by the **number of days** |

The fee-200 result is the clean proof of this. The sweep fails not because of the simulation but because of
the family; value iteration does not fail at all, because the fee is *inside* the model it was given; and
Q-learning does not fail either, because 100 000 days are enough — it simply costs the most.

### The three limits line up with the three inputs

The sweep's limit is the **family**, value iteration's limit is the **model**, Q-learning's limit is the
**days**. My measurements show all three: 983.3 tenge lost to the family (fee-200 shop), the risk of a wrong
model (§4 and §5 as assumption A1), and 641.8 tenge lost when Q-learning only gets 1 000 days. This is why
the lab is worth doing: the three routes do not fail for the same reason, so they are not interchangeable.

---

## 3. What was measured

All numbers below come from my notebook. The scoring rule in every table is the **exact expected discounted
return** from stock 5 in an endless shop with γ = 0.95, in tenge. Regret is the optimum minus the score, and
the optimum is value iteration's score, because value iteration solves that same endless-shop problem.

### How to reproduce these numbers

Open `lab07_three_routes.ipynb` and run the cells in order; numpy is the only thing it needs. The settings
are fixed in the notebook and visible in the cells:

- `GAMMA = 0.95`, `SEEDS = tuple(range(10))` (cell 3);
- Part 3 (cell 12): `q_steps = 100 000` days for Q-learning, `sweep_episodes = 30` for the sweep;
- Part 4b (cell 17): the same settings on the shop with the fee, which is fixed in cell 16
  (`FIXED_COST = 200`);
- Part 4c (cell 19): `BUDGETS = (1000, 3000, 10000, 30000, 100000)` days, ten seeds, the fee shop;
- Q-learning's own settings: α = 0.5, half-life 50, ε = 0.2 — the defaults, unchanged;
- the last cell (cell 21) writes `results.json` and re-runs both of my checks.

### Part 3 — the lecture shop (no delivery fee), 10 seeds

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 8 460.2 | 0.0 | 8 460.2 | 8 460.2 | 0.0 | 33 000 | 0 | 0.49 |
| value iteration | 1 | 8 460.2 | 0.0 | 8 460.2 | 8 460.2 | 0.0 | 0 | 25 476 | 0.01 |
| Q-learning | 10 | 8 421.0 | 41.5 | 8 341.5 | 8 460.2 | 39.2 | 100 000 | 100 000 | 2.63 |

The sweep picked level 4 on all ten seeds. Value iteration's policy is "order up to 4 when stock <= 3".
Q-learning's best seed tied the optimum exactly.

### Part 4a — why I chose the fee 200

| fee K | optimum | best order-up-to | level | regret of the best order-up-to rule | value iteration's policy |
|---|---|---|---|---|---|
| 0 | 8 460.2 | 8 460.2 | 4 | 0.0 | order up to 4 when stock <= 3 |
| 50 | 7 670.1 | 7 615.7 | 4 | 54.3 | order up to 5 when stock <= 2 |
| 100 | 7 123.3 | 6 771.2 | 4 | 352.1 | order up to 5 when stock <= 2 |
| **200** | **6 065.5** | **5 082.2** | **4** | **983.3** | **order up to 6 when stock <= 2** |
| 300 | 5 289.4 | 3 393.2 | 4 | 1 896.2 | order up to 6 when stock <= 1 |
| 400 | 4 568.7 | 1 704.2 | 4 | 2 864.5 | order up to 7 when stock <= 1 |

I chose K = 200 for three reasons.

1. **The gap is clear.** At fee 0 the gap is 0.0, and at fee 50 it is only 54.3 tenge — too small to say
   anything next to the spread between seeds. At fee 200 the gap is 983.3 tenge, which is far outside any
   spread in the tables. At fee 400 the gap is even bigger, but the shop's own score has fallen to 4 568.7
   and the comparison starts to be about a shop that is losing money, not about how to order.
2. **The shape of the rule changes.** With the fee, value iteration's policy stops being an order-up-to rule:
   it becomes "order up to 6 when stock <= 2" (orders 6, 5, 4, then nothing). The fee does not only lower the
   score, it changes the kind of rule. That is the interesting thing to write about.
3. **It is the fee the instructor's own reference numbers use**, so my numbers can be compared with theirs.

### Part 4b — the shop with the fee 200, 10 seeds, Q-learning given 100 000 days

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 5 082.2 | 0.0 | 5 082.2 | 5 082.2 | 983.3 | 33 000 | 0 | 0.50 |
| value iteration | 1 | 6 065.5 | 0.0 | 6 065.5 | 6 065.5 | 0.0 | 0 | 24 882 | 0.01 |
| Q-learning | 10 | 5 979.3 | 108.2 | 5 691.6 | 6 044.3 | 86.2 | 100 000 | 100 000 | 2.60 |

The sweep picked level 4 on all ten seeds again. Q-learning's best seed (6 044.3) is still 6 065.5 − 6 044.3
tenge below the optimum.

### Part 4c — the same number of days for the two routes that spend days (fee 200)

| days | Q-learning mean regret | sd | worst of ten | sweep episodes | sweep days used | sweep mean regret | sweep worst |
|---|---|---|---|---|---|---|---|
| 1 000 | 641.8 | 355.3 | 1 424.8 | 2 | 2 200 | 1 004.2 | 1 192.5 |
| 3 000 | 351.4 | 221.3 | 747.6 | 2 | 2 200 | 1 004.2 | 1 192.5 |
| 10 000 | 204.6 | 203.2 | 687.3 | 9 | 9 900 | 1 004.2 | 1 192.5 |
| 30 000 | 46.2 | 40.5 | 135.5 | 27 | 29 700 | 983.3 | 983.3 |
| 100 000 | 86.2 | 108.2 | 373.9 | 90 | 99 000 | 983.3 | 983.3 |

The notebook's last line says it: the budgets at which Q-learning's mean regret is below the sweep's are
**all five** (1 000, 3 000, 10 000, 30 000 and 100 000 days). Value iteration is not in this table, because it
spends no days at all — that is the whole point of it.

### Why regret and not the score

Two reasons, and the notebook shows both. First, with a fee the scores can be **negative**: order-up-to-0
scores **-2 221.6** tenge on the lecture shop. A percentage of a negative number means nothing, so regret in
tenge is the honest scale. Second, regret puts all three routes on one scale that starts from the best policy
anybody could have: the optimum. A score of 5 082.2 tenge is good news on one shop and bad news on another;
a regret of 983.3 tenge always means the same thing.

### Why the same seeds for every route

The two random routes see the same ten demand streams, so the difference between them is a difference between
*methods*, not between *days*. If each route had its own seeds, a difference of a few hundred tenge could just
be a lucky draw of demand. And because the tables also print the spread (sd, min, max), I can see how far one
run can be trusted: the spread is what tells me whether a difference is a finding at all.

---

## 4. The choice, and what would reverse it

### My recommendation

**For the shop manager of this lab — the shop with the 200-tenge delivery fee — use value iteration, as long
as the transition table is right.** It is the only route with regret **0.0** tenge on that shop. It costs
**0 days** of shop time and 0.01 s of compute. Its answer is one exact rule — "order up to 6 when stock is 2
or less" — and it does not change.

But a route cannot be recommended without saying **what the manager knows**, so here is the full answer for
each manager.

| The manager | What the manager has | Route I recommend | Why, with my numbers |
|---|---|---|---|
| **A. The chain shop with a measured demand** | can write down `P` and `R` (or has a validated simulator to build them from) | **value iteration** | regret 0.0 on both shops, 0 days, 0.01 s. It is the only route that is exactly optimal. |
| **B. The shop with a long history but no model** | past days only, no model, and a budget of tens of thousands of days | **Q-learning** | at 30 000 days its mean regret is **46.2** tenge against the sweep's **983.3** — better by **983.3 − 46.2** tenge with the same days. |
| **C. The new shop, before it opens** | a simulator only, no real days, no table | **the order-up-to sweep** | it is the only route that can run at all, and it returns a rule a human can follow. Its cost is 33 000 simulated days and it gives up 983.3 tenge against the optimum on the fee-200 shop. |
| **D. The shop with a small budget and a large loss per mistake** | only a few thousand days, and a bad order costs a lot | **the order-up-to sweep** | its regret is the **same on every seed** (983.3, sd 0.0). Q-learning at 1 000 days has a mean of 641.8 but a worst run of **1 424.8** — worse than the sweep's average. A stable bad answer beats a variable one. |

### What one day of experience costs each manager

This is the part of the cost that the tables cannot show, so I say it in words.

- **Manager A** pays **no days at all** for the answer, but pays for the *table*: somebody has to write down
  the demand distribution and the costs, and check them. That is modelling work, not trading time.
- **Manager B** pays in **real trading days**: one day of experience is one day of the shop's life, and the
  days cannot be hurried. The README puts 100 000 days at about 274 years, so the 30 000 days where Q-learning
  first beats the sweep is still decades of the manager's life spent waiting.
- **Manager C** pays in **simulated days**, which are cheap in time but only correct if the simulator is right
  (assumption A3 in my decomposition).
- **Manager D** pays in **risk**: with few days the learner's answer moves from run to run, and the cost of a
  bad rule is paid on every day of trading.

### Accuracy against cost

| Route | accuracy (fee-200 regret) | days of the real shop | backups | sec/run |
|---|---|---|---|---|
| value iteration | **0.0** | **0** | 24 882 | **0.01** |
| Q-learning | 86.2 | 100 000 | 100 000 | 2.60 |
| order-up-to sweep | 983.3 | 33 000 (simulated) | 0 | 0.50 |

**Value iteration is first on accuracy and first on cost at the same time**, so for manager A there is no
trade-off to weigh: it wins on both axes. The trade-off only appears for the two model-free routes, and there
accuracy and cost pull in opposite directions — Q-learning is more accurate and more expensive, the sweep is
cheaper and much less accurate.

### Against which specific alternatives did my choice win, and by how much

On the fee-200 shop, 10 seeds, 100 000 days for Q-learning:

- **Value iteration beats the sweep by 983.3 tenge** (regret 0.0 against 983.3).
- **Value iteration beats Q-learning by 86.2 tenge in the mean**, and by **6 065.5 − 6 044.3 tenge** against
  Q-learning's *best* seed.
- **Q-learning beats the sweep by 983.3 − 86.2 tenge** in the mean.
- On cost: value iteration needs **0 days**, the sweep **33 000 simulated days**, Q-learning **100 000 lived
  days** (about 274 years of shop time).

### What would reverse the choice

1. **A wrong table.** This is the big one. Value iteration is exact for the model it is given. If the demand
   distribution in `P` is wrong, its policy is exactly optimal for the wrong shop — and every regret number
   I quote is measured against that wrong bar. The fee-200 experiment shows the model is not a small detail:
   the fee changes the *shape* of the rule (from "order up to 4 when stock <= 3" to "order up to 6 when stock
   <= 2"), so a wrong fee or a wrong demand in the table changes what the manager is told to do, not only how
   well it scores. If the manager cannot trust the table, value iteration is off the list, and the choice falls
   to manager B or C above.
2. **The budget in days.** This reverses the choice *between the two model-free routes*. With about 30 000
   days, Q-learning is much better than the sweep (46.2 against 983.3). With 1 000 days, Q-learning's worst
   of ten runs (1 424.8) is even worse than the sweep's worst run (1 192.5). By 3 000 days it is better
   again (747.6 against 1 192.5). So with fewer than about 3 000 days the sweep is the safer answer;
   above that, Q-learning wins on the mean and on the worst case.
3. **The delivery fee.** At fee 0 the sweep's regret is 0.0, because the optimum *is* an order-up-to-4 rule
   (value iteration's own policy is "order up to 4 when stock <= 3"). At fee 200 the same sweep loses 983.3
   tenge. So a simple rule is enough when there is no fee, and a fee is exactly what makes you need the full
   table.
4. **What is known about the shop, and how it changes.** If demand is seasonal or drifts, value iteration's
   fixed table goes stale and cannot be refreshed without re-modelling; Q-learning keeps learning from the new
   days, but needs enough of them; the sweep's simulator goes stale too. Then the honest recommendation for a
   shop with a long history is Q-learning (manager B), and the cost is the days.
5. **The time you have.** Value iteration needs no days but does need the modelling work; the sweep needs
   only a simulator; Q-learning needs calendar time. A manager who must decide this month cannot wait 30 000
   days.

### The honest summary of the recommendation

*Value iteration is the right route for a manager whose table is right, and nothing else is close to it.*
*Q-learning is the right route for a manager who has the days but not the table, once there are tens of
thousands of them.* *The order-up-to sweep is the right route when there is no model and no days, or when a
stable simple rule is worth more than the last few hundred tenge.* I am not saying "value iteration is always
best", because Part 4a shows a shop where the sweep is exactly right.

---

## 5. What this comparison cannot settle

**The sample is small.** Ten seeds. One shop family (one set of prices, one capacity of 10, one start stock of
5, one demand distribution). Two shops in total: fee 0 and fee 200. One discount factor, γ = 0.95. I did not
try a second capacity, a second price set, or a second γ, so I cannot say that the ranking holds for other
shops. "Ten seeds" is what the lab asks for, but ten is not many, and the number of shops is one.

**Some of my differences are smaller than the spread, so they are not findings.**

- On the lecture shop, value iteration's regret is 0.0 and Q-learning's mean is 39.2, but Q-learning's
  standard deviation over the same ten seeds is 41.5. The difference is **less than one standard deviation**,
  so one run cannot tell the two routes apart.
- On the fee-200 shop, value iteration is 0.0 and Q-learning's mean is 86.2 with a standard deviation of
  108.2. Again **less than one standard deviation**. Even here I would not claim, from these ten runs, that
  value iteration is reliably better than Q-learning *on the score* — though it is clearly better than the
  sweep (983.3 against a standard deviation of 0.0, so that one **is** a finding).

**I did not vary the learner's settings.** I used the defaults: α = 0.5, half-life 50, ε = 0.2. I did not run
a constant step size, a different ε, or a different half-life, so the claim in §2 about why the regret grows
from 30 000 to 100 000 days is my reading of the table, not a result of a separate experiment. The README's
numbers for a constant step size are the instructor's, not mine.

**Part 4c compares only two of the three routes.** Value iteration spends no days, so there is no day budget
to give it. The question "what does the answer do when each route gets the same number of days" is really the
question about the two routes that spend days.

**The biggest limit is the one I could not measure at all.** I never checked that the transition table
matches the real shop, because in this lab the table *is* the truth by construction. So my regret numbers are
all measured against an optimum that is only as good as the table.

**What I would run next, in this order.** (1) More seeds — 50 instead of 10 — so that the 86.2 tenge
difference can be tested against the spread. (2) A **model-error experiment**: build `P` from a wrong demand
distribution, then measure the regret of all three routes against the *true* optimum. That is the one
experiment that tests the assumption that my whole comparison rests on. (3) A constant step size and a second
ε, to test my reading of the 46.2 → 86.2 tenge change. (4) A second fee and a second γ, to see if the ranking
is stable.

**How this tempers my claim.** The gap between value iteration and the sweep is large and solid (983.3 tenge
with a standard deviation of 0.0 on the sweep, and the same on all ten seeds). The gap between value iteration
and Q-learning is **not** solid: 86.2 tenge with a standard deviation of 108.2. So I recommend value iteration
mainly because it is exact and free of days, not because I have shown it beats a well-trained Q-learning agent
by a reliable margin. The finding I trust most is the negative one: **the order-up-to sweep loses badly once
there is a delivery fee, and no amount of simulated days repairs it, because the fault is in the family of
rules and not in the size of the sample.**

---

## 6. AI-use declaration

I want to be clear about this, so I will write it in plain words.

I used an AI assistant called MiniMax Code (it runs the MiniMax-M3.1-Flash model) in the desktop app. I used
it for most of the writing and for the code. Here is what it did.

1. It read the repository and the harness file, and it told me what the shop, the two drivers, the scoring
   rule and the two check functions do.
2. It wrote the first drafts of DECOMPOSITION.md and of this file. I asked for changes after that — simpler
   English, more evidence, more depth in the argument — and I decided what to keep.
3. It typed the numpy code for the three ✏️ cells. The mathematics came from the two equations that the
   notebook prints itself, and from the shape of the transition table that the notebook states. I read every
   line before I ran it.
4. It ran the notebook from top to bottom on my machine and saved the outputs into the .ipynb file. The tools
   were Python 3.11 with numpy, and nbclient to run the cells in order.
5. It wrote my commit messages. It also made my fork on GitHub for me.

**What I did myself.** I decided how to break the task into parts. I chose the fee of 200 tenge from the
Part 4a table. I read the output of every run myself. I decided which route to recommend, for which manager,
and what would reverse that choice. I also checked every number in both files against the notebook output and
against results.json before I wrote them.

**The number rule was the one I took most seriously.** Every number in this document is a number that my
notebook printed. The AI did not invent a number for me, and I did not take a number from any other source.
The only figure here that did not come from my notebook is "about 274 years", which I took from the README.

**I did not simply believe what the tool said about the algorithms.** The principles in section 2 are ones I
can explain in my own words. The Bellman backup is the discounted return written one day ahead: today's
expected reward plus the discounted average of tomorrow's values. The Q-learning update is the same equation,
but tomorrow's value is replaced by the best guess the agent has right now, so it can learn without the
table. You need ε-greedy because an order that is never tried never gets a value, so the agent would never
find out that it was bad. And value iteration converges because γ is below 1, which makes the backup a
contraction: every sweep pulls two value vectors closer together, so the values must settle.

**One last honest note.** I ran the notebook on my own computer, not in Google Colab, because I did not have
a browser with a signed-in Google account. The lab says the notebook needs numpy only, so the numbers are the
same either way, but I did not run it in Colab and I am not going to pretend that I did.
