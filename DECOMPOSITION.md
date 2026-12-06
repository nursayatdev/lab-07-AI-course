# DECOMPOSITION — the task in named parts, before any code

This document was written first, on purpose, before I opened the notebook. I did not run any code when I wrote it.
The only things I read were the README, `lab07_core.py` (the shop and the harness) and the notebook template.

**The task I am decomposing.** *Get an ordering policy for the Lecture 11.1 shop in three different ways (an
order-up-to sweep, value iteration, Q-learning). Score all three with one scoring rule. Change one condition of
the shop (a delivery fee) and compare again. Give the sweep and Q-learning the same number of days and compare
again. Then say in writing which route I recommend, and for which shop manager.*

**The one idea behind my split.** The three routes need *different information*. The sweep needs a simulator.
Value iteration needs the transition table. Q-learning needs days of experience. The lab asks me to compare them
under one rule, so the first thing I had to decide was: *what is the same for everybody, and what is different
by route?* That is where I cut the task.

---

## 1. The subproblems

I split the task into **eight named subproblems**. Each one does one job, has one output, and says what it must
not do.

| # | Name | What it does, in one sentence | What it needs | What it must NOT do |
|---|---|---|---|---|
| SP1 | **The common ground: shop, discount, scoring rule** | Fix the shop, fix γ, fix the one rule that will score every route, and fix the list of legal orders. | Only the given parameters of the task. | Decide anything about the routes. |
| SP2 | **Route A — the order-up-to sweep** | Simulate the shop for every level S = 0..10, keep the level with the best mean return, and return the policy "order up to S". | A simulator only. | Read the table, or do any learning. |
| SP3 | **Route B — value iteration** | Repeatedly apply the Bellman backup on the transition table until the values stop moving, then take the best legal order in every state. | The model: the transition table `P` and the rewards `R`. | Use days of experience. |
| SP4 | **Route C — Q-learning** | Live in the shop for a fixed number of days, and after every day move one entry of the Q-table a little towards what that day showed. | Days of experience only. | See the table `P` or `R`. |
| SP5 | **The comparison under one rule** | Score the policy of each route with the same rule, compute regret against the optimum, and repeat the two random routes over the same ten seeds. | The three policies from SP2, SP3, SP4 and the rule from SP1. | Use different seeds for the two random routes. |
| SP6 | **Change one condition: the delivery fee** | Add a fee K > 0 to the shop and run all three routes again, with everything else the same. | SP1 to SP5, plus one number K. | Change any other parameter of the shop. |
| SP7 | **Same number of days for the two routes that spend days** | Give Q-learning and the sweep the same budget of days and compare their regret, for several budgets. | SP2, SP4 and the fee shop from SP6. | Give the two routes different numbers of days. |
| SP8 | **The decision and the evidence pack** | Choose a route, write the reason, write the limits, and save the numbers to `results.json`. | SP5, SP6, SP7. | State a number the notebook did not print. |

### Is there overlap? Is anything missing?

**No two subproblems do the same work.** SP2, SP3 and SP4 each produce *one policy*, and each one uses a different
source of information. SP5 does not produce a policy; it only *measures* the three policies that already exist.
SP6 and SP7 do not produce new policies either; they change one condition of the shop, or one budget of days.
SP8 writes; it does not compute. The "must not" column above is my no-overlap check: no subproblem is allowed
to touch another one's job.

**Nothing in the task is missing.** Here is how a reader can check that. I take the four things the task asks
for and put them against my list:

| What the task asks for | Which subproblem does it |
|---|---|
| "An ordering policy by each of three routes" | SP2, SP3, SP4 |
| "Score all three by one rule" | SP1 (the rule) + SP5 (the scoring) |
| "Change one condition and compare again" | SP6 (fee K) |
| "See what the answer does when each route gets the same number of days" | SP7 |
| "Justify a choice in writing" | SP8 |
| "Write the decomposition down before any code" | The plan itself (this file, committed first) |

Every row of the task statement has exactly one owner, and no row has two. That is my completeness check: every
sentence of the task maps to a subproblem, and every subproblem is named in the task statement. The same check
also shows that the three routes are not hidden inside a single "get a policy" subproblem, because the task
treats them as three separate things to compare.

**How a reader can check the boundaries are right.** For each boundary, ask one question: *if this subproblem
were moved into another one, would the other one still be able to do its job alone?* SP1 could be moved into
SP5, and then the document could not say that the rule was fixed **before** the routes ran. SP6 could be moved
into SP2, SP3 and SP4, and then the fee would be a part of three subproblems instead of one condition. SP7
could be merged into SP4, and then "the same number of days" would be lost.

### Is there a smaller set that still covers everything?

Yes, and I rejected it. I could put SP2, SP3 and SP4 together into one subproblem called "get a policy". That
would give six subproblems instead of eight.

**I kept the three routes apart on purpose.** They are not three versions of the same job. They have three
different *inputs* (a simulator, a table, days), three different *failure modes* (a noisy wrong pick, a
non-converging sweep, a Q-table that has not seen enough days) and three different *costs* (days of
simulation, zero days, days of living). The lab is exactly about this difference, so if I hide it inside one
subproblem, the comparison in SP5 has nothing to compare. A smaller set here is smaller only in the number of
headings, not in the amount of work, and it would hide the one thing the lab is about.

I did keep SP1 separate from SP5 even though both talk about the scoring rule. SP1 *defines* the rule and
makes sure every route uses the same one. SP5 *applies* the rule and reads the three numbers. If they were one
subproblem, the document could not say clearly that the rule was fixed **before** the routes ran.

---

## 2. Inputs, outputs and data flow

### The whole specification in one table

Shapes are written for the lecture shop of this lab: capacity 10, so 11 stock levels and 11 order sizes
(0..10). The state is the stock on the shelf, the action is the number of units ordered.

| SP | Inputs (name: type) | Outputs (name: type / shape) |
|---|---|---|
| **SP1** | `params`: ShopParams (frozen dataclass) · `gamma`: float = 0.95 · `fee K`: int ≥ 0 | `params`: ShopParams · `gamma`: float · `mask`: bool array (11, 11), True where the order fits · `score_policy(params, policy, gamma)`: float (tenge) |
| **SP2** | `params`: ShopParams · `gamma`: float · `episodes`: int = 30 · `seed`: int | `policy`: TablePolicy, `probs` (11, 11) · `level`: int 0..10 · `score`: float · `env_steps`: int = 11 × episodes × 100 |
| **SP3** | `p_next`: float array (11, 11, 11) = (actions, states, states) · `reward`: float array (11, 11) = (states, actions) · `mask`: bool (11, 11) · `v`: float array (11,) · `gamma`: float | `q`: float array (11, 11) · then `policy`: TablePolicy · `sweeps`: int · `backups`: int = sweeps × 66 legal pairs · `score`: float |
| **SP4** | `q`: float array (11, 11), −inf where illegal · `state`: int · `epsilon`: float = 0.2 · `mask`: bool (11, 11) · `rng`: numpy Generator · `reward`: float · `next_state`: int · `alpha`: float (decays) · `gamma`: float | `epsilon_greedy` → int (one legal order) · `q_update` → None (mutates `q[state, action]` in place) · then `policy`: TablePolicy · `score`: float · `env_steps`: int |
| **SP5** | three `TablePolicy` objects · `params` · `gamma` · `seeds`: tuple of 10 ints | `rows`: list of 10 dicts, one per route — route, runs, score_mean, score_sd, score_min, score_max, regret_mean, env_steps, backups, seconds_per_run |
| **SP6** | everything SP5 needs · `K`: int > 0 (the only new input) | the same list of dicts, for the fee shop |
| **SP7** | fee-shop `params` · `seeds` · `budgets`: tuple of ints (days) | one dict per budget — days, q_regret_mean, q_regret_sd, q_regret_max, sweep_episodes, sweep_days, sweep_regret_mean, sweep_regret_max |
| **SP8** | the numbers of SP5, SP6 and SP7 | `results.json` (written by the last notebook cell) · `JUSTIFICATION.md` (sections 1–6) |

### SP1 — The common ground

- **Inputs:** the given shop parameters (capacity 10, price 500, unit cost 300, holding cost 40, shortage cost
  100, the demand probabilities, start stock 5, horizon 100), the discount factor γ = 0.95, and the delivery fee
  K (0 for the lecture shop, a positive number for SP6).
- **Outputs:** one `ShopParams` object; the number γ; the legality mask `mask[state, action]` (a
  `(11, 11)` boolean array, True where the order fits on the shelf); and the scoring rule
  `score_policy(params, policy, gamma) -> float` (the exact expected discounted return from the starting
  stock, in tenge).
- **What it must not do:** it must not decide anything about the routes. It only fixes the ground.

### SP2 — Route A, the order-up-to sweep

- **Inputs:** `ShopParams`, γ, the number of episodes per level, one seed.
- **Outputs:** a `TablePolicy` (a `(11, 11)` array of probabilities; one row per stock level), the level S that
  was picked, the score of that policy in tenge, and the number of days the simulation used
  (`11 levels × episodes × 100 days`).
- **How it works:** for every level S = 0..10, simulate `episodes` shops of 100 days and take the mean
  discounted return. Pick the level with the largest mean.

### SP3 — Route B, value iteration

- **Inputs:** the model `p_next[a, s, s2]` (shape `(11, 11, 11)`: the chance that order `a` at stock `s`
  leaves stock `s2`), the expected rewards `reward[s, a]` (shape `(11, 11)`), the mask `(11, 11)`, the
  current value vector `v` (shape `(11,)`), and γ. Also a stopping rule (tolerance 1e-6 tenge, at most 10 000
  sweeps).
- **Outputs:** the one-step lookahead `q[s, a]` (shape `(11, 11)`); after the sweeps, the optimal
  `TablePolicy`, the number of sweeps, the number of backups and the score.
- **The equation I implement:** `Q(s,a) = R(s,a) + γ · Σ_{s'} P(s' | s,a) · V(s')`.
- **Who writes what:** I write the backup (the one-step lookahead). The supplied driver writes the sweep loop,
  the stopping test, the counting and the scoring. My code is one function of five arguments.

### SP4 — Route C, Q-learning

- **Inputs:** the Q-table `q[state, action]` (shape `(11, 11)`, `-inf` where the order does not fit), the
  current stock, ε, the mask, the random generator, and for the update: the reward of the day, the next stock,
  the step size α and γ.
- **Outputs:** `epsilon_greedy` returns one legal order (an int). `q_update` changes `q[state, action]` in
  place and returns nothing. After the days, the greedy `TablePolicy`, the score and the number of days.
- **The equations I implement:**
  - choice: with probability ε a uniformly random **legal** order, otherwise the best-looking legal order;
  - update: `Q(s,a) ← Q(s,a) + α · [ r + γ · max_{a'} Q(s',a') − Q(s,a) ]`.
- **Who writes what:** I write the choice and the update. The supplied driver writes the day loop, the decaying
  step size (α = 0.5, half-life 50), the ε = 0.2 default and the scoring.

### SP5 — The comparison under one rule

- **Inputs:** three `TablePolicy` objects, `ShopParams`, γ, and the ten seeds `0..9`.
- **Outputs:** one row per route with the mean score, the standard deviation over the seeds, the minimum, the
  maximum, the mean regret, the days used (`env_steps`), the number of backups, and the seconds per run.
- **The rule:** regret = optimum − score, where the optimum is the score of the value-iteration policy. With a
  delivery fee the scores can go below zero, so a percentage of the score would mean nothing; regret in tenge is
  the honest measure.

### SP6 — Change one condition, the delivery fee

- **Inputs:** everything SP5 needs, plus one number K > 0 (`ShopParams(order_fixed_cost=K)`). Every other
  setting stays the same: same shop, same γ, same rule, same ten seeds, same budgets.
- **Outputs:** the same table as SP5, but for the shop with the fee; plus the table of fees from Part 4a, which
  I use to *choose* K.

### SP7 — The same number of days for both routes that spend days

- **Inputs:** the fee shop, the ten seeds, and a list of day budgets `B`.
- **Outputs:** one row per budget with the mean, standard deviation and worst case of Q-learning's regret, and
  the mean and worst case of the sweep's regret, with the number of episodes and the number of days the sweep
  actually used for that budget.
- **The rule:** one episode per level costs `11 levels × 100 days = 1 100 days`. So for budget B the sweep
  gets `max(2, B // 1100)` episodes, and the table says how many days that really was.

### SP8 — The decision and the evidence pack

- **Inputs:** the numbers from SP5, SP6 and SP7.
- **Outputs:** `results.json` (written by the last notebook cell) and `JUSTIFICATION.md`, with the AI-use
  declaration as its last section.

### The data flow, in order

`@
SP1  shop, gamma, mask, scoring rule
      |
      +--> SP2  sweep  ------ policy_A --+
      |                                |
      +--> SP3  value iteration --- policy_B ----+--> SP5  one rule, one table
      |       (needs P and R)        |            |    regret = optimum - score
      +--> SP4  Q-learning -------- policy_C --+       |    10 seeds each
              (needs days only)                   |       |
                                                 |       +--> SP6  same, plus fee K
                                                 |                |
                                                 |                +--> SP7  same days for both
                                                 |
                                                 +--> SP8  results.json + JUSTIFICATION.md
`@

**The order someone could follow.** Read SP1, take the shop and γ from it. Give them to SP2, SP3 and SP4 (the
three routes run side by side; they do not talk to each other). Give the three policies to SP5 with the rule
from SP1. Give SP5's table to SP6 with one new number, K. Give SP6's shop to SP7. Give everything to SP8.

**The two one-way arrows that matter.** The model `P` and `R` flow **into SP3 and nowhere else**. SP2 and SP4
must never see them; that is the whole point of calling them model-free. And the seeds flow **from SP5 into
SP6 and SP7**, so that the same ten seeds are used every time and the numbers are comparable.

**One thing that does NOT flow anywhere: the output of SP8 back into SP2, SP3 or SP4.** The recommendation is
written *after* the measurements. If I had chosen the fee from the answer I wanted, the fee shop (SP6) would
depend on SP8 instead of the other way round, and the comparison would be circular. That is why the fee K is
picked from the Part 4a table, which only uses the supplied shop and my backup — before the three routes are
compared.

### Could someone implement one subproblem from this description alone?

Yes, each one can be built on its own:

- **SP3** needs only the shape of `p_next` and the one equation. I wrote it without reading the driver.
- **SP4** needs only the two equations and the rule that illegal actions are never chosen.
- **SP2** needs only "simulate every level, keep the best mean". It does not need to know about learning.
- **SP5** needs only the rule "score every policy the same way and subtract from the optimum".

### What happens when an input is wrong or the result is not usable?

| Part | Bad input or bad result | What happens |
|---|---|---|
| SP1 | γ ≥ 1 with an endless shop | `exact_value` raises `ValueError` ("an endless shop needs gamma < 1"). γ = 0.95 is safe. |
| SP1 | A policy that orders more than fits on the shelf | `TablePolicy` raises `ValueError`; the check in `legal_mask` marks legal orders. |
| SP2 | The simulation is noisy and two levels are close | No crash. The route picks the **wrong** level. This is a real failure of the route and SP5 shows it as a big regret. |
| SP2 | Too few episodes | Same as above: the pick is wrong more often. The route never says "I am not sure". |
| SP3 | My backup returns the wrong shape or a non-finite number on a legal action | The driver raises `ValueError` and names the shape it expected. |
| SP3 | The values do not settle in 10 000 sweeps | The driver raises `RuntimeError` and prints how much the values were still moving. |
| SP4 | The Q-table holds `-inf` on an order that does not fit | The driver sets this at the start, and `greedy_policy` masks those entries, so an illegal order can never be chosen. |
| SP4 | My update touches a cell other than `q[state, action]` | `check_q_learning` fails with "update must change Q(state, action) only". |
| SP4 | The agent has seen too few days | No crash. The table is still wrong and the greedy policy is bad. SP7 measures exactly this. |
| SP5 | The two random routes are run on different seeds | No crash, but the comparison is not fair: the spread across seeds would be mixed with the difference between the routes. I use the same ten seeds for both. |
| SP5 | The optimum is taken from a route instead of from value iteration | No crash, but every regret becomes relative to a moving bar and the comparison stops meaning "how far from the best policy". |
| SP7 | The budget is smaller than one episode per level | The sweep needs at least 2 episodes, so it uses `max(2, B // 1100)` and the row prints the days it really used, not the budget. |
| SP8 | A number that the notebook did not print | The grader finds it in a minute and the whole write-up loses trust. So SP8 checks every number against the notebook output and `results.json` before it is written. |

---

## 3. Constraints, assumptions and the reason for the split

### The constraints, and which part each one binds

| # | Constraint | Binds | What it forbids, in one line |
|---|---|---|---|
| C1 | The same shop, the same γ, the same scoring rule and the same ten seeds for all three routes. Only the route may differ. | SP5, SP6, SP7 | A route may not be given a friendlier shop, a bigger discount or a luckier seed set. |
| C2 | Value iteration may use `P` and `R`. Q-learning must never see them; it gets days only. | SP3, SP4 | The learner may not be "helped" with the table. |
| C3 | The sweep may only use the simulator. It does no learning and makes no backup. | SP2 | The sweep may not be turned into a learning route. |
| C4 | numpy only. No API key, no GPU, no cost. | All parts | No deep-learning library, no external service, nothing to buy. |
| C5 | The notebook runs from top to bottom, one cell at a time. The ✏️ cells are mine: the backup, the choice and the update, and the choice of the fee K. | SP3, SP4, SP6 | I may not edit the supplied cells or add cells of my own. |
| C6 | Every number in the write-up must be a number my own notebook printed, and I must say the shop, the fee, the seeds and the days it came from. | SP8 | No number may come from the internet, from the README's example numbers, or from my head. |
| C7 | `DECOMPOSITION.md` is committed **before** the notebook is touched. The order of the commits is part of the evidence. | The whole plan | The decomposition may not be written or rewritten after seeing the results. |
| C8 | The shop has no end state: the 100-day cut is truncation, so the update on the last day still looks ahead. | SP4 | The learner may not treat the end of an episode as a zero future. |
| C9 | The delivery fee is paid on every day on which anything is ordered, whatever the size of the order. | SP6, SP7 | The fee may not be charged per unit, and it may not be ignored when a route orders nothing. |

### The assumptions, and which part each one matters for

| # | Assumption | Matters for | Why it matters | What I can do about it |
|---|---|---|---|---|
| A1 | The transition table `P` and `R` are **correct** for the real shop. | SP3, SP5, SP6 | Value iteration is exact for the model it is given. If the model is wrong, its policy is not optimal for the real shop, and the "optimum" that regret is measured against is the wrong bar. | I cannot test it in this lab, because here the table *is* the truth. I say so in §5 of JUSTIFICATION.md and propose the model-error experiment there. |
| A2 | The demand that arrives day by day is the same kind of demand all the time (the shop is stationary). | SP4 | Q-learning learns from the days it has seen. If demand changes in a way the old days do not show, the learned table is old. | Part 4c gives a partial check: a rule that is still improving at 100 000 days is a rule still learning. |
| A3 | The simulator and the real shop behave the same way. | SP2 | The sweep believes the simulator. If the simulator is wrong, the level it picks is wrong. | Same as A1: not testable here. |
| A4 | Ten seeds are enough to see the spread of a route, and a difference smaller than that spread is not a finding. | SP5, SP6, SP7 | The table prints sd, min and max. I read the spread before I read the difference. | I use it as a rule: any gap smaller than the larger sd is called "not a finding" in JUSTIFICATION.md §5. |
| A5 | γ = 0.95 < 1, so the endless-shop value is a finite number and the backup converges. | SP1, SP5 | With γ = 1 the endless shop has no finite optimum and the scoring rule does not work. | The driver refuses γ ≥ 1 anyway. |
| A6 | The delivery fee K is the only condition I change. | SP6, SP7 | If I changed two things at once I would not know which one caused the change I see. | The Part 4a table changes only the fee, row by row. |
| A7 | Ten seeds and one shop are enough to say something about a *method*, not about this particular shop. | SP8 | A method that wins on one shop may lose on another. | I state the limit in JUSTIFICATION.md §5 instead of hiding it. |

### Why this split, and not another

**The split I considered and rejected: split by the artifact.** I could have made the three subproblems "the
notebook", "the results file" and "the justification document", because those are exactly the three things I
hand in. I rejected this split because of three things.

1. **The boundaries would not be functional.** An artifact is a file, not a job. The notebook contains the three
   routes *and* the two sensitivity experiments, so "the notebook" would be one subproblem holding five different
   jobs with five different inputs. A reader could not tell where one job ends and the next begins, and the
   input/output table of the document would describe files, not data.
2. **The data flow would be empty.** Files do not flow into files: the notebook does not take `results.json` as
   an input. Data does. With my split the arrow from SP3's policy to SP5's score is a real arrow, and I can name
   the shape that travels on it.
3. **It would put the decision before the evidence.** The artifact split makes "the justification document" a
   peer of "the notebook", with no arrow between them. In my split the arrow is explicit: SP8 reads the numbers
   of SP5, SP6 and SP7, and it cannot run before them.

**Why my split is the right one.** Every subproblem in my list has exactly one output, and every output has
exactly one consumer. The split lines fall where the *information* changes: SP2/SP3/SP4 each get a different
kind of information, SP5 is where the three meet and are measured by one rule, SP6 and SP7 change one condition
at a time, and SP8 only writes. That is also the order the lab asks for, so a reader can follow my table, then
read the notebook and see the same eight steps in it.

### Which single assumption would hurt my approach most if it were wrong?

**A1, that the transition table is correct.**

All of my numbers are relative to one bar: the score of the value-iteration policy, which I call the optimum.
Every regret number in SP5, SP6 and SP7 is "how far below that bar" a route sits. If the table is wrong, the bar
is wrong, and then:

- the regret of the sweep and of Q-learning is measured against a wrong optimum, so the size of my main
  differences is not the size I think it is;
- value iteration loses its main advantage, because it is only exact for the model it was given, while the sweep
  and Q-learning both work from the real days and would look better than I report;
- the fee experiment (SP6) does not fix this either, because the fee only changes the rewards *inside the same
  table*; it changes the shop, not the correctness of the model.

**A2 (the demand stays the same kind of demand) is the second most dangerous.** If demand drifts, Q-learning
keeps learning a policy for a shop that no longer exists, while value iteration keeps its old table. But A2 is
weaker than A1, because I can measure A2: Part 4c shows how Q-learning's regret changes as the days grow, and
a rule that is still improving at 100 000 days is a rule still learning from the demand it sees.

**The way A1 would be wrong in real life.** The table is built from the demand distribution and the costs. A
manager who believes the demand is flat when it is seasonal, or who forgets that a big order needs a bigger
shelf, has a table that is not the shop. So the honest statement of my conclusion is: *value iteration is the
right route for a manager whose table is right*, and the cost of being wrong is the whole comparison. This is
why SP8 must also say what would reverse the choice, and why the recommendation is not "value iteration is always
best".
