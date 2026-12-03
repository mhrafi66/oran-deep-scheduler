# Three-cell site: what each learner can know locally (Stage 3f dependency table)

**Site model.** Site 0 = cells {0, 1, 2}. They share `bs_loc` (sector azimuths 60°, 180° and 300°), and it is the centre
site of the 7-site / 21-cell topology. The six other sites are active interferers during capture.

**Site-observable sources** (site interface):

* the site's own cells' public observation: packet queues of its own UEs, HARQ state, report age;
* the published reports from its own UEs: CSI/CQI/rank;
* locally measured interference, contained in those reports;
* its own grants and actions;
* ACK/NACK and deadline outcomes of its own transport blocks, available at the feedback barrier `t + ack_delay − 1`.

**Not site-observable:**

* other sites' queues, actions and rewards;
* the global reward;
* hidden instantaneous CSI;
* counterfactual outcomes of actions not taken.

| Architecture | Actor inputs (scheduling) | Critic / Q inputs | Targets / advantages | Reward / constraint | Teacher | Locality verdict | Precise missing local input / central computation |
|---|---|---|---|---|---|---|---|
| **R** | own cell public observation + own-UE published report, per cell → **local** | conditioned prefix critic over a **21-cell PublicWorldFrame** (all cells' public states + inter-cell links) | physical GAE over **[21,44] component values**; prefix advantage = `mean over 21 cells` of the Lagrangian delta (`prefix_training.freeze_prefix_batch`) | per-cell feedback (local) + **dual prices** (central controller) | MU-PF from own cells' reports (warm phase only) → local | scheduling local; **learning NOT site-local** | the advantage averages remote cells' returns, and the critic reads remote cells' public states. A site version needs a 3-cell value/advantage (padding remote cells as silent is a model change) |
| **T** | as R (subset + allocation) → local | as R | as R | as R | as R | as R | as R |
| **W** | own cell observation, 18 RBGs × 1,013 groups → local | unconditioned full-pool critic over **21-cell frames** | `make_w_physical_actor_batch`: **one scalar per world TTI**; "physical feedback STILL enters the full-time GAE and all 21 costs" | per-cell feedback + duals | MU-PF (warm) → local | scheduling local; **learning NOT site-local** | site-level V-MPO needs a site-level scalar advantage and a 3-cell critic |
| **S** | own cell observation (factor STOP actor) → local | world-Q twins over **21-cell frames × complete 21-cell joint allocation** | 4-TTI Retrace on world rewards; **matched ADD/STOP contrasts** (`world_critic.contrast_set` ← `prefix_replay` rows built from **matched physical slice branches**, `physical_branch_ttis`); the prefix learner also uses the joint two-action MPO from matched branches | world reward + duals | PF imitation (warm) | scheduling local; **learning NOT site-local** and **NOT live-observable** | the counterfactual contrast labels require simulating both branches from one state. A live site observes only the taken action's outcome. A local substitute is a separate versioned experiment |
| **X-A** | own cell observation (goal / bundle / residual) → local | X prefix critic over **21-cell frames** | as R (21-cell GAE, mean over cells) | per-cell feedback + duals | — | scheduling local; **learning NOT site-local** | as R |
| **X-C** | own cell observation → local | **none**: the credit replaces the baseline | `immediate_credit`: `I[t,c] = D[t+lag, c]`. `D` uses **only the cell's own per-UE timely/failed feedback and its own reward row** (`[:, :A]`), and the window baseline is the same (TTI, cell)'s own history | own feedback + **own rows of the dual prices** | — | **scheduling and learning site-local** (verified by boundary tests, §below) | dual prices are a central controller's output. They are fixed per cohort, so the site needs its 3 rows pushed from the controller or a local dual update |

**Packet identity, deadline and ACK.** Each packet's original identity and deadline are in the cell's own packet world
(`Phase4PacketWorld`). The first ACK of a TB sent at TTI `t` appears in the cell's feedback record at `t + ack_delay − 1`
(`x_credit.py`). The per-UE `timely` and `failed` counts that X-C reads are produced from the cell's own ACK-confirmed
completions and deadline expiries, which a site MAC/RLC can plausibly provide.

**Boundary tests (RESULT: both PASS — 96/96 grants bitwise; identical X-C update rows + actor sha256 `e59a1cc5…`).** Hold the site record and RNG fixed, change inaccessible remote records, and require identical local
outputs. Results are in `SITE3_BENCHMARK_REPORT.md`:

* **Scheduling.** Randomise every published-report row of UEs outside site 0 (CSI snapshot, effective channels,
  recommended rank), then compare the site's grants bitwise.
* **X-C learning.** Randomise remote cells' (3..20) reward/cost and per-UE ACK/deadline feedback, then compare the update
  bitwise: weights, optimizer, rows.
