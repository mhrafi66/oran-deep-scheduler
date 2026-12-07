# Steps 4 and 5: the anchor paper's learned comparators (1LDS-PPO, 1LDS-DSACD, 2LDS-SACD)

Steps 4 and 5 add the anchor paper's (Nokia) three learned MU-MIMO schedulers to the temporal world. They run
in the step-2 world (`RadioFidelity.system_level()`). They are evaluated with the step-3 protocol (batch M), so
they compare directly with MU Baseline and MU PF Greedy.

Each method follows the paper's recipe:

- architecture and state;
- reward;
- hyperparameters;
- training length.

None of them was tuned for our world beyond the paper's recipe. The choices the paper leaves open are listed
below. The aim is faithful comparators, not the strongest possible ones.

## Shared pipeline

The pipeline is the one the MU comparators use (`docs/SIMULATOR_STEP3_MU_COMPARATORS.md`):

1. A PF shortlist of 10 candidates, HARQ retransmissions first.
2. RBGs that carry HARQ retransmissions are kept as they are.
3. The learned scheduler fills up to |L| = 4 user layers per RBG.

**Masks.** A UE is legal on an RBG only if all of these hold:

- it is eligible for new data;
- it has a free HARQ process;
- it has a valid CSI report on the RBG;
- it is not already on the RBG;
- it still has unsent data. 1LDS checks this per layer. 2LDS checks it exactly, after every RBG decision.

"No allocation" is always legal.

**Scoring.** Every option is scored with the same gNB-side throughput estimate as the MU comparators
(`score_reported_sets`).

## The three designs

| | 1LDS (`schedulers/one_lds_temporal.py`) | 2LDS (`schedulers/two_lds_temporal.py`) |
|---|---|---|
| Actor passes per TTI | one per layer (4) | one per layer and RBG (4 x 18), RBGs in sequence |
| State | 410 = 10 candidates x 41 | 81 = 10 candidates x 8 + UEs already on the RBG / 8 |
| Actor | 2 x 32 ReLU MLP, 410 -> 18 x 11 | 2 x 32 ReLU MLP, 81 -> 11 |

The features per candidate are listed below.

| Feature | Meaning |
|---|---|
| R_hat | average rate / the largest among the candidates |
| h_hat | rank / 2 |
| d_hat | RBGs granted so far this TTI / 18 |
| b_hat | unsent bits / the bits of a full-band peak TTI |
| o_hat | mean reported rate / (2 x 7.4063) |
| g_hat | the reported rate on each RBG |
| rho | the largest precoder cross-correlation with the UEs already on the RBG |

Notes on the features:

- **g_hat:** 1LDS gets all 18 RBGs; 2LDS gets only the RBG being decided.
- **rho:** 2LDS also gets the mean cross-correlation, the paper's 8th feature.
- **Empty candidate slots** are set to zero.

### 1LDS-PPO (step 4)

**Method.** Centralized PPO, plus the paper's JSD guidance toward a PF expert. On each RBG, the PF expert picks
the legal option with the largest PF sum.

**Reward.**

- P x v at layer 0, and 0.2 x v at later layers.
- v = ±1 is the expert-agreement indicator.
- P = G / G_max: the TTI's geomean throughput G, divided by G_max = 10 Mbps.

**Trainer.** `scripts/train_1lds_ppo.py`.

**Choices the paper leaves open.**

- mini-batch: 128 RBG decisions;
- GAE lambda: 0.9;
- `PPO_MODE`, one of three:
  - `joint`: one advantage per layer decision;
  - `rbg`: a reward, value and advantage per RBG;
  - `off`: JSD imitation only.

### 1LDS-DSACD and 2LDS-SACD (step 5)

**Method.** Paper Appendix D and Table 5: discrete soft actor-critic with twin critics; Q = min over the critics.

- **DSACD** uses distributional critics: 16 quantiles, quantile Huber loss (kappa 1).
- **Temperature:** a learned alpha, with entropy target beta x log |A(s)|.
  - beta = 0.999 for 1LDS and 0.4 for 2LDS.

**Reward.**

- The decision's PF-sum increment, divided by the largest increment on offer in the cell and TTI.
- Clipped to [-1, 1].
- "No allocation" scores +1 if every legal UE would lower the PF sum, and -1 otherwise.

**Training settings.**

- gamma = 0.
- Prioritized replay: omega 0.5, importance weights annealed from 0.4 to 1.
- Mini-batch 32, lr 1e-4, replay buffer 21 x 1,000.

**Trainer.** `scripts/train_lds_sac.py` (`DESIGN=1LDS|2LDS`, `ALGO=DSACD|SACD`).

**Choices the paper leaves open.**

- initial alpha 1;
- alpha learning rate 1e-4;
- gradient clip 1.

### Training and evaluation (all three methods)

**Training** follows the paper's protocol:

- one shared model, fed with samples from all 21 cells every TTI;
- 2,000 TTIs;
- `nokia_train` traffic;
- 20 UEs per cell;
- drop 100, which is not an evaluation drop;
- 3 seeds per method.

**Evaluation** uses the greedy (arg-max) actor.

**How to run.** In `scripts/diagnostics/link_fidelity_diag.py`, set `SCHEDULER` and `LDS_CHECKPOINT=<path>`:

- `SCHEDULER=LDS1` runs a 1LDS checkpoint (PPO or DSACD).
- `SCHEDULER=LDS2` runs a 2LDS checkpoint.
- `SCHEDULER=LDS1 LDS_EXPERT=1` runs the PF expert itself as a scheduler.

## Results (batch M protocol)

**Setup.**

- 21 cells, 20 UEs per cell, 30 km/h.
- CSI report period 10 TTIs, report age 4 TTIs.
- 100 TTIs of warm-up, then 500 TTIs.
- 4 drops.

**How gains are computed.** Gains are over MU Baseline. They are computed per drop, then averaged. For a
learned method, the range covers its 3 seeds.

### nokia_train (the paper's full-buffer + FTP3 mix)

| Scheduler | UE q05 | UE median | UE geomean | Cell throughput |
|---|---|---|---|---|
| MU PF Greedy | +6.7% | +12.9% | +11.3% | +11.4% |
| PF expert (1LDS action space) | +5.5% | +11.7% | +9.2% | +9.9% |
| 1LDS-PPO (`joint`, seed 0) | +1.1% | −1.1% | −0.8% | −1.5% |
| 1LDS-PPO (`rbg`, 3 seeds) | −23% to −33% | −6% to −7% | −8% to −11% | −5% to −6% |
| 1LDS-DSACD (3 seeds) | −7.4% to −7.9% | −6.7% to −7.6% | −6.1% to −6.8% | −6.1% to −6.7% |
| 2LDS-SACD (3 seeds) | −33% to −36% | −4% to −9% | −9.0% to −10.8% | −2.5% to −5.2% |

### qos_mix (our deadline mix)

The first row gives MU Baseline's absolute values. The rows below it are gains over MU Baseline; on-time
delivery is a change in percentage points.

| Scheduler | UE q05 | UE median | UE geomean | Cell throughput | On time |
|---|---|---|---|---|---|
| MU Baseline (absolute) | 0.94 Mbps | 2.87 Mbps | 2.84 Mbps | 72.7 Mbps | 96.6% |
| MU PF Greedy | 0.0% | +2.4% | +6.7% | +11.7% | +0.9 |
| PF expert | −0.8% | +2.9% | +5.1% | +11.7% | −0.4 |
| 1LDS-PPO (`rbg`, 3 seeds) | −3% to −5% | −13% to −16% | −12% to −14% | −12% to −15% | −7.8 to −9.7 |
| 1LDS-DSACD (3 seeds) | 0.0% to +0.2% | −1.0% to +1.1% | −0.2% to −2.3% | −0.7% to −4.1% | −1.4 to −1.7 |
| 2LDS-SACD (3 seeds) | −0.1% to −0.5% | −0.9% to +0.8% | +7.9% to +8.5% | +16.5% to +17.7% | −1.0 to −1.7 |

### Anchor paper, Table 1

The paper's gains over Baseline, from 10 drops at 100 MHz with |L| = 8.

| | Full buffer: q05 / median / geomean | FTP3: q05 / median / geomean |
|---|---|---|
| PF Greedy | +11.1% / +1.3% / +9.5% | +7.9% / +1.4% / +3.5% |
| 1LDS-PPO | −17.6% / +2.2% / +6.4% | +85.5% / +3.5% / +18.5% |
| 1LDS-DSACD | +46.7% / +0.2% / +13.7% | +97.5% / +4.5% / +18.3% |
| 2LDS-SACD | +20.6% / +3.1% / +15.6% | +106.3% / +3.8% / +18.6% |

## What the results say

1. **The heuristic comparators reproduce the paper.** In our world, MU PF Greedy beats MU Baseline by +11.3%
   geomean. The paper reports +9.5% for full buffer.
2. **The learned comparators do not reproduce the paper's gains.** On the paper's own traffic:
   - all three train stably, and alike across seeds;
   - all three end 6–11% below MU Baseline on geomean;
   - the paper reports +6% to +16%.
3. **2LDS-SACD:**
   - It is the best learned method on `qos_mix`: +8% geomean and +17% cell throughput, above MU PF Greedy.
   - It loses 1–1.7 points of on-time delivery.
   - It starves cell-edge UEs on `nokia_train`: q05 falls by 33–36%.
   - It almost always fills all 4 layers.
4. **1LDS-DSACD is the most stable learned method.** Its 3 seeds stay within 1 point of each other.
   - It ties MU Baseline on `qos_mix`.
   - It is 6–7% below MU Baseline on `nokia_train`.
5. **The gap is in the learning, not in the action space.** The PF expert, run as a scheduler in the same
   1LDS action space, beats MU Baseline by 9.2% on geomean.

### Likely reasons for the gap

These reasons were not tested further, by design.

- **Setting.** The paper trains at 6.6 MHz with |L| = 4, then evaluates at 100 MHz with |L| = 8. We evaluate
  at the training setting.
- **Simulator.** The paper's simulator is proprietary, and its CSI and HARQ details are not published. Ours
  has CSI that ages and OLLA. Both make the per-decision reward noisier.
- **Training length.** We trained for 2,000 TTIs, the paper's length. Longer training was not tried.

## Reporting choice

- MU Baseline and MU PF Greedy are the primary comparators, because they reproduce the paper.
- The learned comparators are reported as implemented to the paper's recipe. The gap and the likely reasons
  above are stated openly.
