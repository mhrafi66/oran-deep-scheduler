# The included schedulers

All schedulers, built-in or yours, go through the same steps in each cell and slot:

1. **Time domain.** A shortlist of at most 10 UEs. UEs with a HARQ retransmission due always get a
   place; the rest are filled in the scheduler's order.
2. **Frequency and space.** An `[8, 18]` allocation: which shortlisted UEs go on each RBG.
3. **Transmission** (done by the simulator, the same for every scheduler): regularised zero-forcing
   precoders from the CSI reports of each RBG's UEs, MCS from the predicted SINR and the UE's OLLA
   offset, transport blocks filled from the queue, earliest deadline first.

So the schedulers differ only in steps 1 and 2.


## Classical schedulers

**`PF`: single-user proportional fair.** The shortlist is the 10 eligible UEs with the highest
ratio of mean reported rate to average throughput. Each RBG then goes to the shortlisted UE with the
highest reported rate on that RBG divided by its average throughput. With `mac.pf_buffer_aware = true`
(default) a UE stops receiving RBGs once the ones it has can carry its queue, so the rest go to other
UEs. Averages are updated from ACKed bytes, not from scheduled bytes.

**`MU_BASELINE`: MU-MIMO, first improvement.** Steps 1 and 2 as for PF. Then, RBG by RBG, it walks
the other shortlisted UEs in PF order and adds the first one whose addition raises the RBG's estimated
sum throughput, until no UE qualifies or the RBG holds `mac.mu_max_ues` UEs. The estimate repeats the
real transmit path on the reported channels: RZF precoding, equal power per layer, each UE's measured
interference and OLLA offset, CQI-table efficiency.

**`MU_PF_GREEDY`: MU-MIMO, best improvement.** As `MU_BASELINE`, but among all UEs that would raise
the sum throughput it adds the one that gives the largest PF sum (sum over the RBG's UEs of estimated
rate divided by average throughput).

**`MU_MLWDF`: deadline-aware MU-MIMO.** `MU_BASELINE` with every PF ratio replaced by the M-LWDF
metric of Andrews et al. (IEEE Communications Magazine, 2001):

    a_i * W_i * r_i / R_i,    a_i = -ln(delta_i) / T_i

with `W_i` the head-of-line delay, `T_i` the delay budget and `delta_i` the allowed share of late
packets of UE i's flow (1% for XR video, 0.01% for 5QI 82, whose packet error target is 1e-4, and 2% for
voice). UEs without a real deadline keep the
plain PF ratio, as in LTE-Sim. On deadline traffic this is the strongest classical scheduler here.

The MU-MIMO schedulers follow the classical comparators described in Appendix E of Kela, Liu and
Valcarce (below).


## Learned schedulers of Kela, Liu and Valcarce

P. Kela, B. Liu and A. Valcarce, "From Simulation to Practice: Generalizable Deep Reinforcement
Learning for Cellular Schedulers". The paper proposes two actor designs for MU-MIMO scheduling.
We implemented both from the paper's description so they can serve as learned baselines; our
implementation was not checked against the authors' code, which is not public, and our simulator is
not theirs, so do not expect their numbers.

**1LDS** (`scheduler.name = "LDS1"`, `schedulers/nokia_1lds.py`): one forward pass per user layer
decides all 18 RBGs at once. Input: a 410-number state of the shortlisted UEs (reported rates,
averages, buffer, and the UEs already placed); output: for each RBG, a choice among the 10 shortlisted
UEs or nobody. Layer by layer it fills up to `mu_max_ues` rows.

**2LDS** (`scheduler.name = "LDS2"`, `schedulers/nokia_2lds.py`): a smaller actor called once per
layer and RBG, RBG after RBG, which picks one of the 10 shortlisted UEs or nobody. Its 81-number input
holds 8 features per candidate for that RBG (including how strongly its precoder correlates with the
UEs already placed there) and the number of UEs already on the RBG.

Both are small networks (two hidden layers of 32 units) and run greedily at evaluation.

### Training

    python scripts/train_nokia_ppo.py runs/1lds_ppo                      # 1LDS, PPO with PF-expert guidance
    DESIGN=1LDS ALGO=DSACD python scripts/train_nokia_sac.py runs/1lds_dsacd   # 1LDS, distributional discrete SAC
    DESIGN=2LDS ALGO=SACD  python scripts/train_nokia_sac.py runs/2lds_sacd    # 2LDS, discrete SAC

The scripts' docstrings describe the algorithms, rewards and hyperparameters, and mark which choices
are the paper's and which are ours where the paper is silent. They train on all 21 cells with one
shared actor, by default on drop 100 (evaluation drops are usually 0-9, so training and evaluation
layouts differ) with the `nokia_train` traffic. World settings are read from the same environment
variables as `run_sim.py` (`TRAFFIC`, `XR_UES`, `FIDELITY`, `HARQ_PROCESSES`, ...); training
settings are `TRAIN_TTIS` (default 2000 slots), `SEED` and the algorithm-specific ones listed in each
docstring. Checkpoints are written as `checkpoint_<tag>.pt` in the output folder;
`checkpoint_final.pt` is the one to evaluate:

    python scripts/run_sim.py configs/default.toml --set scheduler.name=LDS1 --set scheduler.checkpoint=runs/1lds_dsacd/checkpoint_final.pt

A PPO checkpoint and a DSACD checkpoint of 1LDS hold the same actor, so both run as `LDS1`.
