# Architecture R: bounded scheduling-competition evaluation

This bundle adds a **read-only** evaluation, not another training component.
It evaluates two frozen actor checkpoints and a *reported-CSI single-user PF
reference* with the same generated Sionna channel and packet-arrival seeds.
The world has 21 base stations but only 2–3 simultaneously active cells; each
active cell has two competing UEs and four packet offers per UE.

Every physical TTI commits all local actions before using hidden current H.
All UEs and active cells see the same scenario across policies. The PF reference
uses reported ideal-SVD spectral efficiencies and past publicly confirmed
original-byte ACKs, one UE per RBG. **It is not the full Nokia PF-Greedy
MU-MIMO TDS/FDS/SDS baseline.** This comparison cannot support paper-level
conclusions yet. The channel is frozen within each scenario and no CSI aging is
tested. Both R actors are evaluated with greedy decoding.

Use the first one-scenario run as an integration smoke. No GPU run has been
performed in the authoring environment; the simulator/PHY must be tested on
CHPC and issues reported as actual traces rather than assumed successful.

Expected output: `~/ORAN_PhaseVI_R_Competition/scenario_results.jsonl` and
`summary.json`; checkpoint hashes checked before and after; no training.
Do not merge or commit until the actual CHPC GPU run succeeds.
