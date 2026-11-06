# Architecture R, Slice 5A — published-SVD radio feature adapter (PROVISIONAL)

Parent is the committed/tagged Slice 4 checkpoint `c9d660b` on `phase6/r-ppo-slice4`.
Create `phase6/r-radio-slice5a`, do not modify prior frozen tags.

The adapter maps an *already published* ideal-SVD CSI surrogate into canonical
40-UE/18-RBG CPU `PublishedRadioTensors`. It checks report age, full-pool mapping,
geometry, rank and finite input, derives rate and rank from the report, and
computes pair subspace overlap from report-only right-singular directions.
Missing UE reports remain zero with explicit false validity masks.

This is a **numerical interface smoke**, not a complete calibrated feature
producer or an end-to-end Sionna experiment. In particular:

- `ue_radio` CQI and `edge[:, :, 0]` use an explicitly **uncalibrated**
  normalized Shannon-rate proxy, not literal 3GPP quantized CQI.
- `edge[..., 3]` is a staleness/age risk proxy, not a calibrated CSI error.
- Estimated nominal payload, quantizer bits, previous-CQI delta and measured
  RBG interference are not available from ideal SVD and remain zero. Do not
  compare final policies using these default placeholders as if they were
  measured features or fully calibrated radio inputs.
- The report must be produced and published **before** the action. The adapter
  deliberately accepts no current-true-H input, but temporal publication
  provenance must also be enforced by the subsequent physical rollout.
- It is not yet the 21-cell action-dependent Sionna rollout, PPO training,
  full-40 UE live physical topology, or HARQ regrant bridge.

CPU tests: `python -m pytest -q tests/simulator/test_phase6_r_report_adapter.py`
The next Slice 5B integration will use this report-only adapter in the causal
world and test freeze/transmit/report-time invariants with real Sionna.
