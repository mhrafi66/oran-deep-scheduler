# Campaign21: pooled 21-cell training

Slurm and helper scripts for the first full-scale training campaign. In this campaign the R, T, W, X-A and X-C
schedulers each train on the 21-cell network (7 sites × 3 sectors, 40 UEs per cell, 18 RBGs).

## Training unit

One *cohort* is a closed 16-TTI episode: 6 TTIs of packet injection, 8 TTIs to the deadline, and 2 TTIs of HARQ
acknowledgement delay. The first milestone is 64 cohorts, which is 1,024 fresh policy-training TTIs per architecture.

## Scripts

| Script | Purpose |
|---|---|
| `campaign21_segment.slurm` | One 3-hour GPU segment. Resumes from the latest checkpoint, trains, checkpoints and queues its successor. |
| `campaign21_a6000_segment.slurm`, `local_a6000_segment.sh`, `local_w_notch501.sh` | The same loop for the A6000 nodes and for an interactive allocation. |
| `a800_xc_segment.slurm`, `run_a800_xc*.sh` | X-C segments on A800 nodes. |
| `submit_campaign21.sh`, `status_campaign21.sh`, `watchdog.sh` | Submit an arm, report progress, restart stalled chains. |
| `env_manifest.py` | Records GPU, driver, CUDA, PyTorch, Sionna, source fingerprint and config hash. Refuses to continue on a hardware or runtime mismatch, so every chain stays on one GPU model. |
| `timed_rwt.py`, `timed_x.py` | Run the standard R/T/W and X training entry points with CUDA-synchronised stage timers. |
| `xc_continuity.slurm`, `compare_ckpt.py` | Check that two cohorts trained in one process match, bit for bit, two cohorts split across a checkpoint and restart. |
| `campaign21_eval.slurm`, `campaign21_a6000_eval.slurm`, `eval21_x.py`, `interim_report.py` | Held-out evaluation and interim summaries. |

## Configs

* R, T and W: `configs/rwt/fullscale/{r,t,w}_21cells_40ue_18prb_512cohorts.json`
* X-A and X-C: `configs/campaign21/X_{A,C}_21cells_40ue_18prb.json`

## Running elsewhere

The scripts assume the CHPC layout: a conda env at `$HOME/miniconda3/envs/oran_scheduler` and run data on
`/scratch/general/vast/$USER`. Adjust `PY`, `ROOT` and the Slurm partition and account lines before using them on
another cluster.
