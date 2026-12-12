"""Run settings: one table of every knob, read from a TOML file.

A run is described by a small TOML file (see ``configs/``). Each knob lives in a section, has a default and a
one-line explanation; ``KNOBS`` below is the single list of them, and ``docs/configuration.md`` is generated
from it (``python -m oran_scheduler.config``).

Where a value comes from, later sources winning:

1. the default in ``KNOBS``;
2. the TOML file given to ``scripts/run_sim.py``;
3. an environment variable with the knob's upper-case name (``SCHEDULER=PF``), which is how
   ``scripts/run_batch.py`` passes per-run changes;
4. ``--set section.key=value`` on the command line.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Knob:
    section: str
    key: str
    env: str            # environment-variable name, also the name the run script uses
    default: Any
    help: str

    @property
    def name(self) -> str:
        return f'{self.section}.{self.key}'


SCHEDULERS = ('PF', 'MU_BASELINE', 'MU_PF_GREEDY', 'MU_MLWDF', 'LDS1', 'LDS2', 'CUSTOM')
TRAFFIC_PROFILES = ('deadline_v1', 'qos_mix', 'nokia_train', 'legacy')

KNOBS = (
    # --- what to run ------------------------------------------------------------------------------
    Knob('run', 'cells', 'CELLS', 21, 'Cells that schedule traffic (1-21). With the system_level preset the '
         'other sectors of the 21-cell layout still transmit at full load and interfere.'),
    Knob('run', 'drop', 'DROP', 0, 'Random drop: picks the UE positions, shadowing and traffic. For independent '
         'repetitions, run several drops (scripts/run_batch.py runs them in parallel).'),
    Knob('run', 'warmup_slots', 'WARMUP', 100, 'Slots simulated before statistics start (lets link adaptation and '
         'queues settle). One slot is 0.5 ms.'),
    Knob('run', 'traffic_slots', 'INJECTION', 1100, 'Slots with packet arrivals. Throughput is measured over '
         '[warmup_slots, traffic_slots).'),
    Knob('run', 'drain_slots', 'DRAIN', 0, 'Extra slots after the last arrival, to let queued packets finish. '
         '-1 = until every deadline has passed (slow with 512-slot budgets).'),
    Knob('run', 'grant_records', 'GRANT_RECORDS', False, 'Store one record per scheduled UE and RBG in the output '
         '(SINR predicted and seen, MCS, BLER). Large: hundreds of MB on long runs.'),
    # --- users and traffic -------------------------------------------------------------------------
    Knob('traffic', 'users_per_cell', 'USERS', 20, 'UEs per cell (at most 40).'),
    Knob('traffic', 'profile', 'TRAFFIC', 'deadline_v1', 'Traffic mix: deadline_v1 (XR video, 5QI 82, voice, '
         'FTP3, full buffer), qos_mix, nokia_train (full buffer + FTP3) or legacy. See docs/traffic.md.'),
    Knob('traffic', 'xr_ues', 'XR_UES', 4, 'deadline_v1 only: XR cloud-gaming UEs per cell (the load knob).'),
    Knob('traffic', 'max_budget_slots', 'DEADLINE', 0, 'Longest packet budget in the run, in slots; best-effort '
         'packets get this budget. 0 = automatic (512, or 8 for the legacy profile).'),
    # --- radio --------------------------------------------------------------------------------------
    Knob('radio', 'fidelity', 'FIDELITY', 'system_level', 'Radio model preset: system_level (recommended), '
         'realistic or legacy, or a comma list of RadioFidelity fields. See docs/simulator.md.'),
    Knob('radio', 'speed_kmh', 'SPEED_KMH', 30.0, 'Speed of outdoor UEs. Indoor UEs move at 3 km/h when the '
         'fidelity preset says so (realistic and system_level do).'),
    Knob('radio', 'csi_period_slots', 'REPORT_PERIOD', 10, 'Slots between CSI reports (10 = 5 ms).'),
    Knob('radio', 'csi_delay_slots', 'REPORT_AGE', 4, 'Age of a CSI report when the scheduler first uses it.'),
    Knob('radio', 'csi_loss', 'MISSING', 0.05, 'Probability that a CSI report is lost.'),
    Knob('radio', 'csi_error_db', 'NMSE_DB', -20.0, 'Channel-estimation error of a report (NMSE, dB).'),
    Knob('radio', 'channel_batching', 'CHANNEL_BATCHING', 'ue', 'How Sionna channels are drawn: ue (default, '
         'reproducible per UE) or cell (batched, more GPU memory).'),
    Knob('radio', 'channel_cache_slots', 'CACHE_TTIS', 'auto', 'Slots of channels kept on the GPU; auto sizes '
         'it from free memory.'),
    # --- MAC ----------------------------------------------------------------------------------------
    Knob('mac', 'harq_processes', 'HARQ_PROCESSES', 8, 'HARQ processes per UE (1 = stop and wait).'),
    Knob('mac', 'harq_feedback_slots', 'ACK_DELAY', 4, 'Slots from a transmission until its ACK/NACK can be '
         'used (4 = 2 ms, the HARQ round trip of slot-based scheduling at 30 kHz).'),
    Knob('mac', 'rlc_segmentation', 'RLC_SEGMENTATION', True, 'Several segments of one packet may be in flight '
         'on different HARQ processes, as with real RLC. Off = one transport block per packet at a time.'),
    Knob('mac', 'mu_max_ues', 'MU_MAX_UES', 4, 'Most UEs that may share one RBG (MU-MIMO).'),
    Knob('mac', 'pf_buffer_aware', 'PF_BUFFER_AWARE', True, 'The built-in schedulers give a UE only the RBGs its '
         'queue needs.'),
    # --- scheduler ----------------------------------------------------------------------------------
    Knob('scheduler', 'name', 'SCHEDULER', 'MU_BASELINE', 'PF, MU_BASELINE, MU_PF_GREEDY, MU_MLWDF, LDS1, LDS2 '
         'or CUSTOM. See docs/schedulers.md.'),
    Knob('scheduler', 'checkpoint', 'LDS_CHECKPOINT', '', 'LDS1/LDS2: the trained checkpoint (.pt) to run.'),
    Knob('scheduler', 'plugin', 'PLUGIN', '', 'CUSTOM: "path/to/file.py:ClassName" of your scheduler. See '
         'docs/writing-a-scheduler.md.'),
    # --- checks and diagnostics -----------------------------------------------------------------------
    Knob('debug', 'oracle_link_adaptation', 'ORACLE_LA', False, 'Pick the MCS from the true SINR at decode (an '
         'upper bound, not causal).'),
    Knob('debug', 'reference_decoder', 'DECODER_LOOP', False, 'Sum interference with the slow per-neighbour loop '
         '(to cross-check the vectorized decoder).'),
    Knob('debug', 'lds_expert', 'LDS_EXPERT', False, 'LDS1: run the PF expert the 1LDS actor imitates instead '
         'of the actor.'),
)
BY_NAME = {k.name: k for k in KNOBS}
BY_ENV = {k.env: k for k in KNOBS}


def _convert(knob: Knob, value: Any) -> Any:
    """Coerce ``value`` (from TOML, the environment or the command line) to the type of the knob's default."""
    default = knob.default
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ('1', 'true', 'yes', 'on'):
            return True
        if text in ('0', 'false', 'no', 'off', ''):
            return False
        raise ValueError(f'{knob.name} must be true or false, got {value!r}')
    if isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return str(value)


def load_settings(path: str | None = None, overrides=(), environ=None) -> dict[str, Any]:
    """Settings keyed by the knobs' upper-case names, e.g. ``settings['SCHEDULER']``."""
    settings = {k.env: k.default for k in KNOBS}
    if path:
        with open(path, 'rb') as fh:
            data = tomllib.load(fh)
        for section, values in data.items():
            if not isinstance(values, dict):
                raise ValueError(f'{path}: "{section}" must be a [section]')
            for key, value in values.items():
                knob = BY_NAME.get(f'{section}.{key}')
                if knob is None:
                    raise ValueError(f'{path}: unknown setting {section}.{key} (see docs/configuration.md)')
                settings[knob.env] = _convert(knob, value)
    for name, value in (os.environ if environ is None else environ).items():
        if name in BY_ENV:
            settings[name] = _convert(BY_ENV[name], value)
    for item in overrides:
        name, sep, value = item.partition('=')
        knob = BY_NAME.get(name.strip())
        if not sep or knob is None:
            raise ValueError(f'--set expects section.key=value with a known setting, got {item!r}')
        settings[knob.env] = _convert(knob, value.strip())
    if settings['SCHEDULER'] not in SCHEDULERS:
        raise ValueError(f'scheduler.name must be one of {SCHEDULERS}')
    if settings['TRAFFIC'] not in TRAFFIC_PROFILES:
        raise ValueError(f'traffic.profile must be one of {TRAFFIC_PROFILES}')
    return settings


def markdown_table() -> str:
    """The knob reference of docs/configuration.md."""
    lines = []
    section = None
    for k in KNOBS:
        if k.section != section:
            section = k.section
            lines += ['', f'### [{section}]', '', '| Setting | Default | Meaning |', '|---|---|---|']
        default = str(k.default).lower() if isinstance(k.default, bool) else (
            f'"{k.default}"' if isinstance(k.default, str) else k.default)
        lines.append(f'| `{k.key}` | `{default}` | {k.help} |')
    return '\n'.join(lines).strip() + '\n'


if __name__ == '__main__':
    print(markdown_table())
