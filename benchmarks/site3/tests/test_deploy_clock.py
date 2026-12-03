import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'site_bench/s4b'))
from deploy_clock import DeploymentClock


def test_short_delay_timeline():
    c = DeploymentClock(batch_slots=4, maturity_slots=2, delay_slots=5, pickup_slots=1)
    active, ups = c.run(40)
    u = ups[0]
    assert u.collect == (0, 4) and u.mature == 6 and u.train_start == 6 and u.publish == 11 and u.first_use == 12
    assert all(v == 0 for v in active[:12]) and active[12] == 1          # old policy until first eligible use
    u2 = ups[1]
    assert u2.collect == (12, 16) and u2.version_in == 1                  # next batch only under the new version
    assert active[u2.first_use] == 2 and all(v == 1 for v in active[12:u2.first_use])


def test_samples_during_training_are_discarded():
    c = DeploymentClock(batch_slots=4, maturity_slots=2, delay_slots=5, pickup_slots=1)
    active, ups = c.run(40)
    assert c.used == 4 * len(ups) and c.used + c.in_training + c.discarded == 40
    # slots collected while v0 -> v1 was training (4..11) are never used
    used_windows = [range(*u.collect) for u in ups]
    assert not any(s in w for w in used_windows for s in range(4, 12))


def test_measured_cadence_never_activates_in_short_physical_run():
    c = DeploymentClock(batch_slots=16, maturity_slots=0, delay_slots=39_400, pickup_slots=1)   # 19.7 s / 0.5 ms
    active, ups = c.run(48)                       # the 48-slot physical smoke horizon
    assert ups == [] and set(active) == {0}
    c2 = DeploymentClock(batch_slots=16, maturity_slots=0, delay_slots=39_400, pickup_slots=1)
    active2, ups2 = c2.run(40_000)
    assert ups2[0].publish == 16 + 39_400 and ups2[0].first_use == 39_417 and active2[39_416] == 0 and active2[39_417] == 1


def test_zero_delay_equals_accelerated_boundary():
    c = DeploymentClock(batch_slots=16, maturity_slots=0, delay_slots=0, pickup_slots=0)
    active, ups = c.run(48)
    assert ups[0].first_use == 16 and active[15] == 0 and active[16] == 1


def test_same_origin_timeline_smoke_pair():
    from deploy_clock import timeline
    acc = timeline(16, 16, 0, 0, 0)            # accelerated: smoke pair's update batch = cohort 1 = slots 16..31
    assert acc['feedback_mature'] == 32 and acc['publication'] == 32 and acc['first_use'] == 32
    dep = timeline(16, 16, 0, 39_400, 1)       # deployment cadence, SAME origin
    assert dep['publication'] == 39_432 and dep['first_use'] == 39_433


def test_other_origin_labelled():
    from deploy_clock import timeline
    assert timeline(0, 16, 0, 39_400, 1)['first_use'] == 39_417   # the earlier 39,417 used batch origin slot 0
