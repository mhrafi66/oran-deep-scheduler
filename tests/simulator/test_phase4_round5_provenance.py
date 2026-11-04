import pytest
from oran_scheduler.simulator.phase4_experiment_provenance import (
    Phase4SeedPlan, estimate_channel_bytes, assert_microbatch_fits,
)


def test_seed_derivation_is_order_independent_and_domain_separated():
    a=Phase4SeedPlan(172,'experiment-a')
    x=a.seed(stream='decode',world=3,tti=27,identity=42)
    assert x==a.seed(stream='decode',world=3,tti=27,identity=42)
    assert x!=a.seed(stream='channel',world=3,tti=27,identity=42)
    assert x!=a.seed(stream='decode',world=3,tti=27,identity=41)
    assert x!=Phase4SeedPlan(173,'experiment-a').seed(stream='decode',world=3,tti=27,identity=42)
    with pytest.raises(ValueError,match='domain'):
        a.seed(stream='unknown')


def test_actual_channel_tensor_bytes_at_fullband_and_budget_guard():
    two=estimate_channel_bytes(batch=1,users=2,rx_ports=4,cells=21,
       tx_ports=192,ofdm_symbols=1,subcarriers=3276)
    assert two==2*4*21*192*3276*8
    assert_microbatch_fits(estimated_channel_bytes=two,available_gpu_bytes=16*1024**3)
    with pytest.raises(MemoryError,match='microbatch'):
        assert_microbatch_fits(estimated_channel_bytes=two*100,
                               available_gpu_bytes=16*1024**3)
