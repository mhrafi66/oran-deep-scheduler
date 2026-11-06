"""Slice 5A: real Sionna CSI report to causal radio features.

This is feature-interface validation, not a physical rollout or PPO training.
"""
import time
import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Requires an allocated GPU")

    device = "cuda:0"

    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from sionna.phy.utils import dbm_to_watt
    from oran_scheduler.simulator.topology import (
        TopologyConfig, generate_topology,
    )
    from oran_scheduler.simulator.channel import (
        ChannelConfig, FrequencyChannelRuntime,
    )
    from oran_scheduler.phy.rank_diagnostic import (
        compute_ideal_svd_rank_diagnostic,
    )
    from oran_scheduler.phy.csi import (
        compute_ideal_svd_csi,
        extract_serving_mimo_rbg_channel,
    )
    from oran_scheduler.simulator.phase6_r_report_adapter import (
        svd_report_to_radio,
    )

    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()

    with torch.no_grad():
        topology = generate_topology(TopologyConfig(
            batch_size=1,
            num_rings=1,
            num_ut_per_sector=1,
            seed=20261105,
            device=device,
        ))

        config = ChannelConfig(
            carrier_frequency_hz=4e9,
            subcarrier_spacing_hz=30e3,
            num_rbs=18,
            subcarriers_per_rb=12,
            num_ofdm_symbols=1,
            antenna_mode="paper",
            device=device,
            seed=20261106,
        )

        H = FrequencyChannelRuntime(config=config).generate(
            topology=topology,
            seed=config.seed,
            batch_size=1,
        ).h_freq

        assert tuple(H.shape) == (1, 21, 4, 21, 192, 1, 216), H.shape
        print("R_SLICE5A_REAL_SIONNA_CHANNEL_SHAPE",
              tuple(H.shape), flush=True)

        serving = torch.arange(
            21, dtype=torch.long, device=device,
        )[None]

        power = dbm_to_watt(
            44., precision=config.precision, device=device,
        ) / config.num_subcarriers

        noise = torch.as_tensor(
            BOLTZMANN_CONSTANT * 294. * config.subcarrier_spacing_hz,
            dtype=torch.float32, device=device,
        )

        rank = compute_ideal_svd_rank_diagnostic(
            h_freq=H,
            serving_bs=serving,
            num_rbgs=18,
            tx_power_per_subcarrier_w=power,
            noise_power_per_subcarrier_w=noise,
        )

        extracted = extract_serving_mimo_rbg_channel(
            h_freq=H,
            serving_bs=serving,
            num_rbgs=18,
        )

        report = compute_ideal_svd_csi(
            h_serving_rbg=extracted.h_serving_rbg,
            rank1_rbg_score=rank.rank1_rbg_spectral_efficiency,
            rank2_rbg_score=rank.rank2_rbg_spectral_efficiency,
        )

        assert report.recommended_rank.device.type == "cuda"
        assert report.precoder_directions.device.type == "cuda"

        p = float(power.detach().cpu())
        n = float(noise.detach().cpu())

        # The adapter receives only the report, not hidden channel H.
        for cell in range(21):
            radio = svd_report_to_radio(
                report=report,
                local_to_global={0: cell},
                admitted_ues=(0, 1),
                report_tti=0,
                decision_tti=1,
                power_per_subcarrier_w=p,
                noise_per_subcarrier_w=n,
            )

            radio.validate(
                current_tti=1,
                num_ues=40,
                num_rbgs=18,
            )

            assert radio.ue_radio.shape == (40, 4)
            assert radio.edge.shape == (40, 18, 8)
            assert radio.pair.shape == (18, 40, 40, 4)

            assert radio.report_valid[0].item()
            assert not radio.report_valid[1:].any().item()
            assert radio.edge_valid[0].all().item()
            assert not radio.edge_valid[1:].any().item()
            assert torch.isclose(
                radio.ue_radio[0, 3],
                torch.tensor(1 / 32.),
            ).item()

            assert radio.source_id.startswith("published:")

        print("R_SLICE5A_21CELL_REPORT_TO_FEATURE_PASS",
              flush=True)

        try:
            svd_report_to_radio(
                report=report,
                local_to_global={0: 0},
                admitted_ues=(0,),
                report_tti=2,
                decision_tti=1,
                power_per_subcarrier_w=p,
                noise_per_subcarrier_w=n,
            )
        except ValueError as exc:
            assert "Future CSI" in str(exc), str(exc)
        else:
            raise AssertionError("Future report incorrectly accepted")

        print("R_SLICE5A_FUTURE_REPORT_REJECTED_PASS",
              flush=True)

    torch.cuda.synchronize(0)

    print("R_SLICE5A_PEAK_GPU_ALLOCATED_BYTES",
          torch.cuda.max_memory_allocated(0), flush=True)
    print("R_SLICE5A_PEAK_GPU_RESERVED_BYTES",
          torch.cuda.max_memory_reserved(0), flush=True)
    print("R_SLICE5A_ELAPSED_SECONDS",
          round(time.perf_counter() - start, 3), flush=True)

    print("R_SLICE5A_REAL_SIONNA_GPU_ACCEPTANCE_PASS",
          flush=True)


if __name__ == "__main__":
    main()
