from bench_optim import bench


def test_bench_returns_positive_timing(cfg):
    r = bench(cfg, "adamw", 1e-4, n_warmup=1, n_steps=2)
    assert r["ms_mean"] > 0 and r["arm"] == "adamw"
    assert set(r) == {"arm", "lr", "ms_mean", "ms_std", "peak_mem_mb", "device"}
