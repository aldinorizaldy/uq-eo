import numpy as np

from scripts.train_seed_replicate import cached_chip_ids, member_seed


def test_member_seeds_are_distinct_across_replicates_and_seed_zero_is_original():
    seeds = {member_seed(s, m) for s in range(5) for m in range(5)}
    assert len(seeds) == 25
    assert [member_seed(0, m) for m in range(5)] == [0, 1, 2, 3, 4]


def test_cached_chip_ids_reads_split_order(tmp_path):
    np.savez(tmp_path / "train.npz", chip_id=np.array(["b", "a", "c"]), f1=np.zeros(3))
    assert cached_chip_ids(str(tmp_path), "train") == ["b", "a", "c"]
