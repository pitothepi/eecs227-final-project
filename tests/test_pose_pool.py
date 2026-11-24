"""Tests for the voxel-balanced pose pool (``sampling.PosePool`` and friends)."""

import numpy as np

from so101ik import sampling
from so101ik.sampling import (MIN_HEIGHT, PosePool, build_pose_qs, load_pose_pool,
                               make_pool, sample_target, top_up_voxels, voxel_cells,
                               voxel_probabilities)
from so101ik.sim import SimArm


def test_pool_poses_are_valid():
    """Every pose in a built pool is collision-free with the gripper above MIN_HEIGHT."""
    sim = SimArm()
    q = build_pose_qs(sim, 50, margin=1.0, seed=0)

    assert q.shape == (50, 5)

    for qi in q:
        sim.reset(qi)
        assert not sim.in_collision()
        assert sim.site_pos()[2] > MIN_HEIGHT


def test_voxel_probabilities_follow_sqrt_count():
    """With flatten 0.5, a voxel holding 4 poses is drawn twice as often as one holding 1."""
    positions = np.array([
        [0.01, 0.01, 0.01],
        [0.02, 0.01, 0.01],
        [0.01, 0.02, 0.01],
        [0.02, 0.02, 0.02],   # four poses in the voxel at the origin
        [0.25, 0.25, 0.25],   # one pose in a voxel far away
    ])

    p = voxel_probabilities(positions, voxel_size=0.04, flatten=0.5)

    np.testing.assert_allclose(p[:4].sum(), 2 / 3)
    np.testing.assert_allclose(p[4], 1 / 3)


def test_flatten_zero_is_joint_sampling_and_one_is_uniform_per_voxel():
    """flatten 0 draws every pose equally (like joint sampling); flatten 1 every voxel equally."""
    positions = np.array([[0.01, 0.01, 0.01]] * 3 + [[0.25, 0.25, 0.25]])

    p0 = voxel_probabilities(positions, voxel_size=0.04, flatten=0.0)
    p1 = voxel_probabilities(positions, voxel_size=0.04, flatten=1.0)

    np.testing.assert_allclose(p0, 0.25)
    np.testing.assert_allclose([p1[:3].sum(), p1[3]], [0.5, 0.5])


def test_pool_sample_follows_its_probabilities():
    """PosePool.sample returns pool rows, each about as often as its probability says."""
    q = np.array([[0.0] * 5, [1.0] * 5])
    pool = PosePool(q=q, cdf=np.cumsum([0.75, 0.25]))
    rng = np.random.default_rng(0)

    draws = np.array([pool.sample(rng)[0] for _ in range(4000)])

    assert set(np.unique(draws)) <= {0.0, 1.0}
    assert abs((draws == 0.0).mean() - 0.75) < 0.03


def test_load_pose_pool_builds_once_then_reads_the_cache(tmp_path, monkeypatch):
    """The first load builds and saves the pool; a later load reads the same poses back."""
    monkeypatch.setattr(sampling, "POOL_DIR", tmp_path)
    load_pose_pool.cache_clear()

    first = load_pose_pool(margin=1.0, n=30)
    load_pose_pool.cache_clear()
    second = load_pose_pool(margin=1.0, n=30)
    load_pose_pool.cache_clear()

    assert len(list(tmp_path.glob("*.npz"))) == 1
    np.testing.assert_array_equal(first.q, second.q)
    np.testing.assert_allclose(first.cdf[-1], 1.0)


def test_sample_target_with_a_pool_takes_its_position_from_a_pool_pose():
    """With a pool, a target's position is the gripper position of one of the pool's poses."""
    sim = SimArm()
    q = build_pose_qs(sim, 20, margin=1.0, seed=1)
    pool_positions = np.array([sim.kin.task(qi)[:3] for qi in q])
    pool = make_pool(q, pool_positions)
    rng = np.random.default_rng(0)

    for _ in range(10):
        target, _, q_goal = sample_target(sim, rng, pool=pool)
        gaps = np.linalg.norm(pool_positions - target.pos, axis=1)

        assert gaps.min() < 1e-12
        assert any(np.array_equal(q_goal, q) for q in pool.q)


def test_top_up_fills_sparse_voxels_with_valid_poses_in_the_same_voxels():
    """Topping up adds valid poses only inside voxels that had poses, keeping the originals."""
    sim = SimArm()
    q = build_pose_qs(sim, 100, margin=1.0, seed=3)
    positions = np.array([sim.kin.task(qi)[:3] for qi in q])

    q2, positions2 = top_up_voxels(sim, q, positions, margin=1.0, seed=0, min_per_voxel=3)

    # The originals come first, unchanged.
    np.testing.assert_array_equal(q2[:100], q)

    # New poses are valid, their positions are right, and they sit in voxels that had poses.
    old_cells = {tuple(c) for c in voxel_cells(positions)}
    for qi, pi in zip(q2[100:], positions2[100:]):
        sim.reset(qi)
        assert not sim.in_collision() and sim.site_pos()[2] > MIN_HEIGHT
        np.testing.assert_allclose(sim.kin.task(qi)[:3], pi)
        assert tuple(voxel_cells(pi[None])[0]) in old_cells

    # Nearly every voxel now has at least 3 poses (thin slivers may stay short).
    _, counts = np.unique(voxel_cells(positions2), axis=0, return_counts=True)
    assert (counts >= 3).mean() > 0.9
