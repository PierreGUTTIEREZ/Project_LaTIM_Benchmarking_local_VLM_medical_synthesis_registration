"""Vérités analytiques synthétiques : unités, indexation, sens et composition."""

import numpy as np
import pytest
import SimpleITK as sitk

from data import landmarks
from geometry import grid_points, inverse_error, jacobian, sample, tre, warp, work_grid


@pytest.fixture
def reference():
    image = sitk.Image([16, 18, 20], sitk.sitkFloat32)
    image.SetSpacing((0.9, 1.3, 2.5))
    image.SetOrigin((10, -5, 3))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    return image


def test_landmarks_index_base_and_spacing(tmp_path):
    path = tmp_path / "points.txt"
    np.savetxt(path, np.tile([2, 3, 4], (300, 1)))
    points = landmarks(path, (10, 10, 10), (0.5, 1, 2))
    np.testing.assert_allclose(points[0], [0.5, 2, 6])
    np.savetxt(path, np.tile([0, 3, 4], (300, 1)))
    with pytest.raises(ValueError, match="hors volume"):
        landmarks(path, (10, 10, 10), (0.5, 1, 2))


def test_translation_tre_and_inverse(reference):
    points = grid_points(reference)
    u = np.zeros_like(points, dtype=np.float32) + [1, 2, 3]
    pf = points[4:7, 4:7, 4:7].reshape(-1, 3)
    np.testing.assert_allclose(tre(u, reference, pf, pf + [1, 2, 3]), 0, atol=1e-6)
    assert tre(u, reference, pf, pf - [1, 2, 3]).mean() > 7
    np.testing.assert_allclose(jacobian(u, reference), 1)
    ice, coverage = inverse_error(u, -u, reference, reference)
    np.testing.assert_allclose(ice, 0, atol=1e-6)
    assert 0.5 < coverage < 1


def test_affine_jacobian_nontrivial_direction(reference):
    points = grid_points(reference)
    matrix = np.diag([1.2, 0.8, 1.1])
    u = points @ (matrix - np.eye(3)).T
    np.testing.assert_allclose(jacobian(u, reference), np.linalg.det(matrix), atol=1e-6)
    inverse = points @ (np.linalg.inv(matrix) - np.eye(3)).T
    ice, _ = inverse_error(u, inverse, reference, reference)
    np.testing.assert_allclose(ice, 0, atol=1e-5)


def test_fold_and_out_of_domain(reference):
    points = grid_points(reference)
    u = points * [-2, 0, 0]
    np.testing.assert_allclose(jacobian(u, reference), -1, atol=1e-6)
    result = sample(u, reference, np.array([[1e6, 0, 0]]))
    assert np.isnan(result).all()


def test_warp_pulls_from_moving_and_grid_keeps_extent():
    array = np.broadcast_to(np.arange(16, dtype=np.float32), (12, 14, 16)).copy()
    moving = sitk.GetImageFromArray(array)
    moving.SetSpacing((2, 3, 4))
    u = np.zeros((*array.shape, 3), np.float32)
    u[..., 0] = 2
    result = sitk.GetArrayFromImage(warp(moving, u, moving))
    np.testing.assert_allclose(result[:, :, :-1], array[:, :, 1:])
    grid = work_grid(moving, (2.5, 3.7, 5.1))
    extent = (np.array(moving.GetSize()) - 1) * moving.GetSpacing()
    np.testing.assert_allclose((np.array(grid.GetSize()) - 1) * grid.GetSpacing(), extent)
