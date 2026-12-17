"""Un champ u est exprimé en mm : fixe x -> mobile x + u(x).

Les tableaux sont z,y,x,composante xyz. La TRE compare x+u(x) au repère mobile.
La cohérence inverse compose u(x) + v(x+u(x)), uniquement dans le domaine commun.
"""

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates


def field_image(array, reference):
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32), isVector=True)
    image.CopyInformation(reference)
    return image


def grid_points(image):
    indices = np.moveaxis(np.indices(sitk.GetArrayViewFromImage(image).shape[:3]), 0, -1)
    xyz = indices[..., ::-1] * image.GetSpacing()
    return xyz @ np.array(image.GetDirection()).reshape(3, 3).T + image.GetOrigin()


def sample(array, reference, points):
    """Interpolation trilinéaire ; valeurs hors domaine = NaN, jamais écrêtées."""
    direction = np.array(reference.GetDirection()).reshape(3, 3)
    indices = (np.asarray(points) - reference.GetOrigin()) @ np.linalg.inv(direction).T
    indices = indices / reference.GetSpacing()
    coords = indices[..., ::-1].reshape(-1, 3).T
    result = np.stack(
        [
            map_coordinates(array[..., c], coords, order=1, mode="constant", cval=np.nan)
            for c in range(3)
        ],
        axis=-1,
    )
    return result.reshape((*indices.shape[:-1], 3))


def tre(array, reference, fixed_points, moving_points):
    errors = np.linalg.norm(
        fixed_points + sample(array, reference, fixed_points) - moving_points, axis=-1
    )
    if not np.isfinite(errors).all():
        raise ValueError(
            "TRE non définie pour certains repères : vérifier grilles et sens du champ"
        )
    return errors


def jacobian(array, reference):
    # Dérivée des composantes physiques suivant les axes d'index, puis conversion en mm.
    gradients = np.stack(
        [np.stack(np.gradient(array[..., c]), axis=-1)[..., ::-1] for c in range(3)], axis=-2
    )
    basis = np.array(reference.GetDirection()).reshape(3, 3) @ np.diag(reference.GetSpacing())
    return np.linalg.det(np.eye(3) + gradients @ np.linalg.inv(basis))


def inverse_error(array, reverse, reference, reverse_reference):
    points = grid_points(reference)
    composed = array + sample(reverse, reverse_reference, points + array)
    errors = np.linalg.norm(composed, axis=-1)
    valid = np.isfinite(errors)
    return errors[valid], float(valid.mean())


def warp(moving, array, reference):
    field = sitk.Cast(field_image(array, reference), sitk.sitkVectorFloat64)
    transform = sitk.DisplacementFieldTransform(field)
    return sitk.Resample(moving, reference, transform, sitk.sitkLinear, -1024, sitk.sitkFloat32)


def work_grid(image, spacing=(2.0, 2.0, 2.5)):
    extent = (np.array(image.GetSize()) - 1) * image.GetSpacing()
    size = np.ceil(extent / spacing).astype(int) + 1
    actual_spacing = extent / (size - 1)
    return sitk.Resample(
        image,
        size.tolist(),
        sitk.Transform(),
        sitk.sitkLinear,
        image.GetOrigin(),
        actual_spacing.tolist(),
        image.GetDirection(),
        -1024,
        sitk.sitkFloat32,
    )
