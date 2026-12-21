"""Mask provenance and coordinates in Nilearn's masked voxel order."""

import hashlib

import numpy as np
from nibabel.affines import apply_affine
from nilearn.masking import load_mask_img


def mask_geometry(mask_img):
    """Return a mask fingerprint and world coordinates in masked array order.

    The hash covers the binary mask shape and membership and its affine, not
    the filename. C-order boolean indexing matches Nilearn's apply_mask.
    """
    mask, affine = load_mask_img(mask_img)
    if not np.isfinite(affine).all():
        raise ValueError("mask affine must contain only finite values")
    indices = np.column_stack(np.nonzero(mask))
    coordinates = apply_affine(affine, indices)
    digest = hashlib.sha256()
    digest.update(np.asarray(mask.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(mask, dtype=np.uint8, order="C").tobytes())
    digest.update(np.asarray(affine, dtype="<f8", order="C").tobytes())
    return digest.hexdigest(), coordinates
