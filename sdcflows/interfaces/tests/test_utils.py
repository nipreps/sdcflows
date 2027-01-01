# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2021 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Test utilities."""

from itertools import permutations, product

import nibabel as nb
import numpy as np
import pytest

from ..utils import ConvertWarp, Deoblique, Flatten, PadSlices, Reoblique, _deoblique, _reoblique


def test_Flatten(tmpdir):
    """Test the flattening interface."""
    tmpdir.chdir()
    shape = (5, 5, 5)
    nb.Nifti1Image(np.zeros(shape), np.eye(4), None).to_filename('file1.nii.gz')
    nb.Nifti1Image(np.zeros((*shape, 6)), np.eye(4), None).to_filename('file2.nii.gz')
    nb.Nifti1Image(np.zeros((*shape, 2)), np.eye(4), None).to_filename('file3.nii.gz')

    out = Flatten(
        in_data=['file1.nii.gz', 'file2.nii.gz', 'file3.nii.gz'],
        in_meta=[{'a': 1}, {'b': 2}, {'c': 3}],
        max_trs=3,
    ).run()

    assert len(out.outputs.out_list) == 6

    out_meta = out.outputs.out_meta
    assert out_meta[0] == {'a': 1}
    assert out_meta[1] == out_meta[2] == out_meta[3] == {'b': 2}
    assert out_meta[4] == out_meta[5] == {'c': 3}


@pytest.mark.parametrize('shape', [(10, 10, 10, 1, 3), (10, 10, 10, 3)])
def test_ConvertWarp(tmpdir, shape):
    """Exercise the interface."""
    tmpdir.chdir()

    nb.Nifti1Image(np.zeros(shape, dtype='uint8'), np.eye(4), None).to_filename('3dQwarp.nii.gz')

    out = ConvertWarp(in_file='3dQwarp.nii.gz').run()

    nii = nb.load(out.outputs.out_file)
    assert nii.header.get_data_dtype() == np.float32
    assert nii.header.get_intent() == ('vector', (), '')
    assert nii.shape == (10, 10, 10, 1, 3)


@pytest.mark.parametrize(
    'angles,oblique',
    [
        ((0, 0, 0), False),
        ((0.9, 0.001, 0.001), True),
        ((0, 0, 2 * np.pi), False),
    ],
)
def test_Xeoblique(tmpdir, angles, oblique):
    """Exercise De/Reoblique interfaces."""
    tmpdir.chdir()

    affine = nb.affines.from_matvec(nb.eulerangles.euler2mat(*angles))
    nb.Nifti1Image(np.zeros((10, 10, 10), dtype='uint8'), affine, None).to_filename('epi.nii.gz')

    result = (
        Deoblique(
            in_file='epi.nii.gz',
            in_mask='epi.nii.gz',
        )
        .run()
        .outputs
    )

    assert np.allclose(nb.load(result.out_file).affine, affine) is not oblique

    reoblique = (
        Reoblique(
            in_plumb=result.out_file,
            in_field=result.out_file,
            in_epi='epi.nii.gz',
        )
        .run()
        .outputs
    )

    assert np.allclose(nb.load(reoblique.out_epi).affine, affine)


@pytest.mark.parametrize(
    ('deg', 'oblique'),
    [
        (0.4, False),
        (0.6, True),
        (10.0, True),
    ],
)
def test_deoblique_threshold_degrees(tmp_path, deg, oblique):
    """Deoblique and Reoblique compare obliquity in degrees against OBLIQUE_THRESHOLD_DEG."""
    affine = nb.affines.from_matvec(
        nb.eulerangles.euler2mat(0.0, 0.0, np.deg2rad(deg)) @ np.diag((2.0, 2.0, 2.5)),
        (-10.0, 15.0, -5.0),
    )
    in_file = tmp_path / 'epi.nii.gz'
    nb.Nifti1Image(np.zeros((8, 10, 6), dtype='float32'), affine).to_filename(in_file)

    out_file = _deoblique(str(in_file), newpath=str(tmp_path))
    if not oblique:
        assert out_file == str(in_file)
    else:
        assert out_file != str(in_file)
        plumb = nb.load(out_file)
        assert np.allclose(nb.affines.obliquity(plumb.affine), 0.0, atol=1e-6)

        reob_epi, reob_field, _ = _reoblique(
            str(in_file), out_file, out_file, newpath=str(tmp_path)
        )
        assert reob_epi != out_file
        assert np.allclose(nb.load(reob_epi).affine, affine, atol=1e-5)
        assert np.allclose(nb.load(reob_field).affine, affine, atol=1e-5)


def test_deoblique_real_epi(tmp_path, testdata_dir):
    """Shipped test EPI (~6.65 deg oblique) is deobliqued while preserving geometry."""
    in_file = testdata_dir / 'epi.nii.gz'
    orig = nb.load(in_file)
    center_ijk = 0.5 * (np.array(orig.shape[:3]) - 1)

    result = Deoblique(in_file=str(in_file), in_mask=str(in_file)).run(cwd=tmp_path).outputs
    plumb = nb.load(result.out_file)
    plumb_mask = nb.load(result.out_mask)

    assert result.out_file != str(in_file)
    assert np.allclose(nb.affines.obliquity(plumb.affine), 0.0, atol=1e-6)
    assert nb.aff2axcodes(plumb.affine) == nb.aff2axcodes(orig.affine)
    assert np.allclose(nb.affines.voxel_sizes(plumb.affine), nb.affines.voxel_sizes(orig.affine))
    assert np.allclose(
        nb.affines.apply_affine(plumb.affine, center_ijk),
        nb.affines.apply_affine(orig.affine, center_ijk),
        atol=1e-4,
    )
    assert np.allclose(plumb_mask.affine, plumb.affine)


@pytest.mark.parametrize('perm', list(permutations(range(3))))
@pytest.mark.parametrize('signs', list(product((-1, 1), repeat=3)))
def test_deoblique_all_orientations(tmp_path, perm, signs):
    """Deoblique preserves axis codes, zooms, handedness, and physical center for all 48 frames."""
    zooms = np.array([1.5, 2.0, 3.0])
    shape = (8, 10, 6)
    center_ijk = 0.5 * (np.array(shape) - 1)

    rot0 = np.zeros((3, 3))
    for col, (row, sign) in enumerate(zip(perm, signs, strict=True)):
        rot0[row, col] = sign

    # 30 deg exceeds both 0.5 deg and the legacy 0.5 rad bug, isolating orientation and origin bugs
    tilt = nb.eulerangles.euler2mat(np.deg2rad(10.0), np.deg2rad(-12.0), np.deg2rad(30.0))
    affine = np.eye(4)
    affine[:3, :3] = tilt @ (rot0 * zooms)
    affine[:3, 3] = [10.0, -20.0, 30.0]

    in_file = tmp_path / 'img.nii.gz'
    nb.Nifti1Image(np.zeros(shape, dtype='float32'), affine).to_filename(in_file)

    out_file = _deoblique(str(in_file), newpath=str(tmp_path))
    plumb = nb.load(out_file)

    assert np.allclose(nb.affines.obliquity(plumb.affine), 0.0, atol=1e-6)
    assert nb.aff2axcodes(plumb.affine) == nb.aff2axcodes(affine)
    assert np.allclose(nb.affines.voxel_sizes(plumb.affine), zooms, atol=1e-5)
    assert np.isclose(
        np.linalg.det(plumb.affine[:3, :3]), np.linalg.det(affine[:3, :3]), atol=1e-4
    )
    assert np.allclose(
        nb.affines.apply_affine(plumb.affine, center_ijk),
        nb.affines.apply_affine(affine, center_ijk),
        atol=1e-4,
    )

    # Frame change between original and plumb direction cosines must be a proper rotation in SO(3)
    frame_change = (plumb.affine[:3, :3] / zooms) @ (affine[:3, :3] / zooms).T
    assert np.allclose(frame_change @ frame_change.T, np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(frame_change), 1.0, atol=1e-5)


@pytest.mark.parametrize(
    'in_shape,expected_shape,padded',
    [
        ((2, 2, 2), (2, 2, 2), False),
        ((2, 2, 3), (2, 2, 4), True),
        ((3, 3, 2, 2), (3, 3, 2, 2), False),
        ((3, 3, 3, 2), (3, 3, 4, 2), True),
    ],
)
def test_pad_slices(tmpdir, in_shape, expected_shape, padded):
    tmpdir.chdir()

    data = np.random.rand(*in_shape)
    aff = np.eye(4)

    # RAS
    img = nb.Nifti1Image(data, aff)
    img.to_filename('epi-ras.nii.gz')
    res = PadSlices(in_file='epi-ras.nii.gz').run().outputs

    # LPS
    newaff = aff.copy()
    newaff[0, 0] *= -1.0
    newaff[1, 1] *= -1.0
    newaff[:2, 3] = aff.dot(np.hstack((np.array(img.shape[:3]) - 1, 1.0)))[:2]
    img2 = nb.Nifti1Image(np.flip(np.flip(data, 0), 1), newaff)
    img2.to_filename('epi-lps.nii.gz')
    res2 = PadSlices(in_file='epi-lps.nii.gz').run().outputs

    out_ras = nb.load(res.out_file)
    out_lps = nb.load(res2.out_file)
    assert out_ras.shape == out_lps.shape == expected_shape
    assert res.padded == padded
