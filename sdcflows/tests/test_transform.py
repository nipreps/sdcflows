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
"""Unit tests of the transform object."""

from itertools import product
from subprocess import check_call

import nibabel as nb
import numpy as np
import pytest
import scipy.ndimage as nd
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from nireports.interfaces.reporting.base import SimpleBeforeAfterRPT as SimpleBeforeAfter
from nitransforms.linear import LinearTransformsMapping
from skimage.morphology import ball

from sdcflows import transform as tf
from sdcflows.interfaces.bspline import bspline_grid
from sdcflows.utils.tools import reorient_pedir


def generate_oracle(
    coeff_file,
    rotation=(None, None, None),
    zooms=(2.0, 2.2, 1.5),
    flip=(False, False, False),
):
    """Generate an in-silico phantom, and a corresponding (aligned) B-Spline field."""
    data = ball(20)
    data[19:22, ...] = 0
    data = np.pad(data + nd.binary_erosion(data, ball(3)), 8)

    zooms = [z if not f else -z for z, f in zip(zooms, flip, strict=False)]
    affine = np.diag(zooms + [1])
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(data.shape) - 1) * 0.5)

    if any(rotation):
        R = nb.affines.from_matvec(
            nb.eulerangles.euler2mat(
                x=rotation[0],
                y=rotation[1],
                z=rotation[2],
            )
        )
        affine = R @ affine

    phantom_nii = nb.Nifti1Image(
        data.astype(np.uint8),
        affine,
        None,
    )

    # Generate the grid with our tools, but fill data with cached file
    coeff_data = nb.load(coeff_file).get_fdata(dtype='float32')
    coeff_nii = bspline_grid(
        phantom_nii,
        np.array(nb.load(coeff_file).header.get_zooms()),
    )
    coeff_nii = nb.Nifti1Image(
        coeff_data,
        coeff_nii.affine,
        coeff_nii.header,
    )
    return phantom_nii, coeff_nii


@pytest.mark.parametrize('pe_dir', ['j', 'j-', 'i', 'i-', 'k', 'k-'])
@pytest.mark.parametrize('rotation', [(None, None, None), (0.2, None, None)])
@pytest.mark.parametrize('flip', list(product(*[(False, True)] * 3)))
def test_displacements_field(tmpdir, testdata_dir, outdir, pe_dir, rotation, flip):
    """Check the generated displacements fields."""
    tmpdir.chdir()

    # Generate test oracle
    phantom_nii, coeff_nii = generate_oracle(
        testdata_dir / 'field-coeff-tests.nii.gz',
        rotation=rotation,
    )

    b0 = tf.B0FieldTransform(coeffs=coeff_nii)
    b0.apply(
        phantom_nii,
        pe_dir=pe_dir,
        ro_time=0.2,
        output_dtype='float32',
    ).to_filename('warped-sdcflows.nii.gz')
    b0.to_displacements(
        ro_time=0.2,
        pe_dir=pe_dir,
    ).to_filename('itk-displacements.nii.gz')

    phantom_nii.to_filename('phantom.nii.gz')
    # Run antsApplyTransform
    exit_code = check_call(
        [
            'antsApplyTransforms -d 3 -r phantom.nii.gz -i phantom.nii.gz '
            '-o warped-ants.nii.gz -n BSpline -t itk-displacements.nii.gz'
        ],
        shell=True,
    )
    assert exit_code == 0

    ours = np.asanyarray(nb.load('warped-sdcflows.nii.gz').dataobj)
    theirs = np.asanyarray(nb.load('warped-ants.nii.gz').dataobj)
    assert np.all((np.sqrt(((ours - theirs) ** 2).sum()) / ours.size) < 1e-1)

    if outdir:
        orientation = ''.join(
            [ax[bool(f)] for ax, f in zip(('RL', 'AP', 'SI'), flip, strict=False)]
        )

        SimpleBeforeAfter(
            after_label='Theirs (ANTs)',
            before_label='Ours (SDCFlows)',
            after='warped-ants.nii.gz',
            before='warped-sdcflows.nii.gz',
            out_report=str(
                outdir / f'xfm_pe-{pe_dir}_flip-{orientation}_x-{rotation[0] or 0}'
                f'_y-{rotation[1] or 0}_z-{rotation[2] or 0}.svg'
            ),
        ).run()


@pytest.mark.parametrize(
    'pe0',
    [
        'LR',
    ],
)
# @pytest.mark.parametrize("hmc", (True, False))
@pytest.mark.parametrize('hmc', (False,))
@pytest.mark.parametrize('fmap', (True, False))
def test_apply_transform(tmpdir, outdir, datadir, pe0, hmc, fmap):
    """Test the .apply() member of the B0Transform object."""
    datadir = datadir / 'hcph-pilot_fieldmaps'
    tmpdir.chdir()

    if not hmc and not fmap:
        return

    # Get coefficients file (at least for a quick reference if fmap is False)
    coeffs = [
        nb.load(datadir / f'sub-pilot_ses-15_desc-topup+coeff+{pe0}+{pe0[::-1]}_fieldmap.nii.gz')
    ]

    if fmap is False:
        data = np.zeros(coeffs[0].shape, dtype=coeffs[0].header.get_data_dtype())

        # Replace coefficients file with all-zeros to test HMC is working
        coeffs[0] = coeffs[0].__class__(data, coeffs[0].affine, coeffs[0].header)

    warp = tf.B0FieldTransform(coeffs=coeffs)

    hmc_xfms = (
        np.load(datadir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-mockmotion_dwi.npy')
        if hmc
        else None
    )

    in_file = (
        datadir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-mockmotion_dwi.nii.gz'
        if hmc
        else datadir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-3dvolreg_dwi.nii.gz'
    )

    corrected = warp.apply(
        in_file,
        ro_time=0.0502149,
        pe_dir='i-',
        xfms=hmc_xfms,
        num_threads=6,
    )
    corrected.to_filename(f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows_dwi.nii.gz')

    corrected.__class__(
        np.asanyarray(corrected.dataobj).mean(-1),
        corrected.affine,
        corrected.header,
    ).to_filename(f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows_dwiref.nii.gz')

    error_margin = 0.5
    if fmap is False:  # If no fieldmap, this is equivalent to only HMC
        realigned = LinearTransformsMapping(hmc_xfms, reference=in_file).apply(in_file)
        error = np.sqrt((corrected.dataobj - realigned.dataobj) ** 2)

        if outdir:
            # Do not include the first volume in the average to enhance differences
            realigned_data = np.asanyarray(corrected.dataobj)[..., 1:].mean(-1)
            realigned_data[realigned_data < 0] = 0
            realigned.__class__(
                realigned_data,
                realigned.affine,
                realigned.header,
            ).to_filename(f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-nitransforms_dwiref.nii.gz')

            SimpleBeforeAfter(
                after_label='Theirs (3dvolreg)',
                before_label='Ours (SDCFlows)',
                after=f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-nitransforms_dwiref.nii.gz',
                before=f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows_dwiref.nii.gz',
                out_report=str(outdir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-justhmc_dwi.svg'),
            ).run()

            realigned.__class__(
                error,
                realigned.affine,
                realigned.header,
            ).to_filename(
                outdir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-justhmc+error_dwi.nii.gz'
            )
    else:
        realigned = nb.load(in_file)
        error = np.nan_to_num(np.sqrt((corrected.dataobj - realigned.dataobj) ** 2), nan=0)
        error_margin = 200  # test oracle is pretty bad here - needs revision.

        if outdir:
            # Do not include the first volume in the average to enhance differences
            realigned_data = np.asanyarray(corrected.dataobj)[..., 1:].mean(-1)
            realigned_data[realigned_data < 0] = 0
            realigned.__class__(
                realigned_data,
                realigned.affine,
                realigned.header,
            ).to_filename(f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-3dvolreg_dwiref.nii.gz')

            SimpleBeforeAfter(
                after_label='Theirs (NiTransforms)',
                before_label='Ours (SDCFlows)',
                after=f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-3dvolreg_dwiref.nii.gz',
                before=f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows_dwiref.nii.gz',
                out_report=str(
                    outdir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-'
                    f'{"just" if not hmc else "hmc+"}fmap_dwi.svg'
                ),
            ).run()

            realigned.__class__(
                error,
                realigned.affine,
                realigned.header,
            ).to_filename(
                outdir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-'
                f'{"" if not hmc else "hmc+"}fmap+error_dwi.nii.gz'
            )

    # error is below 0.5 in 95% of the voxels clipping margins
    assert np.percentile(error[2:-2, 2:-2, 2:-2], 95) < error_margin

    if outdir and fmap and hmc:
        # Generate a conversion without hmc
        corrected_nohmc = warp.apply(
            in_file,
            ro_time=0.0502149,
            pe_dir='i-',
            xfms=None,
            num_threads=6,
        )
        corrected_nohmc.to_filename(
            f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows+nohmc_dwi.nii.gz'
        )

        # Do not include the first volume in the average to enhance differences
        corrected_nohmc.__class__(
            np.asanyarray(corrected.dataobj)[..., 1:].mean(-1),
            corrected.affine,
            corrected.header,
        ).to_filename(f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows+nohmc_dwiref.nii.gz')

        SimpleBeforeAfter(
            after_label='W/o HMC',
            before_label='With HMC',
            after=f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows+nohmc_dwiref.nii.gz',
            before=f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-sdcflows_dwiref.nii.gz',
            out_report=str(outdir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-hmcdiff_dwi.svg'),
        ).run()

        error = np.sqrt((corrected.dataobj - corrected_nohmc.dataobj) ** 2)
        realigned.__class__(
            error,
            realigned.affine,
            realigned.header,
        ).to_filename(outdir / f'sub-pilot_ses-15_acq-b0_dir-{pe0}_desc-hmdiff+error_dwi.nii.gz')


@pytest.mark.parametrize('pe_dir', ['j', 'j-', 'i', 'i-', 'k', 'k-'])
def test_conversions(tmpdir, testdata_dir, pe_dir):
    """Check inverse functions."""
    tmpdir.chdir()

    fmap_nii = nb.load(testdata_dir / 'topup-field.nii.gz')
    new_nii = tf.disp_to_fmap(
        tf.fmap_to_disp(
            fmap_nii,
            ro_time=0.2,
            pe_dir=pe_dir,
        ),
        fmap_nii,
        ro_time=0.2,
        pe_dir=pe_dir,
    )

    assert np.allclose(
        fmap_nii.get_fdata(dtype='float32'),
        new_nii.get_fdata(dtype='float32'),
    )


def test_grid_bspline_weights():
    target_shape = (10, 10, 10)
    target_aff = [[0.5, 0, 0, -2.5], [0, 0.5, 0, -2.5], [0, 0, 0.5, -2.5], [0, 0, 0, 1]]
    ctrl_shape = (4, 4, 4)
    ctrl_aff = [[3, 0, 0, -6], [0, 3, 0, -6], [0, 0, 3, -6], [0, 0, 0, 1]]

    weights = tf.grid_bspline_weights(
        nb.Nifti1Image(np.zeros(target_shape), target_aff),
        nb.Nifti1Image(np.zeros(ctrl_shape), ctrl_aff),
    ).tocsr()
    assert weights.shape == (1000, 64)
    # Empirically determined numbers intended to indicate that something
    # significant has changed. If it turns out we've been doing this wrong,
    # these numbers will probably change.
    assert np.isclose(weights[0, 0], 0.00089725334)
    assert np.isclose(weights[-1, -1], 0.18919244)
    assert np.isclose(weights.sum(axis=0).max(), 129.3907)
    assert np.isclose(weights.sum(axis=0).min(), 0.0052327816)


def _beta3(u):
    """Closed-form cubic B-spline."""
    u = np.abs(u)
    return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.where(u < 2, (2 - u) ** 3 / 6, 0.0))


def test_grid_bspline_weights_exact():
    """Weights equal the closed-form cubic B-spline, also past the edges of the grid."""
    rng = np.random.default_rng(20261217)
    ctrl = _centered((6, 7, 5), np.eye(3) * 4)
    coeffs = rng.standard_normal(ctrl.shape)

    # 1 mm target reaching ~3 knots past each side of the grid, 0.3 mm off the knots
    target = _centered(tuple((np.array(ctrl.shape) + 5) * 4), np.eye(3))
    target.affine[:3, 3] += 0.3
    lattice = _lattice_coords(target, ctrl)
    axes = (lattice[0][:, 0, 0], lattice[1][0, :, 0], lattice[2][0, 0, :])
    assert all(ax.min() < -2 and ax.max() > n + 1 for ax, n in zip(axes, ctrl.shape, strict=True))

    weights = [
        _beta3(ax[:, np.newaxis] - np.arange(n)) for ax, n in zip(axes, ctrl.shape, strict=True)
    ]
    expected = np.einsum('ai,bj,ck,ijk->abc', *weights, coeffs)

    result = tf.grid_bspline_weights(target, ctrl) @ coeffs.ravel()
    assert np.allclose(result.reshape(target.shape), expected, atol=1e-5)


def _centered(shape, lin):
    """Zeros image whose grid is centered on the origin."""
    affine = np.eye(4)
    affine[:3, :3] = lin
    affine[:3, 3] = -np.asarray(lin) @ (np.array(shape) - 1) / 2
    return nb.Nifti1Image(np.zeros(shape, dtype='float32'), affine)


def _rot(x=0.0, z=0.0):
    """Rotation by ``x`` then ``z`` degrees about the x and z axes (applied x first)."""
    ax, az = np.deg2rad([x, z])
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ rx


TARGETS = {
    'ras': np.eye(3) * 2.5,
    'las': np.diag([-2.5, 2.5, 2.5]),
    'oblique': _rot(x=15, z=10) @ np.eye(3) * 2.5,
}
XFMS = {
    'none': None,
    'translation': nb.affines.from_matvec(np.eye(3), (6, -4, 3)),
    'rotation': nb.affines.from_matvec(_rot(x=2) @ _rot(z=3), (6, -4, 3)),
}


def applyT(affine, coords):
    """Apply affine to an array with coordinates as first dimension (3, ...)"""
    # Nibabel assumes coordinates to be in the last dimension
    return nb.affines.apply_affine(affine, coords.T).T


def _world(img):
    """World coordinates of every voxel, shape (3, *img.shape)."""
    return applyT(img.affine, np.indices(img.shape[:3]))


def _lattice_coords(img, level):
    """Voxel coordinates of ``img`` in the index space of ``level``, shape (3, *img.shape)."""
    return applyT(np.linalg.inv(level.affine), _world(img))


@pytest.mark.parametrize('approx', (True, False))
@pytest.mark.parametrize('xfm', XFMS)
@pytest.mark.parametrize('target', TARGETS)
def test_fit_exact_field(bilinear_fieldmap, target, xfm, approx):
    """The field is evaluated exactly on the target grid, however it is oriented."""
    levels, field = bilinear_fieldmap
    img = _centered((40, 44, 32), TARGETS[target])
    xfm_data2fmap = XFMS[xfm]

    b0 = tf.B0FieldTransform(coeffs=levels)
    b0.fit(img, xfm_data2fmap=xfm_data2fmap, approx=approx)

    xyz = _world(img)
    if xfm_data2fmap is not None:
        xyz = applyT(xfm_data2fmap, xyz)

    assert b0.mapped.shape == img.shape
    assert np.allclose(b0.mapped.affine, img.affine)
    assert np.allclose(b0.mapped.get_fdata(), field(xyz), atol=1e-3)
    assert b0.mapped.get_data_dtype() == np.float32
    assert b0.mapped.header.get_intent()[0] == 'estimate'
    assert b0.mapped.header.get_intent()[2] == 'fieldmap Hz'


def test_fit_matches_tensor_weights():
    """Aligned grids reproduce ``grid_bspline_weights``, also past the edges of the lattice."""
    rng = np.random.default_rng(20261227)
    coeff = _centered((12, 13, 11), np.eye(3) * 10)
    coeff = nb.Nifti1Image(
        rng.standard_normal(coeff.shape).astype('float32'), coeff.affine, coeff.header
    )

    # RAS 2.5 mm target reaching 3 knots past each side of the lattice
    img = _centered(tuple((np.array(coeff.shape) + 5) * 4 + 1), np.eye(3) * 2.5)
    lattice = _lattice_coords(img, coeff).reshape(3, -1)
    assert np.allclose(lattice.min(axis=1), -3)
    assert np.allclose(lattice.max(axis=1), np.array(coeff.shape) + 2)

    expected = (tf.grid_bspline_weights(img, coeff) @ coeff.get_fdata().ravel()).reshape(img.shape)

    b0 = tf.B0FieldTransform(coeffs=[coeff])
    b0.fit(img)
    assert np.allclose(b0.mapped.get_fdata(), expected, atol=1e-5)


def test_fit_zero_outside_support(bilinear_fieldmap):
    """The field vanishes beyond the spline support, and is finite everywhere."""
    levels, _ = bilinear_fieldmap
    level = levels[0]
    img = _centered((60, 64, 56), np.eye(3) * 6)

    b0 = tf.B0FieldTransform(coeffs=[level])
    b0.fit(img)

    data = b0.mapped.get_fdata()
    assert np.isfinite(data).all()

    lattice = _lattice_coords(img, level)
    upper = np.array(level.shape)[:, None, None, None] - 1
    distance = np.maximum(-lattice, lattice - upper).max(axis=0)
    assert (distance > 2).any()
    assert np.all(data[distance > 2] == 0)


def test_fit_4d_target(tmp_path, bilinear_fieldmap):
    """A 4D target is reduced to its 3D grid."""
    levels, _ = bilinear_fieldmap
    img3d = _centered((40, 44, 32), TARGETS['ras'])
    img = nb.Nifti1Image(np.zeros((40, 44, 32, 3), dtype='float32'), img3d.affine, img3d.header)
    img.to_filename(tmp_path / 'target.nii.gz')

    b0 = tf.B0FieldTransform(coeffs=levels)
    b0.fit(tmp_path / 'target.nii.gz')

    assert b0.mapped.shape == (40, 44, 32)
    assert np.allclose(b0.mapped.affine, img.affine)


def test_apply_after_fit_flipped(bilinear_fieldmap):
    """Fitting a flipped target first does not change the result of ``apply``."""
    levels, _ = bilinear_fieldmap
    shape = (40, 44, 32)
    img = _centered(shape, TARGETS['las'])
    data = np.random.default_rng(0).uniform(100, 1000, shape).astype('float32')
    img = nb.Nifti1Image(nd.gaussian_filter(data, 2), img.affine)
    kwargs = {'pe_dir': 'j-', 'ro_time': 0.05}

    expected = tf.B0FieldTransform(coeffs=levels).apply(img, **kwargs)

    b0 = tf.B0FieldTransform(coeffs=levels)
    b0.fit(img)
    mapped = b0.mapped
    result = b0.apply(img, **kwargs)

    assert b0.mapped is mapped  # apply reused the cached field
    assert np.allclose(result.get_fdata(), expected.get_fdata())


@pytest.mark.parametrize('pe_dir', ('i', 'j-', 'k'))
@pytest.mark.parametrize('axcodes', ('LAS', 'PSL', 'LPI'))
def test_apply_reorientation_invariant(bilinear_fieldmap, axcodes, pe_dir):
    """Reorienting the data array, with its PE direction, does not change the unwarped image."""
    levels, _ = bilinear_fieldmap
    shape = (40, 44, 32)
    img = _centered(shape, TARGETS['oblique'])
    data = np.random.default_rng(0).uniform(100, 1000, shape).astype('float32')
    img = nb.Nifti1Image(nd.gaussian_filter(data, 2), img.affine)
    to_codes = ornt_transform(io_orientation(img.affine), axcodes2ornt(axcodes))
    reoriented = img.as_reoriented(to_codes)
    ro_time = 0.05

    expected = tf.B0FieldTransform(coeffs=levels).apply(img, pe_dir=pe_dir, ro_time=ro_time)
    result = tf.B0FieldTransform(coeffs=levels).apply(
        reoriented, pe_dir=reorient_pedir(pe_dir, to_codes), ro_time=ro_time
    )

    assert nb.aff2axcodes(result.affine) == tuple(axcodes)
    restored = result.as_reoriented(
        ornt_transform(axcodes2ornt(axcodes), io_orientation(img.affine))
    )
    assert np.allclose(restored.affine, expected.affine)
    assert np.allclose(restored.get_fdata(), expected.get_fdata())
