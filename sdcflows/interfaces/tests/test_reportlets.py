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
"""Test the fieldmap reportlets."""

from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from ...utils.epimanip import epi_mask
from ..reportlets import FieldmapReportlet


def _make_nifti(path, data, affine):
    """Write a synthetic NIfTI image and return its string path."""
    nb.Nifti1Image(data, affine).to_filename(path)
    return str(path)


def _reorient_image(img, target_axcodes):
    """Reorient ``img`` to ``target_axcodes`` without resampling."""
    orig_ornt = nb.orientations.io_orientation(img.affine)
    target_ornt = nb.orientations.axcodes2ornt(target_axcodes)
    xfm = nb.orientations.ornt_transform(orig_ornt, target_ornt)
    return img.as_reoriented(xfm)


@pytest.mark.parametrize('mask', [True, False])
@pytest.mark.parametrize('apply_mask', [True, False])
def test_FieldmapReportlet(tmpdir, outdir, testdata_dir, mask, apply_mask):
    """Generate one reportlet."""
    tmpdir.chdir()

    if not outdir:
        outdir = Path.cwd()

    report = FieldmapReportlet(
        reference=str(testdata_dir / 'epi.nii.gz'),
        moving=str(testdata_dir / 'epi.nii.gz'),
        fieldmap=str(testdata_dir / 'topup-field.nii.gz'),
        out_report=str(outdir / f'test-fieldmap{"-masked" * mask}{"-zeroed" * apply_mask}.svg'),
        apply_mask=apply_mask,
    )

    if mask:
        report.inputs.mask = epi_mask(str(testdata_dir / 'epi.nii.gz'))

    report.run()


def test_FieldmapReportlet_dynamic(tmpdir, testdata_dir):
    """A 4D fieldmap with per-frame reference and mask (e.g., MEDIC) must render."""
    tmpdir.chdir()

    def _as_4d(path, name):
        img = nb.load(path)
        out = Path.cwd() / name
        nb.concat_images([img, img]).to_filename(out)
        return str(out)

    report = FieldmapReportlet(
        reference=_as_4d(testdata_dir / 'epi.nii.gz', 'ref.nii.gz'),
        fieldmap=_as_4d(testdata_dir / 'topup-field.nii.gz', 'fmap.nii.gz'),
        mask=_as_4d(epi_mask(str(testdata_dir / 'epi.nii.gz')), 'mask.nii.gz'),
        out_report='test-fieldmap-dynamic.svg',
    )
    report.run()


@pytest.mark.parametrize('bad_input', ['fieldmap', 'moving', 'mask'])
def test_FieldmapReportlet_mismatched_shape(tmp_path, bad_input):
    """Inputs whose spatial shape differs from reference raise ValueError."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    ref_data = np.ones((12, 16, 10), dtype=np.float32)
    fmap_data = np.linspace(-10.0, 10.0, ref_data.size, dtype=np.float32).reshape(ref_data.shape)
    mask_data = np.ones(ref_data.shape, dtype=np.uint8)

    # Reorient reference to LSP so non-cube axes differ from RAS (reproducing #467).
    ref_img = _reorient_image(nb.Nifti1Image(ref_data, affine), ('L', 'S', 'P'))
    fmap_img = nb.Nifti1Image(fmap_data, affine)
    mask_img = _reorient_image(nb.Nifti1Image(mask_data, affine), ('L', 'S', 'P'))

    ref_path = tmp_path / 'ref_lsp.nii.gz'
    ref_img.to_filename(ref_path)
    matching_fmap_path = tmp_path / 'fmap_lsp.nii.gz'
    _reorient_image(fmap_img, ('L', 'S', 'P')).to_filename(matching_fmap_path)
    matching_mask_path = tmp_path / 'mask_lsp.nii.gz'
    mask_img.to_filename(matching_mask_path)

    bad_path = tmp_path / f'bad_{bad_input}.nii.gz'
    nb.Nifti1Image(
        np.ones(ref_data.shape, dtype=np.uint8 if bad_input == 'mask' else np.float32),
        affine,
    ).to_filename(bad_path)

    kwargs = {
        'reference': str(ref_path),
        'fieldmap': str(matching_fmap_path),
        'moving': str(ref_path),
        'mask': str(matching_mask_path),
        'out_report': str(tmp_path / 'report.svg'),
    }
    kwargs[bad_input] = str(bad_path)

    with pytest.raises(ValueError, match=f"Input '{bad_input}' spatial shape"):
        FieldmapReportlet(**kwargs).run()


@pytest.mark.parametrize('bad_input', ['fieldmap', 'moving', 'mask'])
def test_FieldmapReportlet_mismatched_orientation_cube(tmp_path, bad_input):
    """Cube inputs with different orientations (affines) raise ValueError."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (12, 12, 12)
    ref_data = np.ones(shape, dtype=np.float32)
    fmap_data = np.linspace(-5.0, 5.0, ref_data.size, dtype=np.float32).reshape(shape)
    mask_data = np.ones(shape, dtype=np.uint8)

    ref_img = _reorient_image(nb.Nifti1Image(ref_data, affine), ('L', 'S', 'P'))
    ref_path = tmp_path / 'ref_cube_lsp.nii.gz'
    ref_img.to_filename(ref_path)

    match_fmap = tmp_path / 'fmap_cube_lsp.nii.gz'
    _reorient_image(nb.Nifti1Image(fmap_data, affine), ('L', 'S', 'P')).to_filename(match_fmap)

    match_mask = tmp_path / 'mask_cube_lsp.nii.gz'
    _reorient_image(nb.Nifti1Image(mask_data, affine), ('L', 'S', 'P')).to_filename(match_mask)

    bad_path = _make_nifti(
        tmp_path / f'bad_{bad_input}_ras.nii.gz',
        np.ones(shape, dtype=np.uint8 if bad_input == 'mask' else np.float32),
        affine,
    )

    kwargs = {
        'reference': str(ref_path),
        'fieldmap': str(match_fmap),
        'moving': str(ref_path),
        'mask': str(match_mask),
        'out_report': str(tmp_path / 'report.svg'),
    }
    kwargs[bad_input] = bad_path

    with pytest.raises(ValueError, match=f"Input '{bad_input}' affine \\(RAS\\).*\\(LSP\\)"):
        FieldmapReportlet(**kwargs).run()


def test_FieldmapReportlet_affine_tolerance(tmp_path):
    """Affines within 1e-4 tolerance are accepted; larger mismatches raise ValueError."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (12, 14, 10)
    ref_data = np.zeros(shape, dtype=np.float32)
    ref_data[2:-2, 2:-2, 2:-2] = 10.0
    fmap_data = np.linspace(-20.0, 20.0, ref_data.size, dtype=np.float32).reshape(shape)
    mask_data = (ref_data > 0).astype(np.uint8)

    ref_path = _make_nifti(tmp_path / 'ref.nii.gz', ref_data, affine)
    mask_path = _make_nifti(tmp_path / 'mask.nii.gz', mask_data, affine)

    # Small floating-point header rounding difference (<= 1e-4) passes.
    close_affine = affine.copy()
    close_affine[0, 3] += 1e-5
    close_fmap = _make_nifti(tmp_path / 'fmap_close.nii.gz', fmap_data, close_affine)
    out_svg = tmp_path / 'report_close.svg'
    FieldmapReportlet(
        reference=ref_path,
        fieldmap=close_fmap,
        mask=mask_path,
        out_report=str(out_svg),
    ).run()
    assert out_svg.exists()

    # Genuine translation offset (> 1e-4) raises ValueError.
    shifted_affine = affine.copy()
    shifted_affine[0, 3] += 1e-2
    shifted_fmap = _make_nifti(tmp_path / 'fmap_shifted.nii.gz', fmap_data, shifted_affine)
    with pytest.raises(ValueError, match="Input 'fieldmap' affine"):
        FieldmapReportlet(
            reference=ref_path,
            fieldmap=shifted_fmap,
            mask=mask_path,
            out_report=str(tmp_path / 'report_shifted.svg'),
        ).run()


@pytest.mark.parametrize(
    ('ref_shape', 'fmap_shape', 'expected_name'),
    [
        ((12, 12), (12, 12, 10), 'reference'),
        ((12, 12, 10), (12, 12), 'fieldmap'),
        ((12, 12, 10), (12, 12, 10, 2, 2), 'fieldmap'),
    ],
)
def test_FieldmapReportlet_invalid_ndim(tmp_path, ref_shape, fmap_shape, expected_name):
    """Non-3D/4D inputs raise ValueError before plotting."""
    affine = np.eye(4)
    ref_path = _make_nifti(tmp_path / 'ref.nii.gz', np.ones(ref_shape, dtype=np.float32), affine)
    fmap_path = _make_nifti(
        tmp_path / 'fmap.nii.gz', np.ones(fmap_shape, dtype=np.float32), affine
    )

    with pytest.raises(ValueError, match=f"Input '{expected_name}' must be 3D or 4D"):
        FieldmapReportlet(
            reference=ref_path,
            fieldmap=fmap_path,
            out_report=str(tmp_path / 'report.svg'),
        ).run()


def test_FieldmapReportlet_trailing_singleton_and_allzero_4d(tmp_path):
    """Trailing singleton dims match 3D reference and all-zero 4D fieldmap renders safely."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (12, 14, 10)
    ref_data = np.zeros(shape, dtype=np.float32)
    ref_data[2:-2, 2:-2, 2:-2] = 5.0
    mask_data = (ref_data > 0).astype(np.uint8)

    ref_path = _make_nifti(tmp_path / 'ref.nii.gz', ref_data[..., None], affine)
    fmap_path = _make_nifti(
        tmp_path / 'fmap_zero4d.nii.gz', np.zeros((*shape, 2), dtype=np.float32), affine
    )
    mask_path = _make_nifti(tmp_path / 'mask.nii.gz', mask_data, affine)
    out_svg = tmp_path / 'report_zero4d.svg'

    FieldmapReportlet(
        reference=ref_path,
        fieldmap=fmap_path,
        mask=mask_path,
        out_report=str(out_svg),
    ).run()
    assert out_svg.exists()


def test_format_axcodes_invalid_affines():
    """Non-finite or singular affines degrade gracefully in error formatting."""
    from ..reportlets import _format_axcodes

    assert _format_axcodes(np.diag([2.0, 2.0, 2.0, 1.0])) == 'RAS'
    nan_affine = np.eye(4)
    nan_affine[0, 0] = np.nan
    assert _format_axcodes(nan_affine) == 'invalid'
    assert _format_axcodes(np.zeros((4, 4))) == '???'
