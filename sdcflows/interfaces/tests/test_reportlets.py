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


@pytest.mark.parametrize(
    'input_name,shape,offset',
    [('fieldmap', (4, 3, 2), 0), ('fieldmap', (3, 4, 2), 1), ('mask', (3, 4, 2), 1)],
)
def test_FieldmapReportlet_mismatched_grids(tmp_path, input_name, shape, offset):
    """Grid mismatches are diagnosed before the report applies its mask."""
    affine = np.eye(4)
    ref = tmp_path / 'ref.nii.gz'
    nb.Nifti1Image(np.ones((3, 4, 2)), affine).to_filename(ref)
    affine[0, 3] = offset
    unmatched = tmp_path / 'unmatched.nii.gz'
    nb.Nifti1Image(np.ones(shape), affine).to_filename(unmatched)
    inputs = {'reference': str(ref), 'fieldmap': str(ref), input_name: str(unmatched)}
    with pytest.raises(ValueError, match=rf'{input_name.title()} shape and affine'):
        FieldmapReportlet(**inputs).run(cwd=tmp_path)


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
    import nibabel as nb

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
