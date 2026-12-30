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
"""Interfaces to generate speciality reportlets."""

import nibabel as nb
import numpy as np
from nilearn.image import load_img, threshold_img
from nipype.interfaces.base import File, isdefined, traits
from nipype.interfaces.mixins import reporting
from nireports.reportlets.utils import compose_view, cuts_from_bbox
from niworkflows import NIWORKFLOWS_LOG
from niworkflows.utils.images import rotate_affine, rotation2canonical

from ..viz.utils import coolwarm_transparent, plot_registration


class _FieldmapReportletInputSpec(reporting.ReportCapableInputSpec):
    reference = File(exists=True, mandatory=True, desc='input reference')
    moving = File(exists=True, desc='input moving')
    fieldmap = File(exists=True, mandatory=True, desc='input fieldmap')
    max_alpha = traits.Float(0.7, usedefault=True, desc='maximum alpha channel')
    mask = File(exists=True, desc='brain mask')
    out_report = File('report.svg', usedefault=True, desc='filename for the visual report')
    show = traits.Enum(1, 0, 'both', usedefault=True, desc='where the fieldmap should be shown')
    reference_label = traits.Str(
        'Reference', usedefault=True, desc='a label name for the reference mosaic'
    )
    moving_label = traits.Str(
        'Fieldmap (Hz)', usedefault=True, desc='a label name for the reference mosaic'
    )
    apply_mask = traits.Bool(False, usedefault=True, desc='zero values outside mask')


class FieldmapReportlet(reporting.ReportCapableInterface):
    """An abstract mixin to registration nipype interfaces."""

    _n_cuts = 7
    input_spec = _FieldmapReportletInputSpec
    output_spec = reporting.ReportCapableOutputSpec

    def __init__(self, **kwargs):
        """Instantiate FieldmapReportlet."""
        self._n_cuts = kwargs.pop('n_cuts', self._n_cuts)
        super().__init__(generate_report=True, **kwargs)

    def _run_interface(self, runtime):
        return runtime

    def _generate_report(self):
        """Generate a reportlet."""
        NIWORKFLOWS_LOG.info('Generating visual report')

        refnii = nb.squeeze_image(load_img(self.inputs.reference))
        if refnii.ndim not in (3, 4):
            raise ValueError(
                f"Input 'reference' must be 3D or 4D, got {refnii.ndim}D image "
                f'with shape {refnii.shape}.'
            )

        fmapnii = nb.squeeze_image(load_img(self.inputs.fieldmap))
        _validate_geometry(fmapnii, refnii, 'fieldmap')

        movnii = None
        if isdefined(self.inputs.moving):
            movnii = nb.squeeze_image(load_img(self.inputs.moving))
            _validate_geometry(movnii, refnii, 'moving')

        contour_nii = mask_nii = None
        if isdefined(self.inputs.mask):
            contour_nii = nb.squeeze_image(load_img(self.inputs.mask))
            _validate_geometry(contour_nii, refnii, 'mask')

        canonical_r = rotation2canonical(refnii)
        refnii = rotate_affine(refnii, rot=canonical_r)
        fmapnii = rotate_affine(fmapnii, rot=canonical_r)

        frame = 0
        if fmapnii.dataobj.ndim == 4:
            for idx, tstep in enumerate(nb.four_to_three(fmapnii)):
                if np.any(np.asanyarray(tstep.dataobj) != 0):
                    fmapnii, frame = tstep, idx
                    break
            else:
                fmapnii = _pick_frame(fmapnii, frame)

        # Dynamic estimators (e.g., MEDIC) pair a 4D fieldmap with a per-frame
        # reference and mask; show the frame that matches the fieldmap snapshot.
        refnii = _pick_frame(refnii, frame)
        movnii = (
            _pick_frame(rotate_affine(movnii, rot=canonical_r), frame)
            if movnii is not None
            else refnii
        )

        if contour_nii is not None:
            contour_nii = _pick_frame(rotate_affine(contour_nii, rot=canonical_r), frame)
            maskdata = contour_nii.get_fdata() > 0
        else:
            mask_nii = threshold_img(refnii, 1e-3)
            maskdata = mask_nii.get_fdata() > 0
        cuts = cuts_from_bbox(contour_nii or mask_nii, cuts=self._n_cuts)
        fmapdata = fmapnii.get_fdata()
        vmax = max(
            abs(np.percentile(fmapdata[maskdata], 99.8)),
            abs(np.percentile(fmapdata[maskdata], 0.2)),
        )
        if self.inputs.apply_mask:
            fmapdata[~maskdata] = 0
            fmapnii = fmapnii.__class__(fmapdata, fmapnii.affine, fmapnii.header)

        fmap_overlay = [
            {
                'overlay': fmapnii,
                'overlay_params': {
                    'cmap': coolwarm_transparent(max_alpha=self.inputs.max_alpha),
                    'vmax': vmax,
                    'vmin': -vmax,
                },
            }
        ] * 2

        if self.inputs.show != 'both':
            fmap_overlay[not self.inputs.show] = {}

        # Call composer
        compose_view(
            plot_registration(
                movnii,
                'moving-image',
                estimate_brightness=True,
                cuts=cuts,
                label=self.inputs.moving_label,
                contour=contour_nii,
                compress=False,
                **fmap_overlay[1],
            ),
            plot_registration(
                refnii,
                'fixed-image',
                estimate_brightness=True,
                cuts=cuts,
                label=self.inputs.reference_label,
                contour=contour_nii,
                compress=False,
                **fmap_overlay[0],
            ),
            out_file=self._out_report,
        )


def _format_axcodes(affine):
    """Return a human-readable orientation code string for ``affine``."""
    if not np.all(np.isfinite(affine)):
        return 'invalid'
    try:
        return ''.join(ax or '?' for ax in nb.aff2axcodes(affine))
    except (np.linalg.LinAlgError, ValueError):
        return 'invalid'


def _validate_geometry(img, ref, name, *, atol=1e-4):
    """Verify that ``img`` matches ``ref`` in spatial shape and affine."""
    if img.ndim not in (3, 4):
        raise ValueError(
            f"Input '{name}' must be 3D or 4D, got {img.ndim}D image with shape {img.shape}."
        )
    if img.shape[:3] != ref.shape[:3]:
        raise ValueError(
            f"Input '{name}' spatial shape {img.shape[:3]} does not match "
            f'reference shape {ref.shape[:3]}.'
        )
    if not np.allclose(img.affine, ref.affine, atol=atol):
        img_ornt = _format_axcodes(img.affine)
        ref_ornt = _format_axcodes(ref.affine)
        raise ValueError(
            f"Input '{name}' affine ({img_ornt}) does not match "
            f'reference affine ({ref_ornt}):\n{img.affine}\nvs.\n{ref.affine}'
        )


def _pick_frame(img, frame):
    """Return ``frame`` of a 4D image (clamped to its length), or ``img`` if 3D."""
    img = nb.squeeze_image(img)
    if img.ndim < 4:
        return img
    return img.slicer[..., min(frame, img.shape[3] - 1)]
