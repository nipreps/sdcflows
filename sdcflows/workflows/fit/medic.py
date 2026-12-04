# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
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
"""MEDIC dynamic distortion correction (multi-echo phase + magnitude).

Backed by `warpkit <https://github.com/vanandrew/warpkit>`__, which carries a
Washington University **non-commercial** license. Commercial use requires a
separate WUSTL OTM agreement.
"""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

INPUT_FIELDS = ('phase', 'magnitude', 'metadata')


def init_medic_wf(
    omp_nthreads=1,
    sloppy=False,
    debug=False,
    name='medic_wf',
    use_metadata_estimates=False,
    fallback_total_readout_time=None,
    **kwargs,
):
    """
    Estimate a fieldmap via MEDIC from multi-echo magnitude + phase EPI.

    Workflow Graph
        .. workflow ::
            :graph2use: orig
            :simple_form: yes

            from sdcflows.workflows.fit.medic import init_medic_wf
            wf = init_medic_wf()

    Parameters
    ----------
    omp_nthreads : :obj:`int`
        Maximum number of threads warpkit may use.
    sloppy : :obj:`bool`
        Unused.
    debug : :obj:`bool`
        Pass through to :class:`~sdcflows.interfaces.warpkit.UnwrapPhase`.
    name : :obj:`str`
        Workflow name.
    use_metadata_estimates : :obj:`bool`
        Allow estimation of the total readout time from metadata when
        ``TotalReadoutTime`` and ``EffectiveEchoSpacing`` are unavailable
        (see :func:`~sdcflows.utils.epimanip.get_trt`).
    fallback_total_readout_time : :obj:`float`
        A fallback value for the total readout time, used when it cannot
        be determined from metadata.

    Inputs
    ------
    phase : :obj:`list` of :obj:`str`
        Phase NIfTI per echo.
    magnitude : :obj:`list` of :obj:`str`
        Magnitude NIfTI per echo.
    metadata : :obj:`list` of :obj:`dict`
        BIDS sidecar dicts, one per echo. Must contain ``EchoTime`` and
        ``PhaseEncodingDirection``, plus enough timing information for
        :func:`~sdcflows.utils.epimanip.get_trt` to resolve the total
        readout time.

    Outputs
    -------
    fmap : :obj:`str`
        4D :math:`B_0` map in Hz, one volume per timepoint, on the EPI grid.
    fmap_ref : :obj:`str`
        First-echo magnitude series.
    fmap_mask : :obj:`str`
        4D brain mask, one volume per timepoint.
    method : :obj:`str`
        Short description string.

    """
    # warpkit is imported lazily by the interfaces at run time.
    from ...interfaces.warpkit import ComputeFieldmap, UnwrapPhase

    workflow = Workflow(name=name)
    workflow.__desc__ = """\
A dynamic *B<sub>0</sub>* nonuniformity map was estimated from multi-echo
magnitude and phase EPI series using MEDIC [@van2026medic], as implemented in
``warpkit``.
"""

    inputnode = pe.Node(niu.IdentityInterface(fields=INPUT_FIELDS), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'fmap',
                'fmap_ref',
                'fmap_mask',
                'method',
            ],
        ),
        name='outputnode',
    )
    outputnode.inputs.method = 'MEDIC (multi-echo dynamic distortion correction)'

    extract_meta = pe.Node(
        niu.Function(
            input_names=['metadata', 'in_files', 'use_estimate', 'fallback'],
            output_names=['echo_times', 'total_readout_time', 'phase_encoding_direction'],
            function=_unpack_metadata,
        ),
        name='extract_meta',
        run_without_submitting=True,
    )
    extract_meta.inputs.use_estimate = use_metadata_estimates
    extract_meta.inputs.fallback = fallback_total_readout_time

    unwrap = pe.Node(
        UnwrapPhase(debug=debug),
        name='unwrap',
        n_procs=omp_nthreads,
    )

    compute_fmap = pe.Node(
        ComputeFieldmap(),
        name='compute_fmap',
        n_procs=omp_nthreads,
    )

    # ``fmap_ref`` is the first-echo magnitude series; ``fmap_mask`` is the
    # per-frame mask from phase unwrapping.
    pick_mag1 = pe.Node(
        niu.Function(
            input_names=['in_list'],
            output_names=['out_file'],
            function=_first,
        ),
        name='pick_mag1',
        run_without_submitting=True,
    )

    # fmt: off
    workflow.connect([
        (inputnode, extract_meta, [('metadata', 'metadata'),
                                   ('phase', 'in_files')]),
        (inputnode, unwrap, [('phase', 'phase'),
                             ('magnitude', 'magnitude')]),
        (extract_meta, unwrap, [('echo_times', 'echo_times')]),
        (inputnode, compute_fmap, [('magnitude', 'magnitude')]),
        (unwrap, compute_fmap, [('unwrapped', 'unwrapped'),
                                ('masks', 'masks')]),
        (extract_meta, compute_fmap, [
            ('echo_times', 'echo_times'),
            ('total_readout_time', 'total_readout_time'),
            ('phase_encoding_direction', 'phase_encoding_direction'),
        ]),
        (compute_fmap, outputnode, [('fieldmap', 'fmap')]),
        (inputnode, pick_mag1, [('magnitude', 'in_list')]),
        (pick_mag1, outputnode, [('out_file', 'fmap_ref')]),
        (unwrap, outputnode, [('masks', 'fmap_mask')]),
    ])
    # fmt: on

    return workflow


def _unpack_metadata(metadata, in_files=None, use_estimate=False, fallback=None):
    """Pull echo times (s→ms), TRT, and PE direction from BIDS sidecars."""
    from sdcflows.utils.epimanip import get_trt

    if not metadata:
        raise ValueError('MEDIC requires per-echo metadata.')
    if len(metadata) < 2:
        raise ValueError(f'MEDIC requires at least two echoes; got {len(metadata)}.')
    echo_times = [float(m['EchoTime']) * 1000.0 for m in metadata]
    phase_encoding_direction = metadata[0]['PhaseEncodingDirection']
    peds = {m['PhaseEncodingDirection'] for m in metadata}
    if len(peds) > 1:
        raise ValueError(f'MEDIC echoes must share PhaseEncodingDirection; got {sorted(peds)}.')

    in_files = in_files or [None] * len(metadata)
    trts = [
        get_trt(m, in_file=f, use_estimate=use_estimate, fallback=fallback)
        for m, f in zip(metadata, in_files, strict=True)
    ]
    if any(abs(trt - trts[0]) > 1e-6 for trt in trts):
        raise ValueError(f'MEDIC echoes must share the total readout time; got {trts}.')
    return echo_times, trts[0], phase_encoding_direction


def _first(in_list):
    return in_list[0] if in_list else None
