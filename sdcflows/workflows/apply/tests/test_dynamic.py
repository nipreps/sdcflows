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
"""Tests for the per-volume dynamic apply workflow."""

from json import loads
from pathlib import Path

import pytest

from sdcflows.tests import requires_tools

from ..dynamic import init_dynamic_unwarp_wf


def test_dynamic_unwarp_construct():
    """Build the workflow and verify Jacobian flag is set."""
    wf = init_dynamic_unwarp_wf(jacobian=False)
    unwarp = wf.get_node('unwarp')
    assert unwarp.inputs.jacobian is False

    wf = init_dynamic_unwarp_wf(jacobian=True)
    unwarp = wf.get_node('unwarp')
    assert unwarp.inputs.jacobian is True


@pytest.mark.veryslow
@requires_tools('N4BiasFieldCorrection')
def test_dynamic_unwarp_run(
    tmpdir, datadir, workdir, medic_fixture, medic_test_volumes, truncate_to_volumes
):
    """End-to-end run: estimate via MEDIC then apply via this workflow.

    Skipped without ``warpkit`` or without the multi-echo fixture under
    ``$TEST_DATA_HOME``. See ``test_medic_run`` for fetch instructions.
    """
    pytest.importorskip('warpkit')

    from sdcflows.workflows.fit.medic import init_medic_wf

    dataset, pattern = medic_fixture
    full_pattern = f'{dataset}/{pattern}'
    magnitude_files = sorted(Path(datadir).glob(full_pattern))
    if not magnitude_files:
        pytest.skip(f'no MEDIC fixtures found under {datadir}/{dataset}')

    phase_files = [f.with_name(f.name.replace('part-mag', 'part-phase')) for f in magnitude_files]
    metadata = [
        loads(f.with_name(f.name.replace('.nii.gz', '.json')).read_text()) for f in phase_files
    ]

    tmpdir.chdir()
    trunc_dir = Path(str(tmpdir)) / 'trunc'
    trunc_dir.mkdir(exist_ok=True)
    magnitude_files = truncate_to_volumes(magnitude_files, medic_test_volumes, trunc_dir)
    phase_files = truncate_to_volumes(phase_files, medic_test_volumes, trunc_dir)

    fit_wf = init_medic_wf(omp_nthreads=2)
    fit_wf.inputs.inputnode.magnitude = [str(f) for f in magnitude_files]
    fit_wf.inputs.inputnode.phase = [str(f) for f in phase_files]
    fit_wf.inputs.inputnode.metadata = metadata

    apply_wf = init_dynamic_unwarp_wf(omp_nthreads=2)
    # Use the first-echo magnitude as the distorted target.
    apply_wf.inputs.inputnode.distorted = str(magnitude_files[0])
    apply_wf.inputs.inputnode.metadata = metadata[0]

    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    wf = Workflow(name=f'medic_apply_{magnitude_files[0].stem.replace(".nii", "")}')
    wf.connect([(fit_wf, apply_wf, [('outputnode.fmap', 'inputnode.fmap')])])

    if workdir:
        wf.base_dir = str(workdir)
    wf.run(plugin='Linear')
