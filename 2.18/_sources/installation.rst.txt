
.. include:: links.rst

Installation
============

Make sure all of *SDCflows*' `External Dependencies`_ are installed.
These tools must be installed and their binaries available in the
system's ``$PATH``.
A relatively interpretable description of how your environment can be set-up
is found in the `Dockerfile <https://github.com/nipreps/sdcflows/blob/main/Dockerfile>`_.
As an additional installation setting, FreeSurfer_ requires a license file.

On a functional Python 3.13 (or above) environment with ``pip`` installed,
*SDCflows* can be installed using the habitual command ::

    $ python -m pip install sdcflows

Check your installation with the following command line ::

    $ python -c "from sdcflows import __version__; print(__version__)"


External Dependencies
---------------------

The *SDCflows* are written using Python 3.13 (or above), and are based on
nipype_.

*SDCflows* require some other neuroimaging software tools that are
not handled by the Python's packaging system (Pypi) used to deploy
the ``sdcflows`` package:

- FSL_ (topup, fugue)
- ANTs_ (2.6 or above)
- AFNI_ (version Debian-16.2.07)
- FreeSurfer_ (version 6.0.1)
