.. _dev-guide:

***************
Developer Guide
***************

.. currentmodule:: ctlearn

Getting Started for Developers
------------------------------

.. warning::

   The following guide is used only if you want to *develop* the
   CTLearn package, if you just want to write code that uses it
   as a dependency, you can install CTLearn from PyPI.
   See :ref:`user-guide`.


Installation for Developers
===========================

As a developer, clone the repository and install CTLearn in development mode.
We support two methods: *pip/venv* and `Pixi <https://pixi.sh/>`__.

.. tab-set::

    .. tab-item:: With Pixi

        Install Pixi if needed, then clone the repository and install the
        development environment:

        .. code-block:: shell

            $ git clone https://github.com/ctlearn-project/ctlearn.git
            $ cd ctlearn
            $ pixi install -e dev

        Useful commands from the repository directory:

        .. code-block:: shell

            $ pixi run -e dev test            # run the test suite
            $ pixi run -e test-py313 test     # run tests with Python 3.13
            $ pixi run -e test-py314 test     # run tests with Python 3.14
            $ pixi run -e dev make -C docs html
            $ pixi shell -e dev               # open a shell in the dev environment
            $ pixi clean                      # remove Pixi environments

        Pixi targets Linux x86_64 and Apple Silicon macOS.

    .. tab-item:: With Pip

        .. code-block:: shell

            $ git clone https://github.com/ctlearn-project/ctlearn.git
            $ cd ctlearn
            $ # Linux:
            $ mamba create -n ctlearn-dev -c conda-forge python==3.12 llvmlite triton graphviz nodejs
            $ # macOS:
            $ mamba create -n ctlearn-dev -c conda-forge python==3.12 llvmlite graphviz nodejs
            $ conda activate ctlearn-dev
            $ python -m pip install --upgrade pip
            $ python -m pip install -e ".[dev]"

        Graphviz (rendering CWL workflow graphs) and Node.js (running CWL
        workflows with JavaScript expressions) are not available from PyPI, so
        they are installed from conda-forge. Alternatively, install them with
        your system package manager and use ``python -m venv`` instead.

.. include:: ../../../CONTRIBUTING.rst

Core Dependencies
=================

The following list shows CTLearn's most important dependencies and their minimum
versions where specified. We recommend installing the latest releases.

* ``python``>=3.12
* ``torch``>=2.4.0
* ``tensorflow``>=2.18
* ``keras``>=3.0
* ``astropy``
* ``ctapipe``>=0.29.0
* ``dl1_data_handler``>=0.14.13,<0.15.0
* ``numba``
* ``numpy``
* ``pandas``
* ``pyyaml``
