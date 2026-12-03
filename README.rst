
CTLearn: Deep Learning for IACT Event Reconstruction
====================================================

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.3342952.svg
   :target: https://doi.org/10.5281/zenodo.3342952
   :alt: DOI

.. image:: https://img.shields.io/pypi/v/ctlearn
    :target: https://pypi.org/project/ctlearn/
    :alt: Latest Release

.. image:: https://github.com/ctlearn-project/ctlearn/actions/workflows/ci.yml/badge.svg
    :target: https://github.com/ctlearn-project/ctlearn/actions/workflows/ci.yml
    :alt: Continuous Integration

.. image:: https://sonarcloud.io/api/project_badges/measure?project=ctlearn-project_ctlearn&metric=alert_status
    :target: https://sonarcloud.io/summary/overall?id=ctlearn-project_ctlearn
    :alt: SonarCloud quality gate

.. image:: https://sonarcloud.io/api/project_badges/measure?project=ctlearn-project_ctlearn&metric=coverage
    :target: https://sonarcloud.io/component_measures?id=ctlearn-project_ctlearn&metric=coverage
    :alt: SonarCloud coverage

.. image:: https://img.shields.io/badge/Slack-request%20access-4A154B?logo=slack
    :target: mailto:tmiener@iaa.csic.es,d.nieto@ucm.es?subject=Request%20access%20to%20the%20CTLearn%20Slack%20workspace&body=Hello%20CTLearn%20maintainers%2C%0A%0AI%20would%20like%20to%20request%20access%20to%20the%20CTLearn%20Slack%20workspace.%0A
    :alt: Request Slack access

.. image:: images/CTLearnTextCTinBox_Transparent.svg
   :target: images/CTLearnTextCTinBox_Transparent.svg
   :alt: CTLearn Logo


CTLearn is a package under active development to run deep learning models to analyze data from all major current and future arrays of imaging atmospheric Cherenkov telescopes (IACTs). CTLearn can load R1/DL0/DL1 data from `CTAO <https://www.cta-observatory.org/>`_ (Cherenkov Telescope Array Observatory), `FACT <https://www.isdc.unige.ch/fact/>`_\ , `H.E.S.S. <https://www.mpi-hd.mpg.de/hfm/HESS/>`_\ , `LST-1 <https://www.lst1.iac.es/>`_\ , `MAGIC <https://magic.mpp.mpg.de/>`_\ , and `VERITAS <https://veritas.sao.arizona.edu/>`_ telescopes reduced by `ctapipe <https://github.com/cta-observatory/ctapipe>`_ and processed by `DL1DataHandler <https://github.com/cta-observatory/dl1-data-handler>`_.

* Code, feature requests, bug reports, pull requests: https://github.com/ctlearn-project/ctlearn
* Documentation: https://ctlearn-project.github.io/ctlearn/
* License: BSD-3

Installation
------------

First, create and activate a fresh conda environment:

.. code-block:: bash

   # Linux:
   mamba create -n ctlearn -c conda-forge python==3.12 llvmlite triton graphviz nodejs
   # macOS/Windows:
   mamba create -n ctlearn -c conda-forge python==3.12 llvmlite graphviz nodejs
   conda activate ctlearn

Note: For macOS and Windows, the `triton` package is not available and should be omitted from the installation.
The ``graphviz`` (rendering CWL workflow graphs) and ``nodejs`` (running CWL workflows with JavaScript expressions) packages are installed from conda-forge because they are not available from PyPI.

The latest version of this package can be installed via pip:

.. code-block:: bash

   pip install ctlearn

See the documentation for further information like `installation instructions for the IT-cluster <https://ctlearn-project.github.io/ctlearn/installation.html#install-a-released-version>`_, `installation instructions for developers <https://ctlearn-project.github.io/ctlearn/installation.html#installing-with-pip-setuptools-from-source-for-development>`_, `package usage <https://ctlearn-project.github.io/ctlearn/usage.html>`_, and `dependencies <https://ctlearn-project.github.io/ctlearn/installation.html#dependencies>`_ among other topics.


Citing this software
--------------------

Please cite the corresponding version using the `DOIs from Zenodo <https://zenodo.org/search?q=parent.id:3342952&sort=version&f=allversions:true>`_ if this software package is used to produce results for any publication.

Team
----

.. list-table::
   :header-rows: 1

   * - .. image:: https://github.com/aribrill.png?size=100
        :target: https://github.com/aribrill
        :alt: Ari Brill

     - .. image:: https://github.com/bryankim96.png?size=100
        :target: https://github.com/bryankim96
        :alt: Bryan Kim

     - .. image:: https://github.com/TjarkMiener.png?size=100
        :target: https://github.com/TjarkMiener
        :alt: Tjark Miener

     - .. image:: https://github.com/nietootein.png?size=100
        :target: https://github.com/nietootein
        :alt: Daniel Nieto

   * - `Ari Brill <https://github.com/aribrill>`_
     - `Bryan Kim <https://github.com/bryankim96>`_
     - `Tjark Miener <https://github.com/TjarkMiener>`_
     - `Daniel Nieto <https://github.com/nietootein>`_


Collaborators
-------------

.. list-table::
   :header-rows: 1

   * - .. image:: https://github.com/qi-feng.png?size=100
        :target: https://github.com/qi-feng
        :alt: Qi Feng

     - .. image:: https://github.com/rlopezcoto.png?size=100
        :target: https://github.com/rlopezcoto
        :alt: Ruben Lopez-Coto

   * - `Qi Feng <https://github.com/qi-feng>`_
     - `Ruben Lopez-Coto <https://github.com/rlopezcoto>`_


Active Students
---------------

.. list-table::
   :header-rows: 1

   * - .. image:: https://github.com/alexcervino.png?size=100
        :target: https://github.com/alexcervino
        :alt: Alexander Cerviño Cortínez

     - .. image:: https://github.com/BastienLacave.png?size=100
        :target: https://github.com/BastienLacave
        :alt: Bastien Lacave

     - .. image:: https://github.com/cpozogonzalez.png?size=100
        :target: https://github.com/cpozogonzalez
        :alt: Cristian Pozo González

     - .. image:: https://github.com/YugnatD.png?size=100
        :target: https://github.com/YugnatD
        :alt: Tanguy Dietrich

   * - `Alexander Cerviño Cortínez <https://github.com/alexcervino>`_
     - `Bastien Lacave <https://github.com/BastienLacave>`_
     - `Cristian Pozo González <https://github.com/cpozogonzalez>`_
     - `Tanguy Dietrich <https://github.com/YugnatD>`_
