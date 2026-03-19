.. BayBrainGrads documentation master file

BayBrainGrads
=============

.. image:: https://img.shields.io/pypi/v/baybraingrads?color=blue&logo=pypi
   :target: https://pypi.org/project/baybraingrads/
.. image:: https://github.com/your-lab/baybraingrads/actions/workflows/ci.yml/badge.svg
   :target: https://github.com/your-lab/baybraingrads/actions/workflows/ci.yml
.. image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://github.com/your-lab/baybraingrads/blob/main/LICENSE

**Bayesian multimodal brain-gradient analysis for clinical neuroimaging.**

BayBrainGrads is a Python library for computing, aligning, and statistically
analysing brain gradients — the low-dimensional axes of macroscale cortical and
hippocampal organisation emerging from resting-state fMRI and diffusion MRI data.
It is designed from the ground up for small-sample clinical cohort studies
(n ≈ 10–30) where frequentist group comparisons are underpowered and principled
uncertainty quantification is essential.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   design_principles

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/01_gradient_pipeline
   tutorials/02_scfc_coupling
   tutorials/03_bayesian_inference
   tutorials/04_normative_modelling
   tutorials/05_hippocampal_gradients
   tutorials/06_publication_figures

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/io
   api/parcellation
   api/gradients
   api/metrics
   api/null_models
   api/scfc
   api/bayesian
   api/normative
   api/hippocampal
   api/graph
   api/ml
   api/viz
   api/utils

.. toctree::
   :maxdepth: 1
   :caption: Development

   contributing
   changelog
   citation

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
