.. _cwl-tools:

************************************
CWL Workflows (`~ctlearn.workflows`)
************************************

.. currentmodule:: ctlearn.workflows


Training Workflow
=================

These CWL definitions wrap the CTLearn command-line tools. Their interfaces
can be used as steps in higher-level CWL workflows. See :ref:`workflows` for
workflow pipelines.

.. cwl_workflow:: workflows/train_ctlearn_models.cwl
   :package: ctlearn

Prediction Workflow
===================

.. cwl_workflow:: workflows/predict_ctlearn_models.cwl
   :package: ctlearn
