"""Compatibility imports for studies written before the chromatic optics rename."""
from corr_chromatic_optics import (
    ChromaticOpticsEvaluation as JointNormalEvaluation,
    ChromaticOpticsMeasurement as NormalMeasurement,
    ChromaticOpticsSettings as NormalOpticsSettings,
    NormalEvaluation, event, joint_failures, objective, phase, report_json, validation,
    build_chromatic_optics_optimizer as build_normal_corr_optimizer,
    fit_chromatic_optics as fit_normal_optics,
    plan_chromatic_optics as plan_normal_optics,
    prepare_chromatic_optics_responses as prepare_normal_responses,
    run_chromatic_optics as run_normal_optics,
)
