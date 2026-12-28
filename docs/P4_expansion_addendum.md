# P4 Expansion Addendum

## Purpose

This document records an expansion of the progressive image-degradation
evaluation following completion and inspection of the 144 primary runs.

## Original Protocol v1 design

The original P4 design selected 24 existing run bundles:

- Backbones: EfficientNet-B0 and MobileNetV3-Small
- Frameworks: Softmax and F-EDL
- Augmentations: Base Flips and CutMix
- Seeds: 42, 123 and 2024

The original Protocol v1 remains unchanged.

## Reason for expansion

After completing the 144 primary experiments, we decided to investigate
degradation robustness across the complete primary experimental matrix.

The excluded configurations were not excluded because they were known
to perform poorly. Their degradation behaviour had not yet been evaluated.

## Expanded evaluation

The expanded evaluation covers:

- 3 backbones
- 4 frameworks
- 4 augmentations
- 3 seeds

Total: 144 existing trained-run bundles.

Each bundle will be evaluated under 21 conditions:

- 1 clean reference
- 20 corrupted conditions across four corruption families
  and five severity levels.

Total: 3,024 model-condition-seed evaluations.

No additional model training is planned.

## Status

This is a post-primary, outcome-informed expansion.
Its results will be distinguished from the originally specified P4 analysis.

The frozen Protocol v1 corruption definitions, preprocessing,
checkpoints and evaluation rules will not be silently changed.