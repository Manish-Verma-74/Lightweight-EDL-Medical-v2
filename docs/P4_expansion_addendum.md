
# P4 Expansion Addendum

## Purpose

This addendum documents an expansion of the progressive image-degradation evaluation after completion and inspection of the 144 primary experimental runs.

## Original Protocol v1 design

The original P4 design selected 24 existing run bundles:

- Backbones: EfficientNet-B0 and MobileNetV3-Small
- Frameworks: Softmax and F-EDL
- Augmentations: Base Flips and CutMix
- Seeds: 42, 123 and 2024

This original design remains documented and unchanged.

## Reason for expansion

After completing the full 144-run primary experiment, we decided to investigate degradation robustness across the complete experimental matrix rather than restrict the analysis to the original subset.

The original protocol does not establish that the excluded configurations performed poorly. The expanded analysis allows their degradation behaviour to be examined as well.

## Expanded evaluation

The expanded evaluation includes:

- 3 backbones
- 4 frameworks
- 4 augmentations
- 3 seeds

Total: 144 existing trained-run bundles.

Each bundle will be evaluated on 21 conditions:
- 1 clean reference
- 20 corrupted conditions across four corruption families and five severities.

Total: 3,024 model-condition-seed evaluations.

No additional model training is planned.

## Status and interpretation

This is a post-primary, outcome-informed expansion. Results from the expanded matrix will be reported separately from the originally specified P4 analysis and identified as exploratory/secondary.

The frozen Protocol v1 corruption definitions, preprocessing, checkpoints, and evaluation rules will remain unchanged.
