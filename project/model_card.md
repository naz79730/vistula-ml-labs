# Model card: CareScan

## Model
MobileNetV3 small, ImageNet weights, fine tuned on care symbol crops. Input is a 64x64 grayscale crop, upscaled to 96x96 inside the model. Output is one of 15 groups. 0.94M parameters, 3.79 MB. File: results/pretrained/model.pt

## Intended use
A student project: a helper to read care symbols that are already cut out of a label photo. It is not safe enough to be the only source before washing clothes.

## Performance (test set, 3395 crops from 22 original images)
Macro-F1 0.813, accuracy 0.829. 46 of 1465 "do not" symbols were read as allowed.

## Weak points
- do_not_wash recall is 0.49.
- bleach_ok, wash_30, do_not_wash and wash_50_plus have the lowest F1.
- DN_dry, DN_steam and DN_wring symbols are not covered.
- It does not find symbols in a full photo.

## Training data and ethics
See data_card.md. Pictures come from public Roboflow data sets, mostly web images of labels. No personal data is used on purpose. A wrong answer can damage clothes.
