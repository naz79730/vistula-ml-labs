# CareScan: baseline model

## Goal
Read a care symbol crop and say which of 15 groups it is. Targets from my proposal: macro-F1 at least 0.85, model at most 5 MB, one image in at most 50 ms.

I did not reach the macro-F1 target. This report shows the steps I took, in order.

| stage | what changed | test macro-F1 | test accuracy | "do not" read as allowed |
|---|---|---|---|---|
| 1 | CareScan data, own CNN, first try | 0.318 | 0.471 | 116 of 1489 |
| 2 | broken boxes removed, weaker augmentation | 0.654 | 0.690 | 144 of 1465 |
| 3 | five extra data sets for training | 0.724 | 0.748 | 86 of 1465 |
| 4 | pretrained MobileNetV3 small | **0.813** | 0.829 | 46 of 1465 |

Stage 1 had a slightly different test set because the broken boxes were still in it, so it cannot be compared exactly with the others. Stages 2 to 4 use the same validation and test data.

## Data
See data_card.md. 64x64 grayscale crops, split by original image. The CareScan export has 3251 images but only 145 different originals. Extra data is used only for training.

## Stage 1: first try
CNN with 3 conv blocks (32, 64, 128 channels) and one hidden linear layer, 1.14M parameters. Rotation, zoom, shift and brightness augmentation. Test macro-F1 was 0.318 and even the training loss stayed high (log: results/first_run/log.txt).

## Stage 2: fixing the problems
Two reasons were found:
1. 654 annotations had a box over the whole image, so many crops had a wrong label.
2. The export already contains rotated copies, and my extra rotation and shift made the validation score much worse. I kept only brightness augmentation and changed dropout from 0.4 to 0.2.

Test macro-F1 0.654 (results/carescan_only/).

## Stage 3: more data
I added five Roboflow data sets to the training set, about 220 new originals. I compared the options on validation with two seeds (results/val_comparison.csv):

| training data | seed 42 | seed 1 |
|---|---|---|
| CareScan only | 0.760 | 0.766 |
| extra without WashingLables2 | 0.803 | 0.705 |
| all extra | 0.789 | 0.821 |
| extra without WashingLables2, class weights | 0.796 | 0.755 |

All extra data had the best average, but the difference between seeds is large. Test macro-F1 0.724 (results/classification_report.txt, confusion.png).

## Stage 4: pretrained model
MobileNetV3 small with ImageNet weights, fine tuned on all layers, with a small output head so it stays under 5 MB. Adam, lr 0.0003, 15 epochs. The grayscale crop is upscaled and copied to 3 channels. I chose the input size on validation (results/pretrained/val_comparison.csv):

| input size | seed 42 | seed 1 |
|---|---|---|
| 96 | 0.887 | 0.886 |
| 160 | 0.878 | 0.880 |

Final model: size 96, seed 42. Validation macro-F1 0.892, test macro-F1 0.813.

This is a change from my proposal, where I planned to train my own CNN.

![confusion](results/pretrained/confusion.png)

## Final model against the targets
| metric | value | target |
|---|---|---|
| test macro-F1 | 0.813 | at least 0.85, **not reached** |
| size | 3.79 MB | at most 5 MB |
| latency, one image, CPU | about 25 to 33 ms (two measurements) | at most 50 ms |
| latency, 5 symbols at once | about 52 ms | my own goal was under 50 ms for a whole label |

The pretrained model is better but much slower than my CNN (1.8 ms for one image). The latency was measured while other programs were running.

## Error analysis
- Weakest groups are bleach_ok (F1 0.58), wash_30 (0.62), do_not_wash (0.62) and wash_50_plus (0.70).
- do_not_wash recall is 0.49. Half of these symbols are still missed, which is the most dangerous error for the user.
- The validation score (0.89) is higher than the test score (0.81). I chose settings on validation and both sets have only 22 originals.

## Limitations
- The test set was used four times, once for every stage. Settings were compared on validation, but I decided on the next step after seeing the test result, so 0.813 is probably a bit optimistic.
- Only 22 original images in the test set, another split can give a different number.
- Some extra data is noisy, and some rotated copies of test pictures may be in the extra training data under another name.

## Next steps
Own photos of real labels, more examples of do_not_wash and bleach symbols, then distillation and quantization.

## How to run
    python project/src/prepare.py
    python project/src/prepare_extra.py
    python project/src/train.py              # own CNN
    python project/src/train_pretrained.py   # final model

The stage 1 and 2 results were produced with earlier versions of prepare.py and train.py.
