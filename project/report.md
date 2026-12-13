# CareScan: baseline model

## Data
See data_card.md. 15 classes, 23047 crops of 64x64 grayscale pixels, split by original image into train, validation and test.

    python project/src/prepare.py
    python project/src/train.py

## Model
CNN with 3 conv blocks (32, 64, 128 channels) and one hidden linear layer, 1.14M parameters. Adam, lr 0.001 with cosine schedule, batch 128, 20 epochs, dropout 0.2, brightness augmentation, seed 42. The saved model is the epoch with the best validation macro-F1.

## Results
| metric | value | target from proposal |
|---|---|---|
| test macro-F1 | 0.654 | at least 0.85 |
| test accuracy | 0.690 | |
| validation macro-F1 | 0.751 | |
| size | 4.58 MB | at most 5 MB |
| latency, one image, CPU (median of 100) | 1.7 ms | at most 50 ms |
| "do not" symbols read as allowed | 144 of 1465 | as low as possible |

**The macro-F1 target is not reached.** Size and latency are inside the limits.

![confusion](results/confusion.png)

## Note on this result
This is the result with one data set, the CareScan export from my proposal: test macro-F1 0.654, below the target of 0.85. The export turned out to have only 145 original images, which I think is the main limit. My next step is to add more care symbol data sets to the training data and train again. The test set stays the same, so the two results can be compared. This result is kept here as the baseline.

## What went wrong first
My first run had test macro-F1 0.32. There were two reasons:
1. 654 annotations had a box over the whole image, so many training crops had a wrong label.
2. I added rotation, zoom and shift augmentation. The export already contains rotated copies, and on validation the extra augmentation made the score much worse.

I compared the settings on the validation set only. The test set was used two times in total: for the first run and for this final model.

## Error analysis
- Wash temperatures are confused with each other. wash_50_plus is often read as wash_30 or wash_40. The numbers inside the tub are very small.
- do_not_wash has recall 0.14. It is mostly read as do_not_bleach, do_not_iron or wash_30. This is the most dangerous error for the user.
- Training loss goes down to 0.06 but validation stays around 0.75. The model learns the training images well and does not generalize to new originals.

## Limitations
There are only 145 original images (22 in the test set), so the numbers can change a lot with another split. I ran one seed.

## Next steps
Collect more different labels, try a larger input size for the digits, and only after that do distillation and quantization.
