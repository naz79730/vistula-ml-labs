# CareScan: baseline model

## Data
See data_card.md. 15 classes, 64x64 grayscale crops. The CareScan export is split by original image into train, validation and test. Five extra Roboflow data sets are added to the training set only, so validation and test are the same in both experiments.

    python project/src/prepare.py
    python project/src/prepare_extra.py
    python project/src/train.py

## Model
CNN with 3 conv blocks (32, 64, 128 channels) and one hidden linear layer, 1.14M parameters. Adam, lr 0.001 with cosine schedule, batch 128, 20 epochs, dropout 0.2, brightness augmentation, seed 42. The saved model is the epoch with the best validation macro-F1.

## Results
| metric | CareScan only | with extra data | target |
|---|---|---|---|
| test macro-F1 | 0.654 | 0.724 | at least 0.85 |
| test accuracy | 0.690 | 0.748 | |
| validation macro-F1 | 0.751 | 0.795 | |
| "do not" symbols read as allowed (of 1465) | 144 | 86 | as low as possible |
| size | 4.58 MB | 4.58 MB | at most 5 MB |
| latency, one image, CPU | 1.7 ms | 1.8 ms | at most 50 ms |

**The macro-F1 target is still not reached.** Size and latency are inside the limits.

![confusion](results/confusion.png)

The results of the first experiment are kept in results/carescan_only/. It was run with prepare.py and train.py before the extra data was added.

## Which extra data to use
I compared the options on validation only, with 12 epochs and two seeds (results/val_comparison.csv).

| training data | seed 42 | seed 1 |
|---|---|---|
| CareScan only | 0.760 | 0.766 |
| extra without WashingLables2 | 0.803 | 0.705 |
| all extra | 0.789 | 0.821 |
| extra without WashingLables2, class weights | 0.796 | 0.755 |

I used all extra data because it had the best average. The differences between seeds are large, so this choice is not very certain.

## What went wrong first
My very first run had test macro-F1 0.32. There were two reasons:
1. 654 annotations had a box over the whole image, so many training crops had a wrong label.
2. I added rotation, zoom and shift augmentation. The export already contains rotated copies, and on validation the extra augmentation made the score much worse.

The test set was used three times in total: the first run, the fixed CareScan only model and the model with extra data. Model settings were compared on validation only, but I decided to add more data after seeing the second test result.

## Error analysis
- Wash temperatures are still the weakest part. wash_50_plus has recall 0.36 and is read as a lower temperature. The numbers inside the tub are very small.
- do_not_wash has recall 0.26. This is better than before but it is still the most dangerous error for the user.
- Training loss goes down to 0.06 and validation stays around 0.79, so the model still does not generalize well to new originals.

## Limitations
The test set has only 22 original images, so the numbers can change a lot with another split. The extra sets come partly from the same web pictures, I removed copies by file name and by comparing small versions of the images, but some rotated copies may be left in training. Some labels in WashingLables2 looked wrong when I checked samples.

## Next steps
Try a pretrained backbone, give the digits more resolution, and add my own photos of real labels. Distillation and quantization come after that.
