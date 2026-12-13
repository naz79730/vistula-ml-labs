# Data card: CareScan care symbol crops

## Source
Laundry labels, version 1 (generated 27 November 2024) by CareScan on Roboflow Universe, COCO export.
https://universe.roboflow.com/carescan/laundry-labels-obuwg
License: Public Domain.

## What is in it
3251 images (640x640) with bounding boxes for 46 symbol classes. I cut out every symbol, made it 64x64 grayscale and merged the classes into 15 groups. 23047 crops are used. 519 crops of DN_dry, DN_steam, DN_wring and wring are left out. 654 annotations are broken (the box covers the whole 640x640 image), so they are removed too.

## Important: the export contains many copies
In my proposal I wrote that these are 3251 real photos without augmentation. This is not correct. After downloading I saw that the file names come from only 145 original images, with about 25 copies each. The copies are rotated, made brighter or darker and have added noise. Some originals are also stock images or drawings, not photos of real labels.

So the real amount of different data is much smaller than 3251.

## Split
70 / 15 / 15 by original image name (101 / 22 / 22 originals), seed 42. All copies of one original are in the same split. Counts per class are in results/class_counts.csv.

## Label check
I looked at 50 random crops (results/label_check.png) and did not find wrong labels. The sheet was made before I removed the broken boxes. The check of 50 crops did not show this problem, I found it only after the first training run.

## Limitations
- Few original images, so test results have high uncertainty.
- Classes are imbalanced, some have very few test examples (for example hand_wash).
- Different originals could still show the same label (for example the same stock picture saved twice). The split cannot catch that.
- The model sees an already cut out symbol. Finding the symbols in a photo is not part of this baseline.
- DN_dry, DN_steam and DN_wring symbols are not covered, the model will give them a wrong class.
