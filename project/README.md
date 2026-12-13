# CareScan

Reads a laundry care symbol crop and says which of 15 groups it belongs to.

    python project/src/prepare.py            # needs the CareScan COCO export in data/carescan
    python project/src/prepare_extra.py      # needs the extra exports in data/extra
    python project/src/train.py              # own CNN
    python project/src/train_pretrained.py   # MobileNetV3 small, final model

See report.md for the steps and results, data_card.md for the data and model_card.md for the model.
