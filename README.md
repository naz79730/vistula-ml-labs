# Machine Learning labs - Sudenaz Cetinkaya (79730)

Python 3.11.8

    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Run scripts from the repo root, for example:

    python lab01/src/baselines.py
    python lab02/src/network.py
    python lab04/src/pipeline.py
    python lab05/src/run.py
    PYTHONPATH=lab03/src python lab03/src/compare.py
    PYTHONPATH=lab03/src:lab06/src python lab06/src/studies.py
    PYTHONPATH=lab03/src:lab07/src python lab07/src/compress.py
    PYTHONPATH=lab03/src:lab07/src python lab08/src/quantize.py
    PYTHONPATH=lab03/src:lab06/src:lab07/src python lab09/src/benchmark.py
    python project/src/prepare.py   # needs the Roboflow COCO export in data/carescan
    python project/src/prepare_extra.py   # needs the five extra exports in data/extra, see the data card
    python project/src/train.py
    python project/src/train_pretrained.py   # downloads ImageNet weights the first time

Note: pyarrow is pinned to 15.0.2 because mlflow 2.14.1 does not accept 16.x.
On macOS, if a download gives a certificate error:
export SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())")
