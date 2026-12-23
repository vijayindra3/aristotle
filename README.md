# Aristotle

Give it a photo and it finds the objects in it, then describes the scene in plain English. It runs on your own computer as a small web app.

- **Detect:** draws boxes around objects and describes the scene
- **Find by text:** finds what you type, such as "red bicycle, coffee cup"
- **Generate:** makes a picture from a prompt, then runs the detector on it

## Results

Object detection on all 4,952 images of the Pascal VOC 2007 test set, measured on an Apple M5 MacBook:

| Model | mAP@0.5 |
|---|---|
| RT-DETR-R18, pretrained on COCO (the default) | 0.8375 |
| The same model, fine-tuned on VOC 2007 for 20 epochs | 0.8526 |

Fine-tuning helped most on the weakest classes: potted plant +11.0 points, dining table +8.3 and bottle +4.6. It made 10 of the 20 classes slightly worse, such as bus (-2.5) and cow (-2.1).

The best epoch was chosen using the first 500 test images, so the fine-tuned score is slightly optimistic. The fine-tuned model is not included here.

## Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For **Find by text** and **Generate**, also run `pip install -r requirements-gen.txt`.

## Run it

```bash
python -m aristotle.app        # then open http://127.0.0.1:7860
```

Or use the command line:

```bash
python -m aristotle.infer photo.jpg --save out.jpg
python -m aristotle.openvocab photo.jpg "red bicycle, coffee cup" --save found.jpg
python -m aristotle.generate "two dogs on a green sofa" --out dogs.png --detect PekingU/rtdetr_r18vd
```

Models download the first time you use them: about 80 MB for Detect, 600 MB for Find by text and 7 GB for Generate.

## Train and evaluate

Download the VOC 2007 and 2012 data from the [official site](http://host.robots.ox.ac.uk/pascal/VOC/) and extract it into one `VOCdevkit` folder.

```bash
python -m aristotle.train --voc-root VOCdevkit --out runs/voc --epochs 20 --batch-size 8 --no-voc12
python -m aristotle.evaluate --voc-root VOCdevkit --checkpoint runs/voc/best --out results/finetuned.json
python -m aristotle.evaluate --voc-root VOCdevkit --checkpoint PekingU/rtdetr_r18vd --zero-shot --out results/zero_shot.json
```

Remove `--no-voc12` to train on the 2012 images as well. Add `--resume` to continue a stopped run.

## Tests

```bash
pip install -r requirements-dev.txt -r requirements-gen.txt
python -m pytest
```

The 119 tests use a tiny model and made-up data, so they need no downloads or GPU.

## Project structure

```
aristotle/
  app.py                       Web app
  infer.py                     Detect objects from the command line
  openvocab.py, generate.py    Find by text, and picture generation
  model.py, pipeline.py        Load the detector and process its output
  explain.py, draw.py          Describe the scene and draw the boxes
  data.py, voc.py, train.py    Prepare the data and fine-tune
  evaluate.py, metrics.py      Measure accuracy
  boxes.py, nms.py, wbf.py     Box calculations
tests/                         Automatic tests
```

## Limitations

- Find by text and Generate have been tested with made-up outputs, not with the full models.
- Reading text in pictures (`requirements-ocr.txt`) and mirrored-image detection (`--tta`) have not been tested on real photos.
- There is no phone version.

## Credits and licences

- Detector: [RT-DETR](https://huggingface.co/PekingU/rtdetr_r18vd), Apache-2.0
- Find by text: [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), Apache-2.0
- Generate: [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo), which limits commercial use
- Box merging method: Weighted Boxes Fusion (Solovyev, Wang and Gabruseva, 2021)

This repository's own code is under the MIT licence. Pascal VOC images have their own terms and are not included.
