# Pilgrim ID and Luggage-Tag Rectifier

Makes ID cards and luggage tags readable when they are photographed half in harsh sun and half in shade. It flattens the card, then divides out the local paper colour, which is white balance done region by region, so the shadow disappears before OCR.

![demo](demo.gif)

## Result

OCR character accuracy: 31.1% on the raw photo, 45.6% after rectification, 45.7% with CLAHE, 96.9% with relighting

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/tag-rectifier
cd tag-rectifier
pip install -r requirements.txt
python main.py eval
python main.py fix my_photo.jpg
```

## Files

| File | Purpose |
|---|---|
| `rectifier.py` | card outline, homography, relighting, CLAHE |
| `tags.py` | invents and photographs test cards |
| `main.py` | OCR, scoring, demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

40 generated cards with invented names and numbers. No real person's data. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Not yet tested on real tags; plastic glare will be harder.
- OCR needs [Tesseract](https://github.com/tesseract-ocr/tesseract).
- CLAHE alone barely helped. The gain came from relighting.

<!-- reflection -->

## What I learned

CLAHE barely helped with a hard shadow, because it boosts contrast without knowing what the paper should look like. Dividing by the local paper colour removed the shadow and the OCR improved straight away.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy · Tesseract. CSE381 Computer Vision, MSA University.
