# ML-08 · Visual inspection: finding the defective plate on the line, and where its defect is

The project starts in the plant (OEE, Cp and Cpk, the defect rate on a control chart, the customer's samples against
the 1% limit), fixes a baseline (classical image processing) and a benchmark (the human inspector), opens a neural
network to show a neuron, backpropagation, optimisers, initialisation, vanishing gradients, batch normalisation,
dropout and learning-rate schedules at work, and then trains what the line needs: a convolutional classifier, its
transfer to two new finishes, a grid detector and a U-Net to locate and measure the defect, four detectors of
'not sound' for defects nobody has seen, three generative models for rare cracks, and a reader for the lot label.
An exam opened once, the money with its sensitivity, a model card and a monitoring table close it.

## What is simulated, and what is not

- **Simulated:** the plant and every picture. `data_gen/simulate.py` plays a year of three lines; `data_gen/render.py`
  draws each plate, its defects (with their exact pixels and boxes) and the printed lot labels. Planted on purpose: a
  worn roller on line B from 17 August, a new alloy that pits from 12 October, a lamp that dims over line C, a press
  that aims off-centre, bad coils, an inspector who misses faint defects, and two new finishes with few examples.
- **Real:** everything that learns. Every network is trained here, from zero, in seconds, on two processor cores and no graphics card.
- **Not used:** any downloaded model or weight. Where the industry starts from a network pre-trained on photographs
  (transfer learning, object detection, image generation), the same idea is built in miniature and reported as such.
- **Shown, not run:** the Keras version of the classifier (chapter 7). TensorFlow is not installed in the environment
  that builds the page; the PyTorch version is the one that runs.

## Layout

```
p08_inspection/
  data_gen/simulate.py   the plant: shifts, plates, lots, examined pictures, the customer's samples, and the truth
  data_gen/render.py     procedural pictures: surface, defects, masks, boxes, lot labels and their check symbol
  src/nets.py            the networks: classifier, residual variant, U-Net, grid detector, autoencoder, VAE, GAN,
                         diffusion denoiser, character reader
  src/train.py           training loop, augmentation, learning-rate calendars, prediction in evaluation mode
  src/features.py        classical image processing: twelve measurements per picture, a threshold mask
  src/locate.py          detector targets, loss, decoding; U-Net training; boxes from masks
  src/imagine.py         autoencoder, VAE, GAN and diffusion: training and sampling
  src/ocr.py             cutting a label into characters, template matching, the check symbol
  topics.py              the 57 topics and what each means here
```

Shared helpers added with this project: `mlkit/deep.py` (a neuron, backpropagation and three optimisers written in
NumPy; deep stacks in PyTorch), `mlkit/vision.py` (precision and recall, IoU, Dice, average precision, mAP,
non-maximum suppression) and `mlkit/shopfloor.py` (OEE, Cp and Cpk, exact binomial test, Cochran's Q, p-chart).

## Run it

```
pip install -r requirements.txt
jupytext --to ipynb ../../notebooks/ml08_visual_inspection.py
jupyter nbconvert --to notebook --execute ../../notebooks/ml08_visual_inspection.ipynb
```

About seven minutes on two processor cores. The last cells run 15 tests; if one fails, the run stops there.
