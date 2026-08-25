# Image Processing Studio

A Python/Tkinter GUI application that implements the full image-processing
pipeline requested in the project brief, with every operation written from
scratch on top of numpy (no `cv2.cvtColor`, `cv2.warpAffine`, `cv2.filter2D`,
`cv2.Sobel`, `PIL.Image.resize`, `scipy.signal.convolve`, or any library
call that performs an entire operation end-to-end).

## Running it

```bash
pip install -r requirements.txt
python main.py
```

Requires a desktop environment (it's a Tkinter GUI) — run it locally, not
on a headless server.

## What's implemented

**Image I/O** — upload any image, see resolution/size/type at a glance.

**Point operations** — custom grayscale conversion (luminance weighting),
binary conversion using an average-intensity threshold, with an automatic
evaluation of whether that threshold is a good choice (compared against
the theoretically optimal split, à la Otsu).

**Geometric transformations** — translation, scaling, rotation, and x/y
shear, all built as hand-written 3×3 affine matrices, warped with inverse
mapping and your choice of custom-written nearest/bilinear/bicubic
samplers. Interactive crop: drag a rectangle on the "Original" panel.

**Resolution enhancement** — resize to any size with nearest-neighbor,
bilinear, or bicubic interpolation (all implemented from the interpolation
formulas, not `Image.resize`).

**Histogram analysis** — histogram computed bin-by-bin, a quality
evaluation (contrast/spread/concentration) with a written verdict, and
histogram equalization via a manually accumulated CDF.

**Low-pass filtering** — 19×19 Gaussian filter (kernel built from the
Gaussian formula) and 7×7 median filter, both via a hand-written
convolution/sliding-window routine.

**High-pass filtering** — Laplacian, Sobel, and simple gradient filters,
all via the same custom convolution routine.

**Compression — all 10 required techniques**, each with an encoder and a
decoder so the GUI can report the achieved compression ratio and verify
correctness (lossless vs. lossy + MSE):
- Run-Length Coding (RLE)
- Huffman Coding
- Golomb–Rice Coding
- Arithmetic Coding (real 32-bit range coder)
- LZW Coding
- Symbol-based Coding (frequent-pair dictionary substitution)
- Bit-plane Coding (8 planes, each RLE-coded)
- Block Transform Coding (hand-written 8×8 DCT, JPEG-style quantization)
- Predictive Coding / DPCM (left-neighbor prediction + Huffman on residuals)
- Wavelet Coding (multi-level Haar transform with coefficient thresholding)

Use "Compare ALL Compression Methods" to run every technique on the current
image at once and see a ratio/lossless/MSE table in the Output console.

## Extra / creative features

- Undo history and one-click reset to the originally uploaded image
- Save the current result to disk at any point
- Dark/light theme toggle
- Background threading + progress bar so slower operations (Gaussian,
  median, arithmetic/DCT/wavelet compression) don't freeze the UI
- Before/after histogram plots when equalizing
- Grouped, scrollable, labeled sections in the tool panel for a clean,
  organized workflow

## Project structure

```
main.py                     entry point
core/
  io_utils.py                image load/save/info, numpy <-> Tk conversion
  basic.py                   grayscale, binary threshold + evaluation
  interpolation.py           nearest / bilinear / bicubic samplers + resize
  geometric.py                affine matrices, warp, crop
  histogram.py                histogram, quality evaluation, equalization
  filters.py                  convolution, Gaussian, median, Laplacian, Sobel, gradient
  compression/
    rle.py, huffman.py, golomb_rice.py, arithmetic.py, lzw.py,
    symbol_based.py, bitplane.py, block_transform.py, predictive.py,
    wavelet.py
gui/
  app.py                      the Tkinter application
  dialogs.py                  small parameter-input popups
```

## Notes for the write-up / team questions

This code implements the **program** requirement. The brief also states
that part of the grade covers **questions for each team member** — those
are conceptual/understanding questions that should be answered by your
team based on what you learn from how each function here works (e.g. why
the DCT concentrates energy, why Huffman/arithmetic coding differ, why the
average threshold isn't always optimal, etc.) — that part isn't something
that can be filled in on your behalf.
