# Classic vs. Learned Image Codecs: Can We Trust PSNR and SSIM?

| | |
|---|---|
| **Author** | Ejaz Ahmed |
| **Student ID** | 275656 |
| **Course** | Signal, Image and Video |
| **University** | University of Trento |
| **Academic year** | 2026/2027 |
| **Report** | [report/report.pdf](report/report.pdf) |

---

## Abstract

In 2025 the JPEG AI standard was published, using neural networks instead of the DCT-based approach of classic JPEG. PSNR and SSIM were designed for classic codecs, and a recent subjective study (Jenadeleh et al., QoMEX 2025) showed that objective metrics tend to overrate AI-compressed images; that study, however, evaluated JPEG AI alone, without a direct comparison with JPEG and JPEG2000.

This project compares JPEG, JPEG2000, three pretrained learned codecs of the same family as JPEG AI, and a JPEG-like codec implemented from scratch (8×8 DCT, quantization, zig-zag scan, run-length and Huffman coding) on the 24 images of the Kodak dataset. Rate-distortion curves computed with PSNR and SSIM are compared with the perceptual metrics MS-SSIM and LPIPS, to check whether all metrics rank the codecs in the same order. Zoomed crops and an error-spectrum analysis show the typical artifacts of each codec. As an improvement, a deblocking filter that smooths the borders between 8×8 blocks is added to the custom codec.

## Research question and hypotheses

**Research question.** Do PSNR and SSIM rank classic and learned codecs in the same order as perceptual metrics, or do they disagree when learned codecs are involved?

| | Hypothesis (fixed before the experiment) | Outcome |
|---|---|---|
| **H1** | Learned codecs give the best quality at low bitrates (below about 0.5 bpp). | **Supported** for all four metrics, at every tested bitrate (0.1 to 1.6 bpp). |
| **H2** | PSNR and SSIM agree less with the perceptual metrics for learned codecs than for classic ones. | **Not supported.** The disagreement is largest between the two classic codecs, JPEG and JPEG2000. |
| **H3** | The deblocking filter reduces blocking artifacts at low bitrates (proposal); in the stronger form of the project plan, it also improves the perceptual metrics more than PSNR. | **Supported** as stated in the proposal (blocking reduced by about 80%). The stronger form is **not supported**: the effect on LPIPS depends on the network behind the metric. |

## Main results

* Against JPEG, the best learned codec (cheng2020) needs **65% fewer bits at equal PSNR, but only 40% fewer at equal LPIPS** (50% with the VGG version of LPIPS). JPEG2000 saves 42% by PSNR but only 6% by LPIPS. PSNR and SSIM therefore rank the codecs mostly correctly, but they overstate the gain of smooth reconstructions.
* PSNR and LPIPS order JPEG and JPEG2000 the same way in only 43% of the cases, although PSNR prefers JPEG2000 by 2.6 dB on average.
* The deblocking filter removes most of the blocking and improves PSNR by 0.2 to 0.4 dB at low quality; LPIPS-AlexNet rates the result slightly worse, LPIPS-VGG slightly better.
* The learned codec mbt2018 needs 57.6% fewer bits than JPEG at equal PSNR, close to the 59.8% reported in the original paper, which validates the setup.
* Two complete runs of the pipeline gave identical numbers for all 1728 encodings.

## Repository structure

```
Signal-Image-Video-Project/
├── README.md                  this file
├── LICENSE                    MIT license
├── requirements.txt           Python dependencies
├── run_everything.bat         complete pipeline on Windows (one command)
├── run_everything.sh          complete pipeline on Linux / macOS
├── report/
│   └── report.pdf             project report
├── src/                       source code (see "Code overview")
└── results/                   measurements, tables and figures of the final run
```

## Requirements

* Python 3.10 to 3.13 (tested with Python 3.13 on Windows)
* CPU only; no GPU is needed
* A few GB of free disk space (Python packages and about 2 GB of pretrained weights)
* An internet connection for the first run (Kodak images and pretrained weights of CompressAI, AlexNet and VGG)
* On Windows, the Microsoft C++ Build Tools, because CompressAI is compiled during installation

## How to run

### One command (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux / macOS: source .venv/bin/activate
run_everything.bat                # Windows; on Linux / macOS: bash run_everything.sh
```

The script runs eleven steps and prints the time of each one: installation, data download, sanity checks, filter tuning, main experiment, validation, robustness check, analysis, crops, error spectrum, and ablations with the workflow figure. The Kodak images are downloaded into `data/kodak` on the first run and are not part of the repository. On a laptop CPU the main experiment takes about one hour and the robustness check about two and a half hours. If the run is interrupted, start the script again: completed work is kept and the run resumes where it stopped.

### Step by step

```bash
pip install -r requirements.txt
python src/data.py            # download the 24 Kodak images into data/kodak
python src/checks.py          # sanity checks of the own implementations
python src/tune_deblock.py    # choose the deblocking thresholds on four non-Kodak photos
python src/run_all.py         # main experiment: 24 images x 72 operating points
python src/validate.py        # automatic checks of the finished experiment
python src/robustness.py      # LPIPS with a VGG backbone (re-runs the codecs)
python src/analysis.py        # rate-distortion curves, BD-rate, metric agreement, hypothesis tests
python src/crops.py           # visual comparison of the codecs
python src/spectrum.py        # frequency analysis of the coding errors
python src/ablation.py        # mini-JPEG ablations
python src/diagram.py         # workflow figure
```

Useful options of `run_all.py`: `--limit 3` (first three images only, a quick test), `--no-learned` (skip the learned codecs), `--codecs jpeg,jpeg2000` (a subset of codecs), `--resume` (continue an interrupted run).

### Troubleshooting

* **CompressAI fails to compile on Windows** with `fatal error C1083: Cannot open compiler generated file`: the temporary path is too long. In PowerShell run `mkdir C:\t; $env:TMP="C:\t"; $env:TEMP="C:\t"`, then `pip install compressai --no-cache-dir`, and start again.
* **PowerShell refuses to activate the environment**: run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.
* **Kodak server not reachable**: place the files `kodim01.png` to `kodim24.png` in `data/kodak` manually.
* **Recent PyTorch versions**: the code already handles the two incompatibilities found with PyTorch 2.16 (loading of the LPIPS weights and an unused dependency of CompressAI).

## Experimental setup

| Codec | Implementation | Operating points |
|---|---|---|
| JPEG | Pillow (libjpeg), 4:2:0, optimized Huffman tables | quality 5, 10, 15, 20, 30, 40, 50, 60, 75, 90 |
| JPEG2000 | Pillow (OpenJPEG), irreversible wavelet, colour transform on | target 0.1 to 2.0 bpp (10 values; the real bitrate is measured) |
| bmshj2018 | CompressAI, scale hyperprior (Ballé et al. 2018), pretrained for MSE | quality 1 to 8 |
| mbt2018 | CompressAI, mean-scale hyperprior (Minnen et al. 2018), pretrained for MSE | quality 1 to 8 |
| cheng2020 | CompressAI, anchor model (Cheng et al. 2020), pretrained for MSE | quality 1 to 6 |
| mini-JPEG | implemented in this project | quality 5 to 90 (10 values) |
| mini-JPEG + deblocking | same bitstream, deblocking filter at the decoder | as mini-JPEG |
| mini-JPEG + blur | same bitstream, global Gaussian blur at the decoder (baseline) | as mini-JPEG |

24 images × 72 operating points = **1728 encodings**.

* **Bitrate** is always the size of the real compressed data divided by the number of pixels: file size for JPEG and JPEG2000, the entropy-coded bitstream for the learned codecs (model weights are not counted, since encoder and decoder both have them), and payload plus header for the mini-JPEG.
* **Metrics** on RGB images in [0, 1]: PSNR and SSIM (own implementation, SSIM verified against scikit-image), MS-SSIM, LPIPS (AlexNet; VGG as a robustness check), and a blocking measure (mean luma step across 8×8 block borders relative to the step inside blocks, minus the same ratio of the original image).
* **Analysis:** mean rate-distortion curves; BD-rate against JPEG per image with 95% bootstrap intervals; win rates of the best learned codec against the best classic codec; concordance of metric pairs on the ordering of codec pairs at 0.25, 0.5, 0.75 and 1.0 bpp; radial FFT spectrum of the coding error.
* **Decision rules** for H1 to H3 were written into the code before the experiment was run and are reported in the appendix of the report. Analyses added afterwards are labelled *exploratory*.

## Code overview

| File | Purpose |
|---|---|
| `src/data.py` | download and load the Kodak images; tuning and synthetic test images |
| `src/metrics.py` | PSNR, SSIM, blocking measure (own code); MS-SSIM and LPIPS wrappers |
| `src/codecs_classic.py` | JPEG and JPEG2000 through Pillow |
| `src/codecs_learned.py` | CompressAI models, padding and real bitstream size |
| `src/mini_jpeg.py` | the JPEG-like codec implemented for this project |
| `src/deblock.py` | deblocking filter and Gaussian blur baseline |
| `src/registry.py` | common interface for all codecs |
| `src/checks.py` | sanity checks of the own implementations |
| `src/tune_deblock.py` | selection of the deblocking thresholds |
| `src/run_all.py` | main experiment |
| `src/validate.py` | validation of the finished experiment |
| `src/robustness.py` | LPIPS-VGG robustness check |
| `src/analysis.py` | curves, BD-rate, metric agreement, figures |
| `src/hypotheses.py` | decision rules and verdicts for H1 to H3 |
| `src/crops.py` | visual crops |
| `src/spectrum.py` | error spectrum |
| `src/ablation.py` | mini-JPEG ablations |
| `src/diagram.py` | workflow figure |
| `src/names.py` | display names used in figures and tables |

**The mini-JPEG.** RGB to YCbCr (BT.601); 2×2 averaging of the chroma before 4:2:0 subsampling (an anti-aliasing low-pass filter); padding to a multiple of 16; level shift by 128; orthonormal 8×8 DCT; quantization with the standard tables scaled by the IJG quality formula; zig-zag scan; DPCM of the DC coefficients; (zero run, size) symbols with end-of-block for the AC coefficients; canonical Huffman codes built for each image. The encoder writes a real bitstream, and the checks verify that decoding it returns exactly the same coefficients. At equal quality the mini-JPEG uses 0.98 times the bits of Pillow's JPEG.

**The deblocking filter.** An adaptive, edge-preserving low-pass filter modelled on the H.264/AVC deblocking filter, but applied only after decoding. For the samples `p1 p0 | q0 q1` across a block border, if `|p0 − q0| < α`, `|p1 − p0| < β` and `|q1 − q0| < β`, then `p0' = (p1 + 2p0 + q0)/4` and `q0' = (q1 + 2q0 + p0)/4`. The thresholds are multiples of the quantization step, so the filter is stronger at low quality; large steps are treated as real edges and left unchanged. The thresholds were tuned for PSNR on four photos that are not part of the Kodak test set.

## Outputs

The results of the final run are included in `results/`, so the figures and tables can be inspected without running anything. Running the pipeline again overwrites them.

* `raw.csv`: one row per image, codec and operating point (bitrate, all metrics, encoding and decoding time); `raw_vgg.csv`: LPIPS-VGG values
* `figures/`: rate-distortion curves, BD-rate by metric, PSNR against LPIPS, crops, deblocking crops, error spectrum, filter sensitivity, workflow
* `tables/` (CSV): BD-rate, win rates, metric agreement, deblocking effect per quality level, spectrum, ablations, robustness check, timing; `verdict.txt` (decision rules and verdicts) and `validation.txt` (validation checks)
* `environment.txt`: exact versions of all Python packages used in the run

## Reproducibility

* The pipeline is deterministic: no training and no random sampling, except the bootstrap, which uses a fixed seed.
* Two complete runs on the same machine gave identical bitrates and metric values for all 1728 encodings.
* All validation checks pass (`results/tables/validation.txt`).
* Timings depend on the machine and are reported only to show orders of magnitude.

## Limitations

* No subjective test: MS-SSIM and LPIPS are proxies for human judgement, and the two LPIPS variants disagree on the deblocking filter.
* Only learned codecs trained for MSE were available; they are of the JPEG AI family, not JPEG AI itself.
* One dataset (Kodak, 24 natural images).
* JPEG2000 from one encoder (OpenJPEG through Pillow).
* The concordance measure counts orderings and ignores the size of the differences.

## References

1. M. Jenadeleh et al., *Subjective visual quality assessment for high-fidelity learning-based image compression*, QoMEX 2025, arXiv:2504.06301.
2. S. Esenlik et al., *An overview of the JPEG AI learning-based image coding standard*, IEEE TCSVT, 2025, arXiv:2510.13867.
3. Tsereh et al., *JPEG AI image compression visual artifacts: detection methods and dataset*, arXiv:2411.06810, 2024.
4. ISO/IEC 6048-1:2025 / ITU-T T.840.1, *JPEG AI, Part 1: Core coding system*.
5. G. K. Wallace, *The JPEG still picture compression standard*, IEEE Trans. Consumer Electronics, 1992.
6. A. Skodras, C. Christopoulos, T. Ebrahimi, *The JPEG 2000 still image compression standard*, IEEE Signal Processing Magazine, 2001.
7. D. Taubman, *High performance scalable image compression with EBCOT*, IEEE Trans. Image Processing, 2000.
8. J. Ballé et al., *Variational image compression with a scale hyperprior*, ICLR 2018.
9. D. Minnen, J. Ballé, G. Toderici, *Joint autoregressive and hierarchical priors for learned image compression*, NeurIPS 2018.
10. Z. Cheng et al., *Learned image compression with discretized Gaussian mixture likelihoods and attention modules*, CVPR 2020.
11. J. Bégaint et al., *CompressAI: a PyTorch library and evaluation platform for end-to-end compression research*, arXiv:2011.03029, 2020.
12. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, *Image quality assessment: from error visibility to structural similarity*, IEEE Trans. Image Processing, 2004.
13. Z. Wang, E. P. Simoncelli, A. C. Bovik, *Multiscale structural similarity for image quality assessment*, Asilomar 2003.
14. R. Zhang et al., *The unreasonable effectiveness of deep features as a perceptual metric*, CVPR 2018.
15. G. Bjøntegaard, *Calculation of average PSNR differences between RD curves*, VCEG-M33, 2001.

Dataset: Kodak Lossless True Color Image Suite, https://r0k.us/graphics/kodak/

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The Kodak images, the pretrained CompressAI and LPIPS weights and the cited papers remain under the terms of their respective owners.
