# MaskHadNet: masked-loss HadNet for tensor completion

A small study of how **HadNet** ([Panchal, Sahoo & Behera, 2025](#references)), a neural tensor decomposition built on generalized Hadamard products, behaves when entries of the input tensor are missing, and how much a **masked reconstruction loss** helps.

Done under the guidance of Prof. J.K. Sahoo (BITS Pilani, K K Birla Goa Campus).

## Idea

HadNet approximates a third-order tensor as an element-wise product of two generalized Hadamard (slice-wise) products:

$$\mathcal{X} \approx (\mathcal{W}_1 \square \mathcal{H}_1) \circ (\mathcal{W}_2 \square \mathcal{H}_2)$$

The original model fits every entry of $\mathcal{X}$. When entries are missing (set to zero), it therefore also learns to reproduce the holes. MaskHadNet only changes the loss so that it is computed over observed entries $\Omega$:

$$\mathcal{L} = \lVert M \odot (\mathcal{X} - \hat{\mathcal{X}}) \rVert_F$$

and initializes the factors from a truncated SVD of the mean-filled tensor. This is the standard recipe for turning a low-rank model into a completion method; the question here is how well it works with HadNet's structure.

## Setup

- **Methods:** TSVD (per-slice truncated SVD), TBCD (block-coordinate descent from the paper, mask-aware), HadNet (unmasked loss), MaskHadNet (masked loss). Neural models use Adam (lr 0.05) for 800–1000 steps.
- **Masks:** random pixel dropout, random rectangular blocks, and whole frontal slices (channels).
- **Data:**
  - *Natural image:* one 64×64 RGB photo, rank 10, 20/40/60% random dropout.
  - *Rank × missing-rate sweeps:* a **synthetic, smooth 64×64×3 tensor** (sinusoids and a product term), and a 30-slice smooth synthetic tensor for the slice-mask sweep. These tensors are close to low rank, so absolute PSNR values are much higher than for natural images.
- **Metric:** PSNR (dB) against the uncorrupted tensor, over all entries. Single run per cell, no repeated seeds.

## Results

### Natural image, random dropout (rank 10)

| Missing | TSVD | TBCD | HadNet | MaskHadNet |
|---:|---:|---:|---:|---:|
| 20% | 15.1 | 16.9 | 15.0 | **21.3** |
| 40% | 11.8 | 13.0 | 11.5 | **18.0** |
| 60% | 9.7 | 10.1 | 9.7 | **12.4** |

![PSNR vs missing rate](outputs/PSNR_comparison.png)

MaskHadNet is the best of the four at every rate, by about 4–5 dB over TBCD at 20–40% missing. Recovery quality on a real image is still modest, and the gap narrows at 60%.

### Synthetic tensors, rank × missing-rate sweeps

Heatmaps for every method are in `outputs/random_mask/`, `outputs/block_mask/` and `outputs/slice_mask/`. On the smooth synthetic tensor:

- Unmasked HadNet and TSVD fit the zeroed entries, so their PSNR falls quickly as the missing rate grows (unmasked HadNet: about 13 dB at 10% block occlusion, under 7 dB from 50% up).
- MaskHadNet stays in the 32–48 dB range across ranks and missing rates for block masks, including 80% missing.
- The MaskHadNet heatmaps are noisy (not monotonic in rank or missing rate), which is consistent with single runs and a fixed step budget.

![MaskHadNet block-mask heatmap](outputs/block_mask/maskhadnet_block_robustness_heatmap.png)

### Takeaways and limitations

- Masking the loss is what makes HadNet usable for completion. The large gaps against unmasked HadNet mostly reflect that the baseline was never designed to ignore missing entries, so it is a sanity check more than a head-to-head win.
- The high PSNR values come from smooth, nearly low-rank synthetic data. Results on natural images (above) are much lower.
- One image, one synthetic tensor family, one seed per configuration. Natural next steps: several seeds with error bars, more images and real multi-channel data (e.g. hyperspectral), and comparison with standard completion baselines (e.g. t-SVD nuclear-norm completion).

## Running

```bash
pip install -r requirements.txt
python maskhadnet.py
```

`maskhadnet.py` is an export of the original Colab notebook. It runs each experiment in turn (the natural-image comparison, then the random, block and slice sweeps) and writes figures to `./outputs` and `./plots_and_outputs`. The full sweep takes a while on CPU; a GPU is used if available.

## Repository layout

```text
├── maskhadnet.py          # models, baselines, masks and all experiments
├── requirements.txt
└── outputs/
    ├── PSNR_comparison.png    # natural image, random dropout
    ├── random_mask/           # rank × missing-rate heatmaps (synthetic)
    ├── block_mask/
    └── slice_mask/
```

## References

Panchal, A., Sahoo, J. K., & Behera, R. (2025). *Tensor decomposition and neural architectures through generalized Hadamard products.* BITS Pilani, K K Birla Goa Campus.
