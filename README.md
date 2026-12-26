<!-- path-sync copy -n hunterhogan -->
# hunterFormsBS

A flexible frequency-band splitter for music source separation, organized around a single separator family that can express BS-style, mel-style, and custom layouts.

<!-- === DO_NOT_EDIT: path-sync badges === -->
[![PyPI version](https://img.shields.io/pypi/v/hunterFormsBS)](https://pypi.org/project/hunterFormsBS/)
[![Python requirement](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fhunterhogan%2FhunterFormsBS%2Fmain%2Fpyproject.toml&logo=python)](https://github.com/hunterhogan/hunterFormsBS/blob/main/pyproject.toml)
[![PyPI development status](https://img.shields.io/pypi/status/hunterFormsBS)](https://pypi.org/project/hunterFormsBS/)
[![PyPI typing classification](https://img.shields.io/pypi/types/hunterFormsBS)](https://pypi.org/project/hunterFormsBS/)
<!-- === OK_EDIT: path-sync badges === -->

Instead of treating BS-style and mel-band layouts as separate Python entry points, this package treats them as different band-layout configurations of one core design centered on `BandSplitRotator`.

[![pip install hunterFormsBS](https://img.shields.io/badge/pip_install-hunterFormsBS-gray.svg?labelColor=blue)](https://pypi.org/project/hunterFormsBS/)
[![pip install hunterFormsBS](https://img.shields.io/badge/pip_install-hunterFormsBS-gray.svg?labelColor=blue)](https://pypi.org/project/hunterFormsBS/)

The codebase is implemented in PyTorch, fully typed (`py.typed`), and designed for modular reuse so options such as PoPE, custom filter banks, and optional SageAttention acceleration can live on one aligned constructor surface.

## Quick fix: size mismatch when loading a checkpoint

If loading an older BS-style checkpoint or configuration raises a size-mismatch error, check `mask_estimator_depth` in the configuration.

Some earlier configuration files effectively used `mask_estimator_depth=1` even when stored as `2` because a later subtraction was applied. This package removes that subtraction, so the direct equivalent is:

- set `mask_estimator_depth=1`

Updating that value resolves the most common mismatch quickly.

## Why this architecture helps in practice

- **Forward-looking architecture:** A single model family makes it easier to adopt new ideas, such as PoPE, HyperACE, or custom band-split definitions, while keeping interfaces aligned with established ecosystems.
- **Universal configuration surface:** `BandSplitRotator` exposes downstream attention, transformer, mask-estimator, optional HyperACE segmentation-branch, STFT, and loss settings on one constructor.
- **Rich tooling and ecosystem:** The package provides strong typing (`py.typed`), modular APIs, and rich docstrings focusing on usage, literature citations, and migration paths.

## Easy to migrate

Transitioning from older codebases is straightforward because **most downstream identifiers stay the same** and the data flow is highly similar.

If you're changing from an existing codebase, replace the older import path with `BandSplitRotator`, then choose the desired band layout with `freqs_per_bands`, `sample_rate` together with `num_bands`, or `mask_filter_bank`.

## What is unified here

The key design idea is that the difference between the BS-style front end and the mel-band front end
is treated as a band-layout problem, not as a reason to maintain two unrelated model families.

- `hunterFormsBS.bandSplitRotator.BandSplitRotator` is the primary unified entry point and the only public separator class exported by this package.
- `hunterFormsBS.bands.BandSplit`, `hunterFormsBS.mask.MaskEstimator`, `hunterFormsBS.mask.MLP`, `hunterFormsBS.loss.lossComputation`, `hunterFormsBS.attend.Attention`, and `hunterFormsBS.transform.Transformer` hold the reusable typed building blocks shared across all band-layout modes.
- `hunterFormsBS.hyperACE.SegmModel` supplies the optional segmentation-style mask-estimation branch used when `use_hyperACE=True`.
- Attention and transformer options such as `attn_dropout`, `ff_dropout`, `flash_attn`, `sage_attention`, and `scale` keep the same identifiers as they move from model constructors into downstream blocks.
- All user-configurable separator settings live on `BandSplitRotator`, including optional HyperACE branch settings under the `segm_*` prefix.

At the band level, the model only needs a band-membership map, called `mask_filter_bank` in the
codebase. You can think of that map as a Boolean matrix

$$
F \in \{0, 1\}^{B \times N_f}
$$

where $B$ is the number of bands and $N_f$ is the number of STFT frequency bins.

- In a non-overlapping BS-style layout, each frequency bin belongs to exactly one band, so

$$
\forall f,\; \sum_b F_{b,f} = 1.
$$

- In an overlapping mel-style layout, some frequency bins belong to more than one band, so

$$
\exists f \text{ such that } \sum_b F_{b,f} > 1.
$$

When bands overlap, the reconstructed mask for a frequency bin is averaged across the contributing
bands:

$$
\hat{M}_{f,t} = \frac{1}{S_f} \sum_{b : F_{b,f} = 1} \hat{M}^{(b)}_{f,t},
\qquad
S_f = \sum_b F_{b,f}.
$$

That is why this package makes it easy to move between overlapping and non-overlapping bands, and to
change how bands are distributed across the frequency axis. The architectural difference lives in the
filter bank, not in two separate theories of the model.

## Which band-layout mode you should use

| Use this configuration | When | Key parameters |
| --- | --- | --- |
| `BandSplitRotator` with the default non-overlapping layout | You want a BS-style frequency partition or a close comparison with non-overlapping upstream layouts. | `freqs_per_bands`, optional `num_bands` |
| `BandSplitRotator` with automatic mel-band construction | You want a mel-band layout computed at runtime. | `sample_rate`, `num_bands`, `melscale_fbanks_mel_scale`, `melscale_fbanks_norm` |
| `BandSplitRotator` with explicit custom bands | You want a checkpoint-specific or research-specific layout. | `mask_filter_bank` |

## Attention and optional acceleration

`flash_attn=True` requests PyTorch scaled-dot-product-attention backends when the active device
supports that path. `sage_attention=True` asks downstream `Attend` blocks to call
`sageattention.sageattn`; install [SageAttention](https://github.com/thu-ml/SageAttention) manually
before enabling it because `hunterFormsBS` does not install that package.

`BandSplitRotator` can choose RoPE or PoPE with `use_pope`, so the same model family can switch
positional encoders without changing entry points.

## Automatic and custom `mask_filter_bank` construction

Most users never need this section. When `mask_filter_bank` is `None` and both `sample_rate` and
`num_bands` are provided, `BandSplitRotator` builds mel-band layouts at runtime with
`torchaudio.functional.melscale_fbanks`. The constructor parameters
`melscale_fbanks_mel_scale` and `melscale_fbanks_norm` are forwarded to `torchaudio`, so you can
choose the mel-scale formula and normalization rule used for automatic mel-band construction.

For the package default mel-band layout, keep `sample_rate=44100`, `stft_n_fft=2048`,
`num_bands=60`, `melscale_fbanks_mel_scale='slaney'`, and `melscale_fbanks_norm='slaney'`.

When `sample_rate` and `num_bands` are not both provided, `BandSplitRotator` derives the
non-overlapping BS-style Boolean band-membership map from `freqs_per_bands`.

If a checkpoint uses a different band layout, pass `mask_filter_bank` explicitly as a Boolean
`torch.Tensor` with shape `(band, freq)`.

All optional segmentation-branch settings also live on `BandSplitRotator` under the `segm_*`
prefix.

## Package map

- `hunterFormsBS.__init__`
  - Direct export: `BandSplitRotator`
  - Purpose: small top-level namespace for the primary separator model.
- `hunterFormsBS.bandSplitRotator`
  - Main symbols: `BandSplitRotator`
  - Purpose: unified separator that can build BS-style, mel-style, or custom band layouts from one
    model family, with downstream attention, transformer, STFT, mask-estimator, optional
    segmentation-branch, and loss options on the constructor.
- `hunterFormsBS.bands`
  - Main symbols: `BandSplit`, `DEFAULT_FREQS_PER_BANDS`
  - Purpose: band projection layer and the BS-style default frequency-bin partition.
- `hunterFormsBS.loss`
  - Main symbols: `lossComputation`
  - Purpose: multi-resolution STFT training-loss helper.
- `hunterFormsBS.mask`
  - Main symbols: `MaskEstimator`, `MLP`
  - Purpose: mask-estimation heads and band-local affine blocks.
- `hunterFormsBS.attend`
  - Main symbols: `Attend`, `Attention`
  - Purpose: shared attention core with RoPE / PoPE, PyTorch SDPA, and optional SageAttention support.
- `hunterFormsBS.transform`
  - Main symbols: `FeedForward`, `Transformer`
  - Purpose: position-wise feedforward block and stacked attention-and-feedforward transformer.
- `hunterFormsBS.hyperACE`
  - Main symbols: `SegmModel`, `HyperACE`, `Backbone`, `Decoder`, `ProgressiveUpsampleHead`
  - Purpose: optional segmentation-style mask-estimation branch and its reusable building blocks.
- `hunterFormsBS.theTypes`
  - Main symbols: `ParametersComputeLoss`, `FlashAttentionConfig`, `ParametersAttention`, `ParametersMaskEstimator`, `ParametersSTFT`, `ParametersTransformer`
  - Purpose: typed configuration records used across the package.

## Architecture in one sentence

The stable separator path is

`raw audio → STFT → band gathering → BandSplit → hierarchical attention → MaskEstimator → mask`

followed by overlap-aware mask averaging when needed, complex masking in the STFT domain, and inverse
STFT reconstruction back to waveform audio.

When `use_hyperACE=True`, each `MaskEstimator` head also adds the optional segmentation-style branch
before the final mask accumulation step.

## Top-level exports

The top-level package namespace currently re-exports the primary model that new users most often
need:

- `BandSplitRotator`

Supporting modules stay under explicit submodule imports so the main namespace remains small and
comparisons with upstream repos stay easy to read.

## Reference materials

### Gaussian Error Linear Units (GELUs)

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/hendrycks2016gaussian.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/1606.08415)
- eprint: [arXiv.1606.08415](https://arXiv.org/abs/1606.08415)
- Implementations:
  - [hendrycks/GELUs](https://github.com/hendrycks/GELUs)
  - [torch.nn.GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html)

### Language Modeling with Gated Convolutional Networks

- Common name: GLU (Gated Linear Units)
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/pmlr-v70-dauphin17a.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/1612.08083)
- Proceedings: [proceedings.mlr.press](http://proceedings.mlr.press/v70/dauphin17a/dauphin17a.pdf)

### Attention Is All You Need

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/NIPS2017_3f5ee243.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/1706.03762)
- Proceedings: [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)

### Root Mean Square Layer Normalization

- Common name: RMSNorm
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/NEURIPS2019_1e8a1942.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/1910.07467)
- Proceedings: [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)
- Implementations:
  - [bzhangGo/rmsnorm](https://github.com/bzhangGo/rmsnorm)
    - [context7](https://context7.com/bzhangGo/rmsnorm)
  - [hunterhogan/torch_einops_kit](https://github.com/hunterhogan/torch_einops_kit).scaleValues.RMSNorm
    - [context7](https://context7.com/hunterhogan/torch_einops_kit)

### RoFormer: Enhanced Transformer with Rotary Position Embedding

- Common name: RoPE
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/SU2024127063.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2104.09864)
- DOI: [10.1016/j.neucom.2023.127063](https://doi.org/10.1016/j.neucom.2023.127063)
- Free pre-print: [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Original blog about the idea: [https://kexue.fm/archives/8265](https://kexue.fm/archives/8265)
- An intuitive explanation: [https://blog.eleuther.ai/rotary-embeddings/](https://blog.eleuther.ai/rotary-embeddings/)
- Implementations:
  - [ZhuiyiTechnology/roformer](https://github.com/ZhuiyiTechnology/roformer)
  - [ZhuiyiTechnology/roformer-v2](https://github.com/ZhuiyiTechnology/roformer-v2)
  - [lucidrains/rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch)
    - [context7](https://context7.com/lucidrains/rotary-embedding-torch)
  - [hunterhogan/rotary-embedding-torch](https://github.com/hunterhogan/rotary-embedding-torch)

### XCiT: Cross-Covariance Image Transformers

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/NEURIPS2021_a655fbe4.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2106.09681)
- Proceedings: [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2021/file/a655fbe4b8d7439994aa37ddad80de56-Paper.pdf)

### FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/NEURIPS2022_67d57c32.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2205.14135)
- Proceedings: [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf)
- Implementations:
  - [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
    - [context7](https://context7.com/dao-ailab/flash-attention)

### SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/ICLR2025_b286c344.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2410.02367)
- Proceedings: [proceedings.iclr.cc](https://proceedings.iclr.cc/paper_files/paper/2025/file/b286c344d38e10d2466c0514b78e2f36-Paper-Conference.pdf)
- Implementation:
  - [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)

### SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/pmlr-v267-zhang25ae.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2411.10958)
- Proceedings: [proceedings.mlr.press](https://proceedings.mlr.press/v267/zhang25ae.html)
- Implementation:
  - [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)

### SageAttention2++: A More Efficient Implementation of SageAttention2

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/zhang2025sageattention.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2505.21136)
- Workshop proceedings: [OpenReview](https://openreview.net/forum?id=Eev5rXcgng)
- Implementation:
  - [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)

### Einops: Clear and Reliable Tensor Manipulations with Einstein-like Notation

- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/rogozhnikov2022einops.bib)
- Proceedings: [ICLR 2022 Conference](https://openreview.net/forum?id=oapKSVM2bcj)
- Implementations:
  - [arogozhnikov/einops](https://github.com/arogozhnikov/einops)
    - [Official documentation](https://einops.rocks/)
    - [context7](https://context7.com/arogozhnikov/einops)

### Music Source Separation with Band-Split RoPE Transformer

- Common name: BS-RoFormer
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/10446843.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2309.02612)
- DOI: [10.1109/ICASSP48485.2024.10446843](https://doi.org/10.1109/ICASSP48485.2024.10446843)
- Free pre-print: [arXiv:2309.02612](https://arxiv.org/pdf/2309.02612)
- Implementations:
  - [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)
    - [context7](https://context7.com/lucidrains/bs-roformer)

### Mel-RoFormer for Vocal Separation and Vocal Melody Transcription

- Common name: MelBand-RoFormer
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/ju_chiang_wang_2024_14877371.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2409.04702)
- Proceedings: [10.5281/zenodo.14877371](https://doi.org/10.5281/zenodo.14877371)
- Implementations:
  - [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)
    - [context7](https://context7.com/lucidrains/bs-roformer)

### Sound Demixing Challenge 2023 Music Demixing Track Technical Report: TFC-TDF-UNet v3

- Common name: TFC-TDF-UNet v3
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/kim2023sounddemixingchallenge2023.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2306.09382)
- eprint: [arXiv.2306.09382](https://arxiv.org/abs/2306.09382)
- Implementation:
  - [kuielab/sdx23](https://github.com/kuielab/sdx23)

### Music Source Separation Based on a Lightweight Deep Learning Framework (DTTNET: DUAL-PATH TFC-TDF UNET)

- Common name: DTTNet
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/chen_dttnet_2024.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2309.08684)
- DOI: [10.1109/ICASSP48485.2024.10448020](https://doi.org/10.1109/ICASSP48485.2024.10448020)
- Free pre-print: [arXiv:2309.08684](https://arxiv.org/abs/2309.08684)
- Implementation:
  - [junyuchen-cjy/DTTNet-Pytorch](https://github.com/junyuchen-cjy/DTTNet-Pytorch)

### YOLOv13: Real-Time Object Detection with Hypergraph-Enhanced Adaptive Visual Perception

- Common names: YOLOv13, HyperACE, FullPAD
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/lei2025yolov13realtimeobjectdetection.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2506.17733)
- eprint: [arXiv.2506.17733](https://arxiv.org/abs/2506.17733)
- Implementation:
  - [iMoonLab/yolov13](https://github.com/iMoonLab/yolov13)

### Decoupling the "What" and "Where" With Polar Coordinate Positional Embeddings

- Common name: PoPE
- [BibTeX citation.](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/gopalakrishnan2025decoupling.bib) [TeX Source with precise formulas for AI agents.](https://arxiv.org/src/2509.10534)
- OpenReview.net: [ICLR 2026 Conference](https://openreview.net/forum?id=kf2mzS6xfk)
- eprint: [arXiv.2509.10534](https://arxiv.org/pdf/2509.10534)
- Implementations:
  - [lucidrains/PoPE-pytorch](https://github.com/lucidrains/PoPE-pytorch)
    - [context7](https://context7.com/lucidrains/pope-pytorch)
  - [hunterhogan/PoPE-pytorch](https://github.com/hunterhogan/PoPE-pytorch)
    - [context7](https://context7.com/hunterhogan/pope-pytorch/admin)

### Packages and documentation

- [pytorch/pytorch](https://github.com/pytorch/pytorch)
  - [official documentation](https://docs.pytorch.org/docs/)
  - [context7](https://context7.com/pytorch/pytorch)
  - [BibTeX citation](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/Ansel_PyTorch_2_Faster_2024.bib)
- [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
  - [context7](https://context7.com/zfturbo/music-source-separation-training)
- [pcunwa/BS-Roformer-HyperACE](https://huggingface.co/pcunwa/BS-Roformer-HyperACE)
  - [v2_voc source implementation](https://huggingface.co/pcunwa/BS-Roformer-HyperACE/resolve/main/v2_voc/bs_roformer.py)
  - [BibTeX citation](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/unwa_BS-Roformer-HyperACE_2025.bib)
- [lucidrains/torch-einops-utils](https://github.com/lucidrains/torch-einops-utils)
  - [context7](https://context7.com/lucidrains/torch-einops-utils)
- [hunterhogan/torch_einops_kit](https://github.com/hunterhogan/torch_einops_kit)
  - [context7](https://context7.com/hunterhogan/torch_einops_kit)
  - [BibTeX citation](https://github.com/hunterhogan/hunterFormsBS/blob/main/citations/Hogan_torch-einops-kit_2026.bib)

<!-- === DO_NOT_EDIT: path-sync hunterhogan === -->
## My recovery

[![2011 August: Homeless since](https://img.shields.io/badge/2011_August-Homeless_since-blue?style=flat)](https://HunterThinks.com/support)
![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

By law, authors retain their copyrights unless they grant exceptions. The Creative Commons Attribution-NonCommercial 4.0 International Deed outlines how you may use this work.

The restriction on commercial use (without a license) limits advantage-taking, unjust enrichment, and exploitation. You would be morally wrong if you were to enrich yourself by using this work while I am denied healthcare, housing, security of property, and the safety of my person.

To obtain and retain the right to use this work, you incur the cost of attributing the work to me. Your nominal cost might accrue as a benefit that mitigates my suffering or saves my life.
<!-- === OK_EDIT: path-sync hunterhogan === -->
