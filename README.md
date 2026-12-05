# Road-scene semantic segmentation on BDD100K

**[Open the project website](https://boda7s.github.io/road-scene-segmentation/)**

Which model gives the highest segmentation accuracy while averaging 50 milliseconds or less per image? This project compares SegFormer-B0 and PIDNet-S at three input resolutions on the same 1,000 human-labeled validation images. Accuracy is the mean intersection over union (mIoU) across 19 classes, with each class weighted equally.

**SegFormer-B0 at 1024 × 576 was the most accurate setup within the limit**. It reached 43.44% mIoU in 37.53 ms per image. At the same resolution PIDNet-S was about three times as fast, at 12.18 ms, and reached 41.39% mIoU.

## Validation results

| Input (width × height) | SegFormer-B0 mIoU | SegFormer-B0 mean time | PIDNet-S mIoU | PIDNet-S mean time |
| --- | ---: | ---: | ---: | ---: |
| 640 × 360 | 41.34% | 18.33 ms | 38.10% | 10.44 ms |
| 1024 × 576 | **43.44%** | 37.53 ms | **41.39%** | 12.18 ms |
| 1280 × 720 | 42.84% | 74.65 ms | 41.04% | 17.44 ms |

Five of the six setups met the time limit. Timing used an NVIDIA T4 in FP32, one prepared image at a time, with 20 warm-up predictions followed by 100 timed predictions. The measurement includes resizing the predicted output to the original image dimensions. Image loading and preprocessing happen before the timer starts.

## What the models missed

At 1024 × 576, PIDNet scored higher on the road class (92.37% IoU versus 90.87% for SegFormer). Both models missed every labeled rider, motorcycle, and train pixel across the validation images. About seven in ten rider pixels were predicted as person. Car was the most frequent wrong label for motorcycle and train pixels.

These rare classes occupy a small fraction of labeled pixels. Overall pixel accuracy exceeded 90% at this resolution for both models, even though the three classes scored zero. A follow-up could sample riders, motorcycles, and trains more often during training and compare per-class scores on the same validation images.

## Experimental setup

The models trained on the BDD100K semantic segmentation split (7,000 training images) for 10,000 optimizer updates each. Training used 512 × 512 crops, two crops per microbatch and two microbatches per update. The evaluation used the final trained models at all three input sizes. The results reflect one training run per model and selection on the validation split.

## Review or rerun the notebook

**[Open in Google Colab](https://colab.research.google.com/github/BoDa7s/road-scene-segmentation/blob/main/notebooks/road_scene_segmentation.ipynb)** to read the original T4 results. The six model and resolution scores, dataset preview, and validation chart are visible as soon as the notebook opens. You can also open [the notebook file](notebooks/road_scene_segmentation.ipynb) through **File > Upload notebook** in Colab.

### Rerun with the original dataset ZIP

1. In Colab, choose **Runtime > Change runtime type** and select a T4 GPU if available. The original experiment used a T4, FP32 and random seed `5243`.
2. Choose **Runtime > Run all**. The notebook downloads the [shared dataset ZIP](https://drive.google.com/file/d/1b5N5qN77f7P7nWe0ilRfm6Z2MhMyLwnd/view?usp=sharing) used in the original run. It verifies the download against the original byte count and SHA-256 checksum before extraction. The ZIP contains BDD100K images and labels under the [dataset terms](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst).
3. Colab installs the pinned software and checks the dataset automatically. Each model trains for 10,000 optimizer updates. The final cell compares the models at all three input sizes and displays the validation results.

To download the checkpoints, logs, and results after the run, add a code cell at the end and run `download_run_archive()`. This download is optional.

The saved outputs show what the original run produced. To reproduce the **reported numbers exactly** from its saved measurements, use the [table-building command](#reproduce-the-tables). A fresh training run uses the same data, seed, model settings, and evaluation procedure. GPU operations and runtime conditions can vary, so new scores and especially millisecond timings can differ. [Recorded runtime](environment/measured-runtime.json) · [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.1/notes/randomness.html)

### Alternative: use the official BDD100K downloads

1. Obtain **10K Images** and **Semantic Segmentation** through the [BDD100K download instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst). Extract both downloads and use the single-channel semantic class-ID masks for training and validation.
2. From the repository root, package the dataset with the command below. Adjust the two input paths to your extracted directories. The helper checks the image split identifiers and pairs each mask with its image.

   ```sh
   python scripts/prepare_dataset.py --images bdd100k/images/10k --masks bdd100k/labels/sem_seg/masks --output bdd100k-seg.zip
   ```

3. Upload the resulting ZIP to `/content/bdd100k-seg.zip` in Colab. In the experiment settings cell, set `DATASET_SOURCE = "local"`, then choose **Runtime > Run all**.

## Reproduce the tables

With Python 3.10 or later, run this command from the repository root. It uses the Python standard library and the included [confusion matrices and timing samples](results/raw/), so this step can run on a CPU without downloading the dataset.

```sh
python scripts/build_results.py
```

The script writes the [six-way comparison](results/comparison.csv), [per-class IoUs](results/per_class_iou.csv), and [rare-class error counts and percentages](results/rare_class_errors.csv). The `miou` and `iou` columns are fractions. Multiply by 100 to compare them with the percentages above.

## Presentation and project page

Explore the [interactive model comparison](https://boda7s.github.io/road-scene-segmentation/#results), [view the nine-slide presentation](https://boda7s.github.io/road-scene-segmentation/#slides), or [download the PowerPoint](https://boda7s.github.io/road-scene-segmentation/slides/road-scene-segmentation.pptx). To review the project page locally from the repository root, run:

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

With that server running, open `http://127.0.0.1:8000/` on the same computer. The static website files are under [site/](site/).

## Academic context

This study was developed as the final project for CS 5243 (Computer Vision) at The University of Texas at San Antonio (UTSA) in Fall 2026.

**Author**  Adam Ali

**Course instructor**  Dr. Kevin Desai

## Credits

The images and labels come from [BDD100K](https://github.com/bdd100k/bdd100k). The project uses [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) implementations of [SegFormer](https://arxiv.org/abs/2105.15203) and [PIDNet](https://arxiv.org/abs/2206.02066).
