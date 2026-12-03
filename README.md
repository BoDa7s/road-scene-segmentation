# Road-scene semantic segmentation on BDD100K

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

## Reproduce the tables

With Python 3.10 or later, run this command from the repository root. It uses the Python standard library and the included [confusion matrices and timing samples](results/raw/), so this step can run on a CPU without downloading the dataset.

```sh
python scripts/build_results.py
```

The script writes the [six-way comparison](results/comparison.csv), [per-class IoUs](results/per_class_iou.csv), and [rare-class error counts and percentages](results/rare_class_errors.csv). The `miou` and `iou` columns are fractions; multiply by 100 to compare them with the percentages above.

## Train and evaluate the models

1. Obtain **10K Images** and **Semantic Segmentation** through the [BDD100K download instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst). Extract both downloads. Use the single-channel semantic class-ID masks for training and validation.
2. From the repository root, package the dataset using the command below. Adjust the two input paths to your extracted directories. The helper checks the image split identifiers and pairs the masks with their images.

   ```sh
   python scripts/prepare_dataset.py --images bdd100k/images/10k --masks bdd100k/labels/sem_seg/masks --output bdd100k-seg.zip
   ```

3. Open [the experiment notebook](notebooks/road_scene_segmentation.ipynb) in Google Colab, select a GPU runtime, and upload the prepared ZIP to `/content/bdd100k-seg.zip`. A T4 matches the original timing hardware.
4. Run the notebook cells in order. They install the pinned software in an isolated environment, check the dataset, run a small training check, train both models, and evaluate all six configurations. Allow the full training run to finish. Download the results archive from the final cell before the runtime expires.

The [recorded runtime](environment/measured-runtime.json) documents the original experiment. The timings above apply to that run; hardware and software changes can affect a new measurement.

## Presentation and project page

The [PowerPoint presentation](site/slides/road-scene-segmentation.pptx) and its slide previews are included with the project page. To review the project page locally from the repository root, run:

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the local project page](http://127.0.0.1:8000/). The static website files are under [site/](site/).

## Credits

The images and labels come from [BDD100K](https://www.bdd100k.com/). The [BDD100K notice](site/slides/BDD100K-NOTICE.txt) accompanies the dataset examples in the slides. The project uses [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) implementations of [SegFormer](https://arxiv.org/abs/2105.15203) and [PIDNet](https://arxiv.org/abs/2206.02066).
