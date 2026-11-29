# Field Measure Live

Flutter Android app for offline live object detection, with multi-object IDs and a CCTV-inspired overlay inside a portrait interface. The camera preview stays in landscape and in color, and the detector/depth overlays use the same landscape-oriented frame as the preview. Camera frames are processed on the phone and are not uploaded.

## Install

Download the ARM64 APK from the [GitHub Releases page](https://github.com/Jether34/eyelid/releases). Install on an ARM64 Android phone running Android 9 or later and allow camera access.

## Live scan and measurement limits

The app uses MediaPipe EfficientDet-Lite0 for common COCO objects and Depth Anything V2 Metric (VKITTI-Small) for meter-valued depth. It can also load an optional VOC-trained MediaPipe detector from `assets/trained/voc_object_detector.tflite`; when present, it fuses same-frame predictions with COCO and suppresses overlapping duplicates. COCO remains active for broad category coverage. The v9 Kaggle run did not export a model; the next run is configured to install its missing `pycocotools` dependency. Until a trained `.tflite` is available, the optional detector stays off.

The depth model is trained for outdoor driving scenes; indoor readings and difficult lighting or occlusion can be inaccurate. The live distance is inferred from median predicted depth inside each detection box. Dimensions are derived from the box and camera focal scale, so tap **Calibrate** and enter a known object height and distance before relying on size estimates. Box edges are not object surface measurements, so dimensions remain approximate. A single RGB image cannot reveal an object's weight.

## Build from source

Requires Flutter 3.44+, Android SDK, and an Android 9+ ARM64 target device. The bundled metric depth model adds about 95 MB to the app.

```powershell
flutter pub get
flutter build apk --release --target-platform android-arm64
```

APK output: `build/app/outputs/flutter-apk/app-release.apk`.

## Kaggle training workflow

`training/train_on_kaggle.ipynb` uses the Kaggle PASCAL VOC 2012 dataset (`gopalbhattrai/pascal-voc-2012-dataset`) and TensorFlow Lite Model Maker to fine-tune an EfficientDet-Lite0 detector. It creates a Python 3.9 environment because the pinned Model Maker dependency stack requires older ScaNN wheels, and installs `pycocotools` for the trainer's COCO evaluation callback. The notebook exports `object_detector.tflite` and labels after evaluation. Dataset terms and licensing must be followed.

A Kaggle API token was configured locally at `%USERPROFILE%\.kaggle\field_measure_kaggle_token.json`; that credential file is outside this repository. The VOC fine-tuning notebook was submitted, but no output model was verified. It is not part of the live depth pipeline. The installed app uses the upstream COCO detector and the separately pretrained metric depth model described below.

## Model provenance

The detector is Google MediaPipe EfficientDet-Lite0, pretrained on COCO 2017 and distributed under Apache-2.0. Its 80 categories cover common objects, not every possible object. The depth model is the Apache-2.0 LiteRT export of [Depth Anything V2 Metric VKITTI-Small](https://huggingface.co/litert-community/Depth-Anything-V2-Metric-VKITTI-Small), trained on Virtual KITTI 2 outdoor driving scenes and configured to output depth in metres. See [model details and limits](assets/depth/README.md).
