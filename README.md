# Field Measure Live

Flutter Android app for offline live object detection, with multi-object IDs and a CCTV-inspired overlay inside a portrait interface. The camera preview stays in landscape and in color. Camera frames are processed on the phone and are not uploaded.

## Install

Download the ARM64 APK from the [GitHub Releases page](https://github.com/Jether34/eyelid/releases). Install on an ARM64 Android phone running Android 9 or later and allow camera access.

## Live scan and measurement limits

The app uses the bundled MediaPipe EfficientDet-Lite0 model for common COCO categories. It detects multiple objects, labels their class, and shows distance and dimensions as estimates. It supports a one-time known-height/known-distance calibration to estimate camera focal scale. The remaining size estimate still uses class-average dimensions; it is not a direct measurement of arbitrary unknown objects. A metric depth sensor or known scene scale is needed for dependable distances and sizes. Camera pixels alone cannot determine weight.

## Build from source

Requires Flutter 3.44+, Android SDK, and an Android 9+ target device.

```powershell
flutter pub get
flutter build apk --release --target-platform android-arm64
```

APK output: `build/app/outputs/flutter-apk/app-release.apk`.

## Kaggle training workflow

`training/train_on_kaggle.ipynb` uses the Kaggle PASCAL VOC 2012 dataset (`gopalbhattrai/pascal-voc-2012-dataset`) and TensorFlow Lite Model Maker to fine-tune an EfficientDet-Lite0 detector. It creates a Python 3.9 environment because the pinned Model Maker dependency stack requires older ScaNN wheels. The notebook exports `object_detector.tflite` and labels after evaluation. Dataset terms and licensing must be followed.

A Kaggle API token was configured locally at `%USERPROFILE%\.kaggle\field_measure_kaggle_token.json`; that credential file is outside this repository. The Kaggle notebook has been submitted, but no trained TFLite artifact has been verified or integrated. The released app still uses the upstream COCO-pretrained detector. VOC training fine-tunes object labels; it does not train a model for metric depth, arbitrary object dimensions, or weight.

## Model provenance

The bundled detector is Google MediaPipe EfficientDet-Lite0, pretrained on COCO 2017 and distributed under Apache-2.0. Its 80 categories cover common objects, not every possible object.
