# Field Measure

A Flutter app that identifies common objects in a selected photo with an on-device MediaPipe detector. The model and runtime ship in the app, so inference works offline after installation. The bundled COCO EfficientDet-Lite0 model recognizes common categories; use the Kaggle workflow below to fine-tune an object detector for another dataset.

## Run the app

Requires Flutter 3.44 or newer. Android requires API 28 or newer. Windows and web targets are also configured.

```powershell
flutter pub get
flutter run -d windows
```

For Android, connect a device running Android 9 or newer, then run `flutter run`. The app uses the system image picker; it does not upload photos.

### Install on an Android phone

The ready-to-install ARM64 APK is `FieldMeasure-Android-ARM64.apk` in the project folder. Transfer it to an Android 9+ ARM64 phone, open it, and approve Android's “install unknown apps” prompt if shown. The APK is signed for sideload installation. Its bundled model works without a network connection after installation.

For the web build, the MediaPipe WebAssembly runtime is stored under `web/mediapipe/`, so detection does not need a CDN connection:

```powershell
flutter run -d chrome
```

The model asset lives under `assets/mediapipe/`. It was downloaded and SHA-256 verified by `dart run mediapipe_core:bundle_models`; the package pins the upstream artifact. If the declared model changes, rerun that command.

## Measurement limits

An image detector reports labels, confidence and pixel bounding boxes. A single uncalibrated 2D photo cannot reveal physical size or distance. To get estimates, choose an object with a known width and known distance, enter both values, and calibrate. Then keep the same camera, zoom and image resolution. For each later estimate, enter either the target's known width (to estimate distance) or its known distance (to estimate width). The pinhole-camera estimate is approximate and assumes the object's measured face is oriented toward the camera.

Weight cannot be inferred reliably from pixels. It needs a scale reading or a purpose-built model trained on examples paired with measured mass; this app does not display a guessed weight.

## Kaggle fine-tuning

`training/train_on_kaggle.ipynb` downloads the PASCAL VOC 2012 detection dataset from Kaggle using KaggleHub, splits its VOC annotations, fine-tunes EfficientDet-Lite0 with TensorFlow Lite Model Maker, evaluates on a validation split, and exports a TFLite Object Detector model with task metadata. Open the notebook in Kaggle, enable internet and a GPU, and use a Python 3.10 Kaggle environment (Model Maker pins an older TensorFlow stack). The dataset is publicly available as [`gopalbhattrai/pascal-voc-2012-dataset`](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset); follow its license and Kaggle's terms.

Download `object_detector.tflite` from the Kaggle notebook's Output panel. In the app, tap **Load trained model**, choose that file, then scan a photo. The selected model is kept in memory for the current app session; the bundled COCO detector remains the default after restart.

The Kaggle API Python package is installed on this PC, but this workspace did not contain a Kaggle credential file at `%USERPROFILE%\.kaggle\kaggle.json`, nor a `KAGGLE_*` environment variable. I therefore did not authenticate, download Kaggle data to this PC, or run training here. Kaggle notebooks authenticate through the user's Kaggle account.

## Model provenance

The default object detector is Google MediaPipe EfficientDet-Lite0, pretrained on COCO 2017 and distributed under Apache-2.0. It is a baseline model, not a model trained during this project. The Kaggle notebook is the reproducible training path for creating an app-loadable dataset-specific detector.
