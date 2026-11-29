# Field Measure Live

Flutter Android app for offline live object detection with camera overlays inspired by the supplied CCTV image. It identifies multiple common COCO objects, assigns short-lived tracking IDs, draws green boxes and a red crossing line, and shows per-object estimated distance and dimensions. The app performs detection on the phone; it does not upload camera frames.

## Install

Download `FieldMeasure-Android-ARM64.apk` from the [GitHub Releases page](https://github.com/Jether34/eyelid/releases). Install on an ARM64 Android phone running Android 9 or later and allow camera access. Android may ask you to allow installation from your browser or file manager.

## Live scan

The app opens the rear camera in landscape mode. The bundled MediaPipe EfficientDet-Lite0 model recognizes common COCO categories offline. Tap a box to view its estimate, use **CALIBRATE** to enter a known object height and camera distance, and use the top controls to pause or switch cameras. Calibration is saved on the device.

Distances use the pinhole-camera relationship and an approximate typical height for each detected class. Calibration estimates camera focal scale; it does not establish the actual size of every unknown object. Therefore the on-screen distance and width/height values are estimates and can be substantially wrong when an object's size differs from its class average, is partly hidden, or is tilted relative to the camera. A supported depth sensor or a known-size reference in the scene is needed for dependable metric depth. Object weight cannot be determined from camera pixels and is not estimated.

## Build from source

Requires Flutter 3.44+, Android SDK, and Android API 28+ target device.

```powershell
flutter pub get
flutter build apk --release --target-platform android-arm64
```

APK output: `build/app/outputs/flutter-apk/app-release.apk`. For local installation with a connected device, use `flutter install`.

## Kaggle training workflow

`training/train_on_kaggle.ipynb` and `training/train_on_kaggle.py` provide a Kaggle-hosted fine-tuning workflow using the Kaggle PASCAL VOC 2012 dataset (`gopalbhattrai/pascal-voc-2012-dataset`) and TensorFlow Lite Model Maker. Run it in a Kaggle notebook with internet enabled and an appropriate GPU/runtime, review the dataset's license and Kaggle terms, then export the task-model `.tflite` artifact. This workflow fine-tunes the detector; it does not train a universal model for physical distance or mass.

The local Kaggle credentials were unavailable in this workspace, so no Kaggle dataset download or training run was performed here. The shipped detector remains the upstream COCO pretrained baseline. Kaggle training output must be integrated and evaluated separately before claiming it as the bundled model.

## Model provenance

The bundled detector is Google MediaPipe EfficientDet-Lite0, pretrained on COCO 2017 and distributed under Apache-2.0. It recognizes a fixed set of common object classes; it cannot identify literally every possible object. Model files are bundled with the app for offline inference.
