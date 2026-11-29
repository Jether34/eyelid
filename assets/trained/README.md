# Supplementary VOC detector

When the Kaggle run exports successfully, place its `object_detector.tflite`
here as `voc_object_detector.tflite`. The app loads it as a supplementary
MediaPipe Object Detector alongside the bundled COCO detector. Both models
receive the same landscape-oriented camera frames; overlapping predictions
are merged before tracking and display.

The Kaggle PASCAL VOC detector covers 20 categories. COCO remains enabled for
its broader category set, and the depth model remains a separate component.
