import 'dart:async';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:mediapipe_vision/mediapipe_vision.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'metric_depth.dart';

const _lime = Color(0xFF48FF3B);
const _cyan = Color(0xFF32E4DD);
const _red = Color(0xFFFF3138);
const _hud = Color(0xE90A0B0D);

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  if (!kIsWeb) {
    await SystemChrome.setPreferredOrientations(const [
      DeviceOrientation.portraitUp,
      DeviceOrientation.portraitDown,
    ]);
    await SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge);
    SystemChrome.setSystemUIOverlayStyle(
      const SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: Brightness.light,
        systemNavigationBarColor: Color(0xFF080A0C),
        systemNavigationBarIconBrightness: Brightness.light,
      ),
    );
  }
  runApp(const FieldMeasureApp());
}

class FieldMeasureApp extends StatelessWidget {
  const FieldMeasureApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Field Measure Live',
    debugShowCheckedModeBanner: false,
    theme: ThemeData.dark(useMaterial3: true).copyWith(
      scaffoldBackgroundColor: Colors.black,
      colorScheme: ColorScheme.fromSeed(
        seedColor: _lime,
        brightness: Brightness.dark,
      ),
    ),
    home: const LiveMeasureScreen(),
  );
}

class LiveMeasureScreen extends StatefulWidget {
  const LiveMeasureScreen({super.key});

  @override
  State<LiveMeasureScreen> createState() => _LiveMeasureScreenState();
}

class _LiveMeasureScreenState extends State<LiveMeasureScreen>
    with WidgetsBindingObserver {
  CameraController? _camera;
  ObjectDetector? _detector;
  ObjectDetector? _trainedDetector;
  MetricDepthEstimator? _depthEstimator;
  StreamSubscription<ObjectDetectorResult>? _resultSubscription;
  StreamSubscription<ObjectDetectorResult>? _trainedResultSubscription;
  Timer? _clockTimer;
  Stopwatch? _frameClock;
  DateTime _now = DateTime.now();
  String? _error;
  bool _starting = true;
  bool _paused = false;
  final bool _acceptFrames = true;
  bool _processingFrame = false;
  bool _depthProcessing = false;
  String? _depthModelError;
  int _lastSubmittedMs = -1;
  int _lastTrainedSubmittedMs = -10000;
  int _lastDepthSubmittedMs = -10000;
  int _frameWidth = 640;
  int _frameHeight = 480;
  int _rotationDegrees = 0;
  int _landscapePreviewQuarterTurns = 3;
  int _nextTrackId = 1;
  int _selectedTrackId = -1;
  int _entered = 0;
  int _exited = 0;
  double? _focalFraction;
  List<_ObjectTrack> _tracks = <_ObjectTrack>[];
  Map<int, double> _depthMetersById = <int, double>{};
  final Map<int, ObjectDetectorResult> _cocoResultsByTimestamp = {};
  final Map<int, ObjectDetectorResult> _trainedResultsByTimestamp = {};
  String? _lastFusionKey;

  static const _calibrationKey = 'camera_focal_fraction_v1';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _clockTimer = Timer.periodic(const Duration(seconds: 1), (_) {
      if (mounted) setState(() => _now = DateTime.now());
    });
    unawaited(_initialize());
  }

  Future<void> _initialize() async {
    if (!mounted) return;
    setState(() {
      _starting = true;
      _error = null;
    });
    try {
      final prefs = await SharedPreferences.getInstance();
      _focalFraction ??= prefs.getDouble(_calibrationKey);

      if (_detector == null) {
        _detector = await ObjectDetector.create(
          ObjectDetectorOptions(
            model: VisionModels.objectDetector,
            runningMode: RunningMode.liveStream,
            scoreThreshold: 0.35,
            maxResults: 20,
          ),
        );
        _resultSubscription = _detector!.results.listen(
          _onCocoResult,
          onError: (Object error) {
            if (mounted) setState(() => _error = 'Detector error: $error');
          },
        );
      }

      if (_trainedDetector == null) {
        try {
          final trainedAsset = await rootBundle.load(
            'assets/trained/voc_object_detector.tflite',
          );
          final trainedBytes = trainedAsset.buffer.asUint8List(
            trainedAsset.offsetInBytes,
            trainedAsset.lengthInBytes,
          );
          _trainedDetector = await ObjectDetector.create(
            ObjectDetectorOptions(
              modelBytes: trainedBytes,
              runningMode: RunningMode.liveStream,
              scoreThreshold: 0.35,
              maxResults: 20,
            ),
          );
          _trainedResultSubscription = _trainedDetector!.results.listen(
            _onTrainedResult,
            onError: (Object error) =>
                debugPrint('Supplementary VOC detector error: $error'),
          );
        } catch (error) {
          // The COCO detector remains available until a trained asset is added.
          debugPrint('Supplementary VOC detector not loaded: $error');
        }
      }

      if (_depthEstimator == null && _depthModelError == null) {
        try {
          _depthEstimator = await MetricDepthEstimator.load();
        } catch (error) {
          _depthModelError = error.toString();
          debugPrint('Metric depth unavailable: $error');
        }
      }

      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw StateError('No camera was found on this device.');
      }
      final selectedCamera = cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      _landscapePreviewQuarterTurns =
          ((360 - selectedCamera.sensorOrientation) % 360) ~/ 90;
      final controller = CameraController(
        selectedCamera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      _camera = controller;
      await controller.initialize();
      // Keep the platform camera aligned with the portrait-locked app. The
      // preview is explicitly rotated into its landscape panel below.
      await controller.lockCaptureOrientation(DeviceOrientation.portraitUp);
      if (!mounted) return;
      await controller.startImageStream(_onCameraFrame);
      _frameClock ??= Stopwatch()..start();
      setState(() => _starting = false);
    } catch (error) {
      if (mounted) {
        setState(() {
          _starting = false;
          _error = _cameraError(error);
        });
      }
    }
  }

  String _cameraError(Object error) {
    if (error is CameraException &&
        (error.code == 'CameraAccessDenied' ||
            error.code == 'CameraAccessDeniedWithoutPrompt')) {
      return 'Camera access is off. Allow camera permission in Android Settings, then tap retry.';
    }
    return 'Could not start the camera: $error';
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      unawaited(_stopCamera());
    } else if (state == AppLifecycleState.resumed && _camera == null) {
      unawaited(_initialize());
    }
  }

  Future<void> _stopCamera() async {
    final controller = _camera;
    _camera = null;
    if (controller != null) {
      try {
        if (controller.value.isStreamingImages) {
          await controller.stopImageStream();
        }
      } catch (_) {}
      await controller.dispose();
    }
  }

  int _streamRotation(CameraController controller, CameraImage image) {
    if (image.width >= image.height) return 0;
    // Some Android cameras deliver image-stream buffers in portrait order.
    // Rotate those back to the same sensor-native landscape frame used by the
    // explicitly rotated preview.
    return (360 - controller.description.sensorOrientation) % 360;
  }

  void _onCameraFrame(CameraImage image) {
    if (!_acceptFrames || _paused || _processingFrame || _detector == null) {
      return;
    }
    final clock = _frameClock;
    if (clock == null) return;
    final elapsed = clock.elapsedMilliseconds;
    if (elapsed - _lastSubmittedMs < 110) return;
    final timestamp = math.max(elapsed, _lastSubmittedMs + 1);
    _processingFrame = true;
    _lastSubmittedMs = timestamp;
    _frameWidth = image.width;
    _frameHeight = image.height;
    final controller = _camera;
    if (controller == null) {
      _processingFrame = false;
      return;
    }
    _rotationDegrees = _streamRotation(controller, image);
    try {
      final pixels = _toRgba(image);
      if (_depthModelError == null &&
          !_depthProcessing &&
          elapsed - _lastDepthSubmittedMs >= 700) {
        _lastDepthSubmittedMs = elapsed;
        unawaited(
          _estimateDepth(pixels, image.width, image.height, _rotationDegrees),
        );
      }
      final visionImage = VisionImage.fromPixels(
        pixels: pixels,
        width: image.width,
        height: image.height,
        format: VisionPixelFormat.rgba,
      );
      _detector!.detectAsync(
        visionImage,
        timestampMilliseconds: timestamp,
        rotationDegrees: _rotationDegrees,
      );
      if (_trainedDetector != null &&
          timestamp - _lastTrainedSubmittedMs >= 500) {
        _lastTrainedSubmittedMs = timestamp;
        _trainedDetector!.detectAsync(
          visionImage,
          timestampMilliseconds: timestamp,
          rotationDegrees: _rotationDegrees,
        );
      }
    } catch (error) {
      if (mounted) {
        setState(() => _error = 'Could not read camera frame: $error');
      }
    } finally {
      _processingFrame = false;
    }
  }

  Uint8List _toRgba(CameraImage image) {
    if (image.planes.length < 3) {
      throw UnsupportedError(
        'This camera did not provide YUV420 image planes.',
      );
    }
    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final yBytes = yPlane.bytes;
    final uBytes = uPlane.bytes;
    final vBytes = vPlane.bytes;
    final yStride = yPlane.bytesPerRow;
    final uStride = uPlane.bytesPerRow;
    final vStride = vPlane.bytesPerRow;
    final yPixelStride = yPlane.bytesPerPixel ?? 1;
    final uPixelStride = uPlane.bytesPerPixel ?? 1;
    final vPixelStride = vPlane.bytesPerPixel ?? 1;
    final rgba = Uint8List(image.width * image.height * 4);
    var output = 0;
    for (var row = 0; row < image.height; row++) {
      final yRow = row * yStride;
      final uvRow = (row >> 1);
      for (var column = 0; column < image.width; column++) {
        final y = yBytes[yRow + column * yPixelStride];
        final uvColumn = column >> 1;
        final u = uBytes[uvRow * uStride + uvColumn * uPixelStride] - 128;
        final v = vBytes[uvRow * vStride + uvColumn * vPixelStride] - 128;
        final c = math.max(0, y - 16);
        rgba[output++] = ((298 * c + 409 * v + 128) >> 8).clamp(0, 255).toInt();
        rgba[output++] = ((298 * c - 100 * u - 208 * v + 128) >> 8)
            .clamp(0, 255)
            .toInt();
        rgba[output++] = ((298 * c + 516 * u + 128) >> 8).clamp(0, 255).toInt();
        rgba[output++] = 255;
      }
    }
    return rgba;
  }

  Future<void> _estimateDepth(
    Uint8List rgba,
    int width,
    int height,
    int rotationDegrees,
  ) async {
    final estimator = _depthEstimator;
    if (estimator == null || _tracks.isEmpty) return;
    _depthProcessing = true;
    try {
      final depth = await estimator.predict(
        rgba,
        width,
        height,
        rotationDegrees: rotationDegrees,
      );
      if (!mounted) return;
      final estimates = <int, double>{};
      final depthWidth = rotationDegrees == 90 || rotationDegrees == 270
          ? height
          : width;
      final depthHeight = rotationDegrees == 90 || rotationDegrees == 270
          ? width
          : height;
      for (final track in _tracks.where((item) => item.missedFrames == 0)) {
        final distance = _medianTrackDepth(
          depth,
          track.box,
          depthWidth,
          depthHeight,
        );
        if (distance != null) estimates[track.id] = distance;
      }
      setState(() => _depthMetersById = estimates);
    } catch (error) {
      if (mounted && _depthModelError == null) {
        _depthEstimator = null;
        unawaited(estimator.close());
        setState(() => _depthModelError = error.toString());
      }
    } finally {
      _depthProcessing = false;
    }
  }

  double? _medianTrackDepth(
    Float32List depth,
    Rect box,
    int frameWidth,
    int frameHeight,
  ) {
    final side = math.min(frameWidth, frameHeight).toDouble();
    final cropLeft = (frameWidth - side) / 2;
    final cropTop = (frameHeight - side) / 2;
    final left = math.max(box.left + box.width * 0.2, cropLeft);
    final right = math.min(box.right - box.width * 0.2, cropLeft + side);
    final top = math.max(box.top + box.height * 0.2, cropTop);
    final bottom = math.min(box.bottom - box.height * 0.2, cropTop + side);
    if (right <= left || bottom <= top) return null;

    final samples = <double>[];
    for (var row = 0; row < 8; row++) {
      final y =
          (top + (bottom - top) * (row + 0.5) / 8 - cropTop) /
          side *
          metricDepthSide;
      final yi = y.round().clamp(0, metricDepthSide - 1);
      for (var column = 0; column < 8; column++) {
        final x =
            (left + (right - left) * (column + 0.5) / 8 - cropLeft) /
            side *
            metricDepthSide;
        final xi = x.round().clamp(0, metricDepthSide - 1);
        final value = depth[yi * metricDepthSide + xi];
        if (value.isFinite && value >= 0.2 && value <= 80) {
          samples.add(value);
        }
      }
    }
    if (samples.isEmpty) return null;
    samples.sort();
    return samples[samples.length ~/ 2];
  }

  void _onCocoResult(ObjectDetectorResult result) {
    _storeResult(_cocoResultsByTimestamp, result);
    _refreshFusedResults();
  }

  void _onTrainedResult(ObjectDetectorResult result) {
    _storeResult(_trainedResultsByTimestamp, result);
    _refreshFusedResults();
  }

  void _storeResult(
    Map<int, ObjectDetectorResult> results,
    ObjectDetectorResult result,
  ) {
    final timestamp = result.timestampMilliseconds;
    if (timestamp == null) return;
    results[timestamp] = result;
    while (results.length > 12) {
      results.remove(results.keys.reduce(math.min));
    }
    final newestTimestamp = <int>[
      ..._cocoResultsByTimestamp.keys,
      ..._trainedResultsByTimestamp.keys,
    ].fold<int>(timestamp, math.max);
    _cocoResultsByTimestamp.removeWhere(
      (time, _) => time < newestTimestamp - 1500,
    );
    _trainedResultsByTimestamp.removeWhere(
      (time, _) => time < newestTimestamp - 1500,
    );
  }

  void _refreshFusedResults() {
    if (_cocoResultsByTimestamp.isEmpty && _trainedResultsByTimestamp.isEmpty) {
      return;
    }

    ObjectDetectorResult? bestCoco;
    ObjectDetectorResult? bestTrained;
    var bestPairTimestamp = -1;
    var bestPairDifference = 1 << 30;
    for (final coco in _cocoResultsByTimestamp.values) {
      final cocoTimestamp = coco.timestampMilliseconds!;
      for (final trained in _trainedResultsByTimestamp.values) {
        final trainedTimestamp = trained.timestampMilliseconds!;
        final difference = (cocoTimestamp - trainedTimestamp).abs();
        final pairTimestamp = math.min(cocoTimestamp, trainedTimestamp);
        if (difference <= 250 &&
            (pairTimestamp > bestPairTimestamp ||
                (pairTimestamp == bestPairTimestamp &&
                    difference < bestPairDifference))) {
          bestCoco = coco;
          bestTrained = trained;
          bestPairTimestamp = pairTimestamp;
          bestPairDifference = difference;
        }
      }
    }

    final latestCoco = _cocoResultsByTimestamp.values.isEmpty
        ? null
        : _cocoResultsByTimestamp.values.reduce(
            (a, b) =>
                a.timestampMilliseconds! > b.timestampMilliseconds! ? a : b,
          );
    final latestTrained = _trainedResultsByTimestamp.values.isEmpty
        ? null
        : _trainedResultsByTimestamp.values.reduce(
            (a, b) =>
                a.timestampMilliseconds! > b.timestampMilliseconds! ? a : b,
          );
    final isPair = bestCoco != null && bestTrained != null;
    final coco = isPair
        ? bestCoco
        : latestTrained == null ||
              (latestCoco != null &&
                  latestCoco.timestampMilliseconds! >=
                      latestTrained.timestampMilliseconds!)
        ? latestCoco
        : null;
    final trained = isPair
        ? bestTrained
        : latestCoco == null ||
              (latestTrained != null &&
                  latestTrained.timestampMilliseconds! >
                      latestCoco.timestampMilliseconds!)
        ? latestTrained
        : null;
    if (coco == null && trained == null) return;

    final cocoTimestamp = coco?.timestampMilliseconds ?? -1;
    final trainedTimestamp = trained?.timestampMilliseconds ?? -1;
    final key = isPair
        ? 'coco:$cocoTimestamp:trained:$trainedTimestamp'
        : coco != null
        ? 'coco:$cocoTimestamp'
        : 'trained:$trainedTimestamp';
    if (_lastFusionKey == key) return;
    _lastFusionKey = key;

    final fused = <_DetectionCandidate>[];
    if (isPair) {
      fused.addAll(_candidatesFrom(coco!, isTrained: false));
      for (final candidate in _candidatesFrom(trained!, isTrained: true)) {
        var matchIndex = -1;
        var bestOverlap = 0.48;
        for (var i = 0; i < fused.length; i++) {
          final overlap = _intersectionOverUnion(fused[i].box, candidate.box);
          if (overlap > bestOverlap) {
            bestOverlap = overlap;
            matchIndex = i;
          }
        }
        if (matchIndex < 0) {
          fused.add(candidate);
          continue;
        }

        final existing = fused[matchIndex];
        if (existing.label == candidate.label ||
            (candidate.isTrained &&
                candidate.confidence >= existing.confidence + 0.08)) {
          fused[matchIndex] = candidate.confidence >= existing.confidence
              ? candidate
              : existing;
        }
      }
    } else if (cocoTimestamp >= trainedTimestamp && coco != null) {
      fused.addAll(_candidatesFrom(coco, isTrained: false));
    } else if (trained != null) {
      fused.addAll(_candidatesFrom(trained, isTrained: true));
    }
    _updateTracks(fused);
  }

  List<_DetectionCandidate> _candidatesFrom(
    ObjectDetectorResult result, {
    required bool isTrained,
  }) => [
    for (final detection in result.detections)
      if (detection.categories.isNotEmpty)
        _DetectionCandidate(
          box: Rect.fromLTWH(
            detection.boundingBox.left.toDouble(),
            detection.boundingBox.top.toDouble(),
            detection.boundingBox.width.toDouble(),
            detection.boundingBox.height.toDouble(),
          ),
          label: _canonicalLabel(
            detection.categories.first.categoryName?.toLowerCase() ?? 'object',
          ),
          confidence: detection.categories.first.score,
          isTrained: isTrained,
        ),
  ];

  String _canonicalLabel(String label) => switch (label.replaceAll(' ', '')) {
    'aeroplane' => 'airplane',
    'diningtable' => 'dining table',
    'motorbike' => 'motorcycle',
    'pottedplant' => 'potted plant',
    'sofa' => 'couch',
    'tvmonitor' => 'tv',
    _ => label,
  };

  void _updateTracks(List<_DetectionCandidate> detections) {
    final oldTracks = [..._tracks];
    final usedIds = <int>{};
    final updated = <_ObjectTrack>[];
    final sortedDetections = [...detections]
      ..sort((a, b) => b.confidence.compareTo(a.confidence));

    for (final candidate in sortedDetections) {
      final label = candidate.label;
      final box = candidate.box;
      _ObjectTrack? match;
      var bestIou = 0.18;
      for (final candidate in oldTracks) {
        if (usedIds.contains(candidate.id) || candidate.label != label) {
          continue;
        }
        final overlap = _intersectionOverUnion(candidate.box, box);
        if (overlap > bestIou) {
          bestIou = overlap;
          match = candidate;
        }
      }
      if (match == null) {
        match = _ObjectTrack(
          id: _nextTrackId++,
          label: label,
          box: box,
          confidence: candidate.confidence,
          previousLineY: _displayRect(box).center.dy / _displayHeight,
        );
      } else {
        final lineY = _displayRect(box).center.dy / _displayHeight;
        final previousY = match.previousLineY;
        if (previousY != null && previousY < 0.62 && lineY >= 0.62) {
          if (label == 'person') _entered++;
        } else if (previousY != null && previousY >= 0.62 && lineY < 0.62) {
          if (label == 'person') _exited++;
        }
        match
          ..box = box
          ..confidence = candidate.confidence
          ..missedFrames = 0
          ..previousLineY = lineY;
      }
      usedIds.add(match.id);
      updated.add(match);
    }

    for (final track in oldTracks) {
      if (usedIds.contains(track.id)) continue;
      track.missedFrames++;
      if (track.missedFrames <= 4) updated.add(track);
    }
    if (!mounted) return;
    setState(() => _tracks = updated);
  }

  double get _displayWidth => _rotationDegrees == 90 || _rotationDegrees == 270
      ? _frameHeight.toDouble()
      : _frameWidth.toDouble();

  double get _displayHeight => _rotationDegrees == 90 || _rotationDegrees == 270
      ? _frameWidth.toDouble()
      : _frameHeight.toDouble();

  Rect _displayRect(Rect rect) {
    // MediaPipe applies rotationDegrees before inference and returns boxes in
    // the rotated display orientation, so rotating its boxes again misaligns
    // the overlay with CameraPreview.
    return rect;
  }

  double _intersectionOverUnion(Rect a, Rect b) {
    final intersection = a.intersect(b);
    if (intersection.isEmpty) return 0;
    final intersectionArea = intersection.width * intersection.height;
    final unionArea =
        a.width * a.height + b.width * b.height - intersectionArea;
    return unionArea <= 0 ? 0 : intersectionArea / unionArea;
  }

  _ObjectTrack? get _selectedTrack {
    for (final track in _tracks) {
      if (track.id == _selectedTrackId && track.missedFrames == 0) return track;
    }
    return null;
  }

  _ObjectDimensions _dimensionsFor(String label) =>
      _dimensions[label] ?? const _ObjectDimensions(0.45, 0.35);

  _ObjectMeasurement _measure(_ObjectTrack track) {
    final box = _displayRect(track.box);
    final distance = _depthMetersById[track.id];
    if (box.height <= 0 || distance == null) {
      return const _ObjectMeasurement(null, null, null);
    }
    if (_focalFraction == null) {
      return _ObjectMeasurement(distance, null, null);
    }
    final focal = _displayWidth * _focalFraction!;
    if (focal <= 0) return _ObjectMeasurement(distance, null, null);
    final width = (box.width * distance / focal).clamp(0.01, 30.0);
    final height = (box.height * distance / focal).clamp(0.01, 30.0);
    return _ObjectMeasurement(distance, width, height);
  }

  Future<void> _calibrate() async {
    final track =
        _selectedTrack ??
        _tracks.where((item) => item.missedFrames == 0).firstOrNull;
    if (track == null) {
      _showMessage('Point the camera at an object before calibrating.');
      return;
    }
    final sizeController = TextEditingController(
      text: _dimensionsFor(track.label).height.toStringAsFixed(2),
    );
    final distanceController = TextEditingController(text: '2.0');
    final values = await showDialog<(double, double)>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text('Calibrate ${track.label}'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Text(
              'Measure a visible object once. This camera scale is saved on this device and used for every live detection.',
            ),
            const SizedBox(height: 14),
            TextField(
              controller: sizeController,
              keyboardType: const TextInputType.numberWithOptions(
                decimal: true,
              ),
              decoration: const InputDecoration(
                labelText: 'Known object height',
                suffixText: 'm',
              ),
            ),
            TextField(
              controller: distanceController,
              keyboardType: const TextInputType.numberWithOptions(
                decimal: true,
              ),
              decoration: const InputDecoration(
                labelText: 'Camera to object distance',
                suffixText: 'm',
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () {
              final knownHeight = double.tryParse(sizeController.text);
              final knownDistance = double.tryParse(distanceController.text);
              if (knownHeight == null ||
                  knownDistance == null ||
                  knownHeight <= 0 ||
                  knownDistance <= 0) {
                return;
              }
              Navigator.pop(context, (knownHeight, knownDistance));
            },
            child: const Text('Save calibration'),
          ),
        ],
      ),
    );
    sizeController.dispose();
    distanceController.dispose();
    if (values == null || !mounted) return;
    final orientedBox = _displayRect(track.box);
    if (orientedBox.height <= 0 || _displayWidth <= 0) return;
    final focalPixels = orientedBox.height * values.$2 / values.$1;
    _focalFraction = focalPixels / _displayWidth;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setDouble(_calibrationKey, _focalFraction!);
    if (mounted) setState(() {});
  }

  Future<void> _switchCamera() async {
    final current = _camera;
    if (current == null) return;
    final cameras = await availableCameras();
    final next = cameras.firstWhere(
      (camera) => camera.lensDirection != current.description.lensDirection,
      orElse: () => current.description,
    );
    if (next.name == current.description.name) return;
    setState(() => _starting = true);
    await _stopCamera();
    try {
      final controller = CameraController(
        next,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      _camera = controller;
      await controller.initialize();
      await controller.lockCaptureOrientation(DeviceOrientation.landscapeLeft);
      await controller.startImageStream(_onCameraFrame);
      if (mounted) setState(() => _starting = false);
    } catch (error) {
      if (mounted) {
        setState(() {
          _starting = false;
          _error = _cameraError(error);
        });
      }
    }
  }

  void _showMessage(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(message), duration: const Duration(seconds: 2)),
    );
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _clockTimer?.cancel();
    unawaited(_resultSubscription?.cancel());
    unawaited(_trainedResultSubscription?.cancel());
    unawaited(_stopCamera());
    unawaited(_detector?.dispose());
    unawaited(_trainedDetector?.dispose());
    unawaited(_depthEstimator?.close());
    if (!kIsWeb) {
      unawaited(
        SystemChrome.setPreferredOrientations(DeviceOrientation.values),
      );
      unawaited(SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge));
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _camera;
    final activeTracks =
        _tracks.where((track) => track.missedFrames == 0).toList()
          ..sort((a, b) => a.id.compareTo(b.id));
    final people = activeTracks
        .where((track) => track.label == 'person')
        .length;
    final aspectRatio = controller?.value.isInitialized == true
        ? math.max(
            controller!.value.aspectRatio,
            1 / controller.value.aspectRatio,
          )
        : 4 / 3;

    return Scaffold(
      backgroundColor: const Color(0xFF080A0C),
      body: SafeArea(
        child: Stack(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(14, 8, 14, 12),
              child: Column(
                children: [
                  _buildHeader(),
                  const SizedBox(height: 12),
                  AspectRatio(
                    aspectRatio: aspectRatio,
                    child: _buildCameraPanel(controller, activeTracks),
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      Expanded(
                        child: _metricTile(
                          'OBJECTS',
                          '${activeTracks.length}',
                          _lime,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(child: _metricTile('PEOPLE', '$people', _cyan)),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _metricTile(
                          'CROSSINGS',
                          '$_entered / $_exited',
                          Colors.white,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      const Expanded(
                        child: Text(
                          'LIVE OBJECTS',
                          style: TextStyle(
                            color: Colors.white,
                            fontSize: 14,
                            fontWeight: FontWeight.w800,
                            letterSpacing: 0.8,
                          ),
                        ),
                      ),
                      Text(
                        'OFFLINE  /  ESTIMATES',
                        style: TextStyle(
                          color: _focalFraction == null
                              ? Colors.amberAccent
                              : _cyan,
                          fontSize: 10,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 4),
                  Expanded(child: _buildObjectList(activeTracks)),
                  const SizedBox(height: 8),
                  _buildActions(),
                ],
              ),
            ),
            if (_error != null && !_starting)
              Positioned.fill(
                child: ColoredBox(
                  color: const Color(0xCC080A0C),
                  child: _buildError(),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader() => Row(
    children: [
      Container(
        width: 40,
        height: 40,
        decoration: BoxDecoration(
          color: const Color(0xFF17291B),
          borderRadius: BorderRadius.circular(12),
        ),
        child: const Icon(Icons.center_focus_strong, color: _lime, size: 23),
      ),
      const SizedBox(width: 10),
      const Expanded(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'FIELD MEASURE',
              style: TextStyle(
                color: Colors.white,
                fontSize: 16,
                fontWeight: FontWeight.w900,
                letterSpacing: 0.7,
              ),
            ),
            SizedBox(height: 2),
            Text(
              'LIVE CAMERA  /  ON-DEVICE DETECTION',
              style: TextStyle(
                color: Colors.white60,
                fontSize: 9,
                letterSpacing: 0.4,
              ),
            ),
          ],
        ),
      ),
      Text(
        _dateTimeString(_now).substring(11),
        style: const TextStyle(
          color: _lime,
          fontSize: 12,
          fontFeatures: [FontFeature.tabularFigures()],
          fontWeight: FontWeight.w700,
        ),
      ),
    ],
  );

  Widget _buildCameraPanel(
    CameraController? controller,
    List<_ObjectTrack> activeTracks,
  ) => ClipRRect(
    borderRadius: BorderRadius.circular(14),
    child: ColoredBox(
      color: const Color(0xFF171A1D),
      child: Stack(
        fit: StackFit.expand,
        children: [
          if (controller?.value.isInitialized == true)
            RotatedBox(
              quarterTurns: _landscapePreviewQuarterTurns,
              child: CameraPreview(controller!),
            )
          else
            const Center(
              child: Icon(Icons.videocam, color: Colors.white24, size: 40),
            ),
          if (controller?.value.isInitialized == true)
            _DetectionOverlay(
              tracks: activeTracks,
              selectedId: _selectedTrackId,
              rotation: 0,
              frameWidth: _displayWidth.round(),
              frameHeight: _displayHeight.round(),
              focalFraction: _focalFraction,
              depthMetersById: _depthMetersById,
              onTap: _selectTrackAt,
            ),
          Positioned(
            left: 9,
            top: 9,
            child: _cameraBadge(
              Icons.circle,
              _paused ? 'PAUSED' : 'LIVE  /  COLOR',
              _paused ? Colors.amber : _lime,
            ),
          ),
          Positioned(
            right: 9,
            top: 9,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                _cameraBadge(Icons.wifi_off, 'OFFLINE', Colors.white),
                const SizedBox(height: 5),
                _cameraBadge(
                  Icons.layers,
                  _trainedDetector == null ? 'COCO DETECTOR' : 'COCO + VOC',
                  _trainedDetector == null ? _cyan : _lime,
                ),
                const SizedBox(height: 5),
                _cameraBadge(
                  Icons.straighten,
                  _depthModelError != null
                      ? 'DEPTH UNAVAILABLE'
                      : _depthEstimator == null
                      ? 'DEPTH LOADING'
                      : 'METRIC DEPTH  /  OUTDOOR',
                  _depthModelError != null
                      ? _red
                      : _depthEstimator == null
                      ? Colors.amber
                      : _lime,
                ),
                if (_focalFraction == null)
                  Padding(
                    padding: const EdgeInsets.only(top: 4),
                    child: _cameraBadge(
                      Icons.tune,
                      'CALIBRATE FOR SIZE',
                      _cyan,
                    ),
                  ),
              ],
            ),
          ),
          if (_starting)
            const Center(
              child: CircularProgressIndicator(color: _lime, strokeWidth: 2.4),
            ),
        ],
      ),
    ),
  );

  Widget _cameraBadge(IconData icon, String label, Color color) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
    decoration: BoxDecoration(
      color: _hud,
      borderRadius: BorderRadius.circular(6),
    ),
    child: Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(icon, size: 9, color: color),
        const SizedBox(width: 5),
        Text(
          label,
          style: TextStyle(
            color: color,
            fontSize: 9,
            fontWeight: FontWeight.w800,
            letterSpacing: 0.35,
          ),
        ),
      ],
    ),
  );

  Widget _metricTile(String label, String value, Color color) => Container(
    height: 54,
    padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 7),
    decoration: BoxDecoration(
      color: const Color(0xFF14171A),
      borderRadius: BorderRadius.circular(10),
      border: Border.all(color: Colors.white10),
    ),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Text(
          label,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(
            color: Colors.white54,
            fontSize: 8,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.6,
          ),
        ),
        const SizedBox(height: 3),
        Text(
          value,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: color,
            fontSize: 15,
            fontWeight: FontWeight.w800,
          ),
        ),
      ],
    ),
  );

  Widget _buildObjectList(List<_ObjectTrack> activeTracks) {
    if (activeTracks.isEmpty) {
      return Center(
        child: Text(
          _starting
              ? 'Starting camera and offline model...'
              : 'Point the camera at an object',
          style: const TextStyle(color: Colors.white54, fontSize: 12),
        ),
      );
    }
    return ListView.separated(
      padding: const EdgeInsets.only(top: 3, bottom: 4),
      itemCount: activeTracks.length,
      separatorBuilder: (_, _) => const SizedBox(height: 6),
      itemBuilder: (context, index) {
        final track = activeTracks[index];
        final selected = track.id == _selectedTrackId;
        final measurement = _measure(track);
        return Material(
          color: selected ? const Color(0xFF18251A) : const Color(0xFF14171A),
          borderRadius: BorderRadius.circular(10),
          child: InkWell(
            borderRadius: BorderRadius.circular(10),
            onTap: () => setState(() => _selectedTrackId = track.id),
            child: Container(
              constraints: const BoxConstraints(minHeight: 66),
              padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 9),
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(10),
                border: Border.all(
                  color: selected
                      ? _lime.withValues(alpha: 0.65)
                      : Colors.white10,
                ),
              ),
              child: Row(
                children: [
                  Container(
                    width: 35,
                    height: 35,
                    decoration: BoxDecoration(
                      color: selected
                          ? _lime.withValues(alpha: 0.12)
                          : Colors.white.withValues(alpha: 0.06),
                      borderRadius: BorderRadius.circular(9),
                    ),
                    child: Center(
                      child: Text(
                        track.id.toString().padLeft(2, '0'),
                        style: TextStyle(
                          color: selected ? _lime : Colors.white70,
                          fontSize: 11,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        Text(
                          track.label.toUpperCase(),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: selected ? _lime : Colors.white,
                            fontSize: 12,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          '${(track.confidence * 100).round()}% confidence  |  ESTIMATED',
                          style: const TextStyle(
                            color: Colors.white54,
                            fontSize: 9,
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 8),
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Text(
                        '${_formatDistance(measurement.distance)} est.',
                        style: const TextStyle(
                          color: _cyan,
                          fontSize: 11,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                      const SizedBox(height: 3),
                      Text(
                        '${_formatDimension(measurement.width)} x ${_formatDimension(measurement.height)}',
                        style: const TextStyle(
                          color: Colors.white70,
                          fontSize: 9,
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildActions() => Row(
    children: [
      Expanded(
        child: FilledButton.icon(
          onPressed: _calibrate,
          icon: const Icon(Icons.straighten, size: 17),
          label: Text(_focalFraction == null ? 'CALIBRATE' : 'RECALIBRATE'),
          style: FilledButton.styleFrom(
            backgroundColor: const Color(0xFF24442A),
            foregroundColor: _lime,
            minimumSize: const Size.fromHeight(46),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
            ),
          ),
        ),
      ),
      const SizedBox(width: 8),
      Expanded(
        child: OutlinedButton.icon(
          onPressed: () => setState(() => _paused = !_paused),
          icon: Icon(_paused ? Icons.play_arrow : Icons.pause, size: 17),
          label: Text(_paused ? 'RESUME' : 'PAUSE'),
          style: OutlinedButton.styleFrom(
            foregroundColor: Colors.white,
            minimumSize: const Size.fromHeight(46),
            side: const BorderSide(color: Colors.white24),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
            ),
          ),
        ),
      ),
      const SizedBox(width: 8),
      SizedBox(
        width: 48,
        height: 46,
        child: IconButton.filledTonal(
          tooltip: 'Switch camera',
          onPressed: _switchCamera,
          icon: const Icon(Icons.flip_camera_android, size: 19),
          style: IconButton.styleFrom(
            backgroundColor: const Color(0xFF1D2226),
            foregroundColor: Colors.white,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
            ),
          ),
        ),
      ),
    ],
  );

  Widget _buildError() => Center(
    child: Container(
      constraints: const BoxConstraints(maxWidth: 430),
      padding: const EdgeInsets.all(20),
      margin: const EdgeInsets.all(24),
      decoration: BoxDecoration(
        color: _hud,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(Icons.videocam_off, color: _red, size: 30),
          const SizedBox(height: 10),
          Text(_error!, textAlign: TextAlign.center),
          const SizedBox(height: 12),
          FilledButton(onPressed: _initialize, child: const Text('Retry')),
        ],
      ),
    ),
  );

  void _selectTrackAt(Offset tap, Size size) {
    final sourceWidth = _displayWidth;
    final sourceHeight = _displayHeight;
    if (sourceWidth <= 0 || sourceHeight <= 0) return;
    final scale = math.max(
      size.width / sourceWidth,
      size.height / sourceHeight,
    );
    final dx = (size.width - sourceWidth * scale) / 2;
    final dy = (size.height - sourceHeight * scale) / 2;
    final sourcePoint = Offset((tap.dx - dx) / scale, (tap.dy - dy) / scale);
    _ObjectTrack? nearest;
    var smallest = double.infinity;
    for (final track in _tracks.where((item) => item.missedFrames == 0)) {
      final rect = _displayRect(track.box);
      if (rect.contains(sourcePoint)) {
        final area = rect.width * rect.height;
        if (area < smallest) {
          smallest = area;
          nearest = track;
        }
      }
    }
    if (nearest != null) setState(() => _selectedTrackId = nearest!.id);
  }

  String _formatDistance(double? distance) =>
      distance == null ? '--' : '${distance.toStringAsFixed(1)} m';

  String _formatDimension(double? dimension) =>
      dimension == null ? '--' : '${dimension.toStringAsFixed(2)} m';
}

class _DetectionOverlay extends StatelessWidget {
  const _DetectionOverlay({
    required this.tracks,
    required this.selectedId,
    required this.rotation,
    required this.frameWidth,
    required this.frameHeight,
    required this.focalFraction,
    required this.depthMetersById,
    required this.onTap,
  });

  final List<_ObjectTrack> tracks;
  final int selectedId;
  final int rotation;
  final int frameWidth;
  final int frameHeight;
  final double? focalFraction;
  final Map<int, double> depthMetersById;
  final void Function(Offset position, Size size) onTap;

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, constraints) {
      final size = Size(constraints.maxWidth, constraints.maxHeight);
      return GestureDetector(
        behavior: HitTestBehavior.translucent,
        onTapDown: (details) => onTap(details.localPosition, size),
        child: CustomPaint(
          size: size,
          painter: _DetectionPainter(
            tracks: tracks,
            selectedId: selectedId,
            rotation: rotation,
            frameWidth: frameWidth,
            frameHeight: frameHeight,
            focalFraction: focalFraction,
            depthMetersById: depthMetersById,
          ),
        ),
      );
    },
  );
}

class _DetectionPainter extends CustomPainter {
  _DetectionPainter({
    required this.tracks,
    required this.selectedId,
    required this.rotation,
    required this.frameWidth,
    required this.frameHeight,
    required this.focalFraction,
    required this.depthMetersById,
  });

  final List<_ObjectTrack> tracks;
  final int selectedId;
  final int rotation;
  final int frameWidth;
  final int frameHeight;
  final double? focalFraction;
  final Map<int, double> depthMetersById;

  @override
  void paint(Canvas canvas, Size size) {
    final rotated = rotation == 90 || rotation == 270;
    final sourceWidth = (rotated ? frameHeight : frameWidth).toDouble();
    final sourceHeight = (rotated ? frameWidth : frameHeight).toDouble();
    final scale = math.max(
      size.width / sourceWidth,
      size.height / sourceHeight,
    );
    final dx = (size.width - sourceWidth * scale) / 2;
    final dy = (size.height - sourceHeight * scale) / 2;
    final lineY = size.height * 0.62;
    canvas.drawLine(
      Offset(0, lineY),
      Offset(size.width, lineY),
      Paint()
        ..color = _red
        ..strokeWidth = 2.2,
    );
    final focal = focalFraction == null ? null : sourceWidth * focalFraction!;

    for (final track in tracks) {
      final box = _rotate(track.box);
      final rect = Rect.fromLTWH(
        dx + box.left * scale,
        dy + box.top * scale,
        box.width * scale,
        box.height * scale,
      );
      final selected = track.id == selectedId;
      final color = selected ? _red : _lime;
      canvas.drawRect(
        rect,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = selected ? 2.8 : 2,
      );
      final distance = depthMetersById[track.id];
      final label = distance == null
          ? 'ID:${track.id} ${track.label.toUpperCase()}'
          : focal == null
          ? 'ID:${track.id} ${track.label.toUpperCase()}  ${distance.toStringAsFixed(1)}m'
          : 'ID:${track.id} ${track.label.toUpperCase()}  ${distance.toStringAsFixed(1)}m  ${(box.width * distance / focal).clamp(0.01, 30.0).toStringAsFixed(1)}x${(box.height * distance / focal).clamp(0.01, 30.0).toStringAsFixed(1)}m';
      _drawLabel(canvas, rect, label, color, size);
    }
  }

  Rect _rotate(Rect rect) {
    switch (rotation) {
      case 90:
        return Rect.fromLTWH(
          frameHeight - rect.bottom,
          rect.left,
          rect.height,
          rect.width,
        );
      case 180:
        return Rect.fromLTWH(
          frameWidth - rect.right,
          frameHeight - rect.bottom,
          rect.width,
          rect.height,
        );
      case 270:
        return Rect.fromLTWH(
          rect.top,
          frameWidth - rect.right,
          rect.height,
          rect.width,
        );
      default:
        return rect;
    }
  }

  void _drawLabel(
    Canvas canvas,
    Rect rect,
    String label,
    Color color,
    Size size,
  ) {
    final text = TextPainter(
      text: TextSpan(
        text: label,
        style: TextStyle(
          color: color,
          fontSize: 10,
          fontWeight: FontWeight.w800,
          backgroundColor: const Color(0xCC070908),
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
    )..layout(maxWidth: math.min(size.width * 0.58, 240));
    final top = (rect.top - text.height - 2).clamp(0.0, size.height);
    canvas.drawRect(
      Rect.fromLTWH(rect.left, top, text.width + 6, text.height + 2),
      Paint()..color = const Color(0xCC070908),
    );
    text.paint(canvas, Offset(rect.left + 3, top + 1));
  }

  @override
  bool shouldRepaint(covariant _DetectionPainter oldDelegate) =>
      oldDelegate.tracks != tracks ||
      oldDelegate.selectedId != selectedId ||
      oldDelegate.rotation != rotation ||
      oldDelegate.frameWidth != frameWidth ||
      oldDelegate.frameHeight != frameHeight ||
      oldDelegate.focalFraction != focalFraction;
}

class _DetectionCandidate {
  const _DetectionCandidate({
    required this.box,
    required this.label,
    required this.confidence,
    required this.isTrained,
  });

  final Rect box;
  final String label;
  final double confidence;
  final bool isTrained;
}

class _ObjectTrack {
  _ObjectTrack({
    required this.id,
    required this.label,
    required this.box,
    required this.confidence,
    this.previousLineY,
  });

  final int id;
  final String label;
  Rect box;
  double confidence;
  int missedFrames = 0;
  double? previousLineY;
}

class _ObjectDimensions {
  const _ObjectDimensions(this.width, this.height);
  final double width;
  final double height;
}

class _ObjectMeasurement {
  const _ObjectMeasurement(this.distance, this.width, this.height);
  final double? distance;
  final double? width;
  final double? height;
}

String _dateTimeString(DateTime value) {
  final year = value.year.toString().padLeft(4, '0');
  final month = value.month.toString().padLeft(2, '0');
  final day = value.day.toString().padLeft(2, '0');
  final hour = value.hour.toString().padLeft(2, '0');
  final minute = value.minute.toString().padLeft(2, '0');
  final second = value.second.toString().padLeft(2, '0');
  return '$year-$month-$day $hour:$minute:$second';
}

const Map<String, _ObjectDimensions> _dimensions = <String, _ObjectDimensions>{
  'person': _ObjectDimensions(0.45, 1.70),
  'bicycle': _ObjectDimensions(0.60, 1.10),
  'car': _ObjectDimensions(1.80, 1.50),
  'motorcycle': _ObjectDimensions(0.80, 1.20),
  'airplane': _ObjectDimensions(30.0, 8.0),
  'bus': _ObjectDimensions(2.50, 3.20),
  'train': _ObjectDimensions(3.00, 3.00),
  'truck': _ObjectDimensions(2.50, 3.00),
  'boat': _ObjectDimensions(4.00, 1.80),
  'traffic light': _ObjectDimensions(0.30, 0.80),
  'fire hydrant': _ObjectDimensions(0.30, 0.80),
  'stop sign': _ObjectDimensions(0.75, 0.75),
  'parking meter': _ObjectDimensions(0.30, 1.50),
  'bench': _ObjectDimensions(1.60, 0.50),
  'bird': _ObjectDimensions(0.30, 0.25),
  'cat': _ObjectDimensions(0.50, 0.30),
  'dog': _ObjectDimensions(0.80, 0.50),
  'horse': _ObjectDimensions(1.50, 1.60),
  'sheep': _ObjectDimensions(1.20, 0.80),
  'cow': _ObjectDimensions(2.00, 1.50),
  'elephant': _ObjectDimensions(3.00, 2.50),
  'bear': _ObjectDimensions(1.50, 1.30),
  'zebra': _ObjectDimensions(1.20, 1.50),
  'giraffe': _ObjectDimensions(1.50, 5.00),
  'backpack': _ObjectDimensions(0.30, 0.45),
  'umbrella': _ObjectDimensions(0.90, 1.00),
  'handbag': _ObjectDimensions(0.35, 0.25),
  'tie': _ObjectDimensions(0.10, 1.20),
  'suitcase': _ObjectDimensions(0.45, 0.65),
  'frisbee': _ObjectDimensions(0.25, 0.03),
  'skis': _ObjectDimensions(0.10, 1.70),
  'snowboard': _ObjectDimensions(0.30, 1.50),
  'sports ball': _ObjectDimensions(0.22, 0.22),
  'kite': _ObjectDimensions(0.70, 0.70),
  'baseball bat': _ObjectDimensions(0.08, 0.85),
  'baseball glove': _ObjectDimensions(0.30, 0.30),
  'skateboard': _ObjectDimensions(0.80, 0.20),
  'surfboard': _ObjectDimensions(2.00, 0.60),
  'tennis racket': _ObjectDimensions(0.30, 0.70),
  'bottle': _ObjectDimensions(0.08, 0.25),
  'wine glass': _ObjectDimensions(0.08, 0.20),
  'cup': _ObjectDimensions(0.10, 0.12),
  'fork': _ObjectDimensions(0.03, 0.20),
  'knife': _ObjectDimensions(0.03, 0.25),
  'spoon': _ObjectDimensions(0.04, 0.18),
  'bowl': _ObjectDimensions(0.18, 0.10),
  'banana': _ObjectDimensions(0.03, 0.18),
  'apple': _ObjectDimensions(0.08, 0.08),
  'sandwich': _ObjectDimensions(0.10, 0.10),
  'orange': _ObjectDimensions(0.08, 0.08),
  'broccoli': _ObjectDimensions(0.20, 0.18),
  'carrot': _ObjectDimensions(0.03, 0.20),
  'hot dog': _ObjectDimensions(0.07, 0.18),
  'pizza': _ObjectDimensions(0.35, 0.08),
  'donut': _ObjectDimensions(0.10, 0.05),
  'cake': _ObjectDimensions(0.25, 0.15),
  'chair': _ObjectDimensions(0.50, 0.90),
  'couch': _ObjectDimensions(2.00, 0.85),
  'potted plant': _ObjectDimensions(0.40, 0.60),
  'bed': _ObjectDimensions(2.00, 0.60),
  'dining table': _ObjectDimensions(1.50, 0.75),
  'toilet': _ObjectDimensions(0.40, 0.75),
  'tv': _ObjectDimensions(1.10, 0.65),
  'laptop': _ObjectDimensions(0.35, 0.25),
  'mouse': _ObjectDimensions(0.07, 0.05),
  'remote': _ObjectDimensions(0.05, 0.02),
  'keyboard': _ObjectDimensions(0.45, 0.04),
  'cell phone': _ObjectDimensions(0.08, 0.15),
  'microwave': _ObjectDimensions(0.50, 0.30),
  'oven': _ObjectDimensions(0.70, 0.90),
  'toaster': _ObjectDimensions(0.30, 0.20),
  'sink': _ObjectDimensions(0.60, 0.90),
  'refrigerator': _ObjectDimensions(0.75, 1.80),
  'book': _ObjectDimensions(0.17, 0.25),
  'clock': _ObjectDimensions(0.30, 0.30),
  'vase': _ObjectDimensions(0.18, 0.30),
  'scissors': _ObjectDimensions(0.08, 0.15),
  'teddy bear': _ObjectDimensions(0.25, 0.30),
  'hair drier': _ObjectDimensions(0.10, 0.20),
  'toothbrush': _ObjectDimensions(0.02, 0.18),
};
