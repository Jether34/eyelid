import 'dart:async';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:mediapipe_vision/mediapipe_vision.dart';
import 'package:shared_preferences/shared_preferences.dart';

const _lime = Color(0xFF48FF3B);
const _cyan = Color(0xFF32E4DD);
const _red = Color(0xFFFF3138);
const _hud = Color(0xE90A0B0D);

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  if (!kIsWeb) {
    await SystemChrome.setPreferredOrientations(const [
      DeviceOrientation.landscapeLeft,
      DeviceOrientation.landscapeRight,
    ]);
    await SystemChrome.setEnabledSystemUIMode(SystemUiMode.immersiveSticky);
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
  StreamSubscription<ObjectDetectorResult>? _resultSubscription;
  Timer? _clockTimer;
  Stopwatch? _frameClock;
  DateTime _now = DateTime.now();
  String? _error;
  bool _starting = true;
  bool _paused = false;
  final bool _acceptFrames = true;
  bool _processingFrame = false;
  int _lastSubmittedMs = -1;
  int _frameWidth = 640;
  int _frameHeight = 480;
  int _rotationDegrees = 0;
  int _nextTrackId = 1;
  int _selectedTrackId = -1;
  int _entered = 0;
  int _exited = 0;
  double? _focalFraction;
  List<_ObjectTrack> _tracks = <_ObjectTrack>[];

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
          _onResult,
          onError: (Object error) {
            if (mounted) setState(() => _error = 'Detector error: $error');
          },
        );
      }

      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw StateError('No camera was found on this device.');
      }
      final selectedCamera = cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      final controller = CameraController(
        selectedCamera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      _camera = controller;
      await controller.initialize();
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

  int _streamRotation(CameraController controller) {
    final deviceDegrees = switch (controller.value.deviceOrientation) {
      DeviceOrientation.portraitUp => 0,
      DeviceOrientation.landscapeLeft => 90,
      DeviceOrientation.portraitDown => 180,
      DeviceOrientation.landscapeRight => 270,
    };
    final sensor = controller.description.sensorOrientation;
    if (controller.description.lensDirection == CameraLensDirection.front) {
      return (sensor + deviceDegrees) % 360;
    }
    return (sensor - deviceDegrees + 360) % 360;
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
    _rotationDegrees = _streamRotation(controller);
    try {
      final pixels = _toRgba(image);
      _detector!.detectAsync(
        VisionImage.fromPixels(
          pixels: pixels,
          width: image.width,
          height: image.height,
          format: VisionPixelFormat.rgba,
        ),
        timestampMilliseconds: timestamp,
        rotationDegrees: _rotationDegrees,
      );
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

  void _onResult(ObjectDetectorResult result) {
    final detections = result.detections
        .where((detection) => detection.categories.isNotEmpty)
        .toList(growable: false);
    final oldTracks = [..._tracks];
    final usedIds = <int>{};
    final updated = <_ObjectTrack>[];
    final sortedDetections = [...detections]
      ..sort(
        (a, b) => b.categories.first.score.compareTo(a.categories.first.score),
      );

    for (final detection in sortedDetections) {
      final category = detection.categories.first;
      final label = category.categoryName?.toLowerCase() ?? 'object';
      final box = Rect.fromLTWH(
        detection.boundingBox.left.toDouble(),
        detection.boundingBox.top.toDouble(),
        detection.boundingBox.width.toDouble(),
        detection.boundingBox.height.toDouble(),
      );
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
          confidence: category.score,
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
          ..confidence = category.score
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
    switch (_rotationDegrees) {
      case 90:
        return Rect.fromLTWH(
          _frameHeight - rect.bottom,
          rect.left,
          rect.height,
          rect.width,
        );
      case 180:
        return Rect.fromLTWH(
          _frameWidth - rect.right,
          _frameHeight - rect.bottom,
          rect.width,
          rect.height,
        );
      case 270:
        return Rect.fromLTWH(
          rect.top,
          _frameWidth - rect.right,
          rect.height,
          rect.width,
        );
      default:
        return rect;
    }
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
    final typical = _dimensionsFor(track.label);
    final focal = _displayWidth * (_focalFraction ?? 0.9);
    if (box.height <= 0 || focal <= 0) {
      return const _ObjectMeasurement(null, null, null);
    }
    final distance = (focal * typical.height / box.height).clamp(0.1, 80.0);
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
    unawaited(_stopCamera());
    unawaited(_detector?.dispose());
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
    final activeTracks = _tracks
        .where((track) => track.missedFrames == 0)
        .toList();
    final people = activeTracks
        .where((track) => track.label == 'person')
        .length;
    return Scaffold(
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (controller?.value.isInitialized == true)
            _buildPreview(controller!)
          else
            const ColoredBox(color: Color(0xFF111315)),
          if (controller?.value.isInitialized == true)
            _DetectionOverlay(
              tracks: activeTracks,
              selectedId: _selectedTrackId,
              rotation: _rotationDegrees,
              frameWidth: _frameWidth,
              frameHeight: _frameHeight,
              focalFraction: _focalFraction ?? 0.9,
              onTap: _selectTrackAt,
            ),
          _buildHud(activeTracks.length, people),
          if (_starting)
            const Center(
              child: CircularProgressIndicator(color: _lime, strokeWidth: 2.5),
            ),
          if (_error != null && !_starting) _buildError(),
        ],
      ),
    );
  }

  Widget _buildPreview(CameraController controller) => ClipRect(
    child: ColorFiltered(
      colorFilter: const ColorFilter.matrix(<double>[
        0.2126,
        0.7152,
        0.0722,
        0,
        0,
        0.2126,
        0.7152,
        0.0722,
        0,
        0,
        0.2126,
        0.7152,
        0.0722,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
      ]),
      child: FittedBox(
        fit: BoxFit.cover,
        child: SizedBox(
          width: controller.value.aspectRatio * 1000,
          height: 1000,
          child: CameraPreview(controller),
        ),
      ),
    ),
  );

  Widget _buildHud(int objectCount, int peopleCount) {
    final selected = _selectedTrack;
    final measurement = selected == null ? null : _measure(selected);
    return Stack(
      children: [
        Positioned(
          left: 12,
          top: 12,
          child: Container(
            width: 244,
            padding: const EdgeInsets.fromLTRB(11, 8, 12, 9),
            decoration: BoxDecoration(
              color: _hud,
              border: Border.all(color: Colors.white24, width: 0.7),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                _hudLine('OBJECTS NOW: $objectCount', _lime, 14),
                const SizedBox(height: 2),
                _hudLine('PEOPLE NOW: $peopleCount', _cyan, 13),
                _hudLine(
                  'ENTERED: $_entered   EXITED: $_exited',
                  Colors.white,
                  11,
                ),
                const SizedBox(height: 4),
                Text(
                  _dateTimeString(_now),
                  style: const TextStyle(color: Colors.white, fontSize: 10),
                ),
                const SizedBox(height: 3),
                _hudLine(
                  'STATUS: ${_paused ? 'PAUSED' : 'LIVE · OFFLINE'}',
                  _paused ? Colors.amber : _lime,
                  11,
                ),
                _hudLine(
                  _focalFraction == null
                      ? 'RANGE: ESTIMATED · CALIBRATE'
                      : 'RANGE: CALIBRATED',
                  _focalFraction == null ? Colors.amberAccent : _cyan,
                  10,
                ),
              ],
            ),
          ),
        ),
        Positioned(
          right: 12,
          top: 12,
          child: Row(
            children: [
              _iconButton(
                icon: _paused ? Icons.play_arrow : Icons.pause,
                hint: _paused ? 'Resume live scan' : 'Pause live scan',
                onPressed: () => setState(() => _paused = !_paused),
              ),
              const SizedBox(width: 7),
              _iconButton(
                icon: Icons.tune,
                hint: 'Calibrate measurements',
                onPressed: _calibrate,
              ),
              const SizedBox(width: 7),
              _iconButton(
                icon: Icons.flip_camera_android,
                hint: 'Switch camera',
                onPressed: _switchCamera,
              ),
            ],
          ),
        ),
        Positioned(
          left: 12,
          right: 12,
          bottom: 10,
          child: Row(
            children: [
              Expanded(
                child: Container(
                  height: 51,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10,
                    vertical: 6,
                  ),
                  color: _hud,
                  child: selected == null
                      ? const Align(
                          alignment: Alignment.centerLeft,
                          child: Text(
                            'Tap a box to inspect it · tap CALIBRATE to improve range estimates',
                            style: TextStyle(
                              color: Colors.white70,
                              fontSize: 11,
                            ),
                          ),
                        )
                      : Row(
                          children: [
                            Text(
                              'ID:${selected.id.toString().padLeft(2, '0')}  ${selected.label.toUpperCase()}',
                              style: const TextStyle(
                                color: _lime,
                                fontSize: 12,
                                fontWeight: FontWeight.w800,
                              ),
                            ),
                            const SizedBox(width: 14),
                            Text(
                              '${_formatDistance(measurement?.distance)}  ·  ${_formatDimension(measurement?.width)} × ${_formatDimension(measurement?.height)}',
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 13,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                            const SizedBox(width: 9),
                            Text(
                              '${(selected.confidence * 100).round()}%',
                              style: const TextStyle(
                                color: Colors.white70,
                                fontSize: 11,
                              ),
                            ),
                          ],
                        ),
                ),
              ),
              const SizedBox(width: 8),
              FilledButton.tonalIcon(
                onPressed: _calibrate,
                icon: const Icon(Icons.straighten, size: 17),
                label: Text(
                  _focalFraction == null ? 'CALIBRATE' : 'RECALIBRATE',
                ),
                style: FilledButton.styleFrom(
                  backgroundColor: const Color(0xFF17291B),
                  foregroundColor: _lime,
                  shape: const RoundedRectangleBorder(
                    borderRadius: BorderRadius.zero,
                  ),
                  padding: const EdgeInsets.symmetric(horizontal: 12),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _hudLine(String text, Color color, double size) => Text(
    text,
    maxLines: 1,
    overflow: TextOverflow.ellipsis,
    style: TextStyle(
      color: color,
      fontSize: size,
      fontWeight: FontWeight.w700,
      height: 1.25,
    ),
  );

  Widget _iconButton({
    required IconData icon,
    required String hint,
    required VoidCallback onPressed,
  }) => Material(
    color: _hud,
    child: IconButton(
      tooltip: hint,
      visualDensity: VisualDensity.compact,
      onPressed: onPressed,
      icon: Icon(icon, color: Colors.white, size: 20),
    ),
  );

  Widget _buildError() => Center(
    child: Container(
      constraints: const BoxConstraints(maxWidth: 430),
      padding: const EdgeInsets.all(20),
      margin: const EdgeInsets.all(24),
      color: _hud,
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
      distance == null ? '—' : '${distance.toStringAsFixed(1)} m';

  String _formatDimension(double? dimension) =>
      dimension == null ? '—' : '${dimension.toStringAsFixed(2)} m';
}

class _DetectionOverlay extends StatelessWidget {
  const _DetectionOverlay({
    required this.tracks,
    required this.selectedId,
    required this.rotation,
    required this.frameWidth,
    required this.frameHeight,
    required this.focalFraction,
    required this.onTap,
  });

  final List<_ObjectTrack> tracks;
  final int selectedId;
  final int rotation;
  final int frameWidth;
  final int frameHeight;
  final double focalFraction;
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
  });

  final List<_ObjectTrack> tracks;
  final int selectedId;
  final int rotation;
  final int frameWidth;
  final int frameHeight;
  final double focalFraction;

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
    final focal = sourceWidth * focalFraction;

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
      final dimensions =
          _dimensions[track.label] ?? const _ObjectDimensions(0.45, 0.35);
      final distance = box.height > 0
          ? (focal * dimensions.height / box.height).clamp(0.1, 80.0)
          : null;
      final label = distance == null
          ? 'ID:${track.id} ${track.label.toUpperCase()}'
          : 'ID:${track.id} ${track.label.toUpperCase()}  EST ${distance.toStringAsFixed(1)}m  ${((box.width * dimensions.height / box.height).clamp(0.01, 30.0)).toStringAsFixed(1)}x${dimensions.height.toStringAsFixed(1)}m';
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
