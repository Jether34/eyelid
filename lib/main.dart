import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:mediapipe_vision/mediapipe_vision.dart';

void main() {
  if (kIsWeb) MediaPipeWebRuntime.baseUrl = 'mediapipe/';
  runApp(const MeasureApp());
}

class MeasureApp extends StatelessWidget {
  const MeasureApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Field Measure',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      colorScheme: ColorScheme.fromSeed(
        seedColor: const Color(0xFF236B5D),
        brightness: Brightness.light,
      ),
      useMaterial3: true,
      scaffoldBackgroundColor: const Color(0xFFF4F6F3),
    ),
    home: const DetectorHome(),
  );
}

class DetectorHome extends StatefulWidget {
  const DetectorHome({super.key});

  @override
  State<DetectorHome> createState() => _DetectorHomeState();
}

class _DetectorHomeState extends State<DetectorHome> {
  Uint8List? _photo;
  int? _width;
  int? _height;
  List<Detection> _detections = const [];
  String? _error;
  bool _busy = false;
  int _selected = 0;
  Uint8List? _customModel;
  final _knownWidth = TextEditingController();
  final _knownDistance = TextEditingController();
  double? _calibratedFocalPx;

  Future<void> _pickAndDetect() async {
    final picked = await FilePicker.pickFile(type: FileType.image);
    if (picked == null) return;
    final bytes = await picked.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      setState(
        () => _error = 'That image could not be opened. Choose a JPG or PNG.',
      );
      return;
    }
    final oriented = img.bakeOrientation(decoded);
    final rgba = oriented.getBytes(order: img.ChannelOrder.rgba);
    setState(() {
      _busy = true;
      _error = null;
      _photo = bytes;
      _width = oriented.width;
      _height = oriented.height;
      _detections = const [];
      _selected = 0;
      _knownWidth.clear();
      _knownDistance.clear();
    });

    ObjectDetector? detector;
    try {
      detector = await ObjectDetector.create(
        ObjectDetectorOptions(
          model: _customModel == null ? VisionModels.objectDetector : null,
          modelBytes: _customModel,
          scoreThreshold: 0.35,
          maxResults: 12,
        ),
      );
      final result = await detector.detect(
        VisionImage.fromPixels(
          pixels: rgba,
          width: oriented.width,
          height: oriented.height,
          format: VisionPixelFormat.rgba,
        ),
      );
      if (!mounted) return;
      setState(() {
        _detections = result.detections;
        _error = result.detections.isEmpty
            ? 'No familiar objects found. Try a clear, well-lit photo.'
            : null;
      });
    } catch (e) {
      if (mounted) setState(() => _error = 'Detection failed: $e');
    } finally {
      await detector?.dispose();
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _pickModel() async {
    final picked = await FilePicker.pickFile(
      type: FileType.custom,
      allowedExtensions: ['tflite', 'task'],
    );
    if (picked == null) return;
    final modelBytes = await picked.readAsBytes();
    setState(() {
      _customModel = modelBytes;
      _detections = const [];
      _error =
          'Custom model loaded for this session. Select a photo to run it.';
    });
  }

  double? get _measuredDistanceCm {
    final widthCm = double.tryParse(_knownWidth.text);
    final focal = _calibratedFocalPx;
    final box = _currentDetection?.boundingBox;
    if (widthCm == null || focal == null || box == null || box.width <= 0) {
      return null;
    }
    return focal * widthCm / box.width;
  }

  double? get _measuredWidthCm {
    final distanceCm = double.tryParse(_knownDistance.text);
    final focal = _calibratedFocalPx;
    final box = _currentDetection?.boundingBox;
    if (distanceCm == null || focal == null || box == null) return null;
    return box.width * distanceCm / focal;
  }

  Detection? get _currentDetection => _detections.isEmpty
      ? null
      : _detections[_selected.clamp(0, _detections.length - 1).toInt()];

  void _calibrate() {
    final width = double.tryParse(_knownWidth.text);
    final distance = double.tryParse(_knownDistance.text);
    final box = _currentDetection?.boundingBox;
    if (width == null ||
        distance == null ||
        width <= 0 ||
        distance <= 0 ||
        box == null) {
      setState(
        () => _error = 'Enter the real width and camera distance for a visible object first.',
      );
      return;
    }
    final value = box.width * distance / width;
    setState(() {
      _calibratedFocalPx = value;
      _knownWidth.clear();
      _knownDistance.clear();
      _error = null;
    });
  }

  @override
  void dispose() {
    _knownWidth.dispose();
    _knownDistance.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final selected = _detections.isEmpty
        ? null
        : _detections[_selected.clamp(0, _detections.length - 1).toInt()];
    return Scaffold(
      appBar: AppBar(
        title: const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'FIELD MEASURE',
              style: TextStyle(
                fontSize: 12,
                letterSpacing: 2,
                fontWeight: FontWeight.w800,
              ),
            ),
            Text(
              'Offline object scanner',
              style: TextStyle(fontSize: 17, fontWeight: FontWeight.w600),
            ),
          ],
        ),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 18),
            child: Chip(
              avatar: const Icon(Icons.offline_bolt, size: 16),
              label: const Text('ON DEVICE'),
              visualDensity: VisualDensity.compact,
              side: BorderSide.none,
              backgroundColor: const Color(0xFFDCECE5),
            ),
          ),
        ],
      ),
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 980),
          child: ListView(
            padding: const EdgeInsets.fromLTRB(20, 14, 20, 36),
            children: [
              _intro(),
              const SizedBox(height: 18),
              _photoPanel(),
              const SizedBox(height: 18),
              if (_detections.isNotEmpty) ...[
                _sectionTitle('DETECTIONS', '${_detections.length} found'),
                const SizedBox(height: 8),
                _detectionList(),
                const SizedBox(height: 18),
                _measurementPanel(selected),
                const SizedBox(height: 14),
                _weightNotice(),
              ],
              if (_error != null) ...[
                const SizedBox(height: 12),
                _errorPanel(_error!),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _intro() => const Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(
        'See it. Measure it.',
        style: TextStyle(
          fontSize: 30,
          fontWeight: FontWeight.w700,
          letterSpacing: -0.8,
        ),
      ),
      SizedBox(height: 6),
      Text(
        'Choose a photo to identify common objects on this device. Calibrate once with an object of known size to estimate measurements.',
        style: TextStyle(height: 1.45, color: Color(0xFF5C6862)),
      ),
    ],
  );

  Widget _photoPanel() => Container(
    decoration: BoxDecoration(
      color: Colors.white,
      borderRadius: BorderRadius.circular(22),
      border: Border.all(color: const Color(0xFFE2E8E3)),
    ),
    clipBehavior: Clip.antiAlias,
    child: Column(
      children: [
        AspectRatio(
          aspectRatio: _photo == null || _width == null || _height == null
              ? 1.9
              : (_width! / _height!).clamp(0.75, 2.2).toDouble(),
          child: _photo == null
              ? const _EmptyImage()
              : Stack(
                  fit: StackFit.expand,
                  children: [
                    Image.memory(_photo!, fit: BoxFit.contain),
                    if (_detections.isNotEmpty)
                      _BoxesOverlay(
                        detections: _detections,
                        imageWidth: _width!,
                        imageHeight: _height!,
                        selected: _selected,
                      ),
                    if (_busy)
                      Container(
                        color: Colors.black38,
                        child: const Center(
                          child: CircularProgressIndicator(color: Colors.white),
                        ),
                      ),
                  ],
                ),
        ),
        Padding(
          padding: const EdgeInsets.all(14),
          child: Row(
            children: [
              const Icon(
                Icons.lock_outline,
                size: 18,
                color: Color(0xFF236B5D),
              ),
              const SizedBox(width: 8),
              const Expanded(
                child: Text(
                  'Photo stays on your device',
                  style: TextStyle(fontSize: 13, color: Color(0xFF52615A)),
                ),
              ),
              FilledButton.icon(
                onPressed: _busy ? null : _pickAndDetect,
                icon: Icon(
                  _photo == null
                      ? Icons.add_photo_alternate_outlined
                      : Icons.refresh,
                ),
                label: Text(_photo == null ? 'Choose photo' : 'Scan another'),
              ),
            ],
          ),
        ),
        if (_photo == null)
          Align(
            alignment: Alignment.centerRight,
            child: TextButton.icon(
              onPressed: _busy ? null : _pickModel,
              icon: const Icon(Icons.model_training_outlined, size: 18),
              label: Text(
                _customModel == null
                    ? 'Load trained model'
                    : 'Custom model active',
              ),
            ),
          ),
      ],
    ),
  );

  Widget _sectionTitle(String title, String caption) => Row(
    children: [
      Text(
        title,
        style: const TextStyle(
          fontSize: 12,
          letterSpacing: 1.6,
          fontWeight: FontWeight.w800,
          color: Color(0xFF52615A),
        ),
      ),
      const Spacer(),
      Text(
        caption,
        style: const TextStyle(fontSize: 12, color: Color(0xFF78847D)),
      ),
    ],
  );

  Widget _detectionList() => Wrap(
    spacing: 8,
    runSpacing: 8,
    children: List.generate(_detections.length, (index) {
      final detection = _detections[index];
      final category = detection.categories.first;
      return ChoiceChip(
        selected: _selected == index,
        label: Text(
          '${category.categoryName}  ${(category.score * 100).round()}%',
        ),
        onSelected: (_) => setState(() {
          _selected = index;
          _knownWidth.clear();
          _knownDistance.clear();
        }),
      );
    }),
  );

  Widget _measurementPanel(Detection? selected) {
    final width = _measuredWidthCm;
    final distance = _measuredDistanceCm;
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: const Color(0xFFEAF1EC),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'SIZE & DISTANCE',
            style: TextStyle(
              fontSize: 12,
              letterSpacing: 1.4,
              fontWeight: FontWeight.w800,
              color: Color(0xFF315B4E),
            ),
          ),
          const SizedBox(height: 6),
          Text(
            selected == null
                ? 'Select a detection above'
                : 'Selected: ${selected.categories.first.categoryName}',
            style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 4),
          const Text(
            'Enter this object’s real width and camera distance to calibrate. Afterward, provide one known value for each target to estimate the other.',
            style: TextStyle(
              fontSize: 13,
              height: 1.45,
              color: Color(0xFF58665F),
            ),
          ),
          const SizedBox(height: 14),
          Row(
            children: [
              Expanded(child: _numberField(_knownWidth, 'Known width (cm)')),
              const SizedBox(width: 10),
              Expanded(
                child: _numberField(_knownDistance, 'Known distance (cm)'),
              ),
            ],
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: selected == null ? null : _calibrate,
                  icon: const Icon(Icons.tune),
                  label: const Text('Calibrate from this object'),
                ),
              ),
              const SizedBox(width: 8),
              IconButton(
                tooltip: 'Clear calibration',
                onPressed: () => setState(() {
                  _calibratedFocalPx = null;
                }),
                icon: const Icon(Icons.restart_alt),
              ),
            ],
          ),
          if (_calibratedFocalPx != null) ...[
            const Divider(height: 22),
            Text(
              'Camera calibration: ${_calibratedFocalPx!.toStringAsFixed(0)} px focal length',
              style: const TextStyle(fontSize: 12, color: Color(0xFF58665F)),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: _resultMetric(
                    'Estimated width',
                    width == null ? '—' : '${width.toStringAsFixed(1)} cm',
                  ),
                ),
                Expanded(
                  child: _resultMetric(
                    'Estimated distance',
                    distance == null
                        ? '—'
                        : '${distance.toStringAsFixed(1)} cm',
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            const Text(
              'Pinhole-camera estimate. Keep the same camera, zoom and image resolution; measurement assumes the object faces the camera.',
              style: TextStyle(
                fontSize: 11,
                height: 1.4,
                color: Color(0xFF68766E),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _numberField(TextEditingController controller, String label) =>
      TextField(
        controller: controller,
        keyboardType: const TextInputType.numberWithOptions(decimal: true),
        onChanged: (_) => setState(() {}),
        decoration: InputDecoration(
          labelText: label,
          suffixText: 'cm',
          filled: true,
          fillColor: Colors.white,
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(12),
            borderSide: BorderSide.none,
          ),
          contentPadding: const EdgeInsets.symmetric(
            horizontal: 12,
            vertical: 12,
          ),
        ),
      );

  Widget _resultMetric(String title, String value) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(
        title,
        style: const TextStyle(fontSize: 12, color: Color(0xFF58665F)),
      ),
      const SizedBox(height: 2),
      Text(
        value,
        style: const TextStyle(
          fontSize: 22,
          fontWeight: FontWeight.w700,
          color: Color(0xFF236B5D),
        ),
      ),
    ],
  );

  Widget _weightNotice() => Container(
    padding: const EdgeInsets.all(16),
    decoration: BoxDecoration(
      color: const Color(0xFFFFF5E7),
      borderRadius: BorderRadius.circular(16),
      border: Border.all(color: const Color(0xFFF1E0C2)),
    ),
    child: const Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Icon(Icons.info_outline, color: Color(0xFF9A6514)),
        SizedBox(width: 10),
        Expanded(
          child: Text(
            'Weight cannot be determined from a photo alone. It needs a scale reading or an object-specific dataset with labeled masses; this app does not invent a weight.',
            style: TextStyle(height: 1.45, color: Color(0xFF755622)),
          ),
        ),
      ],
    ),
  );

  Widget _errorPanel(String message) => Container(
    padding: const EdgeInsets.all(14),
    decoration: BoxDecoration(
      color: const Color(0xFFFFECEA),
      borderRadius: BorderRadius.circular(14),
    ),
    child: Text(message, style: const TextStyle(color: Color(0xFF8B3B35))),
  );
}

class _EmptyImage extends StatelessWidget {
  const _EmptyImage();

  @override
  Widget build(BuildContext context) => Container(
    color: const Color(0xFFE8EEEA),
    child: const Column(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(Icons.center_focus_strong, size: 42, color: Color(0xFF668278)),
        SizedBox(height: 8),
        Text(
          'Choose a clear photo to begin',
          style: TextStyle(color: Color(0xFF54635C)),
        ),
      ],
    ),
  );
}

class _BoxesOverlay extends StatelessWidget {
  const _BoxesOverlay({
    required this.detections,
    required this.imageWidth,
    required this.imageHeight,
    required this.selected,
  });
  final List<Detection> detections;
  final int imageWidth;
  final int imageHeight;
  final int selected;

  @override
  Widget build(BuildContext context) => CustomPaint(
    painter: _BoxesPainter(detections, imageWidth, imageHeight, selected),
    child: const SizedBox.expand(),
  );
}

class _BoxesPainter extends CustomPainter {
  _BoxesPainter(
    this.detections,
    this.imageWidth,
    this.imageHeight,
    this.selected,
  );
  final List<Detection> detections;
  final int imageWidth;
  final int imageHeight;
  final int selected;

  @override
  void paint(Canvas canvas, Size size) {
    final scale = (size.width / imageWidth)
        .clamp(0.0, size.height / imageHeight)
        .toDouble();
    final drawnWidth = imageWidth * scale;
    final drawnHeight = imageHeight * scale;
    final dx = (size.width - drawnWidth) / 2;
    final dy = (size.height - drawnHeight) / 2;
    for (var i = 0; i < detections.length; i++) {
      final box = detections[i].boundingBox;
      final rect = Rect.fromLTWH(
        dx + box.left * scale,
        dy + box.top * scale,
        box.width * scale,
        box.height * scale,
      );
      final color = i == selected
          ? const Color(0xFF38D39F)
          : const Color(0xFFFFCB66);
      canvas.drawRect(
        rect,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 3,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _BoxesPainter oldDelegate) =>
      oldDelegate.detections != detections ||
      oldDelegate.selected != selected ||
      oldDelegate.imageWidth != imageWidth ||
      oldDelegate.imageHeight != imageHeight;
}
