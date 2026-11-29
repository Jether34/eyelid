import 'dart:isolate';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

const int metricDepthSide = 518;

/// LiteRT wrapper for the Apache-2.0 Depth Anything V2 metric VKITTI model.
/// The model was trained on outdoor driving scenes and outputs metres.
class MetricDepthEstimator {
  MetricDepthEstimator._(this._interpreter, this._worker);

  final Interpreter _interpreter;
  final IsolateInterpreter _worker;
  bool _closed = false;

  static Future<MetricDepthEstimator> load() async {
    final options = InterpreterOptions()..threads = 4;
    late final Interpreter interpreter;
    try {
      interpreter = await Interpreter.fromAsset(
        'assets/depth/Depth-Anything-V2-Metric-VKITTI-Small-fp32.tflite',
        options: options,
      );
    } finally {
      options.delete();
    }
    if (interpreter.getInputTensor(0).shape.join(',') != '1,3,518,518' ||
        interpreter.getOutputTensor(0).shape.join(',') != '1,518,518') {
      interpreter.close();
      throw StateError('Unexpected metric depth model tensor shape.');
    }
    final worker = await IsolateInterpreter.create(
      address: interpreter.address,
      debugName: 'MetricDepthInference',
    );
    return MetricDepthEstimator._(interpreter, worker);
  }

  /// Returns a 518-by-518 map of metres in display orientation.
  Future<Float32List> predict(
    Uint8List rgba,
    int width,
    int height, {
    int rotationDegrees = 0,
  }) async {
    final input = await _prepareInput(rgba, width, height, rotationDegrees);
    final outputBytes = Uint8List(metricDepthSide * metricDepthSide * 4);
    await _worker.run(input, outputBytes.buffer);
    final output = Float32List(metricDepthSide * metricDepthSide);
    final data = ByteData.sublistView(outputBytes);
    for (var i = 0; i < output.length; i++) {
      output[i] = data.getFloat32(i * 4, Endian.little);
    }
    return output;
  }

  Future<Uint8List> _prepareInput(
    Uint8List rgba,
    int width,
    int height,
    int rotationDegrees,
  ) {
    return Isolate.run(
      () => _prepareMetricDepthInput(rgba, width, height, rotationDegrees),
    );
  }

  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    await _worker.close();
    _interpreter.close();
  }
}

Uint8List _prepareMetricDepthInput(
  Uint8List rgba,
  int width,
  int height,
  int rotationDegrees,
) {
  final source = img.Image.fromBytes(
    width: width,
    height: height,
    bytes: rgba.buffer,
    numChannels: 4,
    order: img.ChannelOrder.rgba,
  );
  final oriented = rotationDegrees % 360 == 0
      ? source
      : img.copyRotate(source, angle: rotationDegrees);
  final side = oriented.width < oriented.height
      ? oriented.width
      : oriented.height;
  final crop = img.copyCrop(
    oriented,
    x: (oriented.width - side) ~/ 2,
    y: (oriented.height - side) ~/ 2,
    width: side,
    height: side,
  );
  final resized = img.copyResize(
    crop,
    width: metricDepthSide,
    height: metricDepthSide,
    interpolation: img.Interpolation.cubic,
  );

  final planeSize = metricDepthSide * metricDepthSide;
  final values = Float32List(planeSize * 3);
  const means = [0.485, 0.456, 0.406];
  const deviations = [0.229, 0.224, 0.225];
  for (var y = 0; y < metricDepthSide; y++) {
    for (var x = 0; x < metricDepthSide; x++) {
      final pixel = resized.getPixel(x, y);
      final index = y * metricDepthSide + x;
      values[index] = (pixel.r / 255.0 - means[0]) / deviations[0];
      values[planeSize + index] = (pixel.g / 255.0 - means[1]) / deviations[1];
      values[2 * planeSize + index] =
          (pixel.b / 255.0 - means[2]) / deviations[2];
    }
  }
  return Uint8List.view(values.buffer);
}
