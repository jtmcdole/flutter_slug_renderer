import 'dart:js_interop';
import 'dart:typed_data';

import 'font_types.dart';

@JS('__gpuTextHbReady')
external JSPromise<_JsHbBridge>? get _hbReadyPromise;

extension type _JsHbBridge._(JSObject _) implements JSObject {
  external _JsWasmFontEngine createFont(JSUint8Array fontBytes);
}

extension type _JsWasmFontEngine._(JSObject _) implements JSObject {
  external JSFloat64Array get metrics;
  external JSFloat64Array shape(String text);
  external JSFloat64Array extractOutline(int glyphId);
  external void dispose();
}

/// HarfBuzz WASM font engine for Flutter Web (JS & Skwasm).
///
/// Mirrors [HbFontEngine] on native platforms by driving official `harfbuzzjs`
/// (`harfbuzz.wasm`) through `web/harfbuzz/bridge.js` for real OpenType shaping
/// (`hb_shape`) and quadratic Bezier outline extraction (`hb_font_draw_glyph`).
final class HbFontEngine {
  HbFontEngine._(this._handle, this.metrics);

  /// Synchronous disk loading is unavailable on Web.
  factory HbFontEngine.fromFile(String path) {
    throw UnsupportedError('HbFontEngine.fromFile is not supported on Web.');
  }

  /// Synchronous construction is unavailable on Web; use [loadFromBytes].
  factory HbFontEngine.fromBytes(Uint8List bytes) {
    throw UnsupportedError(
      'Use HbFontEngine.loadFromBytes(bytes) on Web to await HarfBuzz WASM.',
    );
  }

  /// Awaits `web/harfbuzz/bridge.js` WASM initialization and instantiates a
  /// HarfBuzz font face/engine from [bytes].
  static Future<HbFontEngine> loadFromBytes(Uint8List bytes) async {
    if (bytes.isEmpty) {
      throw ArgumentError('Font byte buffer must not be empty.');
    }
    final readyPromise = _hbReadyPromise;
    if (readyPromise == null) {
      throw StateError(
        'HarfBuzz WASM bridge (__gpuTextHbReady) not loaded. '
        'Ensure web/index.html includes <script type="module" src="harfbuzz/bridge.js">.',
      );
    }
    final bridge = await readyPromise.toDart;
    final handle = bridge.createFont(bytes.toJS);
    final rawMetrics = handle.metrics.toDart;
    final metrics = FontMetrics(
      upem: rawMetrics[0].round(),
      ascender: rawMetrics[1],
      descender: rawMetrics[2],
      lineGap: rawMetrics[3],
    );
    return HbFontEngine._(handle, metrics);
  }

  final _JsWasmFontEngine _handle;
  final FontMetrics metrics;
  final Map<int, GlyphOutline> _outlineCache = {};
  bool _disposed = false;

  /// Shapes [text] using HarfBuzz WASM and returns positioned glyphs in em units.
  List<ShapedGlyph> shape(String text) {
    _checkNotDisposed();
    if (text.isEmpty) {
      return const [];
    }

    final packed = _handle.shape(text).toDart;
    final count = packed.length ~/ 6;
    if (count == 0) {
      return const [];
    }

    return List<ShapedGlyph>.generate(count, (i) {
      final base = i * 6;
      return ShapedGlyph(
        glyphId: packed[base].toInt(),
        cluster: packed[base + 1].toInt(),
        xAdvance: packed[base + 2],
        yAdvance: packed[base + 3],
        xOffset: packed[base + 4],
        yOffset: packed[base + 5],
      );
    }, growable: false);
  }

  /// Extracts (or returns cached) quadratic Bezier contours for [glyphId].
  GlyphOutline extractOutline(int glyphId) {
    _checkNotDisposed();
    final cached = _outlineCache[glyphId];
    if (cached != null) {
      return cached;
    }

    final packed = _handle.extractOutline(glyphId).toDart;
    final count = packed.length ~/ 6;
    if (count == 0) {
      final empty = GlyphOutline.empty(glyphId);
      _outlineCache[glyphId] = empty;
      return empty;
    }

    var minX = double.infinity;
    var minY = double.infinity;
    var maxX = double.negativeInfinity;
    var maxY = double.negativeInfinity;

    final curves = List<QuadraticBezier>.generate(count, (i) {
      final base = i * 6;
      final c = QuadraticBezier(
        packed[base],
        packed[base + 1],
        packed[base + 2],
        packed[base + 3],
        packed[base + 4],
        packed[base + 5],
      );
      if (c.minX < minX) minX = c.minX;
      if (c.minY < minY) minY = c.minY;
      if (c.maxX > maxX) maxX = c.maxX;
      if (c.maxY > maxY) maxY = c.maxY;
      return c;
    }, growable: false);

    final outline = GlyphOutline(
      glyphId: glyphId,
      curves: List<QuadraticBezier>.unmodifiable(curves),
      minX: minX,
      minY: minY,
      maxX: maxX,
      maxY: maxY,
    );
    _outlineCache[glyphId] = outline;
    return outline;
  }

  /// Releases HarfBuzz WASM buffers, font, face, blob, and callback slots.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _handle.dispose();
  }

  void _checkNotDisposed() {
    if (_disposed) {
      throw StateError('HbFontEngine has already been disposed.');
    }
  }
}
