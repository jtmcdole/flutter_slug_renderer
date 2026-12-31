import 'dart:convert';
import 'dart:ffi' as ffi;
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:harfbuzz_ffi/harfbuzz_ffi_bindings.dart';

/// A single quadratic Bezier curve in normalized font em-space (Y-up).
final class QuadraticBezier {
  const QuadraticBezier(this.x1, this.y1, this.x2, this.y2, this.x3, this.y3);

  final double x1;
  final double y1;
  final double x2;
  final double y2;
  final double x3;
  final double y3;

  double get minX => math.min(x1, math.min(x2, x3));
  double get maxX => math.max(x1, math.max(x2, x3));
  double get minY => math.min(y1, math.min(y2, y3));
  double get maxY => math.max(y1, math.max(y2, y3));

  bool get isHorizontal => y1 == y2 && y2 == y3;
  bool get isVertical => x1 == x2 && x2 == x3;
}

/// Extracted quadratic Bezier outline and bounding box for a single glyph ID.
final class GlyphOutline {
  const GlyphOutline({
    required this.glyphId,
    required this.curves,
    required this.minX,
    required this.minY,
    required this.maxX,
    required this.maxY,
  });

  const GlyphOutline.empty(this.glyphId)
    : curves = const [],
      minX = 0.0,
      minY = 0.0,
      maxX = 0.0,
      maxY = 0.0;

  final int glyphId;
  final List<QuadraticBezier> curves;
  final double minX;
  final double minY;
  final double maxX;
  final double maxY;

  bool get isEmpty => curves.isEmpty;
}

/// A single shaped glyph returned by HarfBuzz, with metrics in em units.
final class ShapedGlyph {
  const ShapedGlyph({
    required this.glyphId,
    required this.cluster,
    required this.xAdvance,
    required this.yAdvance,
    required this.xOffset,
    required this.yOffset,
  });

  final int glyphId;
  final int cluster;
  final double xAdvance;
  final double yAdvance;
  final double xOffset;
  final double yOffset;
}

/// Horizontal font metrics in normalized em units (Y-up).
final class FontMetrics {
  const FontMetrics({
    required this.upem,
    required this.ascender,
    required this.descender,
    required this.lineGap,
  });

  final int upem;
  final double ascender;
  final double descender;
  final double lineGap;

  double get lineHeight => ascender - descender + lineGap;
}

/// HarfBuzz FFI font engine for text shaping and quadratic outline extraction.
///
/// Extracts glyph outlines strictly in normalized font em-space (Y-up).
final class HbFontEngine {
  HbFontEngine._(this._blob, this._face, this._font, this.metrics) {
    _invUpem = 1.0 / metrics.upem;
    _buffer = hb_buffer_create();
    _drawFuncs = hb_draw_funcs_create();

    _moveToCb = ffi.NativeCallable<hb_draw_move_to_func_tFunction>.isolateLocal(
      _onMoveTo,
    );
    _lineToCb = ffi.NativeCallable<hb_draw_line_to_func_tFunction>.isolateLocal(
      _onLineTo,
    );
    _quadToCb =
        ffi.NativeCallable<hb_draw_quadratic_to_func_tFunction>.isolateLocal(
          _onQuadraticTo,
        );
    _cubicToCb =
        ffi.NativeCallable<hb_draw_cubic_to_func_tFunction>.isolateLocal(
          _onCubicTo,
        );
    _closePathCb =
        ffi.NativeCallable<hb_draw_close_path_func_tFunction>.isolateLocal(
          _onClosePath,
        );

    hb_draw_funcs_set_move_to_func(
      _drawFuncs,
      _moveToCb.nativeFunction,
      ffi.nullptr,
      ffi.nullptr,
    );
    hb_draw_funcs_set_line_to_func(
      _drawFuncs,
      _lineToCb.nativeFunction,
      ffi.nullptr,
      ffi.nullptr,
    );
    hb_draw_funcs_set_quadratic_to_func(
      _drawFuncs,
      _quadToCb.nativeFunction,
      ffi.nullptr,
      ffi.nullptr,
    );
    hb_draw_funcs_set_cubic_to_func(
      _drawFuncs,
      _cubicToCb.nativeFunction,
      ffi.nullptr,
      ffi.nullptr,
    );
    hb_draw_funcs_set_close_path_func(
      _drawFuncs,
      _closePathCb.nativeFunction,
      ffi.nullptr,
      ffi.nullptr,
    );
    hb_draw_funcs_make_immutable(_drawFuncs);
  }

  /// Creates an engine by loading a TrueType/OpenType font file from disk.
  factory HbFontEngine.fromFile(String path) {
    final blob = using((arena) {
      final nativePath = path.toNativeUtf8(allocator: arena);
      return hb_blob_create_from_file_or_fail(nativePath.cast());
    });
    if (blob == ffi.nullptr) {
      throw StateError('HarfBuzz failed to open font file: $path');
    }
    return _createFromBlob(blob);
  }

  /// Creates an engine from in-memory font bytes (e.g. from `rootBundle`).
  factory HbFontEngine.fromBytes(Uint8List bytes) {
    if (bytes.isEmpty) {
      throw ArgumentError('Font byte buffer must not be empty.');
    }
    final blob = using((arena) {
      final nativeBytes = arena<ffi.Uint8>(bytes.length);
      nativeBytes.asTypedList(bytes.length).setAll(0, bytes);
      return hb_blob_create_or_fail(
        nativeBytes.cast(),
        bytes.length,
        hb_memory_mode_t.HB_MEMORY_MODE_DUPLICATE,
        ffi.nullptr,
        ffi.nullptr,
      );
    });
    if (blob == ffi.nullptr) {
      throw StateError('HarfBuzz failed to create blob from font bytes.');
    }
    return _createFromBlob(blob);
  }

  static HbFontEngine _createFromBlob(ffi.Pointer<hb_blob_t> blob) {
    final face = hb_face_create(blob, 0);
    if (face == ffi.nullptr) {
      hb_blob_destroy(blob);
      throw StateError('HarfBuzz failed to create face from blob.');
    }
    final upem = hb_face_get_upem(face);
    if (upem <= 0) {
      hb_face_destroy(face);
      hb_blob_destroy(blob);
      throw StateError('Invalid font UPEM: $upem');
    }

    final font = hb_font_create(face);
    if (font == ffi.nullptr) {
      hb_face_destroy(face);
      hb_blob_destroy(blob);
      throw StateError('HarfBuzz failed to create font from face.');
    }
    hb_font_set_scale(font, upem, upem);

    final invUpem = 1.0 / upem;
    final metrics = using((arena) {
      final extents = arena<hb_font_extents_t>();
      final ok = hb_font_get_h_extents(font, extents);
      if (ok != 0) {
        return FontMetrics(
          upem: upem,
          ascender: extents.ref.ascender * invUpem,
          descender: extents.ref.descender * invUpem,
          lineGap: extents.ref.line_gap * invUpem,
        );
      }
      return FontMetrics(
        upem: upem,
        ascender: 0.85,
        descender: -0.25,
        lineGap: 0.1,
      );
    });

    return HbFontEngine._(blob, face, font, metrics);
  }

  final ffi.Pointer<hb_blob_t> _blob;
  final ffi.Pointer<hb_face_t> _face;
  final ffi.Pointer<hb_font_t> _font;
  final FontMetrics metrics;

  late final double _invUpem;
  late final ffi.Pointer<hb_buffer_t> _buffer;
  late final ffi.Pointer<hb_draw_funcs_t> _drawFuncs;

  late final ffi.NativeCallable<hb_draw_move_to_func_tFunction> _moveToCb;
  late final ffi.NativeCallable<hb_draw_line_to_func_tFunction> _lineToCb;
  late final ffi.NativeCallable<hb_draw_quadratic_to_func_tFunction> _quadToCb;
  late final ffi.NativeCallable<hb_draw_cubic_to_func_tFunction> _cubicToCb;
  late final ffi.NativeCallable<hb_draw_close_path_func_tFunction> _closePathCb;

  final Map<int, GlyphOutline> _outlineCache = {};
  bool _disposed = false;

  // Scratch state used strictly during synchronous hb_font_draw_glyph calls.
  List<QuadraticBezier>? _activeCurves;
  double _curX = 0.0;
  double _curY = 0.0;
  double _startX = 0.0;
  double _startY = 0.0;
  bool _pathOpen = false;

  static const double _cubicTolerance = 1e-3;
  static const int _maxCubicDepth = 8;

  /// Shapes [text] using HarfBuzz and returns positioned glyphs in em units.
  List<ShapedGlyph> shape(String text) {
    _checkNotDisposed();
    if (text.isEmpty) {
      return const [];
    }

    hb_buffer_clear_contents(_buffer);
    final utf8Bytes = utf8.encode(text);

    return using((arena) {
      final textPtr = arena<ffi.Uint8>(utf8Bytes.length);
      textPtr.asTypedList(utf8Bytes.length).setAll(0, utf8Bytes);

      hb_buffer_add_utf8(
        _buffer,
        textPtr.cast(),
        utf8Bytes.length,
        0,
        utf8Bytes.length,
      );
      hb_buffer_guess_segment_properties(_buffer);
      hb_shape(_font, _buffer, ffi.nullptr, 0);

      final countPtr = arena<ffi.UnsignedInt>();
      final infos = hb_buffer_get_glyph_infos(_buffer, countPtr);
      final count = countPtr.value;
      if (count == 0) {
        return const [];
      }

      final posCountPtr = arena<ffi.UnsignedInt>();
      final positions = hb_buffer_get_glyph_positions(_buffer, posCountPtr);

      return List<ShapedGlyph>.generate(count, (i) {
        final info = (infos + i).ref;
        final pos = (positions + i).ref;
        return ShapedGlyph(
          glyphId: info.codepoint,
          cluster: info.cluster,
          xAdvance: pos.x_advance * _invUpem,
          yAdvance: pos.y_advance * _invUpem,
          xOffset: pos.x_offset * _invUpem,
          yOffset: pos.y_offset * _invUpem,
        );
      }, growable: false);
    });
  }

  /// Extracts (or returns cached) quadratic Bezier contours for [glyphId].
  GlyphOutline extractOutline(int glyphId) {
    _checkNotDisposed();
    final cached = _outlineCache[glyphId];
    if (cached != null) {
      return cached;
    }

    final curves = <QuadraticBezier>[];
    _activeCurves = curves;
    _curX = 0.0;
    _curY = 0.0;
    _startX = 0.0;
    _startY = 0.0;
    _pathOpen = false;

    try {
      hb_font_draw_glyph(_font, glyphId, _drawFuncs, ffi.nullptr);
    } finally {
      _activeCurves = null;
      _pathOpen = false;
    }

    if (curves.isEmpty) {
      final empty = GlyphOutline.empty(glyphId);
      _outlineCache[glyphId] = empty;
      return empty;
    }

    var minX = double.infinity;
    var minY = double.infinity;
    var maxX = double.negativeInfinity;
    var maxY = double.negativeInfinity;

    for (final c in curves) {
      if (c.minX < minX) minX = c.minX;
      if (c.minY < minY) minY = c.minY;
      if (c.maxX > maxX) maxX = c.maxX;
      if (c.maxY > maxY) maxY = c.maxY;
    }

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

  /// Releases all native HarfBuzz resources and FFI callbacks.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    hb_buffer_destroy(_buffer);
    hb_draw_funcs_destroy(_drawFuncs);
    hb_font_destroy(_font);
    hb_face_destroy(_face);
    hb_blob_destroy(_blob);
    _moveToCb.close();
    _lineToCb.close();
    _quadToCb.close();
    _cubicToCb.close();
    _closePathCb.close();
  }

  void _checkNotDisposed() {
    if (_disposed) {
      throw StateError('HbFontEngine has already been disposed.');
    }
  }

  void _onMoveTo(
    ffi.Pointer<hb_draw_funcs_t> dfuncs,
    ffi.Pointer<ffi.Void> drawData,
    ffi.Pointer<hb_draw_state_t> st,
    double toX,
    double toY,
    ffi.Pointer<ffi.Void> userData,
  ) {
    _startX = toX * _invUpem;
    _startY = toY * _invUpem;
    _curX = _startX;
    _curY = _startY;
    _pathOpen = true;
  }

  void _onLineTo(
    ffi.Pointer<hb_draw_funcs_t> dfuncs,
    ffi.Pointer<ffi.Void> drawData,
    ffi.Pointer<hb_draw_state_t> st,
    double toX,
    double toY,
    ffi.Pointer<ffi.Void> userData,
  ) {
    final nx = toX * _invUpem;
    final ny = toY * _invUpem;
    _emitLine(_curX, _curY, nx, ny);
    _curX = nx;
    _curY = ny;
  }

  void _onQuadraticTo(
    ffi.Pointer<hb_draw_funcs_t> dfuncs,
    ffi.Pointer<ffi.Void> drawData,
    ffi.Pointer<hb_draw_state_t> st,
    double controlX,
    double controlY,
    double toX,
    double toY,
    ffi.Pointer<ffi.Void> userData,
  ) {
    final cx = controlX * _invUpem;
    final cy = controlY * _invUpem;
    final nx = toX * _invUpem;
    final ny = toY * _invUpem;
    if ((nx - _curX).abs() > 1e-9 ||
        (ny - _curY).abs() > 1e-9 ||
        (cx - _curX).abs() > 1e-9 ||
        (cy - _curY).abs() > 1e-9) {
      _activeCurves?.add(QuadraticBezier(_curX, _curY, cx, cy, nx, ny));
    }
    _curX = nx;
    _curY = ny;
  }

  void _onCubicTo(
    ffi.Pointer<hb_draw_funcs_t> dfuncs,
    ffi.Pointer<ffi.Void> drawData,
    ffi.Pointer<hb_draw_state_t> st,
    double c1x,
    double c1y,
    double c2x,
    double c2y,
    double toX,
    double toY,
    ffi.Pointer<ffi.Void> userData,
  ) {
    final x1 = c1x * _invUpem;
    final y1 = c1y * _invUpem;
    final x2 = c2x * _invUpem;
    final y2 = c2y * _invUpem;
    final x3 = toX * _invUpem;
    final y3 = toY * _invUpem;
    _subdivideCubic(_curX, _curY, x1, y1, x2, y2, x3, y3, 0);
    _curX = x3;
    _curY = y3;
  }

  void _onClosePath(
    ffi.Pointer<hb_draw_funcs_t> dfuncs,
    ffi.Pointer<ffi.Void> drawData,
    ffi.Pointer<hb_draw_state_t> st,
    ffi.Pointer<ffi.Void> userData,
  ) {
    if (_pathOpen) {
      _emitLine(_curX, _curY, _startX, _startY);
      _curX = _startX;
      _curY = _startY;
      _pathOpen = false;
    }
  }

  void _emitLine(double x0, double y0, double x1, double y1) {
    if ((x1 - x0).abs() < 1e-7 && (y1 - y0).abs() < 1e-7) {
      return;
    }
    final mx = 0.5 * (x0 + x1);
    final my = 0.5 * (y0 + y1);
    _activeCurves?.add(QuadraticBezier(x0, y0, mx, my, x1, y1));
  }

  void _subdivideCubic(
    double x0,
    double y0,
    double x1,
    double y1,
    double x2,
    double y2,
    double x3,
    double y3,
    int depth,
  ) {
    // Error bound of midpoint quadratic approximation to cubic Bezier:
    // max_t |C(t) - Q(t)| <= (sqrt(3) / 36) * |(P3 - 3*P2 + 3*P1 - P0)|
    final dx = x3 - 3.0 * x2 + 3.0 * x1 - x0;
    final dy = y3 - 3.0 * y2 + 3.0 * y1 - y0;
    final err = math.sqrt(dx * dx + dy * dy) * 0.04811252243246881;
    if (err <= _cubicTolerance || depth >= _maxCubicDepth) {
      final qx = 0.75 * (x1 + x2) - 0.25 * (x0 + x3);
      final qy = 0.75 * (y1 + y2) - 0.25 * (y0 + y3);
      _activeCurves?.add(QuadraticBezier(x0, y0, qx, qy, x3, y3));
      return;
    }

    // De Casteljau split at t = 0.5
    final x01 = 0.5 * (x0 + x1);
    final y01 = 0.5 * (y0 + y1);
    final x12 = 0.5 * (x1 + x2);
    final y12 = 0.5 * (y1 + y2);
    final x23 = 0.5 * (x2 + x3);
    final y23 = 0.5 * (y2 + y3);

    final x012 = 0.5 * (x01 + x12);
    final y012 = 0.5 * (y01 + y12);
    final x123 = 0.5 * (x12 + x23);
    final y123 = 0.5 * (y12 + y23);

    final xm = 0.5 * (x012 + x123);
    final ym = 0.5 * (y012 + y123);

    _subdivideCubic(x0, y0, x01, y01, x012, y012, xm, ym, depth + 1);
    _subdivideCubic(xm, ym, x123, y123, x23, y23, x3, y3, depth + 1);
  }
}
