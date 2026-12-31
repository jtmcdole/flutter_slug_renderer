import 'dart:math' as math;
import 'dart:typed_data';

import '../font/hb_font_engine.dart';

/// Fixed atlas texture width required by `flutter_gpu` / Slug 12-bit row wrap.
const int kSlugAtlasWidth = 4096;

/// Default number of horizontal and vertical bands per glyph.
///
/// 16 bands cuts average curves/band by ~33% over 8 bands for +16 KB of
/// band texture memory on a typical serif book font.
const int kSlugBandCount = 16;

/// Metadata for a single glyph baked into a [SlugAtlas].
final class SlugGlyphEntry {
  const SlugGlyphEntry({
    required this.glyphId,
    required this.minX,
    required this.minY,
    required this.maxX,
    required this.maxY,
    required this.bandOriginX,
    required this.bandOriginY,
    required this.bandCount,
    required this.bandScaleX,
    required this.bandScaleY,
    required this.bandOffsetX,
    required this.bandOffsetY,
    required this.curveCount,
  });

  final int glyphId;
  final double minX;
  final double minY;
  final double maxX;
  final double maxY;

  /// Origin texel `(x, y)` in `u_bandTex` where this glyph's band headers begin.
  final int bandOriginX;
  final int bandOriginY;

  /// Number of horizontal (and vertical) bands for this glyph.
  final int bandCount;

  /// Transform mapping em-space coordinates into band indices `[0, bandCount)`.
  final double bandScaleX;
  final double bandScaleY;
  final double bandOffsetX;
  final double bandOffsetY;

  /// Number of quadratic curves baked for this glyph.
  final int curveCount;

  bool get isEmpty => curveCount == 0;
}

/// GPU-ready baked Slug curve and band atlas textures plus per-glyph metadata.
final class SlugAtlas {
  const SlugAtlas({
    required this.glyphs,
    required this.curveData,
    required this.curveTexWidth,
    required this.curveTexHeight,
    required this.bandData,
    required this.bandTexWidth,
    required this.bandTexHeight,
    required this.totalCurves,
    required this.bandCount,
  });

  /// Map from HarfBuzz `glyphId` to baked [SlugGlyphEntry].
  final Map<int, SlugGlyphEntry> glyphs;

  /// `RGBA32F` texels (`4 * curveTexWidth * curveTexHeight` floats).
  /// Each curve uses 2 consecutive texels: `(x1, y1, x2, y2)` and `(x3, y3, 0, 0)`.
  final Float32List curveData;
  final int curveTexWidth;
  final int curveTexHeight;

  /// `RGBA8UNorm` texels (`4 * bandTexWidth * bandTexHeight` bytes).
  /// Each texel packs two little-endian uint16 values: `(R | G<<8, B | A<<8)`.
  final Uint8List bandData;
  final int bandTexWidth;
  final int bandTexHeight;

  final int totalCurves;
  final int bandCount;

  int get glyphCount => glyphs.length;
}

final class _Float32Builder {
  _Float32Builder([int initialCapacity = 4096])
    : _buffer = Float32List(initialCapacity);

  Float32List _buffer;
  int _length = 0;

  int get length => _length;

  void _ensureCapacity(int additional) {
    final needed = _length + additional;
    if (needed <= _buffer.length) return;
    var nextCap = _buffer.length * 2;
    while (nextCap < needed) {
      nextCap *= 2;
    }
    final next = Float32List(nextCap);
    next.setRange(0, _length, _buffer);
    _buffer = next;
  }

  void addZeros(int count) {
    if (count <= 0) return;
    _ensureCapacity(count);
    // Fresh Float32List entries are zero-initialized; advance cursor only.
    _length += count;
  }

  void addCurvePair(
    double x1,
    double y1,
    double x2,
    double y2,
    double x3,
    double y3,
  ) {
    _ensureCapacity(8);
    final i = _length;
    _buffer[i + 0] = x1;
    _buffer[i + 1] = y1;
    _buffer[i + 2] = x2;
    _buffer[i + 3] = y2;
    _buffer[i + 4] = x3;
    _buffer[i + 5] = y3;
    _buffer[i + 6] = 0.0;
    _buffer[i + 7] = 0.0;
    _length = i + 8;
  }

  void copyInto(Float32List target) {
    target.setRange(0, _length, _buffer);
  }
}

final class _Uint8Builder {
  _Uint8Builder([int initialCapacity = 4096])
    : _buffer = Uint8List(initialCapacity);

  Uint8List _buffer;
  int _length = 0;

  int get length => _length;

  void _ensureCapacity(int additional) {
    final needed = _length + additional;
    if (needed <= _buffer.length) return;
    var nextCap = _buffer.length * 2;
    while (nextCap < needed) {
      nextCap *= 2;
    }
    final next = Uint8List(nextCap);
    next.setRange(0, _length, _buffer);
    _buffer = next;
  }

  int reserveZeros(int count) {
    final start = _length;
    if (count > 0) {
      _ensureCapacity(count);
      _length += count;
    }
    return start;
  }

  void addUint16Pair(int first, int second) {
    _ensureCapacity(4);
    final i = _length;
    _buffer[i + 0] = first & 0xFF;
    _buffer[i + 1] = (first >> 8) & 0xFF;
    _buffer[i + 2] = second & 0xFF;
    _buffer[i + 3] = (second >> 8) & 0xFF;
    _length = i + 4;
  }

  void setUint16Pair(int byteOffset, int first, int second) {
    _buffer[byteOffset + 0] = first & 0xFF;
    _buffer[byteOffset + 1] = (first >> 8) & 0xFF;
    _buffer[byteOffset + 2] = second & 0xFF;
    _buffer[byteOffset + 3] = (second >> 8) & 0xFF;
  }

  void copyInto(Uint8List target) {
    target.setRange(0, _length, _buffer);
  }
}

/// Bakes HarfBuzz glyph outlines into Lengyel Slug curve and band textures.
final class SlugBaker {
  SlugBaker({this.bandCount = kSlugBandCount}) {
    if (bandCount <= 0 || bandCount > 64) {
      throw ArgumentError.value(bandCount, 'bandCount', 'Must be in 1..64');
    }
  }

  final int bandCount;

  static const double _bboxPadding = 1.0 / 1024.0;
  static const double _bandEpsilon = 1e-6;

  /// Bakes all unique [glyphIds] extracted via [fontEngine] into a [SlugAtlas].
  SlugAtlas bake(HbFontEngine fontEngine, Iterable<int> glyphIds) {
    final curveTexels = _Float32Builder(32768);
    final bandTexels = _Uint8Builder(32768);
    final entries = <int, SlugGlyphEntry>{};

    var curveTexelCursor = 0; // Always even (2 texels per curve).
    var bandTexelCursor = 0;
    var totalCurves = 0;
    final seen = <int>{};

    for (final glyphId in glyphIds) {
      if (!seen.add(glyphId)) continue;

      final outline = fontEngine.extractOutline(glyphId);
      if (outline.isEmpty) {
        entries[glyphId] = _emptyGlyphEntry(glyphId);
        continue;
      }

      final (entry, nextCurveCursor, nextBandCursor) = _bakeGlyph(
        glyphId: glyphId,
        outline: outline,
        curveTexels: curveTexels,
        bandTexels: bandTexels,
        curveTexelCursor: curveTexelCursor,
        bandTexelCursor: bandTexelCursor,
      );
      entries[glyphId] = entry;
      curveTexelCursor = nextCurveCursor;
      bandTexelCursor = nextBandCursor;
      totalCurves += outline.curves.length;
    }

    // Pad both textures to full multiples of kSlugAtlasWidth (at least 1 row).
    final curveTexHeight = math.max(
      1,
      (curveTexelCursor + kSlugAtlasWidth - 1) ~/ kSlugAtlasWidth,
    );
    final curveBuffer = Float32List(kSlugAtlasWidth * curveTexHeight * 4);
    curveTexels.copyInto(curveBuffer);

    final bandTexHeight = math.max(
      1,
      (bandTexelCursor + kSlugAtlasWidth - 1) ~/ kSlugAtlasWidth,
    );
    final bandBuffer = Uint8List(kSlugAtlasWidth * bandTexHeight * 4);
    bandTexels.copyInto(bandBuffer);

    return SlugAtlas(
      glyphs: Map<int, SlugGlyphEntry>.unmodifiable(entries),
      curveData: curveBuffer,
      curveTexWidth: kSlugAtlasWidth,
      curveTexHeight: curveTexHeight,
      bandData: bandBuffer,
      bandTexWidth: kSlugAtlasWidth,
      bandTexHeight: bandTexHeight,
      totalCurves: totalCurves,
      bandCount: bandCount,
    );
  }

  SlugGlyphEntry _emptyGlyphEntry(int glyphId) {
    return SlugGlyphEntry(
      glyphId: glyphId,
      minX: 0.0,
      minY: 0.0,
      maxX: 0.0,
      maxY: 0.0,
      bandOriginX: 0,
      bandOriginY: 0,
      bandCount: bandCount,
      bandScaleX: 0.0,
      bandScaleY: 0.0,
      bandOffsetX: 0.0,
      bandOffsetY: 0.0,
      curveCount: 0,
    );
  }

  (SlugGlyphEntry, int, int) _bakeGlyph({
    required int glyphId,
    required GlyphOutline outline,
    required _Float32Builder curveTexels,
    required _Uint8Builder bandTexels,
    required int curveTexelCursor,
    required int bandTexelCursor,
  }) {
    final minX = outline.minX - _bboxPadding;
    final minY = outline.minY - _bboxPadding;
    final maxX = outline.maxX + _bboxPadding;
    final maxY = outline.maxY + _bboxPadding;
    final spanX = math.max(maxX - minX, 1e-5);
    final spanY = math.max(maxY - minY, 1e-5);

    final bandScaleX = bandCount / spanX;
    final bandScaleY = bandCount / spanY;
    final bandOffsetX = -minX * bandScaleX;
    final bandOffsetY = -minY * bandScaleY;

    // 1. Emit all curves for this glyph into curveTexels (2 texels each,
    //    never straddling a 4096-texel row boundary).
    final curves = outline.curves;
    final curveCoords = List<(int, int)>.filled(curves.length, (0, 0));

    for (var i = 0; i < curves.length; i++) {
      final col = curveTexelCursor & (kSlugAtlasWidth - 1);
      if (col + 2 > kSlugAtlasWidth) {
        final pad = kSlugAtlasWidth - col;
        curveTexels.addZeros(pad * 4);
        curveTexelCursor += pad;
      }
      final cx = curveTexelCursor & (kSlugAtlasWidth - 1);
      final cy = curveTexelCursor >> 12;
      curveCoords[i] = (cx, cy);

      final c = curves[i];
      curveTexels.addCurvePair(c.x1, c.y1, c.x2, c.y2, c.x3, c.y3);
      curveTexelCursor += 2;
    }

    // 2. Slice into horizontal and vertical bands, sorted descending by max coord.
    final (hBands, vBands) = _sliceAndSortBands(
      curves: curves,
      minX: minX,
      minY: minY,
      spanX: spanX,
      spanY: spanY,
    );

    // 3. Pack band headers + curve-location lists into bandTexels.
    final headerCount = bandCount * 2;
    final bandCol = bandTexelCursor & (kSlugAtlasWidth - 1);
    if (bandCol + headerCount > kSlugAtlasWidth) {
      final pad = kSlugAtlasWidth - bandCol;
      bandTexels.reserveZeros(pad * 4);
      bandTexelCursor += pad;
    }

    final glyphBandOrigin = bandTexelCursor;
    final bandOriginX = glyphBandOrigin & (kSlugAtlasWidth - 1);
    final bandOriginY = glyphBandOrigin >> 12;

    final headerByteStart = bandTexels.reserveZeros(headerCount * 4);
    bandTexelCursor += headerCount;

    bandTexelCursor = _emitBands(
      glyphId: glyphId,
      bandTexels: bandTexels,
      headerByteStart: headerByteStart,
      glyphBandOrigin: glyphBandOrigin,
      bandTexelCursor: bandTexelCursor,
      curveCoords: curveCoords,
      hBands: hBands,
      vBands: vBands,
    );

    final entry = SlugGlyphEntry(
      glyphId: glyphId,
      minX: minX,
      minY: minY,
      maxX: maxX,
      maxY: maxY,
      bandOriginX: bandOriginX,
      bandOriginY: bandOriginY,
      bandCount: bandCount,
      bandScaleX: bandScaleX,
      bandScaleY: bandScaleY,
      bandOffsetX: bandOffsetX,
      bandOffsetY: bandOffsetY,
      curveCount: curves.length,
    );
    return (entry, curveTexelCursor, bandTexelCursor);
  }

  (List<List<int>>, List<List<int>>) _sliceAndSortBands({
    required List<QuadraticBezier> curves,
    required double minX,
    required double minY,
    required double spanX,
    required double spanY,
  }) {
    final hBands = List<List<int>>.generate(bandCount, (_) => <int>[]);
    final vBands = List<List<int>>.generate(bandCount, (_) => <int>[]);
    final hStep = spanY / bandCount;
    final vStep = spanX / bandCount;

    for (var i = 0; i < curves.length; i++) {
      final c = curves[i];
      if (!c.isHorizontal) {
        final bMin = ((c.minY - _bandEpsilon - minY) / hStep).floor().clamp(
          0,
          bandCount - 1,
        );
        final bMax = ((c.maxY + _bandEpsilon - minY) / hStep).floor().clamp(
          0,
          bandCount - 1,
        );
        for (var b = bMin; b <= bMax; b++) {
          hBands[b].add(i);
        }
      }
      if (!c.isVertical) {
        final bMin = ((c.minX - _bandEpsilon - minX) / vStep).floor().clamp(
          0,
          bandCount - 1,
        );
        final bMax = ((c.maxX + _bandEpsilon - minX) / vStep).floor().clamp(
          0,
          bandCount - 1,
        );
        for (var b = bMin; b <= bMax; b++) {
          vBands[b].add(i);
        }
      }
    }

    for (final band in hBands) {
      band.sort((a, b) => curves[b].maxX.compareTo(curves[a].maxX));
    }
    for (final band in vBands) {
      band.sort((a, b) => curves[b].maxY.compareTo(curves[a].maxY));
    }
    return (hBands, vBands);
  }

  int _emitBands({
    required int glyphId,
    required _Uint8Builder bandTexels,
    required int headerByteStart,
    required int glyphBandOrigin,
    required int bandTexelCursor,
    required List<(int, int)> curveCoords,
    required List<List<int>> hBands,
    required List<List<int>> vBands,
  }) {
    int emitOne(int headerIndex, List<int> curveIndices, int cursor) {
      final relOffset = cursor - glyphBandOrigin;
      if (curveIndices.length > 0xFFFF || relOffset > 0xFFFF) {
        throw StateError(
          'Band metadata overflow for glyph $glyphId: '
          'count=${curveIndices.length}, offset=$relOffset',
        );
      }
      bandTexels.setUint16Pair(
        headerByteStart + headerIndex * 4,
        curveIndices.length,
        relOffset,
      );
      for (final ci in curveIndices) {
        final (cx, cy) = curveCoords[ci];
        bandTexels.addUint16Pair(cx, cy);
        cursor++;
      }
      return cursor;
    }

    var cursor = bandTexelCursor;
    for (var b = 0; b < bandCount; b++) {
      cursor = emitOne(b, hBands[b], cursor);
    }
    for (var b = 0; b < bandCount; b++) {
      cursor = emitOne(bandCount + b, vBands[b], cursor);
    }
    return cursor;
  }
}
