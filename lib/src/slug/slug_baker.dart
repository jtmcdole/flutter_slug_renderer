import 'dart:math' as math;
import 'dart:typed_data';

import '../font/hb_font_engine.dart';

/// Fixed atlas texture width required by `flutter_gpu` / Slug 12-bit row wrap.
const int kSlugAtlasWidth = 4096;

/// Default number of horizontal and vertical bands per glyph.
const int kSlugBandCount = 8;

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
    final curveTexels = <double>[]; // 4 floats per texel
    final bandTexels = <int>[]; // 4 bytes per texel
    final entries = <int, SlugGlyphEntry>{};

    var curveTexelCursor = 0; // Always even (2 texels per curve).
    var bandTexelCursor = 0;
    var totalCurves = 0;

    final seen = <int>{};

    for (final glyphId in glyphIds) {
      if (!seen.add(glyphId)) continue;

      final outline = fontEngine.extractOutline(glyphId);
      if (outline.isEmpty) {
        entries[glyphId] = SlugGlyphEntry(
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
        continue;
      }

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
          // Pad to start of next row so the 2-texel pair stays on one row.
          final pad = kSlugAtlasWidth - col;
          for (var p = 0; p < pad * 4; p++) {
            curveTexels.add(0.0);
          }
          curveTexelCursor += pad;
        }
        final cx = curveTexelCursor & (kSlugAtlasWidth - 1);
        final cy = curveTexelCursor >> 12;
        curveCoords[i] = (cx, cy);

        final c = curves[i];
        curveTexels
          ..add(c.x1)
          ..add(c.y1)
          ..add(c.x2)
          ..add(c.y2)
          ..add(c.x3)
          ..add(c.y3)
          ..add(0.0)
          ..add(0.0);
        curveTexelCursor += 2;
      }
      totalCurves += curves.length;

      // 2. Slice into horizontal and vertical bands and sort descending by max coord.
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

      // 3. Pack band headers + curve-location lists into bandTexels.
      //    Ensure the 2 * bandCount header texels don't straddle a row boundary
      //    for clean cache locality, while list offsets wrap cleanly via CalcBandLoc.
      final headerCount = bandCount * 2;
      final bandCol = bandTexelCursor & (kSlugAtlasWidth - 1);
      if (bandCol + headerCount > kSlugAtlasWidth) {
        final pad = kSlugAtlasWidth - bandCol;
        for (var p = 0; p < pad * 4; p++) {
          bandTexels.add(0);
        }
        bandTexelCursor += pad;
      }

      final glyphBandOrigin = bandTexelCursor;
      final bandOriginX = glyphBandOrigin & (kSlugAtlasWidth - 1);
      final bandOriginY = glyphBandOrigin >> 12;

      // Reserve space for headerCount texels (written after offsets are known).
      final headerByteStart = bandTexels.length;
      for (var p = 0; p < headerCount * 4; p++) {
        bandTexels.add(0);
      }
      bandTexelCursor += headerCount;

      void writeBandHeader(int headerIndex, int count, int relativeOffset) {
        if (count > 0xFFFF || relativeOffset > 0xFFFF) {
          throw StateError(
            'Band metadata overflow for glyph $glyphId: '
            'count=$count, offset=$relativeOffset',
          );
        }
        final base = headerByteStart + headerIndex * 4;
        bandTexels[base + 0] = count & 0xFF;
        bandTexels[base + 1] = (count >> 8) & 0xFF;
        bandTexels[base + 2] = relativeOffset & 0xFF;
        bandTexels[base + 3] = (relativeOffset >> 8) & 0xFF;
      }

      void emitBandList(int headerIndex, List<int> curveIndices) {
        final relOffset = bandTexelCursor - glyphBandOrigin;
        writeBandHeader(headerIndex, curveIndices.length, relOffset);
        for (final ci in curveIndices) {
          final (cx, cy) = curveCoords[ci];
          bandTexels
            ..add(cx & 0xFF)
            ..add((cx >> 8) & 0xFF)
            ..add(cy & 0xFF)
            ..add((cy >> 8) & 0xFF);
          bandTexelCursor++;
        }
      }

      for (var b = 0; b < bandCount; b++) {
        emitBandList(b, hBands[b]);
      }
      for (var b = 0; b < bandCount; b++) {
        emitBandList(bandCount + b, vBands[b]);
      }

      entries[glyphId] = SlugGlyphEntry(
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
    }

    // Pad both textures to full multiples of kSlugAtlasWidth (at least 1 row).
    final curveTexHeight = math.max(
      1,
      (curveTexelCursor + kSlugAtlasWidth - 1) ~/ kSlugAtlasWidth,
    );
    final curveBuffer = Float32List(kSlugAtlasWidth * curveTexHeight * 4);
    curveBuffer.setRange(0, curveTexels.length, curveTexels);

    final bandTexHeight = math.max(
      1,
      (bandTexelCursor + kSlugAtlasWidth - 1) ~/ kSlugAtlasWidth,
    );
    final bandBuffer = Uint8List(kSlugAtlasWidth * bandTexHeight * 4);
    bandBuffer.setRange(0, bandTexels.length, bandTexels);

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
}
