import 'dart:math' as math;

import 'slug_baker.dart';

/// Pure-Dart CPU reference implementation of Eric Lengyel's Slug fragment shader.
///
/// Reads directly from the packed [SlugAtlas.curveData] (`RGBA32F`) and
/// [SlugAtlas.bandData] (`RGBA8UNorm`) buffers using identical bit-unpacking,
/// root eligibility (`0x2E74`), quadratic root solving, and band raycasting
/// math as `shaders/slug_text.frag`.
final class SlugCpuEvaluator {
  const SlugCpuEvaluator(this.atlas);

  final SlugAtlas atlas;

  /// Evaluates Slug anti-aliased coverage in `[0.0, 1.0]` at [emX], [emY]
  /// with pixel density [pixelsPerEmX], [pixelsPerEmY].
  double evaluateCoverage(
    SlugGlyphEntry glyph,
    double emX,
    double emY, {
    required double pixelsPerEmX,
    required double pixelsPerEmY,
  }) {
    if (glyph.isEmpty) {
      return 0.0;
    }

    final hBandIndex = (emY * glyph.bandScaleY + glyph.bandOffsetY)
        .floor()
        .clamp(0, glyph.bandCount - 1);
    final vBandIndex = (emX * glyph.bandScaleX + glyph.bandOffsetX)
        .floor()
        .clamp(0, glyph.bandCount - 1);

    // 1. Horizontal ray (+X) coverage
    var xcov = 0.0;
    var xwgt = 0.0;

    final (hCount, hOffset) = _fetchBand(
      _calcBandLoc(glyph.bandOriginX, glyph.bandOriginY, hBandIndex),
    );
    final (hListX, hListY) = _calcBandLoc(
      glyph.bandOriginX,
      glyph.bandOriginY,
      hOffset,
    );

    for (var i = 0; i < hCount; i++) {
      final (cx, cy) = _fetchBand(_calcBandLoc(hListX, hListY, i));
      final (p1x, p1y, p2x, p2y, p3x, p3y) = _fetchCurveRelative(
        cx,
        cy,
        emX,
        emY,
      );

      // Early exit: curves sorted descending by max(x1, x2, x3).
      if (math.max(p1x, math.max(p2x, p3x)) * pixelsPerEmX < -0.5) {
        break;
      }

      final code = calcRootCode(p1y, p2y, p3y);
      if (code != 0) {
        final (r1, r2) = solveHorizPoly(p1x, p1y, p2x, p2y, p3x, p3y);
        if ((code & 1) != 0) {
          final sx = r1 * pixelsPerEmX;
          xcov += (sx + 0.5).clamp(0.0, 1.0);
          xwgt = math.max(xwgt, (1.0 - sx.abs() * 2.0).clamp(0.0, 1.0));
        }
        if ((code & 2) != 0) {
          final sx = r2 * pixelsPerEmX;
          xcov -= (sx + 0.5).clamp(0.0, 1.0);
          xwgt = math.max(xwgt, (1.0 - sx.abs() * 2.0).clamp(0.0, 1.0));
        }
      }
    }

    // 2. Vertical ray (+Y) coverage
    var ycov = 0.0;
    var ywgt = 0.0;

    final (vCount, vOffset) = _fetchBand(
      _calcBandLoc(
        glyph.bandOriginX,
        glyph.bandOriginY,
        glyph.bandCount + vBandIndex,
      ),
    );
    final (vListX, vListY) = _calcBandLoc(
      glyph.bandOriginX,
      glyph.bandOriginY,
      vOffset,
    );

    for (var i = 0; i < vCount; i++) {
      final (cx, cy) = _fetchBand(_calcBandLoc(vListX, vListY, i));
      final (p1x, p1y, p2x, p2y, p3x, p3y) = _fetchCurveRelative(
        cx,
        cy,
        emX,
        emY,
      );

      // Early exit: curves sorted descending by max(y1, y2, y3).
      if (math.max(p1y, math.max(p2y, p3y)) * pixelsPerEmY < -0.5) {
        break;
      }

      final code = calcRootCode(p1x, p2x, p3x);
      if (code != 0) {
        final (r1, r2) = solveVertPoly(p1x, p1y, p2x, p2y, p3x, p3y);
        // Winding signs are inverted relative to horizontal ray so xcov and
        // ycov share the same sign inside a contour.
        if ((code & 1) != 0) {
          final sy = r1 * pixelsPerEmY;
          ycov -= (sy + 0.5).clamp(0.0, 1.0);
          ywgt = math.max(ywgt, (1.0 - sy.abs() * 2.0).clamp(0.0, 1.0));
        }
        if ((code & 2) != 0) {
          final sy = r2 * pixelsPerEmY;
          ycov += (sy + 0.5).clamp(0.0, 1.0);
          ywgt = math.max(ywgt, (1.0 - sy.abs() * 2.0).clamp(0.0, 1.0));
        }
      }
    }

    return calcCoverage(xcov, ycov, xwgt, ywgt);
  }

  /// Rasterizes [glyph] to a [width]x[height] grid (row 0 = top / maxY).
  List<List<double>> rasterizeGlyph(
    SlugGlyphEntry glyph, {
    int width = 32,
    int height = 32,
    double marginEm = 0.08,
  }) {
    final minX = glyph.minX - marginEm;
    final maxX = glyph.maxX + marginEm;
    final minY = glyph.minY - marginEm;
    final maxY = glyph.maxY + marginEm;

    final spanX = math.max(maxX - minX, 1e-4);
    final spanY = math.max(maxY - minY, 1e-4);
    final pixelsPerEmX = width / spanX;
    final pixelsPerEmY = height / spanY;

    return List<List<double>>.generate(height, (row) {
      final emY = maxY - ((row + 0.5) / height) * spanY;
      return List<double>.generate(width, (col) {
        final emX = minX + ((col + 0.5) / width) * spanX;
        return evaluateCoverage(
          glyph,
          emX,
          emY,
          pixelsPerEmX: pixelsPerEmX,
          pixelsPerEmY: pixelsPerEmY,
        );
      });
    });
  }

  /// Renders a coverage grid as ASCII art for visual inspection in test logs.
  static String toAsciiArt(List<List<double>> grid) {
    const ramp = ' .:-=+*#%@';
    final buf = StringBuffer();
    for (final row in grid) {
      for (final cov in row) {
        final idx = (cov * (ramp.length - 1)).round().clamp(0, ramp.length - 1);
        buf.write(ramp[idx]);
      }
      buf.writeln();
    }
    return buf.toString();
  }

  /// Lengyel's `0x2E74` root eligibility lookup table.
  ///
  /// Bit 0 set => root 1 (`(b - sqrt(d)) / a`, decreasing crossing) eligible.
  /// Bit 1 set => root 2 (`(b + sqrt(d)) / a`, increasing crossing) eligible.
  static int calcRootCode(double y1, double y2, double y3) {
    final shift = (y1 > 0.0 ? 2 : 0) | (y2 > 0.0 ? 4 : 0) | (y3 > 0.0 ? 8 : 0);
    return (0x2E74 >> shift) & 0x03;
  }

  /// Solves `B_y(t) = 0` and returns `(B_x(t1), B_x(t2))`.
  static (double, double) solveHorizPoly(
    double x1,
    double y1,
    double x2,
    double y2,
    double x3,
    double y3,
  ) {
    final ax = x1 - 2.0 * x2 + x3;
    final ay = y1 - 2.0 * y2 + y3;
    final bx = x1 - x2;
    final by = y1 - y2;

    double t1;
    double t2;
    if (ay.abs() < 1.0 / 65536.0) {
      final t = by.abs() > 1e-12 ? y1 / (2.0 * by) : 0.0;
      t1 = t;
      t2 = t;
    } else {
      final disc = math.sqrt(math.max(by * by - ay * y1, 0.0));
      final invA = 1.0 / ay;
      t1 = (by - disc) * invA;
      t2 = (by + disc) * invA;
    }

    final rx1 = (ax * t1 - 2.0 * bx) * t1 + x1;
    final rx2 = (ax * t2 - 2.0 * bx) * t2 + x1;
    return (rx1, rx2);
  }

  /// Solves `B_x(t) = 0` and returns `(B_y(t1), B_y(t2))`.
  static (double, double) solveVertPoly(
    double x1,
    double y1,
    double x2,
    double y2,
    double x3,
    double y3,
  ) {
    final ax = x1 - 2.0 * x2 + x3;
    final ay = y1 - 2.0 * y2 + y3;
    final bx = x1 - x2;
    final by = y1 - y2;

    double t1;
    double t2;
    if (ax.abs() < 1.0 / 65536.0) {
      final t = bx.abs() > 1e-12 ? x1 / (2.0 * bx) : 0.0;
      t1 = t;
      t2 = t;
    } else {
      final disc = math.sqrt(math.max(bx * bx - ax * x1, 0.0));
      final invA = 1.0 / ax;
      t1 = (bx - disc) * invA;
      t2 = (bx + disc) * invA;
    }

    final ry1 = (ay * t1 - 2.0 * by) * t1 + y1;
    final ry2 = (ay * t2 - 2.0 * by) * t2 + y1;
    return (ry1, ry2);
  }

  /// Combines horizontal and vertical ray coverage and weights.
  static double calcCoverage(
    double xcov,
    double ycov,
    double xwgt,
    double ywgt,
  ) {
    final weighted =
        (xcov * xwgt + ycov * ywgt).abs() /
        math.max(xwgt + ywgt, 1.0 / 65536.0);
    final interior = math.min(xcov.abs(), ycov.abs());
    return math.max(weighted, interior).clamp(0.0, 1.0);
  }

  (int, int) _calcBandLoc(int originX, int originY, int offset) {
    final x = originX + offset;
    return (x & (kSlugAtlasWidth - 1), originY + (x >> 12));
  }

  (int, int) _fetchBand((int, int) loc) {
    final (x, y) = loc;
    final base = (y * atlas.bandTexWidth + x) * 4;
    final r = atlas.bandData[base + 0];
    final g = atlas.bandData[base + 1];
    final b = atlas.bandData[base + 2];
    final a = atlas.bandData[base + 3];
    return (r | (g << 8), b | (a << 8));
  }

  (double, double, double, double, double, double) _fetchCurveRelative(
    int cx,
    int cy,
    double emX,
    double emY,
  ) {
    final base0 = (cy * atlas.curveTexWidth + cx) * 4;
    final base1 = (cy * atlas.curveTexWidth + cx + 1) * 4;
    final cd = atlas.curveData;
    return (
      cd[base0 + 0] - emX,
      cd[base0 + 1] - emY,
      cd[base0 + 2] - emX,
      cd[base0 + 3] - emY,
      cd[base1 + 0] - emX,
      cd[base1 + 1] - emY,
    );
  }
}
