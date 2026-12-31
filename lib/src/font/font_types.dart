import 'dart:math' as math;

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
