import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:vector_math/vector_math.dart' as vm;

import '../layout/page_layouter.dart';

/// Immutable parameters describing the current 3D page-curl camera & fold state.
final class PageCurlParams {
  const PageCurlParams({
    required this.frontPageIndex,
    required this.backPageIndex,
    this.versoPageIndex,
    this.progress = 0.0,
    this.angleDeg = 12.0,
    this.baseRadius = 56.0,
    this.zoom = 1.0,
    this.zoomPan = ui.Offset.zero,
    this.showVersoText = true,
    this.opticalStemBoost = true,
  });

  final int frontPageIndex;
  final int backPageIndex;
  final int? versoPageIndex;

  /// Curl progress in `[0.0, 1.0]`.
  final double progress;

  /// Fold axis tilt angle in degrees (`[-25, +25]`).
  final double angleDeg;

  /// Base cylinder radius in logical page pixels (`[20, 120]`).
  final double baseRadius;

  /// Crispness Inspector camera magnification (`1.0`, `2.5`, `6.0`).
  final double zoom;

  /// Optional pan offset in logical page pixels when zoomed.
  final ui.Offset zoomPan;

  /// `true` = Book Leaf Verso Text; `false` = Translucent Paper Back bleed-through.
  final bool showVersoText;

  /// Enables subtle optical stem weight enhancement in `slug_text.frag`.
  final bool opticalStemBoost;

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other is PageCurlParams &&
            other.frontPageIndex == frontPageIndex &&
            other.backPageIndex == backPageIndex &&
            other.versoPageIndex == versoPageIndex &&
            other.progress == progress &&
            other.angleDeg == angleDeg &&
            other.baseRadius == baseRadius &&
            other.zoom == zoom &&
            other.zoomPan == zoomPan &&
            other.showVersoText == showVersoText &&
            other.opticalStemBoost == opticalStemBoost);
  }

  @override
  int get hashCode => Object.hash(
    frontPageIndex,
    backPageIndex,
    versoPageIndex,
    progress,
    angleDeg,
    baseRadius,
    zoom,
    zoomPan,
    showVersoText,
    opticalStemBoost,
  );
}

/// Byte offsets of `FrameUniforms` (`std140` layout, 7 vec4s = 112 bytes).
final class FrameUniformOffsets {
  const FrameUniformOffsets({
    required this.totalSize,
    required this.viewportAndZoom,
    required this.camAndFb,
    required this.curlGeom,
    required this.curlParams,
    required this.pageRect,
    required this.inkColor,
    required this.paperColor,
  });

  /// Canonical GLSL `std140` offsets used by WebGL2 and as reflection fallback.
  static const FrameUniformOffsets std140 = FrameUniformOffsets(
    totalSize: 112,
    viewportAndZoom: 0,
    camAndFb: 16,
    curlGeom: 32,
    curlParams: 48,
    pageRect: 64,
    inkColor: 80,
    paperColor: 96,
  );

  final int totalSize;
  final int viewportAndZoom;
  final int camAndFb;
  final int curlGeom;
  final int curlParams;
  final int pageRect;
  final int inkColor;
  final int paperColor;
}

/// Resolved per-frame cylinder and camera geometry shared by native & Web.
final class FrameGeometry {
  const FrameGeometry({
    required this.logicalW,
    required this.logicalH,
    required this.physW,
    required this.physH,
    required this.effectiveZoom,
    required this.camCenterX,
    required this.camCenterY,
    required this.curlOriginX,
    required this.curlOriginY,
    required this.dirX,
    required this.dirY,
    required this.effectiveRadius,
    required this.maxCurlS,
    required this.pageOffsetX,
    required this.pageOffsetY,
    required this.pageW,
    required this.pageH,
    required this.opticalBoost,
    required this.isCurling,
  });

  final double logicalW;
  final double logicalH;
  final double physW;
  final double physH;
  final double effectiveZoom;
  final double camCenterX;
  final double camCenterY;
  final double curlOriginX;
  final double curlOriginY;
  final double dirX;
  final double dirY;
  final double effectiveRadius;
  final double maxCurlS;
  final double pageOffsetX;
  final double pageOffsetY;
  final double pageW;
  final double pageH;
  final double opticalBoost;
  final bool isCurling;
}

/// Shared constants, palette, uniform packing, and geometry helpers for
/// `PageCurlRenderer` across `flutter_gpu` (native) and WebGL2 (Web).
abstract final class PageCurlShared {
  static const double camDist = 1800.0;

  // Disjoint 3-bit hardware stencil masks for Front-to-Back (L3 -> L2 -> L1).
  static const int stencilMaskL3 = 0x01;
  static const int stencilMaskL2 = 0x02;
  static const int stencilMaskL1 = 0x04;

  // Warm library desk (#231F1C), cream paper (#FAF6EE), charcoal ink (#1E1A16).
  static final vm.Vector4 deskClearColor = vm.Vector4(0.137, 0.122, 0.110, 1.0);
  static final vm.Vector4 frontPaperColor = vm.Vector4(
    0.980,
    0.965,
    0.933,
    1.0,
  );
  static final vm.Vector4 versoPaperColor = vm.Vector4(
    0.953,
    0.925,
    0.878,
    1.0,
  );
  static final vm.Vector4 inkDark = vm.Vector4(0.118, 0.102, 0.086, 1.0);
  static final vm.Vector4 inkBleedThrough = vm.Vector4(0.16, 0.14, 0.12, 0.14);

  /// Computes cylindrical fold geometry and camera focus for a single frame.
  static FrameGeometry computeFrameGeometry({
    required PaginatedBook book,
    required ui.Size logicalSize,
    required int physW,
    required int physH,
    required PageCurlParams params,
  }) {
    final pageW = book.config.pageWidth;
    final pageH = book.config.pageHeight;

    final availW = logicalSize.width * 0.88;
    final availH = logicalSize.height * 0.90;
    final fitScale = math.min(availW / (pageW * 1.18), availH / pageH);
    final effectiveZoom = params.zoom * fitScale;

    final pageOffsetX = (logicalSize.width - pageW) * 0.5 + pageW * 0.08;
    final pageOffsetY = (logicalSize.height - pageH) * 0.5;

    final t = params.progress.clamp(0.0, 1.0);
    final isCurling = t > 0.0005;

    final effectiveRadius = math.max(
      14.0,
      params.baseRadius * (0.48 + 0.52 * math.sin(math.pi * t)),
    );

    final angleRad = params.angleDeg.clamp(-30.0, 30.0) * (math.pi / 180.0);
    final dirX = math.cos(angleRad);
    final dirY = math.sin(angleRad);

    final c1 = pageW * dirX;
    final c2 = pageH * dirY;
    final c3 = c1 + c2;
    final projMin = math.min(math.min(0.0, c1), math.min(c2, c3));
    final projMax = math.max(math.max(0.0, c1), math.max(c2, c3));

    final endProj = projMin - pageW * 0.10;
    final originProj = projMax + (endProj - projMax) * t;

    final midProj = (pageW * 0.5) * dirX + (pageH * 0.5) * dirY;
    final shift = originProj - midProj;
    final curlOriginX = pageW * 0.5 + shift * dirX;
    final curlOriginY = pageH * 0.5 + shift * dirY;
    final maxCurlS = math.max(0.0, projMax - originProj);

    var camCenterX = logicalSize.width * 0.5;
    var camCenterY = logicalSize.height * 0.5;
    if (params.zoom > 1.05) {
      final ridgeLocalX = (curlOriginX + effectiveRadius * dirX).clamp(
        pageW * 0.12,
        pageW * 0.88,
      );
      final ridgeLocalY = (curlOriginY + effectiveRadius * dirY).clamp(
        pageH * 0.15,
        pageH * 0.85,
      );
      final blend = ((params.zoom - 1.0) / 1.5).clamp(0.0, 1.0);
      final targetX = pageOffsetX + ridgeLocalX;
      final targetY = pageOffsetY + ridgeLocalY;
      camCenterX =
          camCenterX + (targetX - camCenterX) * blend + params.zoomPan.dx;
      camCenterY =
          camCenterY + (targetY - camCenterY) * blend + params.zoomPan.dy;
    }

    return FrameGeometry(
      logicalW: logicalSize.width,
      logicalH: logicalSize.height,
      physW: physW.toDouble(),
      physH: physH.toDouble(),
      effectiveZoom: effectiveZoom,
      camCenterX: camCenterX,
      camCenterY: camCenterY,
      curlOriginX: curlOriginX,
      curlOriginY: curlOriginY,
      dirX: dirX,
      dirY: dirY,
      effectiveRadius: effectiveRadius,
      maxCurlS: maxCurlS,
      pageOffsetX: pageOffsetX,
      pageOffsetY: pageOffsetY,
      pageW: pageW,
      pageH: pageH,
      opticalBoost: params.opticalStemBoost ? 1.0 : 0.0,
      isCurling: isCurling,
    );
  }

  /// Writes `FrameUniforms` into [data] at [off] in little-endian float32.
  static void packFrameUniforms({
    required ByteData data,
    required FrameUniformOffsets off,
    required FrameGeometry geom,
    required double curlActive,
    required double layerMode,
    required vm.Vector4 inkColor,
    required vm.Vector4 paperColor,
  }) {
    _writeVec4(
      data,
      off.viewportAndZoom,
      geom.logicalW,
      geom.logicalH,
      geom.effectiveZoom,
      camDist,
    );
    _writeVec4(
      data,
      off.camAndFb,
      geom.camCenterX,
      geom.camCenterY,
      geom.physW,
      geom.physH,
    );
    _writeVec4(
      data,
      off.curlGeom,
      geom.curlOriginX,
      geom.curlOriginY,
      geom.dirX,
      geom.dirY,
    );
    _writeVec4(
      data,
      off.curlParams,
      geom.effectiveRadius,
      curlActive,
      layerMode,
      geom.maxCurlS,
    );
    _writeVec4(
      data,
      off.pageRect,
      geom.pageOffsetX,
      geom.pageOffsetY,
      geom.pageW,
      geom.pageH,
    );
    _writeVec4(
      data,
      off.inkColor,
      inkColor.x,
      inkColor.y,
      inkColor.z,
      inkColor.w,
    );
    _writeVec4(
      data,
      off.paperColor,
      paperColor.x,
      paperColor.y,
      paperColor.z,
      geom.opticalBoost,
    );
  }

  static void _writeVec4(
    ByteData data,
    int offset,
    double x,
    double y,
    double z,
    double w,
  ) {
    data.setFloat32(offset + 0, x, Endian.little);
    data.setFloat32(offset + 4, y, Endian.little);
    data.setFloat32(offset + 8, z, Endian.little);
    data.setFloat32(offset + 12, w, Endian.little);
  }

  /// Builds a subdivided unit-UV paper mesh (`[0..1] x [0..1]`).
  static (Float32List, Uint16List) buildPaperGrid(int cols, int rows) {
    final vertCount = (cols + 1) * (rows + 1);
    final vertices = Float32List(vertCount * 2);
    var v = 0;
    for (var r = 0; r <= rows; r++) {
      final tv = r / rows;
      for (var c = 0; c <= cols; c++) {
        final tu = c / cols;
        vertices[v++] = tu;
        vertices[v++] = tv;
      }
    }

    final indices = Uint16List(cols * rows * 6);
    var i = 0;
    final stride = cols + 1;
    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        final tl = r * stride + c;
        final tr = tl + 1;
        final bl = tl + stride;
        final br = bl + 1;
        indices[i++] = tl;
        indices[i++] = bl;
        indices[i++] = tr;
        indices[i++] = tr;
        indices[i++] = bl;
        indices[i++] = br;
      }
    }
    return (vertices, indices);
  }
}
