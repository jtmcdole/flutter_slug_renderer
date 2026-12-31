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
    this.staticPageIndex,
    this.twoPageSpread = false,
    this.turningBackward = false,
    this.progress = 0.0,
    this.angleDeg = 12.0,
    this.baseRadius = 56.0,
    this.zoom = 1.0,
    this.zoomPan = ui.Offset.zero,
    this.showVersoText = true,
    this.opticalStemBoost = true,
  });

  /// Turning leaf front face (right page on forward 2-up, left page on backward
  /// 2-up, active page in 1-up). May be `null` on the final left-only spread.
  final int? frontPageIndex;

  /// Revealed background page underneath [frontPageIndex] on the turning side.
  /// May be `null` (desk visible) at book start/end boundaries.
  final int? backPageIndex;

  /// Back/verso face of the turning leaf (lands face-up on the opposite half
  /// of the book in 2-up mode).
  final int? versoPageIndex;

  /// Static opposite page of a 2-up spread (`left` page during forward turn,
  /// `right` page during backward turn; `null` on Spread 0 or in 1-up mode).
  final int? staticPageIndex;

  /// `true` = open-book 2-up spread; `false` = single-page 1-up view.
  final bool twoPageSpread;

  /// `false` = right-to-left forward turn; `true` = left-to-right backward turn.
  final bool turningBackward;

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
            other.staticPageIndex == staticPageIndex &&
            other.twoPageSpread == twoPageSpread &&
            other.turningBackward == turningBackward &&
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
    staticPageIndex,
    twoPageSpread,
    turningBackward,
    progress,
    angleDeg,
    baseRadius,
    zoom,
    zoomPan,
    showVersoText,
    opticalStemBoost,
  );
}

/// Byte offsets of `FrameUniforms` (`std140` layout, 8 vec4s = 128 bytes).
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
    required this.spreadParams,
  });

  /// Canonical GLSL `std140` offsets used by WebGL2 and as reflection fallback.
  static const FrameUniformOffsets std140 = FrameUniformOffsets(
    totalSize: 128,
    viewportAndZoom: 0,
    camAndFb: 16,
    curlGeom: 32,
    curlParams: 48,
    pageRect: 64,
    inkColor: 80,
    paperColor: 96,
    spreadParams: 112,
  );

  final int totalSize;
  final int viewportAndZoom;
  final int camAndFb;
  final int curlGeom;
  final int curlParams;
  final int pageRect;
  final int inkColor;
  final int paperColor;
  final int spreadParams;
}

/// Resolved per-frame cylinder, spread placement, and camera geometry shared
/// by native (`flutter_gpu`) and Web (`WebGL2`) renderers.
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
    required this.staticCurlOriginX,
    required this.dirX,
    required this.dirY,
    required this.effectiveRadius,
    required this.maxCurlS,
    required this.turnPageOffsetX,
    required this.staticPageOffsetX,
    required this.pageOffsetY,
    required this.pageW,
    required this.pageH,
    required this.turnSpineOnRight,
    required this.staticSpineOnRight,
    required this.landingBlend,
    required this.versoPaperColor,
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
  final double staticCurlOriginX;
  final double dirX;
  final double dirY;
  final double effectiveRadius;
  final double maxCurlS;
  final double turnPageOffsetX;
  final double staticPageOffsetX;
  final double pageOffsetY;
  final double pageW;
  final double pageH;
  final double turnSpineOnRight;
  final double staticSpineOnRight;
  final double landingBlend;
  final vm.Vector4 versoPaperColor;
  final double opticalBoost;
  final bool isCurling;
}

/// Shared constants, palette, spread indexing, uniform packing, and geometry
/// helpers for `PageCurlRenderer` across `flutter_gpu` (native) and WebGL2.
abstract final class PageCurlShared {
  static const double camDist = 1800.0;

  /// Maximum GPU page meshes retained per cache (`flat`, `curled`, `verso`)
  /// so navigating full 200+ page books stays within bounded VRAM.
  static const int maxCachedPageMeshes = 24;

  // Disjoint 4-bit hardware stencil masks for Front-to-Back (L3 -> L2 -> L1 -> L0).
  static const int stencilMaskL3 = 0x01;
  static const int stencilMaskL2 = 0x02;
  static const int stencilMaskL1 = 0x04;
  static const int stencilMaskL0 = 0x08;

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

  /// Maximum valid 2-up spread index for [pageCount] pages.
  ///
  /// Spread 0 shows `(null, page 0)` ("Page 1"), Spread 1 shows `(page 1, page 2)`
  /// ("Pages 2-3"), etc. For an even [pageCount], the final spread shows the
  /// last page alone on the left: `(pageCount - 1, null)`.
  static int maxSpreadIndex(int pageCount) =>
      pageCount <= 1 ? 0 : pageCount ~/ 2;

  /// Returns `(leftPageIndex, rightPageIndex)` for 2-up [spreadIndex].
  static (int?, int?) spreadPages(int spreadIndex, int pageCount) {
    if (pageCount <= 0) return (null, null);
    final k = spreadIndex.clamp(0, maxSpreadIndex(pageCount));
    final leftRaw = k == 0 ? -1 : (2 * k - 1);
    final rightRaw = 2 * k;
    return (
      (leftRaw >= 0 && leftRaw < pageCount) ? leftRaw : null,
      (rightRaw >= 0 && rightRaw < pageCount) ? rightRaw : null,
    );
  }

  /// Maps a 0-based single [pageIndex] to the 2-up spread containing it.
  static int spreadForPage(int pageIndex, int pageCount) {
    if (pageCount <= 1 || pageIndex <= 0) return 0;
    return ((pageIndex + 1) ~/ 2).clamp(0, maxSpreadIndex(pageCount));
  }

  static double _smoothstep(double edge0, double edge1, double x) {
    final u = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
  }

  /// Computes cylindrical fold geometry, spread offsets, and camera focus.
  static FrameGeometry computeFrameGeometry({
    required PaginatedBook book,
    required ui.Size logicalSize,
    required int physW,
    required int physH,
    required PageCurlParams params,
  }) {
    final pageW = book.config.pageWidth;
    final pageH = book.config.pageHeight;

    final double fitScale;
    final double turnPageOffsetX;
    final double staticPageOffsetX;
    final double turnSpineOnRight;
    final double staticSpineOnRight;

    if (params.twoPageSpread) {
      final availW = logicalSize.width * 0.92;
      final availH = logicalSize.height * 0.92;
      fitScale = math.min(availW / (pageW * 2.04), availH / pageH);
      final spineX = logicalSize.width * 0.5;
      final leftOffsetX = spineX - pageW;
      final rightOffsetX = spineX;

      if (params.turningBackward) {
        turnPageOffsetX = leftOffsetX;
        staticPageOffsetX = rightOffsetX;
        turnSpineOnRight = 1.0;
        staticSpineOnRight = 0.0;
      } else {
        turnPageOffsetX = rightOffsetX;
        staticPageOffsetX = leftOffsetX;
        turnSpineOnRight = 0.0;
        staticSpineOnRight = 1.0;
      }
    } else {
      final availW = logicalSize.width * 0.88;
      final availH = logicalSize.height * 0.90;
      fitScale = math.min(availW / (pageW * 1.18), availH / pageH);
      final centeredX = (logicalSize.width - pageW) * 0.5;
      turnPageOffsetX = centeredX;
      staticPageOffsetX = centeredX;
      turnSpineOnRight = 0.0;
      staticSpineOnRight = 0.0;
    }

    final effectiveZoom = params.zoom * fitScale;
    final pageOffsetY = (logicalSize.height - pageH) * 0.5;

    final t = params.progress.clamp(0.0, 1.0);
    final isCurling = t > 0.0005 && params.frontPageIndex != null;

    final double landingBlend;
    final double effectiveRadius;
    final double effectiveAngleDeg;
    if (params.twoPageSpread) {
      // Ease angle to 0 and radius down to ~1px near t=1 so the overturned
      // verso flap settles flush on the opposite half of the spread without
      // a geometry or brightness pop when the spread advances.
      landingBlend = _smoothstep(0.74, 1.0, t);
      final angleTaper = 1.0 - _smoothstep(0.65, 1.0, t);
      effectiveAngleDeg = params.angleDeg.clamp(-25.0, 25.0) * angleTaper;
      final radiusTaper = 1.0 - _smoothstep(0.72, 1.0, t);
      final rEnv = (0.45 + 0.55 * math.sin(math.pi * t)) * radiusTaper;
      effectiveRadius = math.max(1.0, params.baseRadius * rEnv);
    } else {
      landingBlend = 0.0;
      effectiveAngleDeg = params.angleDeg.clamp(-30.0, 30.0);
      effectiveRadius = math.max(
        14.0,
        params.baseRadius * (0.48 + 0.52 * math.sin(math.pi * t)),
      );
    }

    final angleRad = effectiveAngleDeg * (math.pi / 180.0);
    final dirX = params.turningBackward
        ? -math.cos(angleRad)
        : math.cos(angleRad);
    final dirY = math.sin(angleRad);

    final c1 = pageW * dirX;
    final c2 = pageH * dirY;
    final c3 = c1 + c2;
    final projMin = math.min(math.min(0.0, c1), math.min(c2, c3));
    final projMax = math.max(math.max(0.0, c1), math.max(c2, c3));

    final double endProj;
    if (params.twoPageSpread) {
      // Bound spine point is (0, pageH/2) for forward turns (right leaf) and
      // (pageW, pageH/2) for backward turns (left leaf). Placing originProj at
      // spineProj - (pi/2)*R at t=1 aligns xy.x exactly onto the opposite page.
      final spineProj =
          (params.turningBackward ? pageW * dirX : 0.0) + (pageH * 0.5) * dirY;
      endProj = spineProj - 0.5 * math.pi * effectiveRadius;
    } else {
      endProj = projMin - pageW * 0.10;
    }
    final originProj = projMax + (endProj - projMax) * t;

    final midProj = (pageW * 0.5) * dirX + (pageH * 0.5) * dirY;
    final shift = originProj - midProj;
    final curlOriginX = pageW * 0.5 + shift * dirX;
    final curlOriginY = pageH * 0.5 + shift * dirY;
    final maxCurlS = math.max(0.0, projMax - originProj);

    // Express the turning cylinder's origin in the static opposite page's local
    // coordinate system so flap drop shadows remain continuous across the spine.
    final staticCurlOriginX = params.turningBackward
        ? (curlOriginX - pageW)
        : (curlOriginX + pageW);

    final versoColor = vm.Vector4(
      versoPaperColor.x +
          (frontPaperColor.x - versoPaperColor.x) * landingBlend,
      versoPaperColor.y +
          (frontPaperColor.y - versoPaperColor.y) * landingBlend,
      versoPaperColor.z +
          (frontPaperColor.z - versoPaperColor.z) * landingBlend,
      1.0,
    );

    var camCenterX = logicalSize.width * 0.5;
    var camCenterY = logicalSize.height * 0.5;
    if (params.zoom > 1.05) {
      final blend = ((params.zoom - 1.0) / 1.5).clamp(0.0, 1.0);
      final double targetX;
      final double targetY;
      if (isCurling) {
        final ridgeLocalX = (curlOriginX + effectiveRadius * dirX).clamp(
          pageW * 0.10,
          pageW * 0.90,
        );
        final ridgeLocalY = (curlOriginY + effectiveRadius * dirY).clamp(
          pageH * 0.15,
          pageH * 0.85,
        );
        targetX = turnPageOffsetX + ridgeLocalX;
        targetY = pageOffsetY + ridgeLocalY;
      } else {
        targetX = logicalSize.width * 0.5;
        targetY = logicalSize.height * 0.5;
      }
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
      staticCurlOriginX: staticCurlOriginX,
      dirX: dirX,
      dirY: dirY,
      effectiveRadius: effectiveRadius,
      maxCurlS: maxCurlS,
      turnPageOffsetX: turnPageOffsetX,
      staticPageOffsetX: staticPageOffsetX,
      pageOffsetY: pageOffsetY,
      pageW: pageW,
      pageH: pageH,
      turnSpineOnRight: turnSpineOnRight,
      staticSpineOnRight: staticSpineOnRight,
      landingBlend: landingBlend,
      versoPaperColor: versoColor,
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
    double? pageOffsetXOverride,
    double? curlOriginXOverride,
    double? spineOnRightOverride,
    double? landingBlendOverride,
    double? maxCurlSOverride,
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
      curlOriginXOverride ?? geom.curlOriginX,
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
      maxCurlSOverride ?? geom.maxCurlS,
    );
    _writeVec4(
      data,
      off.pageRect,
      pageOffsetXOverride ?? geom.turnPageOffsetX,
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
    _writeVec4(
      data,
      off.spreadParams,
      spineOnRightOverride ?? geom.turnSpineOnRight,
      landingBlendOverride ?? geom.landingBlend,
      0.0,
      0.0,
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
