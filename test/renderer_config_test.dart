import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter_test/flutter_test.dart';
import 'package:gpu_text/src/benchmark/gpu_timeline.dart';
import 'package:gpu_text/src/corpus/gutenberg_loader.dart';
import 'package:gpu_text/src/font/hb_font_engine.dart';
import 'package:gpu_text/src/gpu/page_curl_renderer.dart';
import 'package:gpu_text/src/layout/page_layouter.dart';
import 'package:gpu_text/src/slug/slug_baker.dart';

/// Pure-Dart mirror of `projectPagePos3(deformPagePoint(p, curlActive).pos3)`
/// returning screen pixel coordinates to verify `evalCurlWithJacobian` math.
(double, double) _projectToPixel({
  required double px,
  required double py,
  required bool curlActive,
  required double originX,
  required double originY,
  required double dirX,
  required double dirY,
  required double radius,
  required double pageOffsetX,
  required double pageOffsetY,
  required double camCenterX,
  required double camCenterY,
  required double camDist,
  required double zoom,
  required double viewportW,
  required double viewportH,
  required double fbW,
  required double fbH,
}) {
  final s = (px - originX) * dirX + (py - originY) * dirY;
  double x3;
  double y3;
  double z3;
  if (!curlActive || s <= 0.0) {
    x3 = px;
    y3 = py;
    z3 = 0.0;
  } else if (s < math.pi * radius) {
    final theta = s / radius;
    final sinT = math.sin(theta);
    final cosT = math.cos(theta);
    x3 = px + (radius * sinT - s) * dirX;
    y3 = py + (radius * sinT - s) * dirY;
    z3 = radius * (1.0 - cosT);
  } else {
    final shift = 2.0 * s - math.pi * radius;
    x3 = px - shift * dirX;
    y3 = py - shift * dirY;
    z3 = 2.0 * radius;
  }

  final relX = pageOffsetX + x3 - camCenterX;
  final relY = pageOffsetY + y3 - camCenterY;
  final w = math.max((camDist - z3) / camDist, 0.15);
  final ndcX = ((relX * zoom) / (0.5 * viewportW)) / w;
  final ndcY = (-(relY * zoom) / (0.5 * viewportH)) / w;
  return (ndcX * 0.5 * fbW, ndcY * 0.5 * fbH);
}

/// Pure-Dart mirror of `evalCurlWithJacobian` from `shaders/page_curl_math.glsl`.
(double, double) _analyticalPxPerPage({
  required double px,
  required double py,
  required bool curlActive,
  required double originX,
  required double originY,
  required double dirX,
  required double dirY,
  required double radius,
  required double pageOffsetX,
  required double pageOffsetY,
  required double camCenterX,
  required double camCenterY,
  required double camDist,
  required double zoom,
  required double viewportW,
  required double viewportH,
  required double fbW,
  required double fbH,
}) {
  if (!curlActive) {
    return (zoom * fbW / viewportW, zoom * fbH / viewportH);
  }

  final s = (px - originX) * dirX + (py - originY) * dirY;
  final piR = math.pi * radius;
  double x3;
  double y3;
  double z3;
  double dxx;
  double dxy;
  double dxz;
  double dyx;
  double dyy;
  double dyz;

  if (s <= 0.0) {
    x3 = px;
    y3 = py;
    z3 = 0.0;
    dxx = 1.0;
    dxy = 0.0;
    dxz = 0.0;
    dyx = 0.0;
    dyy = 1.0;
    dyz = 0.0;
  } else if (s < piR) {
    final theta = s / radius;
    final sinT = math.sin(theta);
    final cosT = math.cos(theta);
    x3 = px + (radius * sinT - s) * dirX;
    y3 = py + (radius * sinT - s) * dirY;
    z3 = radius * (1.0 - cosT);
    final cMinus1 = cosT - 1.0;
    dxx = 1.0 + cMinus1 * dirX * dirX;
    dxy = cMinus1 * dirX * dirY;
    dxz = sinT * dirX;
    dyx = cMinus1 * dirY * dirX;
    dyy = 1.0 + cMinus1 * dirY * dirY;
    dyz = sinT * dirY;
  } else {
    final shift = 2.0 * s - piR;
    x3 = px - shift * dirX;
    y3 = py - shift * dirY;
    z3 = 2.0 * radius;
    dxx = 1.0 - 2.0 * dirX * dirX;
    dxy = -2.0 * dirX * dirY;
    dxz = 0.0;
    dyx = -2.0 * dirY * dirX;
    dyy = 1.0 - 2.0 * dirY * dirY;
    dyz = 0.0;
  }

  final relX = pageOffsetX + x3 - camCenterX;
  final relY = pageOffsetY + y3 - camCenterY;
  final rawW = (camDist - z3) / camDist;
  final w = math.max(rawW, 0.15);
  final invW = 1.0 / w;
  final zPersp = rawW > 0.15 ? invW / camDist : 0.0;

  final scaleX = (zoom * fbW * invW) / viewportW;
  final scaleY = -(zoom * fbH * invW) / viewportH;

  final dPixXX = scaleX * (dxx + relX * dxz * zPersp);
  final dPixXY = scaleY * (dxy + relY * dxz * zPersp);
  final dPixYX = scaleX * (dyx + relX * dyz * zPersp);
  final dPixYY = scaleY * (dyy + relY * dyz * zPersp);

  return (
    math.sqrt(dPixXX * dPixXX + dPixXY * dPixXY),
    math.sqrt(dPixYX * dPixYX + dPixYY * dPixYY),
  );
}

void main() {
  test(
    'GpuCompletionTracker gates samples on session and computes percentiles',
    () {
      final tracker = GpuCompletionTracker(capacity: 5);
      expect(tracker.isActive, isFalse);
      expect(tracker.percentiles(), equals((0.0, 0.0, 0.0)));

      // Ignored while inactive.
      tracker.recordLatencyMs(12.5);
      expect(tracker.sampleCount, equals(0));

      tracker.startSession();
      expect(tracker.isActive, isTrue);
      for (final v in [5.0, 1.0, 4.0, 2.0, 3.0]) {
        tracker.recordLatencyMs(v);
      }
      expect(tracker.sampleCount, equals(5));
      expect(tracker.percentiles(), equals((3.0, 5.0, 5.0)));

      // Ring wraparound overwrites oldest slot cleanly.
      tracker.recordLatencyMs(10.0);
      expect(tracker.sampleCount, equals(5));
      final (p50, p95, p99) = tracker.percentiles();
      expect(p50, equals(3.0));
      expect(p95, equals(10.0));
      expect(p99, equals(10.0));

      tracker.stopSession();
      tracker.recordLatencyMs(99.0);
      expect(tracker.percentiles(), equals((3.0, 10.0, 10.0)));

      // Stale callbacks from a previous session are ignored even after a new
      // session starts.
      final firstSession = tracker.sessionId;
      tracker.reset();
      tracker.startSession();
      final secondSession = tracker.sessionId;
      expect(secondSession, greaterThan(firstSession));

      tracker.recordLatencyMs(42.0, sessionId: firstSession);
      expect(tracker.sampleCount, equals(0));

      tracker.recordLatencyMs(2.5, sessionId: secondSession);
      expect(tracker.sampleCount, equals(1));
      expect(tracker.percentiles(), equals((2.5, 2.5, 2.5)));

      tracker.reset();
      expect(tracker.sampleCount, equals(0));
      expect(tracker.percentiles(), equals((0.0, 0.0, 0.0)));
    },
  );

  test('PageCurlParams implements value equality and hashCode', () {
    const a = PageCurlParams(
      frontPageIndex: 1,
      backPageIndex: 2,
      versoPageIndex: 2,
      progress: 0.42,
      angleDeg: 10.0,
      baseRadius: 56.0,
      zoom: 2.5,
      zoomPan: ui.Offset(12.0, -8.0),
    );
    const b = PageCurlParams(
      frontPageIndex: 1,
      backPageIndex: 2,
      versoPageIndex: 2,
      progress: 0.42,
      angleDeg: 10.0,
      baseRadius: 56.0,
      zoom: 2.5,
      zoomPan: ui.Offset(12.0, -8.0),
    );
    const c = PageCurlParams(
      frontPageIndex: 1,
      backPageIndex: 2,
      versoPageIndex: 2,
      progress: 0.43,
      angleDeg: 10.0,
      baseRadius: 56.0,
      zoom: 2.5,
      zoomPan: ui.Offset(12.0, -8.0),
    );

    expect(a, equals(b));
    expect(a.hashCode, equals(b.hashCode));
    expect(a, isNot(equals(c)));
  });

  test('Flat 1x1 PageGlyphMesh cuts vertex buffer bytes by 60% on Page 1', () {
    final engine = HbFontEngine.fromFile('assets/fonts/EBGaramond.ttf');
    addTearDown(engine.dispose);

    final doc = GutenbergLoader.loadFromFile(
      'assets/corpus/maltese_falcon_excerpt.html',
    );
    final book = PageLayouter.paginate(doc, engine, maxPages: 1);
    final atlas = SlugBaker().bake(engine, book.uniqueGlyphIds);

    final curled = PageLayouter.buildPageMesh(
      book.pages.first,
      atlas,
      pageWidth: book.config.pageWidth,
      horizontalSubdivisions: PageGlyphMesh.stripSubdivisions,
    );
    final flat = PageLayouter.buildPageMesh(
      book.pages.first,
      atlas,
      pageWidth: book.config.pageWidth,
      horizontalSubdivisions: PageGlyphMesh.flatSubdivisions,
    );

    expect(
      flat.vertices.lengthInBytes,
      equals((curled.vertices.lengthInBytes * 4) ~/ 10),
    );
    expect(
      flat.indices.lengthInBytes,
      equals(curled.indices.lengthInBytes ~/ 4),
    );
  });

  test('Analytical vertex Jacobian matches central finite differences across all curl regions', () {
    const angleRad = 14.0 * math.pi / 180.0;
    final dirX = math.cos(angleRad);
    final dirY = math.sin(angleRad);
    const originX = 240.0;
    const originY = 370.0;
    const radius = 56.0;
    const pageOffsetX = 390.0;
    const pageOffsetY = 60.0;
    const camCenterX = 620.0;
    const camCenterY = 410.0;
    const camDist = 1800.0;
    const zoom = 2.5;
    const viewportW = 1280.0;
    const viewportH = 820.0;
    const fbW = 1920.0;
    const fbH = 1230.0;
    const eps = 1e-4;

    final testCases = <(String, double, double, bool)>[
      ('flat_disabled', 310.0, 220.0, false),
      ('s_negative', 120.0, 300.0, true),
      (
        'cylinder_quarter',
        originX + radius * 0.6 * dirX,
        originY + radius * 0.6 * dirY,
        true,
      ),
      (
        'cylinder_horizon',
        originX + radius * 0.5 * math.pi * dirX,
        originY + radius * 0.5 * math.pi * dirY,
        true,
      ),
      (
        'cylinder_three_quarter',
        originX + radius * 2.4 * dirX,
        originY + radius * 2.4 * dirY,
        true,
      ),
      (
        'overturned_flap',
        originX + radius * 4.2 * dirX,
        originY + radius * 4.2 * dirY,
        true,
      ),
    ];

    for (final (label, px, py, curlActive) in testCases) {
      final (ax, ay) = _analyticalPxPerPage(
        px: px,
        py: py,
        curlActive: curlActive,
        originX: originX,
        originY: originY,
        dirX: dirX,
        dirY: dirY,
        radius: radius,
        pageOffsetX: pageOffsetX,
        pageOffsetY: pageOffsetY,
        camCenterX: camCenterX,
        camCenterY: camCenterY,
        camDist: camDist,
        zoom: zoom,
        viewportW: viewportW,
        viewportH: viewportH,
        fbW: fbW,
        fbH: fbH,
      );

      final (xPlusX, xPlusY) = _projectToPixel(
        px: px + eps,
        py: py,
        curlActive: curlActive,
        originX: originX,
        originY: originY,
        dirX: dirX,
        dirY: dirY,
        radius: radius,
        pageOffsetX: pageOffsetX,
        pageOffsetY: pageOffsetY,
        camCenterX: camCenterX,
        camCenterY: camCenterY,
        camDist: camDist,
        zoom: zoom,
        viewportW: viewportW,
        viewportH: viewportH,
        fbW: fbW,
        fbH: fbH,
      );
      final (xMinusX, xMinusY) = _projectToPixel(
        px: px - eps,
        py: py,
        curlActive: curlActive,
        originX: originX,
        originY: originY,
        dirX: dirX,
        dirY: dirY,
        radius: radius,
        pageOffsetX: pageOffsetX,
        pageOffsetY: pageOffsetY,
        camCenterX: camCenterX,
        camCenterY: camCenterY,
        camDist: camDist,
        zoom: zoom,
        viewportW: viewportW,
        viewportH: viewportH,
        fbW: fbW,
        fbH: fbH,
      );
      final (yPlusX, yPlusY) = _projectToPixel(
        px: px,
        py: py + eps,
        curlActive: curlActive,
        originX: originX,
        originY: originY,
        dirX: dirX,
        dirY: dirY,
        radius: radius,
        pageOffsetX: pageOffsetX,
        pageOffsetY: pageOffsetY,
        camCenterX: camCenterX,
        camCenterY: camCenterY,
        camDist: camDist,
        zoom: zoom,
        viewportW: viewportW,
        viewportH: viewportH,
        fbW: fbW,
        fbH: fbH,
      );
      final (yMinusX, yMinusY) = _projectToPixel(
        px: px,
        py: py - eps,
        curlActive: curlActive,
        originX: originX,
        originY: originY,
        dirX: dirX,
        dirY: dirY,
        radius: radius,
        pageOffsetX: pageOffsetX,
        pageOffsetY: pageOffsetY,
        camCenterX: camCenterX,
        camCenterY: camCenterY,
        camDist: camDist,
        zoom: zoom,
        viewportW: viewportW,
        viewportH: viewportH,
        fbW: fbW,
        fbH: fbH,
      );

      final numDxX = (xPlusX - xMinusX) / (2.0 * eps);
      final numDxY = (xPlusY - xMinusY) / (2.0 * eps);
      final numDyX = (yPlusX - yMinusX) / (2.0 * eps);
      final numDyY = (yPlusY - yMinusY) / (2.0 * eps);

      final fx = math.sqrt(numDxX * numDxX + numDxY * numDxY);
      final fy = math.sqrt(numDyX * numDyX + numDyY * numDyY);

      expect(ax, closeTo(fx, 1e-4), reason: 'pxPerPageX mismatch at $label');
      expect(ay, closeTo(fy, 1e-4), reason: 'pxPerPageY mismatch at $label');
    }
  });
}
