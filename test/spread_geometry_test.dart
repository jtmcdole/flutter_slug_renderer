import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter_test/flutter_test.dart';
import 'package:gpu_text/src/gpu/page_curl_types.dart';
import 'package:gpu_text/src/layout/page_layouter.dart';

PaginatedBook _dummyBook(int pageCount) {
  return PaginatedBook(
    config: const PageLayoutConfig(),
    pages: List<LayoutPage>.generate(
      pageCount,
      (i) => LayoutPage(
        pageIndex: i,
        glyphs: const [],
        characterCount: 0,
        lineCount: 0,
      ),
    ),
    uniqueGlyphIds: const {},
    totalCharacters: 0,
    totalGlyphs: 0,
    layoutDurationMs: 0.0,
  );
}

void main() {
  test(
    '2-up spread indexing maps cover, middle spreads, and odd/even ends',
    () {
      // 5-page book (odd): (null, 0), (1, 2), (3, 4)
      expect(PageCurlShared.maxSpreadIndex(5), equals(2));
      expect(PageCurlShared.spreadPages(0, 5), equals((null, 0)));
      expect(PageCurlShared.spreadPages(1, 5), equals((1, 2)));
      expect(PageCurlShared.spreadPages(2, 5), equals((3, 4)));

      // 4-page book (even): (null, 0), (1, 2), (3, null)
      expect(PageCurlShared.maxSpreadIndex(4), equals(2));
      expect(PageCurlShared.spreadPages(0, 4), equals((null, 0)));
      expect(PageCurlShared.spreadPages(1, 4), equals((1, 2)));
      expect(PageCurlShared.spreadPages(2, 4), equals((3, null)));

      // Single-page round-trip to spreads
      expect(PageCurlShared.spreadForPage(0, 10), equals(0));
      expect(PageCurlShared.spreadForPage(1, 10), equals(1));
      expect(PageCurlShared.spreadForPage(2, 10), equals(1));
      expect(PageCurlShared.spreadForPage(3, 10), equals(2));
      expect(PageCurlShared.spreadForPage(4, 10), equals(2));
    },
  );

  test('2-up forward turn at t=1 lands flush on left slot with full lighting blend', () {
    final book = _dummyBook(6);
    const viewport = ui.Size(1280, 720);
    final geom = PageCurlShared.computeFrameGeometry(
      book: book,
      logicalSize: viewport,
      physW: 1280,
      physH: 720,
      params: const PageCurlParams(
        frontPageIndex: 2,
        backPageIndex: 4,
        versoPageIndex: 3,
        staticPageIndex: 1,
        twoPageSpread: true,
        turningBackward: false,
        progress: 1.0,
        angleDeg: 18.0,
        baseRadius: 58.0,
      ),
    );

    expect(geom.landingBlend, closeTo(1.0, 1e-6));
    expect(geom.dirX, closeTo(1.0, 1e-6));
    expect(geom.dirY, closeTo(0.0, 1e-6));
    expect(geom.effectiveRadius, closeTo(1.0, 1e-6));
    expect(geom.turnSpineOnRight, equals(0.0));
    expect(geom.staticSpineOnRight, equals(1.0));
    expect(geom.turnPageOffsetX, closeTo(viewport.width * 0.5, 1e-6));
    expect(
      geom.staticPageOffsetX,
      closeTo(viewport.width * 0.5 - geom.pageW, 1e-6),
    );

    // Verify overturned flap world X maps turning page [0..pageW] onto
    // left page [spineX - pageW .. spineX].
    for (final x in [10.0, geom.pageW * 0.5, geom.pageW]) {
      final s = (x - geom.curlOriginX) * geom.dirX;
      final xyX = x - (2.0 * s - math.pi * geom.effectiveRadius) * geom.dirX;
      final worldX = geom.turnPageOffsetX + xyX;
      expect(worldX, closeTo(geom.turnPageOffsetX - x, 1e-4));
    }
  });

  test('2-up backward turn at t=1 lands flush on right slot with mirrored verso aligned', () {
    final book = _dummyBook(6);
    const viewport = ui.Size(1280, 720);
    final geom = PageCurlShared.computeFrameGeometry(
      book: book,
      logicalSize: viewport,
      physW: 1280,
      physH: 720,
      params: const PageCurlParams(
        frontPageIndex: 3,
        backPageIndex: 1,
        versoPageIndex: 2,
        staticPageIndex: 4,
        twoPageSpread: true,
        turningBackward: true,
        progress: 1.0,
        angleDeg: -16.0,
        baseRadius: 58.0,
      ),
    );

    expect(geom.landingBlend, closeTo(1.0, 1e-6));
    expect(geom.dirX, closeTo(-1.0, 1e-6));
    expect(geom.dirY, closeTo(0.0, 1e-6));
    expect(geom.effectiveRadius, closeTo(1.0, 1e-6));
    expect(geom.turnSpineOnRight, equals(1.0));
    expect(geom.staticSpineOnRight, equals(0.0));
    expect(
      geom.turnPageOffsetX,
      closeTo(viewport.width * 0.5 - geom.pageW, 1e-6),
    );
    expect(geom.staticPageOffsetX, closeTo(viewport.width * 0.5, 1e-6));

    // Verify mirrored verso glyph at rawPageX -> local x = pageW - rawPageX
    // lands at world X = spineX + rawPageX on the right page.
    final spineX = viewport.width * 0.5;
    for (final rawPageX in [0.0, 54.0, geom.pageW * 0.5, geom.pageW - 10.0]) {
      final localX = geom.pageW - rawPageX;
      final s = (localX - geom.curlOriginX) * geom.dirX;
      final xyX =
          localX - (2.0 * s - math.pi * geom.effectiveRadius) * geom.dirX;
      final worldX = geom.turnPageOffsetX + xyX;
      expect(worldX, closeTo(spineX + rawPageX, 1e-4));
    }
  });
}
