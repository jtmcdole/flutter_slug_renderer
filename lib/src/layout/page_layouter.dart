import 'dart:math' as math;
import 'dart:typed_data';

import '../corpus/gutenberg_loader.dart';
import '../font/hb_font_engine.dart';
import '../slug/slug_baker.dart';

/// Configuration controlling book page dimensions, margins, and typography.
final class PageLayoutConfig {
  const PageLayoutConfig({
    this.pageWidth = 540.0,
    this.pageHeight = 740.0,
    this.marginLeft = 58.0,
    this.marginRight = 50.0,
    this.marginTop = 64.0,
    this.marginBottom = 60.0,
    this.bodyFontSize = 15.5,
    this.chapterTitleFontSize = 20.0,
    this.chapterNumberFontSize = 12.5,
    this.runningHeaderFontSize = 10.5,
    this.lineHeightMultiplier = 1.42,
    this.paragraphSpacingEm = 0.35,
    this.firstLineIndentEm = 1.65,
    this.justifyBody = true,
  });

  final double pageWidth;
  final double pageHeight;
  final double marginLeft;
  final double marginRight;
  final double marginTop;
  final double marginBottom;
  final double bodyFontSize;
  final double chapterTitleFontSize;
  final double chapterNumberFontSize;
  final double runningHeaderFontSize;
  final double lineHeightMultiplier;
  final double paragraphSpacingEm;
  final double firstLineIndentEm;
  final bool justifyBody;

  double get contentWidth => pageWidth - marginLeft - marginRight;
  double get contentBottom => pageHeight - marginBottom;
}

/// A single shaped glyph placed at an exact page baseline position.
final class PositionedGlyph {
  const PositionedGlyph({
    required this.glyphId,
    required this.baselineX,
    required this.baselineY,
    required this.fontSizePx,
  });

  final int glyphId;
  final double baselineX;
  final double baselineY;
  final double fontSizePx;
}

/// One laid-out page of positioned glyphs.
final class LayoutPage {
  const LayoutPage({
    required this.pageIndex,
    required this.glyphs,
    required this.characterCount,
    required this.lineCount,
  });

  final int pageIndex;
  final List<PositionedGlyph> glyphs;
  final int characterCount;
  final int lineCount;
}

/// Result of paginating a [BookDocument] through [HbFontEngine].
final class PaginatedBook {
  const PaginatedBook({
    required this.config,
    required this.pages,
    required this.uniqueGlyphIds,
    required this.totalCharacters,
    required this.totalGlyphs,
    required this.layoutDurationMs,
  });

  final PageLayoutConfig config;
  final List<LayoutPage> pages;
  final Set<int> uniqueGlyphIds;
  final int totalCharacters;
  final int totalGlyphs;
  final double layoutDurationMs;
}

/// Packed GPU vertex & index buffers for a single page's Slug glyphs.
///
/// Each visible glyph is emitted as a `cols x 1` horizontal quad strip sharing
/// the same 16-float (64-byte) vertex layout:
/// - Flat mode (`cols = 1`): 4 vertices, 6 indices (2 triangles) per glyph.
/// - Curled mode (`cols = 4`): 10 vertices, 24 indices (8 triangles) per glyph.
final class PageGlyphMesh {
  const PageGlyphMesh({
    required this.vertices,
    required this.indices,
    required this.glyphCount,
    required this.vertexCount,
    required this.indexCount,
  });

  static const int floatsPerVertex = 16;
  static const int bytesPerVertex = floatsPerVertex * 4;
  static const int flatSubdivisions = 1;
  static const int stripSubdivisions = 4;
  static const int verticesPerGlyph = (stripSubdivisions + 1) * 2; // 10
  static const int indicesPerGlyph = stripSubdivisions * 6; // 24

  static int verticesForSubdivisions(int cols) => (cols + 1) * 2;
  static int indicesForSubdivisions(int cols) => cols * 6;

  final Float32List vertices;
  final Uint32List indices;
  final int glyphCount;
  final int vertexCount;
  final int indexCount;

  bool get isEmpty => indexCount == 0;
}

final class _ShapedWord {
  const _ShapedWord({
    required this.text,
    required this.glyphs,
    required this.advanceEm,
  });

  final String text;
  final List<ShapedGlyph> glyphs;
  final double advanceEm;
}

/// Greedy line-breaker and book paginator backed directly by [HbFontEngine].
final class PageLayouter {
  PageLayouter._();

  /// Shapes and paginates [document] into pages using [fontEngine].
  ///
  /// Optionally cap pagination to [maxPages] for fast startup or benchmarks.
  static PaginatedBook paginate(
    BookDocument document,
    HbFontEngine fontEngine, {
    PageLayoutConfig config = const PageLayoutConfig(),
    int? maxPages,
  }) {
    final sw = Stopwatch()..start();

    final spaceShaped = fontEngine.shape(' ');
    final spaceAdvanceEm = spaceShaped.isNotEmpty
        ? math.max(spaceShaped.first.xAdvance, 0.22)
        : 0.25;

    final wordCache = <String, _ShapedWord>{};
    _ShapedWord shapeWord(String word) {
      return wordCache.putIfAbsent(word, () {
        final glyphs = fontEngine.shape(word);
        var adv = 0.0;
        for (final g in glyphs) {
          adv += g.xAdvance;
        }
        return _ShapedWord(text: word, glyphs: glyphs, advanceEm: adv);
      });
    }

    final pages = <LayoutPage>[];
    final uniqueGlyphIds = <int>{};
    var currentGlyphs = <PositionedGlyph>[];
    var currentChars = 0;
    var currentLines = 0;
    var totalChars = 0;
    var totalGlyphs = 0;

    final ascender = fontEngine.metrics.ascender;
    final bodyLineHeight = config.bodyFontSize * config.lineHeightMultiplier;
    var cursorY = config.marginTop + ascender * config.bodyFontSize;

    void addRunningChrome(int pageIndex) {
      final headerY = config.marginTop * 0.56;
      final headerText = pageIndex.isEven ? document.title : document.author;
      final headerGlyphs = fontEngine.shape(headerText);
      var headerW = 0.0;
      for (final g in headerGlyphs) {
        headerW += g.xAdvance * config.runningHeaderFontSize;
      }
      var hx = (config.pageWidth - headerW) * 0.5;
      for (final g in headerGlyphs) {
        uniqueGlyphIds.add(g.glyphId);
        currentGlyphs.add(
          PositionedGlyph(
            glyphId: g.glyphId,
            baselineX: hx + g.xOffset * config.runningHeaderFontSize,
            baselineY: headerY - g.yOffset * config.runningHeaderFontSize,
            fontSizePx: config.runningHeaderFontSize,
          ),
        );
        hx += g.xAdvance * config.runningHeaderFontSize;
      }

      // Page number footer
      final pageNumText = '${pageIndex + 1}';
      final numGlyphs = fontEngine.shape(pageNumText);
      var numW = 0.0;
      for (final g in numGlyphs) {
        numW += g.xAdvance * config.runningHeaderFontSize;
      }
      final footerY = config.pageHeight - config.marginBottom * 0.45;
      var fx = (config.pageWidth - numW) * 0.5;
      for (final g in numGlyphs) {
        uniqueGlyphIds.add(g.glyphId);
        currentGlyphs.add(
          PositionedGlyph(
            glyphId: g.glyphId,
            baselineX: fx + g.xOffset * config.runningHeaderFontSize,
            baselineY: footerY - g.yOffset * config.runningHeaderFontSize,
            fontSizePx: config.runningHeaderFontSize,
          ),
        );
        fx += g.xAdvance * config.runningHeaderFontSize;
      }
    }

    void flushPage() {
      if (currentGlyphs.isEmpty) return;
      final pageIdx = pages.length;
      addRunningChrome(pageIdx);
      final finalized = List<PositionedGlyph>.unmodifiable(currentGlyphs);
      pages.add(
        LayoutPage(
          pageIndex: pageIdx,
          glyphs: finalized,
          characterCount: currentChars,
          lineCount: currentLines,
        ),
      );
      totalChars += currentChars;
      totalGlyphs += finalized.length;
      currentGlyphs = <PositionedGlyph>[];
      currentChars = 0;
      currentLines = 0;
      cursorY = config.marginTop + ascender * config.bodyFontSize;
    }

    bool reachedLimit() => maxPages != null && pages.length >= maxPages;

    void emitSingleLine(
      String text, {
      required double fontSizePx,
      required bool centered,
      double xStart = 0.0,
    }) {
      final shaped = fontEngine.shape(text);
      var widthPx = 0.0;
      for (final g in shaped) {
        widthPx += g.xAdvance * fontSizePx;
      }
      var penX = centered
          ? config.marginLeft + (config.contentWidth - widthPx) * 0.5
          : xStart;
      for (final g in shaped) {
        uniqueGlyphIds.add(g.glyphId);
        currentGlyphs.add(
          PositionedGlyph(
            glyphId: g.glyphId,
            baselineX: penX + g.xOffset * fontSizePx,
            baselineY: cursorY - g.yOffset * fontSizePx,
            fontSizePx: fontSizePx,
          ),
        );
        penX += g.xAdvance * fontSizePx;
      }
      currentChars += text.length;
      currentLines++;
    }

    void emitWordLine(
      List<_ShapedWord> lineWords, {
      required double fontSizePx,
      required double indentPx,
      required bool isLastLineOfParagraph,
    }) {
      if (lineWords.isEmpty) return;

      final availableW = config.contentWidth - indentPx;
      var wordsWidthPx = 0.0;
      for (final w in lineWords) {
        wordsWidthPx += w.advanceEm * fontSizePx;
      }

      final baseSpacePx = spaceAdvanceEm * fontSizePx;
      final gaps = lineWords.length - 1;
      var spacePx = baseSpacePx;

      if (config.justifyBody && !isLastLineOfParagraph && gaps > 0) {
        final stretched = (availableW - wordsWidthPx) / gaps;
        if (stretched >= baseSpacePx * 0.72 &&
            stretched <= baseSpacePx * 2.25) {
          spacePx = stretched;
        }
      }

      var penX = config.marginLeft + indentPx;
      for (var wi = 0; wi < lineWords.length; wi++) {
        final word = lineWords[wi];
        for (final g in word.glyphs) {
          uniqueGlyphIds.add(g.glyphId);
          currentGlyphs.add(
            PositionedGlyph(
              glyphId: g.glyphId,
              baselineX: penX + g.xOffset * fontSizePx,
              baselineY: cursorY - g.yOffset * fontSizePx,
              fontSizePx: fontSizePx,
            ),
          );
          penX += g.xAdvance * fontSizePx;
        }
        currentChars += word.text.length;
        if (wi < gaps) {
          penX += spacePx;
          currentChars += 1;
        }
      }
      currentLines++;
    }

    for (final block in document.blocks) {
      if (reachedLimit()) break;

      switch (block.kind) {
        case BookBlockKind.chapterNumber:
          // Start a new chapter nicely with breathing space (or a new page if
          // less than 30% of the page remains).
          if (currentLines > 0 &&
              cursorY >
                  config.marginTop +
                      (config.pageHeight -
                              config.marginTop -
                              config.marginBottom) *
                          0.65) {
            flushPage();
            if (reachedLimit()) break;
          } else if (currentLines > 0) {
            cursorY += bodyLineHeight * 1.4;
          } else {
            cursorY += bodyLineHeight * 0.7;
          }
          emitSingleLine(
            block.text,
            fontSizePx: config.chapterNumberFontSize,
            centered: true,
          );
          cursorY += config.chapterNumberFontSize * 1.75;

        case BookBlockKind.chapterTitle:
          if (cursorY > config.contentBottom - bodyLineHeight * 2.5) {
            flushPage();
            if (reachedLimit()) break;
          }
          emitSingleLine(
            block.text,
            fontSizePx: config.chapterTitleFontSize,
            centered: true,
          );
          cursorY += config.chapterTitleFontSize * 1.85;

        case BookBlockKind.paragraph:
        case BookBlockKind.paragraphNoIndent:
          final rawWords = block.text.split(' ');
          final words = <_ShapedWord>[
            for (final w in rawWords)
              if (w.isNotEmpty) shapeWord(w),
          ];
          if (words.isEmpty) continue;

          final baseSpacePx = spaceAdvanceEm * config.bodyFontSize;
          final firstIndentPx = block.kind == BookBlockKind.paragraph
              ? config.firstLineIndentEm * config.bodyFontSize
              : 0.0;

          var lineWords = <_ShapedWord>[];
          var lineWidthPx = 0.0;
          var isFirstLine = true;

          for (var i = 0; i < words.length; i++) {
            final word = words[i];
            final wordPx = word.advanceEm * config.bodyFontSize;
            final indentPx = isFirstLine ? firstIndentPx : 0.0;
            final maxLinePx = config.contentWidth - indentPx;

            final candidateW = lineWords.isEmpty
                ? wordPx
                : lineWidthPx + baseSpacePx + wordPx;

            if (lineWords.isNotEmpty && candidateW > maxLinePx) {
              if (cursorY > config.contentBottom) {
                flushPage();
                if (reachedLimit()) break;
              }
              emitWordLine(
                lineWords,
                fontSizePx: config.bodyFontSize,
                indentPx: indentPx,
                isLastLineOfParagraph: false,
              );
              cursorY += bodyLineHeight;
              lineWords = [word];
              lineWidthPx = wordPx;
              isFirstLine = false;
            } else {
              lineWords.add(word);
              lineWidthPx = candidateW;
            }
          }

          if (reachedLimit()) break;
          if (lineWords.isNotEmpty) {
            if (cursorY > config.contentBottom) {
              flushPage();
              if (reachedLimit()) break;
            }
            emitWordLine(
              lineWords,
              fontSizePx: config.bodyFontSize,
              indentPx: isFirstLine ? firstIndentPx : 0.0,
              isLastLineOfParagraph: true,
            );
            cursorY +=
                bodyLineHeight +
                config.bodyFontSize * config.paragraphSpacingEm;
          }
      }
    }

    if (!reachedLimit()) {
      flushPage();
    }

    sw.stop();
    return PaginatedBook(
      config: config,
      pages: List<LayoutPage>.unmodifiable(pages),
      uniqueGlyphIds: Set<int>.unmodifiable(uniqueGlyphIds),
      totalCharacters: totalChars,
      totalGlyphs: totalGlyphs,
      layoutDurationMs: sw.elapsedMicroseconds / 1000.0,
    );
  }

  /// Builds packed GPU vertex and index buffers for [page] using [atlas].
  ///
  /// Every non-empty glyph emits a `[horizontalSubdivisions]x1` quad strip
  /// (`4x1` by default for smooth 3D cylindrical curl deformation; pass
  /// [PageGlyphMesh.flatSubdivisions] = `1` for planar pages to save 60%
  /// vertices and 75% triangles). Set [mirrorHorizontally] to `true` for
  /// Layer 3 verso book pages so text un-mirrors cleanly on the overturned leaf.
  static PageGlyphMesh buildPageMesh(
    LayoutPage page,
    SlugAtlas atlas, {
    required double pageWidth,
    bool mirrorHorizontally = false,
    int horizontalSubdivisions = PageGlyphMesh.stripSubdivisions,
  }) {
    if (horizontalSubdivisions < 1) {
      throw ArgumentError.value(
        horizontalSubdivisions,
        'horizontalSubdivisions',
        'Must be at least 1.',
      );
    }

    // Count visible (non-whitespace / non-empty outline) glyphs first.
    var visibleCount = 0;
    for (final g in page.glyphs) {
      final entry = atlas.glyphs[g.glyphId];
      if (entry != null && !entry.isEmpty) {
        visibleCount++;
      }
    }

    if (visibleCount == 0) {
      return PageGlyphMesh(
        vertices: Float32List(0),
        indices: Uint32List(0),
        glyphCount: 0,
        vertexCount: 0,
        indexCount: 0,
      );
    }

    final cols = horizontalSubdivisions;
    final vertsPerGlyph = PageGlyphMesh.verticesForSubdivisions(cols);
    final indicesPerGlyph = PageGlyphMesh.indicesForSubdivisions(cols);
    final vertexCount = visibleCount * vertsPerGlyph;
    final indexCount = visibleCount * indicesPerGlyph;
    final vertices = Float32List(vertexCount * PageGlyphMesh.floatsPerVertex);
    final indices = Uint32List(indexCount);

    final mirrorSign = mirrorHorizontally ? -1.0 : 1.0;
    final invCols = 1.0 / cols;

    var vFloatOffset = 0;
    var iOffset = 0;
    var baseVertex = 0;

    for (final placed in page.glyphs) {
      final entry = atlas.glyphs[placed.glyphId];
      if (entry == null || entry.isEmpty) continue;

      final size = placed.fontSizePx;
      final minX = entry.minX;
      final maxX = entry.maxX;
      final minY = entry.minY;
      final maxY = entry.maxY;
      final spanX = maxX - minX;

      final topPageY = placed.baselineY - maxY * size;
      final botPageY = placed.baselineY - minY * size;

      final bScaleX = entry.bandScaleX;
      final bScaleY = entry.bandScaleY;
      final bOffX = entry.bandOffsetX;
      final bOffY = entry.bandOffsetY;
      final bOrigX = entry.bandOriginX.toDouble();
      final bOrigY = entry.bandOriginY.toDouble();
      final bCount = entry.bandCount.toDouble();

      // Emit top row (5 vertices: u = 0..4)
      for (var u = 0; u <= cols; u++) {
        final t = u * invCols;
        final emX = minX + t * spanX;
        final rawPageX = placed.baselineX + emX * size;
        final pageX = mirrorHorizontally ? (pageWidth - rawPageX) : rawPageX;
        final dilateX = u == 0 ? -1.0 : (u == cols ? 1.0 : 0.0);

        vertices[vFloatOffset++] = pageX;
        vertices[vFloatOffset++] = topPageY;
        vertices[vFloatOffset++] = emX;
        vertices[vFloatOffset++] = maxY;
        vertices[vFloatOffset++] = dilateX;
        vertices[vFloatOffset++] = 1.0;
        vertices[vFloatOffset++] = size;
        vertices[vFloatOffset++] = mirrorSign;
        vertices[vFloatOffset++] = bScaleX;
        vertices[vFloatOffset++] = bScaleY;
        vertices[vFloatOffset++] = bOffX;
        vertices[vFloatOffset++] = bOffY;
        vertices[vFloatOffset++] = bOrigX;
        vertices[vFloatOffset++] = bOrigY;
        vertices[vFloatOffset++] = bCount;
        vertices[vFloatOffset++] = 0.0;
      }

      // Emit bottom row (5 vertices: u = 0..4)
      for (var u = 0; u <= cols; u++) {
        final t = u * invCols;
        final emX = minX + t * spanX;
        final rawPageX = placed.baselineX + emX * size;
        final pageX = mirrorHorizontally ? (pageWidth - rawPageX) : rawPageX;
        final dilateX = u == 0 ? -1.0 : (u == cols ? 1.0 : 0.0);

        vertices[vFloatOffset++] = pageX;
        vertices[vFloatOffset++] = botPageY;
        vertices[vFloatOffset++] = emX;
        vertices[vFloatOffset++] = minY;
        vertices[vFloatOffset++] = dilateX;
        vertices[vFloatOffset++] = -1.0;
        vertices[vFloatOffset++] = size;
        vertices[vFloatOffset++] = mirrorSign;
        vertices[vFloatOffset++] = bScaleX;
        vertices[vFloatOffset++] = bScaleY;
        vertices[vFloatOffset++] = bOffX;
        vertices[vFloatOffset++] = bOffY;
        vertices[vFloatOffset++] = bOrigX;
        vertices[vFloatOffset++] = bOrigY;
        vertices[vFloatOffset++] = bCount;
        vertices[vFloatOffset++] = 0.0;
      }

      // Emit 4 sub-quads (8 triangles = 24 indices)
      for (var k = 0; k < cols; k++) {
        final t0 = baseVertex + k;
        final t1 = baseVertex + k + 1;
        final b0 = baseVertex + (cols + 1) + k;
        final b1 = baseVertex + (cols + 1) + k + 1;

        indices[iOffset++] = t0;
        indices[iOffset++] = b0;
        indices[iOffset++] = t1;
        indices[iOffset++] = t1;
        indices[iOffset++] = b0;
        indices[iOffset++] = b1;
      }

      baseVertex += vertsPerGlyph;
    }

    return PageGlyphMesh(
      vertices: vertices,
      indices: indices,
      glyphCount: visibleCount,
      vertexCount: vertexCount,
      indexCount: indexCount,
    );
  }
}
