import 'package:flutter_test/flutter_test.dart';
import 'package:gpu_text/src/corpus/gutenberg_loader.dart';
import 'package:gpu_text/src/font/hb_font_engine.dart';
import 'package:gpu_text/src/layout/page_layouter.dart';
import 'package:gpu_text/src/slug/slug_baker.dart';

void main() {
  const fontPath = 'assets/fonts/EBGaramond.ttf';
  const corpusPath = 'assets/corpus/maltese_falcon.html';

  test(
    'GutenbergLoader parses full Maltese Falcon cleanly with decoded entities',
    () {
      final doc = GutenbergLoader.loadFromFile(corpusPath);

      expect(doc.title, equals('THE MALTESE FALCON'));
      expect(doc.blocks.length, greaterThan(1500));
      expect(doc.totalCharacters, greaterThan(300000));

      final chapterNums = doc.blocks
          .where(
            (b) =>
                b.kind == BookBlockKind.chapterNumber &&
                b.text.startsWith('CHAPTER '),
          )
          .length;
      final chapterTitles = doc.blocks
          .where((b) => b.kind == BookBlockKind.chapterTitle)
          .length;
      expect(chapterNums, equals(20));
      expect(chapterTitles, equals(20));
      expect(doc.blocks.last.text, equals('THE END'));
      expect(
        doc.blocks.any((b) => b.text.contains('TRANSCRIBER NOTES')),
        isFalse,
      );

      // Chapter 1 heading & opening sentence check
      expect(doc.blocks[0].kind, equals(BookBlockKind.chapterNumber));
      expect(doc.blocks[0].text, equals('CHAPTER 1'));
      expect(doc.blocks[1].kind, equals(BookBlockKind.chapterTitle));
      expect(doc.blocks[1].text, equals('SPADE & ARCHER'));
      expect(doc.blocks[2].kind, equals(BookBlockKind.paragraphNoIndent));
      expect(doc.blocks[2].text, contains('Samuel Spade'));
      expect(doc.blocks[2].text, contains('\u2014')); // em-dash
      expect(doc.blocks[2].text, isNot(contains('<')));
      expect(doc.blocks[2].text, isNot(contains('&amp;')));
    },
  );

  test('PageLayouter paginates 4+ pages (>10,000 chars) and builds 4x1 glyph strip meshes', () {
    final engine = HbFontEngine.fromFile(fontPath);
    addTearDown(engine.dispose);

    final doc = GutenbergLoader.loadFromFile(corpusPath);
    const config = PageLayoutConfig();
    final book = PageLayouter.paginate(doc, engine, config: config);

    expect(book.pages.length, greaterThanOrEqualTo(180));
    expect(book.totalCharacters, greaterThan(300000));
    expect(book.uniqueGlyphIds.length, greaterThan(50));

    final atlas = SlugBaker(bandCount: 8).bake(engine, book.uniqueGlyphIds);
    expect(atlas.glyphCount, equals(book.uniqueGlyphIds.length));

    final page0 = book.pages.first;
    final mesh = PageLayouter.buildPageMesh(
      page0,
      atlas,
      pageWidth: config.pageWidth,
    );

    expect(mesh.glyphCount, greaterThan(200));
    expect(mesh.vertexCount, equals(mesh.glyphCount * 10));
    expect(mesh.indexCount, equals(mesh.glyphCount * 24));
    expect(
      mesh.vertices.length,
      equals(mesh.vertexCount * PageGlyphMesh.floatsPerVertex),
    );
    expect(mesh.indices.length, equals(mesh.indexCount));

    // Verify all page coordinates lie strictly within the page bounds (with small AA pad).
    for (var v = 0; v < mesh.vertexCount; v++) {
      final base = v * PageGlyphMesh.floatsPerVertex;
      final px = mesh.vertices[base + 0];
      final py = mesh.vertices[base + 1];
      expect(px, greaterThanOrEqualTo(-5.0));
      expect(px, lessThanOrEqualTo(config.pageWidth + 5.0));
      expect(py, greaterThanOrEqualTo(-5.0));
      expect(py, lessThanOrEqualTo(config.pageHeight + 5.0));
    }

    // Verify mirrored verso mesh mirrors X symmetrically around pageWidth/2.
    final versoMesh = PageLayouter.buildPageMesh(
      page0,
      atlas,
      pageWidth: config.pageWidth,
      mirrorHorizontally: true,
    );
    expect(versoMesh.vertexCount, equals(mesh.vertexCount));
    for (var v = 0; v < 20; v++) {
      final base = v * PageGlyphMesh.floatsPerVertex;
      final pxNormal = mesh.vertices[base + 0];
      final pxVerso = versoMesh.vertices[base + 0];
      expect(pxVerso, closeTo(config.pageWidth - pxNormal, 1e-4));
      expect(versoMesh.vertices[base + 7], equals(-1.0)); // mirrorSign
    }
  });

  test('buildPageMesh emits 1x1 flat quads with 60% fewer vertices and 75% fewer triangles', () {
    final engine = HbFontEngine.fromFile(fontPath);
    addTearDown(engine.dispose);

    final doc = GutenbergLoader.loadFromFile(corpusPath);
    const config = PageLayoutConfig();
    final book = PageLayouter.paginate(
      doc,
      engine,
      config: config,
      maxPages: 2,
    );
    final atlas = SlugBaker().bake(engine, book.uniqueGlyphIds);
    final page0 = book.pages.first;

    final stripMesh = PageLayouter.buildPageMesh(
      page0,
      atlas,
      pageWidth: config.pageWidth,
    );
    final flatMesh = PageLayouter.buildPageMesh(
      page0,
      atlas,
      pageWidth: config.pageWidth,
      horizontalSubdivisions: PageGlyphMesh.flatSubdivisions,
    );

    expect(flatMesh.glyphCount, equals(stripMesh.glyphCount));
    expect(flatMesh.vertexCount, equals(flatMesh.glyphCount * 4));
    expect(flatMesh.indexCount, equals(flatMesh.glyphCount * 6));
    expect(flatMesh.vertexCount * 10, equals(stripMesh.vertexCount * 4));
    expect(flatMesh.indexCount * 4, equals(stripMesh.indexCount));

    // Check outward dilation directions on the 4 corners of each flat glyph quad.
    for (var g = 0; g < 10 && g < flatMesh.glyphCount; g++) {
      final vBase = g * 4;
      // Top-left (0), Top-right (1), Bottom-left (2), Bottom-right (3)
      expect(flatMesh.vertices[(vBase + 0) * 16 + 4], equals(-1.0));
      expect(flatMesh.vertices[(vBase + 0) * 16 + 5], equals(1.0));
      expect(flatMesh.vertices[(vBase + 1) * 16 + 4], equals(1.0));
      expect(flatMesh.vertices[(vBase + 1) * 16 + 5], equals(1.0));
      expect(flatMesh.vertices[(vBase + 2) * 16 + 4], equals(-1.0));
      expect(flatMesh.vertices[(vBase + 2) * 16 + 5], equals(-1.0));
      expect(flatMesh.vertices[(vBase + 3) * 16 + 4], equals(1.0));
      expect(flatMesh.vertices[(vBase + 3) * 16 + 5], equals(-1.0));

      // Verify 2 triangles reference vertices inside [vBase, vBase + 3].
      final iBase = g * 6;
      expect(
        flatMesh.indices.sublist(iBase, iBase + 6),
        equals([vBase, vBase + 2, vBase + 1, vBase + 1, vBase + 2, vBase + 3]),
      );
    }

    // Check horizontal mirroring parity for flat quads as well.
    final flatMirrored = PageLayouter.buildPageMesh(
      page0,
      atlas,
      pageWidth: config.pageWidth,
      mirrorHorizontally: true,
      horizontalSubdivisions: PageGlyphMesh.flatSubdivisions,
    );
    expect(flatMirrored.vertexCount, equals(flatMesh.vertexCount));
    for (var v = 0; v < 16 && v < flatMesh.vertexCount; v++) {
      final base = v * PageGlyphMesh.floatsPerVertex;
      expect(
        flatMirrored.vertices[base + 0],
        closeTo(config.pageWidth - flatMesh.vertices[base + 0], 1e-4),
      );
      expect(flatMirrored.vertices[base + 7], equals(-1.0));
    }

    // Reject invalid horizontalSubdivisions < 1.
    expect(
      () => PageLayouter.buildPageMesh(
        page0,
        atlas,
        pageWidth: config.pageWidth,
        horizontalSubdivisions: 0,
      ),
      throwsArgumentError,
    );
  });
}
