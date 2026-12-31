import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:gpu_text/src/font/hb_font_engine.dart';

void main() {
  const fontPath = 'assets/fonts/EBGaramond.ttf';

  test('HbFontEngine shapes text and extracts closed quadratic contours', () {
    expect(File(fontPath).existsSync(), isTrue);

    final engine = HbFontEngine.fromFile(fontPath);
    addTearDown(engine.dispose);

    expect(engine.metrics.upem, greaterThan(0));
    expect(engine.metrics.ascender, greaterThan(0.5));
    expect(engine.metrics.descender, lessThan(0.0));
    expect(engine.metrics.lineHeight, greaterThan(0.8));

    const sample = 'The Maltese Falcon — Sam Spade.';
    final shaped = engine.shape(sample);
    expect(shaped, isNotEmpty);
    expect(shaped.length, greaterThanOrEqualTo(20));

    var nonEmptyOutlines = 0;
    for (final glyph in shaped) {
      expect(glyph.xAdvance, greaterThan(0.0));
      final outline = engine.extractOutline(glyph.glyphId);
      if (!outline.isEmpty) {
        nonEmptyOutlines++;
        expect(outline.maxX, greaterThan(outline.minX));
        expect(outline.maxY, greaterThan(outline.minY));

        // Verify all contours are closed: sum of signed edge endpoint vectors is ~0.
        var sumDx = 0.0;
        var sumDy = 0.0;
        for (final c in outline.curves) {
          sumDx += c.x3 - c.x1;
          sumDy += c.y3 - c.y1;
        }
        expect(sumDx.abs(), lessThan(1e-4));
        expect(sumDy.abs(), lessThan(1e-4));
      }
    }

    // All non-space characters should have non-empty outlines.
    expect(nonEmptyOutlines, greaterThanOrEqualTo(22));
  });

  test('HbFontEngine.fromBytes matches fromFile shaping', () {
    final bytes = File(fontPath).readAsBytesSync();
    final fromFile = HbFontEngine.fromFile(fontPath);
    final fromBytes = HbFontEngine.fromBytes(bytes);
    addTearDown(() {
      fromFile.dispose();
      fromBytes.dispose();
    });

    final a = fromFile.shape('Spade');
    final b = fromBytes.shape('Spade');
    expect(a.length, equals(b.length));
    for (var i = 0; i < a.length; i++) {
      expect(a[i].glyphId, equals(b[i].glyphId));
      expect(a[i].xAdvance, closeTo(b[i].xAdvance, 1e-6));
    }
  });
}
