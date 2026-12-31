import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:gpu_text/src/font/hb_font_engine.dart';
import 'package:gpu_text/src/slug/slug_baker.dart';
import 'package:gpu_text/src/slug/slug_cpu_eval.dart';

/// Flood-fills exterior pixels (`cov < 0.1`) starting from the 4 border edges
/// and returns the set of interior hollow counter pixels (`cov < 0.1` not
/// reachable from the border).
int countEnclosedHollowPixels(List<List<double>> grid) {
  final h = grid.length;
  final w = grid[0].length;
  final visited = List.generate(h, (_) => List<bool>.filled(w, false));
  final queue = <(int, int)>[];

  void tryEnqueue(int r, int c) {
    if (r < 0 || r >= h || c < 0 || c >= w) return;
    if (visited[r][c]) return;
    if (grid[r][c] >= 0.1) return;
    visited[r][c] = true;
    queue.add((r, c));
  }

  for (var c = 0; c < w; c++) {
    tryEnqueue(0, c);
    tryEnqueue(h - 1, c);
  }
  for (var r = 0; r < h; r++) {
    tryEnqueue(r, 0);
    tryEnqueue(r, w - 1);
  }

  var head = 0;
  while (head < queue.length) {
    final (r, c) = queue[head++];
    tryEnqueue(r - 1, c);
    tryEnqueue(r + 1, c);
    tryEnqueue(r, c - 1);
    tryEnqueue(r, c + 1);
  }

  var enclosed = 0;
  for (var r = 0; r < h; r++) {
    for (var c = 0; c < w; c++) {
      if (!visited[r][c] && grid[r][c] < 0.1) {
        enclosed++;
      }
    }
  }
  return enclosed;
}

void main() {
  const fontPath = 'assets/fonts/EBGaramond.ttf';

  test('Slug CPU evaluator rasterizes S, a, g, e with crisp interiors and hollow counters', () {
    final engine = HbFontEngine.fromFile(fontPath);
    addTearDown(engine.dispose);

    const testChars = ['S', 'a', 'g', 'e'];
    final glyphIds = <String, int>{};
    for (final ch in testChars) {
      final shaped = engine.shape(ch);
      expect(shaped, hasLength(1), reason: 'Expected 1 glyph for "$ch"');
      glyphIds[ch] = shaped.first.glyphId;
    }

    final baker = SlugBaker(bandCount: 8);
    final atlas = baker.bake(engine, glyphIds.values);
    final eval = SlugCpuEvaluator(atlas);

    expect(atlas.glyphCount, equals(testChars.length));
    expect(atlas.curveTexWidth, equals(kSlugAtlasWidth));
    expect(atlas.bandTexWidth, equals(kSlugAtlasWidth));

    for (final ch in testChars) {
      final glyph = atlas.glyphs[glyphIds[ch]]!;
      final grid = eval.rasterizeGlyph(glyph, width: 32, height: 32);

      // Print ASCII art so visual verification is visible in test logs.
      // ignore: avoid_print
      print(
        '--- Glyph "$ch" (id=${glyph.glyphId}, curves=${glyph.curveCount}) ---',
      );
      // ignore: avoid_print
      print(SlugCpuEvaluator.toAsciiArt(grid));

      // Corners of the padded 32x32 grid must be exterior (< 0.05).
      expect(grid[0][0], lessThan(0.05), reason: 'Top-left exterior of "$ch"');
      expect(
        grid[0][31],
        lessThan(0.05),
        reason: 'Top-right exterior of "$ch"',
      );
      expect(
        grid[31][0],
        lessThan(0.05),
        reason: 'Bottom-left exterior of "$ch"',
      );
      expect(
        grid[31][31],
        lessThan(0.05),
        reason: 'Bottom-right exterior of "$ch"',
      );

      // Interior pixels must reach > 0.9 coverage.
      var solidPixels = 0;
      var maxCov = 0.0;
      for (final row in grid) {
        for (final cov in row) {
          maxCov = math.max(maxCov, cov);
          if (cov > 0.9) solidPixels++;
        }
      }
      expect(maxCov, greaterThan(0.95), reason: 'Peak coverage of "$ch"');
      expect(
        solidPixels,
        greaterThan(40),
        reason: 'Expected substantial solid stroke area for "$ch"',
      );

      // Characters 'a', 'g', and 'e' must have enclosed hollow counters (< 0.1).
      if (ch == 'a' || ch == 'g' || ch == 'e') {
        final hollowCount = countEnclosedHollowPixels(grid);
        expect(
          hollowCount,
          greaterThanOrEqualTo(4),
          reason:
              'Expected hollow counter inside "$ch", found $hollowCount pixels',
        );
      }
    }
  });
}
