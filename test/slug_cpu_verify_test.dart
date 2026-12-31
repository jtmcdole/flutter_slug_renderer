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

double averageCurvesPerBand(SlugAtlas atlas) {
  var totalEntries = 0;
  var totalBands = 0;
  for (final g in atlas.glyphs.values) {
    if (g.isEmpty) continue;
    final bc = g.bandCount * 2;
    for (var b = 0; b < bc; b++) {
      final x = (g.bandOriginX + b) & (kSlugAtlasWidth - 1);
      final y = g.bandOriginY + ((g.bandOriginX + b) >> 12);
      final base = (y * atlas.bandTexWidth + x) * 4;
      final count = atlas.bandData[base] | (atlas.bandData[base + 1] << 8);
      totalEntries += count;
      totalBands++;
    }
  }
  return totalBands == 0 ? 0.0 : totalEntries / totalBands;
}

void main() {
  const fontPath = 'assets/fonts/EBGaramond.ttf';

  test('Slug CPU evaluator rasterizes S, a, g, e with default 16 bands and matches 8-band coverage', () {
    expect(kSlugBandCount, equals(16));

    final engine = HbFontEngine.fromFile(fontPath);
    addTearDown(engine.dispose);

    const testChars = ['S', 'a', 'g', 'e'];
    final glyphIds = <String, int>{};
    for (final ch in testChars) {
      final shaped = engine.shape(ch);
      expect(shaped, hasLength(1), reason: 'Expected 1 glyph for "$ch"');
      glyphIds[ch] = shaped.first.glyphId;
    }

    final atlas16 = SlugBaker().bake(engine, glyphIds.values);
    final atlas8 = SlugBaker(bandCount: 8).bake(engine, glyphIds.values);
    final eval16 = SlugCpuEvaluator(atlas16);
    final eval8 = SlugCpuEvaluator(atlas8);

    expect(atlas16.bandCount, equals(16));
    expect(atlas16.glyphCount, equals(testChars.length));
    expect(atlas16.curveTexWidth, equals(kSlugAtlasWidth));
    expect(atlas16.bandTexWidth, equals(kSlugAtlasWidth));

    // 16 bands must materially reduce average curves evaluated per band vs 8.
    final avg16 = averageCurvesPerBand(atlas16);
    final avg8 = averageCurvesPerBand(atlas8);
    expect(avg16, lessThan(avg8 * 0.8));

    for (final ch in testChars) {
      final glyph16 = atlas16.glyphs[glyphIds[ch]]!;
      final glyph8 = atlas8.glyphs[glyphIds[ch]]!;
      final grid16 = eval16.rasterizeGlyph(glyph16, width: 32, height: 32);
      final grid8 = eval8.rasterizeGlyph(glyph8, width: 32, height: 32);

      // Corners of the padded 32x32 grid must be exterior (< 0.05).
      expect(
        grid16[0][0],
        lessThan(0.05),
        reason: 'Top-left exterior of "$ch"',
      );
      expect(
        grid16[0][31],
        lessThan(0.05),
        reason: 'Top-right exterior of "$ch"',
      );
      expect(
        grid16[31][0],
        lessThan(0.05),
        reason: 'Bottom-left exterior of "$ch"',
      );
      expect(
        grid16[31][31],
        lessThan(0.05),
        reason: 'Bottom-right exterior of "$ch"',
      );

      // Interior pixels must reach > 0.9 coverage and match 8-band reference.
      var solidPixels = 0;
      var maxCov = 0.0;
      var maxDiff = 0.0;
      for (var r = 0; r < 32; r++) {
        for (var c = 0; c < 32; c++) {
          final cov = grid16[r][c];
          maxCov = math.max(maxCov, cov);
          if (cov > 0.9) solidPixels++;
          maxDiff = math.max(maxDiff, (cov - grid8[r][c]).abs());
        }
      }
      expect(maxCov, greaterThan(0.95), reason: 'Peak coverage of "$ch"');
      expect(
        solidPixels,
        greaterThan(40),
        reason: 'Expected substantial solid stroke area for "$ch"',
      );
      expect(
        maxDiff,
        lessThan(0.02),
        reason: '16-band vs 8-band parity for "$ch" (maxDiff=$maxDiff)',
      );

      // Characters 'a', 'g', and 'e' must have enclosed hollow counters (< 0.1).
      if (ch == 'a' || ch == 'g' || ch == 'e') {
        final hollowCount = countEnclosedHollowPixels(grid16);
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
