import 'package:flutter/services.dart' show rootBundle;
import 'package:http/http.dart' as http;

import 'corpus_cache.dart' as corpus_cache;

/// Semantic block type parsed from Project Gutenberg HTML.
enum BookBlockKind { chapterNumber, chapterTitle, paragraph, paragraphNoIndent }

/// A single cleaned text block from the book corpus.
final class BookBlock {
  const BookBlock({required this.kind, required this.text});

  final BookBlockKind kind;
  final String text;
}

/// Parsed book content ready for pagination and GPU text layout.
final class BookDocument {
  const BookDocument({
    required this.title,
    required this.author,
    required this.blocks,
    required this.sourceLabel,
  });

  final String title;
  final String author;
  final List<BookBlock> blocks;
  final String sourceLabel;

  int get totalCharacters {
    var count = 0;
    for (final b in blocks) {
      count += b.text.length;
    }
    return count;
  }
}

/// Loads and parses *The Maltese Falcon* (Project Gutenberg #77600) from either
/// the bundled offline excerpt asset or live Gutenberg HTML with local caching.
final class GutenbergLoader {
  GutenbergLoader._();

  static const String gutenbergUrl =
      'https://www.gutenberg.org/cache/epub/77600/pg77600-images.html';
  static const String bundledAssetPath = 'assets/corpus/maltese_falcon.html';

  static final RegExp _blockPattern = RegExp(
    r'<div\s+class="h1"[^>]*>([\s\S]*?)</div>|'
    r'<h2\b[^>]*>([\s\S]*?)</h2>|'
    r'<p\b([^>]*)>([\s\S]*?)</p>',
    caseSensitive: false,
  );

  static final RegExp _tagPattern = RegExp(r'<[^>]+>');
  static final RegExp _whitespacePattern = RegExp(r'\s+');
  static final RegExp _numericEntityPattern = RegExp(r'&#(\d+);');
  static final RegExp _hexEntityPattern = RegExp(r'&#x([0-9a-fA-F]+);');

  /// Loads the bundled full novel (Chapters 1-20) from Flutter assets.
  static Future<BookDocument> loadBundledAsset() async {
    final html = await rootBundle.loadString(bundledAssetPath);
    return parseHtml(html, sourceLabel: 'Bundled Full Book (Ch. 1-20)');
  }

  /// Synchronously loads and parses an HTML file from disk (for unit tests).
  static BookDocument loadFromFile(String path) {
    final html = corpus_cache.readLocalFileSync(path);
    return parseHtml(html, sourceLabel: 'Local File');
  }

  /// Fetches the full Project Gutenberg #77600 HTML with temp-directory disk
  /// caching on native platforms. Throws on network failure so callers can fall
  /// back cleanly.
  static Future<BookDocument> loadLiveOrCached({
    http.Client? client,
    Duration timeout = const Duration(seconds: 12),
  }) async {
    const cacheFilename = 'gpu_text_pg77600.html';
    final cached = await corpus_cache.readCachedCorpusHtml(cacheFilename);
    if (cached != null && cached.length > 50000) {
      return parseHtml(cached, sourceLabel: 'Gutenberg #77600 (Cached)');
    }

    final httpClient = client ?? http.Client();
    try {
      final response = await httpClient
          .get(Uri.parse(gutenbergUrl))
          .timeout(timeout);
      if (response.statusCode != 200) {
        throw StateError(
          'Gutenberg fetch failed with HTTP ${response.statusCode}',
        );
      }
      final html = response.body;
      await corpus_cache.writeCachedCorpusHtml(cacheFilename, html);
      return parseHtml(html, sourceLabel: 'Gutenberg #77600 (Live)');
    } finally {
      if (client == null) {
        httpClient.close();
      }
    }
  }

  /// Parses Project Gutenberg #77600 HTML into clean book blocks starting at
  /// Chapter 1 and stopping before the Gutenberg footer boilerplate.
  static BookDocument parseHtml(
    String html, {
    String sourceLabel = 'Parsed HTML',
  }) {
    // Trim Gutenberg header boilerplate: start at Chapter 1 (<div class="h1">).
    var startIdx = html.indexOf('<div class="h1">');
    if (startIdx < 0) {
      startIdx = html.indexOf('<h2 class="nobreak">');
    }
    if (startIdx < 0) {
      startIdx = 0;
    }

    // Trim Gutenberg transcriber notes & footer boilerplate.
    var endIdx = html.indexOf('TRANSCRIBER NOTES', startIdx);
    if (endIdx < 0 || endIdx <= startIdx) {
      endIdx = html.indexOf('id="pg-footer"', startIdx);
    }
    if (endIdx < 0 || endIdx <= startIdx) {
      endIdx = html.indexOf('THE FULL PROJECT GUTENBERG', startIdx);
    }
    if (endIdx < 0 || endIdx <= startIdx) {
      endIdx = html.length;
    }

    final body = html.substring(startIdx, endIdx);
    final blocks = <BookBlock>[];

    for (final match in _blockPattern.allMatches(body)) {
      final chapNumRaw = match.group(1);
      final chapTitleRaw = match.group(2);
      final pAttrs = match.group(3);
      final pBodyRaw = match.group(4);

      if (chapNumRaw != null) {
        final cleaned = _cleanText(chapNumRaw);
        if (cleaned.isNotEmpty) {
          blocks.add(
            BookBlock(
              kind: BookBlockKind.chapterNumber,
              text: 'CHAPTER $cleaned',
            ),
          );
        }
      } else if (chapTitleRaw != null) {
        final cleaned = _cleanText(chapTitleRaw);
        if (cleaned.isNotEmpty) {
          blocks.add(
            BookBlock(kind: BookBlockKind.chapterTitle, text: cleaned),
          );
        }
      } else if (pBodyRaw != null) {
        final attrs = pAttrs ?? '';
        final cleaned = _cleanText(pBodyRaw);
        if (cleaned.isEmpty) continue;
        // Skip structural spacer lines, but keep the final "THE END" colophon.
        if (attrs.contains('class="line"')) {
          if (cleaned == 'THE END') {
            blocks.add(
              const BookBlock(
                kind: BookBlockKind.chapterNumber,
                text: 'THE END',
              ),
            );
          }
          continue;
        }
        final isNoIndent = attrs.contains('noindent');
        blocks.add(
          BookBlock(
            kind: isNoIndent
                ? BookBlockKind.paragraphNoIndent
                : BookBlockKind.paragraph,
            text: cleaned,
          ),
        );
      }
    }

    return BookDocument(
      title: 'THE MALTESE FALCON',
      author: 'DASHIELL HAMMETT',
      blocks: List<BookBlock>.unmodifiable(blocks),
      sourceLabel: sourceLabel,
    );
  }

  static String _cleanText(String raw) {
    final withoutTags = raw.replaceAll(_tagPattern, ' ');
    final decoded = decodeHtmlEntities(withoutTags);
    return decoded.replaceAll(_whitespacePattern, ' ').trim();
  }

  /// Decodes common named, decimal, and hex HTML entities into Unicode text.
  static String decodeHtmlEntities(String input) {
    if (!input.contains('&')) return input;
    var out = input
        .replaceAll('&nbsp;', ' ')
        .replaceAll('&mdash;', '\u2014')
        .replaceAll('&ndash;', '\u2013')
        .replaceAll('&ldquo;', '\u201C')
        .replaceAll('&rdquo;', '\u201D')
        .replaceAll('&lsquo;', '\u2018')
        .replaceAll('&rsquo;', '\u2019')
        .replaceAll('&hellip;', '\u2026')
        .replaceAll('&quot;', '"')
        .replaceAll('&apos;', "'")
        .replaceAll('&lt;', '<')
        .replaceAll('&gt;', '>')
        .replaceAll('&amp;', '&');

    if (out.contains('&#')) {
      out = out.replaceAllMapped(_numericEntityPattern, (m) {
        final code = int.tryParse(m.group(1)!);
        return code != null ? String.fromCharCode(code) : m.group(0)!;
      });
      out = out.replaceAllMapped(_hexEntityPattern, (m) {
        final code = int.tryParse(m.group(1)!, radix: 16);
        return code != null ? String.fromCharCode(code) : m.group(0)!;
      });
    }
    return out;
  }
}
