String readLocalFileSync(String path) {
  throw UnsupportedError(
    'Reading local files synchronously ($path) is not supported on Web.',
  );
}

Future<String?> readCachedCorpusHtml(String filename) async => null;

Future<void> writeCachedCorpusHtml(String filename, String html) async {}
