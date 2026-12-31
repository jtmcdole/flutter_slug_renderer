import 'dart:io';

String readLocalFileSync(String path) => File(path).readAsStringSync();

Future<String?> readCachedCorpusHtml(String filename) async {
  final cacheFile = File(
    '${Directory.systemTemp.path}${Platform.pathSeparator}$filename',
  );
  if (await cacheFile.exists()) {
    return cacheFile.readAsString();
  }
  return null;
}

Future<void> writeCachedCorpusHtml(String filename, String html) async {
  final cacheFile = File(
    '${Directory.systemTemp.path}${Platform.pathSeparator}$filename',
  );
  try {
    await cacheFile.writeAsString(html);
  } on FileSystemException {
    // Caching is best-effort.
  }
}
