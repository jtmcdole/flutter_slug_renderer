import 'dart:math' as math;

import 'package:flutter/scheduler.dart';

import 'gpu_timeline.dart';

/// Immutable summary of cold-start bake and per-page pipeline timings.
final class ColdPipelineStats {
  const ColdPipelineStats({
    required this.fontAndAtlasBakeMs,
    required this.pageLayoutMs,
    required this.pageMeshBuildMs,
    required this.pageCount,
    required this.totalCharacters,
    required this.uniqueGlyphCount,
    required this.totalCurves,
    required this.curveTexWidth,
    required this.curveTexHeight,
    required this.bandTexWidth,
    required this.bandTexHeight,
  });

  final double fontAndAtlasBakeMs;
  final double pageLayoutMs;
  final double pageMeshBuildMs;
  final int pageCount;
  final int totalCharacters;
  final int uniqueGlyphCount;
  final int totalCurves;
  final int curveTexWidth;
  final int curveTexHeight;
  final int bandTexWidth;
  final int bandTexHeight;

  double get avgPerPageLayoutMs =>
      pageCount > 0 ? pageLayoutMs / pageCount : 0.0;
}

/// Aggregated timing report from the 600-frame automated multi-page curl sweep.
final class BenchmarkResult {
  const BenchmarkResult({
    required this.totalFrames,
    required this.elapsedMs,
    required this.effectiveFps,
    required this.buildP50Ms,
    required this.buildP95Ms,
    required this.buildP99Ms,
    required this.rasterP50Ms,
    required this.rasterP95Ms,
    required this.rasterP99Ms,
    required this.totalP50Ms,
    required this.totalP95Ms,
    required this.totalP99Ms,
    required this.pagesSwept,
    this.gpuP50Ms = 0.0,
    this.gpuP95Ms = 0.0,
    this.gpuP99Ms = 0.0,
  });

  final int totalFrames;
  final double elapsedMs;
  final double effectiveFps;
  final double buildP50Ms;
  final double buildP95Ms;
  final double buildP99Ms;
  final double rasterP50Ms;
  final double rasterP95Ms;
  final double rasterP99Ms;
  final double totalP50Ms;
  final double totalP95Ms;
  final double totalP99Ms;
  final int pagesSwept;
  final double gpuP50Ms;
  final double gpuP95Ms;
  final double gpuP99Ms;
}

/// Automated 600-frame multi-page curl benchmark harness capturing real
/// `SchedulerBinding.instance.addTimingsCallback` build & raster latencies
/// alongside optional GPU command-buffer completion timings.
final class BenchmarkHarness {
  BenchmarkHarness({
    this.totalFrames = 600,
    this.pagesToSweep = 4,
    this.gpuTracker,
    required this.onStep,
    required this.onComplete,
  });

  final int totalFrames;
  final int pagesToSweep;
  final GpuCompletionTracker? gpuTracker;

  /// Invoked every frame with `(pageOffset, curlProgress, angleDeg, frameIndex)`.
  final void Function(
    int pageOffset,
    double curlProgress,
    double angleDeg,
    int frameIndex,
  )
  onStep;

  final void Function(BenchmarkResult result) onComplete;

  bool _running = false;
  bool get isRunning => _running;

  int _frameIndex = 0;
  int get frameIndex => _frameIndex;

  final Stopwatch _wallClock = Stopwatch();
  final List<double> _buildMs = [];
  final List<double> _rasterMs = [];
  final List<double> _totalMs = [];

  Ticker? _ticker;

  void start(TickerProvider vsync) {
    if (_running) return;
    _running = true;
    _frameIndex = 0;
    _buildMs.clear();
    _rasterMs.clear();
    _totalMs.clear();
    gpuTracker
      ?..reset()
      ..startSession();
    _wallClock
      ..reset()
      ..start();

    SchedulerBinding.instance.addTimingsCallback(_onFrameTimings);
    _ticker = vsync.createTicker(_onTick)..start();
  }

  void cancel() {
    if (!_running) return;
    _running = false;
    _ticker?.stop();
    _ticker?.dispose();
    _ticker = null;
    SchedulerBinding.instance.removeTimingsCallback(_onFrameTimings);
    gpuTracker?.stopSession();
    _wallClock.stop();
  }

  void _onTick(Duration elapsed) {
    if (!_running) return;

    if (_frameIndex >= totalFrames) {
      _finish();
      return;
    }

    GpuTimeline.run('gpu_text.benchmarkTick', () {
      final framesPerTurn = totalFrames / pagesToSweep;
      final turnIdx = (_frameIndex ~/ framesPerTurn).clamp(0, pagesToSweep - 1);
      final localT = (_frameIndex - turnIdx * framesPerTurn) / framesPerTurn;
      // Smooth ease-in-out sweep across [0..1] so every frame exercises active curl.
      final smoothT = 0.5 - 0.5 * math.cos(math.pi * localT.clamp(0.0, 1.0));
      final angleDeg = 14.0 * math.sin(2.0 * math.pi * localT + turnIdx * 0.9);

      onStep(turnIdx, smoothT, angleDeg, _frameIndex);
      _frameIndex++;
    });
  }

  void _onFrameTimings(List<FrameTiming> timings) {
    if (!_running) return;
    for (final t in timings) {
      _buildMs.add(t.buildDuration.inMicroseconds / 1000.0);
      _rasterMs.add(t.rasterDuration.inMicroseconds / 1000.0);
      _totalMs.add(t.totalSpan.inMicroseconds / 1000.0);
    }
  }

  void _finish() {
    _running = false;
    _ticker?.stop();
    _ticker?.dispose();
    _ticker = null;
    SchedulerBinding.instance.removeTimingsCallback(_onFrameTimings);
    gpuTracker?.stopSession();
    _wallClock.stop();

    final elapsedMs = math.max(1.0, _wallClock.elapsedMicroseconds / 1000.0);
    final effectiveFps = (_frameIndex * 1000.0) / elapsedMs;
    final (gpuP50, gpuP95, gpuP99) =
        gpuTracker?.percentiles() ?? (0.0, 0.0, 0.0);

    final result = BenchmarkResult(
      totalFrames: _frameIndex,
      elapsedMs: elapsedMs,
      effectiveFps: effectiveFps,
      buildP50Ms: _percentile(_buildMs, 0.50),
      buildP95Ms: _percentile(_buildMs, 0.95),
      buildP99Ms: _percentile(_buildMs, 0.99),
      rasterP50Ms: _percentile(_rasterMs, 0.50),
      rasterP95Ms: _percentile(_rasterMs, 0.95),
      rasterP99Ms: _percentile(_rasterMs, 0.99),
      totalP50Ms: _percentile(_totalMs, 0.50),
      totalP95Ms: _percentile(_totalMs, 0.95),
      totalP99Ms: _percentile(_totalMs, 0.99),
      pagesSwept: pagesToSweep,
      gpuP50Ms: gpuP50,
      gpuP95Ms: gpuP95,
      gpuP99Ms: gpuP99,
    );
    onComplete(result);
  }

  static double _percentile(List<double> samples, double q) {
    if (samples.isEmpty) return 0.0;
    final sorted = List<double>.of(samples)..sort();
    final idx = ((sorted.length - 1) * q).round().clamp(0, sorted.length - 1);
    return sorted[idx];
  }
}
