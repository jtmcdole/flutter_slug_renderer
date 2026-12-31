import 'dart:developer' as developer;
import 'dart:typed_data';

/// Lightweight Perfetto / DevTools `Timeline` tracing helpers.
final class GpuTimeline {
  GpuTimeline._();

  /// Executes [action] inside a synchronous `dart:developer` `Timeline` span.
  @pragma('vm:prefer-inline')
  static T run<T>(String name, T Function() action) {
    developer.Timeline.startSync(name);
    try {
      return action();
    } finally {
      developer.Timeline.finishSync();
    }
  }
}

/// Pre-allocated ring sampler for GPU command-buffer completion latencies (ms).
///
/// Gate `CommandBuffer.submit(completionCallback:)` on [isActive] so interactive
/// frames outside benchmark runs allocate zero native persistent handles.
final class GpuCompletionTracker {
  GpuCompletionTracker({int capacity = 2048})
    : assert(capacity > 0),
      _samples = Float64List(capacity);

  final Float64List _samples;
  int _writeIndex = 0;
  int _count = 0;
  int _sessionId = 0;
  bool _active = false;

  /// Whether GPU completion callbacks should be attached and recorded.
  bool get isActive => _active;

  /// Monotonically increasing session identifier incremented on [startSession].
  ///
  /// Capture this token before submitting asynchronous GPU work and pass it to
  /// [recordLatencyMs] so late callbacks from a prior session are ignored.
  int get sessionId => _sessionId;

  /// Number of recorded samples currently stored in the buffer.
  int get sampleCount => _count;

  void startSession() {
    _sessionId++;
    _active = true;
  }

  void stopSession() {
    _active = false;
  }

  void reset() {
    _writeIndex = 0;
    _count = 0;
  }

  /// Records a single submit-to-GPU-complete duration in milliseconds.
  ///
  /// When [sessionId] is provided and does not match the current session, the
  /// sample is dropped as stale.
  void recordLatencyMs(double ms, {int? sessionId}) {
    if (!_active || ms < 0.0 || !ms.isFinite) return;
    if (sessionId != null && sessionId != _sessionId) return;
    _samples[_writeIndex] = ms;
    _writeIndex = (_writeIndex + 1) % _samples.length;
    if (_count < _samples.length) {
      _count++;
    }
  }

  /// Computes `(p50, p95, p99)` milliseconds over recorded samples.
  (double p50, double p95, double p99) percentiles() {
    if (_count == 0) {
      return (0.0, 0.0, 0.0);
    }
    final sorted = Float64List(_count);
    for (var i = 0; i < _count; i++) {
      sorted[i] = _samples[i];
    }
    sorted.sort();
    return (
      _percentileSorted(sorted, 0.50),
      _percentileSorted(sorted, 0.95),
      _percentileSorted(sorted, 0.99),
    );
  }

  static double _percentileSorted(Float64List sorted, double q) {
    final idx = ((sorted.length - 1) * q).round().clamp(0, sorted.length - 1);
    return sorted[idx];
  }
}
