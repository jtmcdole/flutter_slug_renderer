import 'dart:math' as math;

/// Spring parameters for a page-turn settle animation.
final class TurnSpringProfile {
  const TurnSpringProfile({
    required this.stiffness,
    required this.dampingRatio,
    required this.minVelocity,
  });

  final double stiffness;
  final double dampingRatio;
  final double minVelocity;
}

/// Outcome returned by [PageTurnQueue.requestTurn] describing what the
/// animation controller should do next.
enum TurnRequestAction {
  /// Turn cannot proceed (already at book start/end boundary).
  ignored,

  /// Start a fresh animated turn from `progress ~ 0` to `1.0`.
  startNew,

  /// An active turn in the same direction is already running; accelerate it
  /// toward `1.0` and dequeue the newly queued step(s) upon completion.
  accelerateCurrent,

  /// Reversed an in-flight completing turn back toward `0.0` (cancel to origin).
  reverseCurrentToZero,

  /// Cancelled one pending queued turn without altering the active turn.
  decrementedQueue,
}

/// Pure-Dart state machine managing rapid page-turn queuing, direction
/// reversal, and progressive spring acceleration for both 1-up and 2-up modes.
final class PageTurnQueue {
  PageTurnQueue({
    this.maxQueuedTurns = 4,
    this.rapidWindowMs = 600,
    this.maxStreak = 4,
  });

  final int maxQueuedTurns;
  final int rapidWindowMs;
  final int maxStreak;

  /// Pending turns waiting behind the currently animating turn.
  /// Positive = forward turns, negative = backward turns.
  int _queuedDelta = 0;
  int get queuedDelta => _queuedDelta;

  int _streak = 0;
  int get streak => _streak;

  int? _lastInputMs;
  bool? _lastDirectionBackward;

  /// Spring profiles indexed by speed level `0..4` (critically damped so
  /// landing hits `1.0` cleanly with zero oscillation tail).
  static const List<TurnSpringProfile> _profiles = [
    TurnSpringProfile(stiffness: 280.0, dampingRatio: 1.0, minVelocity: 2.4),
    TurnSpringProfile(stiffness: 650.0, dampingRatio: 1.0, minVelocity: 5.0),
    TurnSpringProfile(stiffness: 1200.0, dampingRatio: 1.0, minVelocity: 8.0),
    TurnSpringProfile(stiffness: 2000.0, dampingRatio: 1.0, minVelocity: 11.5),
    TurnSpringProfile(stiffness: 3000.0, dampingRatio: 1.0, minVelocity: 15.0),
  ];

  /// Current acceleration tier in `[0 .. maxStreak]`.
  int get speedLevel => math.max(_streak, _queuedDelta.abs()).clamp(0, 4);

  /// Active spring profile matching the current rapid-turn pace.
  TurnSpringProfile get currentProfile => _profiles[speedLevel];

  /// Effective logical index accounting for an in-flight completing turn plus
  /// any queued turns.
  int projectedIndex({
    required int currentIndex,
    required bool activeCompletingTurn,
    required bool activeBackward,
  }) {
    final activeDelta = activeCompletingTurn ? (activeBackward ? -1 : 1) : 0;
    return currentIndex + activeDelta + _queuedDelta;
  }

  /// Records a directional turn request (keyboard arrow or `<` / `>` button).
  TurnRequestAction requestTurn({
    required bool backward,
    required int currentIndex,
    required int maxIndex,
    required bool isAnimating,
    required bool activeCompletingTurn,
    required bool activeBackward,
    required int nowMs,
  }) {
    if (maxIndex <= 0) return TurnRequestAction.ignored;

    final step = backward ? -1 : 1;

    // If a completing turn is currently running, either queue + accelerate
    // (same direction) or cancel/reverse (opposite direction).
    if (isAnimating && activeCompletingTurn) {
      final activeStep = activeBackward ? -1 : 1;
      if (step == activeStep) {
        final projected = projectedIndex(
          currentIndex: currentIndex,
          activeCompletingTurn: true,
          activeBackward: activeBackward,
        );
        final nextProjected = projected + step;
        if (nextProjected < 0 || nextProjected > maxIndex) {
          return TurnRequestAction.ignored;
        }
        if (_queuedDelta.abs() < maxQueuedTurns) {
          _queuedDelta += step;
        }
        _bumpStreak(backward: backward, nowMs: nowMs);
        return TurnRequestAction.accelerateCurrent;
      }

      // Opposite direction while turning: pop from queue first, otherwise
      // reverse the in-flight page back to rest.
      if (_queuedDelta != 0 && _queuedDelta.sign == activeStep) {
        _queuedDelta -= activeStep;
        _streak = 0;
        _lastInputMs = nowMs;
        _lastDirectionBackward = backward;
        return TurnRequestAction.decrementedQueue;
      }
      _queuedDelta = 0;
      _streak = 0;
      _lastInputMs = nowMs;
      _lastDirectionBackward = backward;
      return TurnRequestAction.reverseCurrentToZero;
    }

    // No completing turn currently running (resting or snapping back to 0).
    final nextIndex = currentIndex + step;
    if (nextIndex < 0 || nextIndex > maxIndex) {
      return TurnRequestAction.ignored;
    }

    _queuedDelta = 0;
    _bumpStreak(backward: backward, nowMs: nowMs);
    return TurnRequestAction.startNew;
  }

  /// Pops the next queued turn direction (`true` = backward, `false` = forward)
  /// once an active turn finishes, or `null` when the queue is empty or hits
  /// book boundaries.
  bool? dequeueNext({required int currentIndex, required int maxIndex}) {
    if (_queuedDelta == 0) return null;
    final backward = _queuedDelta < 0;
    final step = backward ? -1 : 1;
    final nextIndex = currentIndex + step;
    if (nextIndex < 0 || nextIndex > maxIndex) {
      _queuedDelta = 0;
      return null;
    }
    _queuedDelta -= step;
    return backward;
  }

  /// Records a manual drag release completing a turn so rapid successive swipes
  /// also benefit from progressive acceleration.
  void noteSwipeCompletion({required bool backward, required int nowMs}) {
    _queuedDelta = 0;
    _bumpStreak(backward: backward, nowMs: nowMs);
  }

  /// Clears any pending queued turns (e.g. when mode changes or drag starts).
  void clearQueue() {
    _queuedDelta = 0;
  }

  /// Resets both queue and streak completely.
  void reset() {
    _queuedDelta = 0;
    _streak = 0;
    _lastInputMs = null;
    _lastDirectionBackward = null;
  }

  void _bumpStreak({required bool backward, required int nowMs}) {
    final prevMs = _lastInputMs;
    if (prevMs != null &&
        _lastDirectionBackward == backward &&
        (nowMs - prevMs) <= rapidWindowMs) {
      _streak = math.min(maxStreak, _streak + 1);
    } else {
      _streak = 0;
    }
    _lastInputMs = nowMs;
    _lastDirectionBackward = backward;
  }
}
