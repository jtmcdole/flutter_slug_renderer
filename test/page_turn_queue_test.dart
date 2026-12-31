import 'package:flutter_test/flutter_test.dart';
import 'package:gpu_text/src/gpu/page_turn_queue.dart';

void main() {
  test(
    'issuing turns mid-animation queues and accelerates instead of cancelling',
    () {
      final q = PageTurnQueue(maxQueuedTurns: 4, rapidWindowMs: 600);

      // 1st press at rest: starts turn 0 -> 1 at base speed (level 0).
      final a1 = q.requestTurn(
        backward: false,
        currentIndex: 0,
        maxIndex: 10,
        isAnimating: false,
        activeCompletingTurn: false,
        activeBackward: false,
        nowMs: 1000,
      );
      expect(a1, equals(TurnRequestAction.startNew));
      expect(q.speedLevel, equals(0));
      final baseStiffness = q.currentProfile.stiffness;
      final baseVelocity = q.currentProfile.minVelocity;

      // 2nd press while 0 -> 1 is still animating: queues +1 and accelerates!
      final a2 = q.requestTurn(
        backward: false,
        currentIndex: 0,
        maxIndex: 10,
        isAnimating: true,
        activeCompletingTurn: true,
        activeBackward: false,
        nowMs: 1120,
      );
      expect(a2, equals(TurnRequestAction.accelerateCurrent));
      expect(q.queuedDelta, equals(1));
      expect(q.speedLevel, greaterThan(0));
      expect(q.currentProfile.stiffness, greaterThan(baseStiffness));
      expect(q.currentProfile.minVelocity, greaterThan(baseVelocity));

      // 3rd press mid-animation: queues +2 and accelerates further.
      final level2Stiffness = q.currentProfile.stiffness;
      final a3 = q.requestTurn(
        backward: false,
        currentIndex: 0,
        maxIndex: 10,
        isAnimating: true,
        activeCompletingTurn: true,
        activeBackward: false,
        nowMs: 1220,
      );
      expect(a3, equals(TurnRequestAction.accelerateCurrent));
      expect(q.queuedDelta, equals(2));
      expect(q.currentProfile.stiffness, greaterThan(level2Stiffness));

      // Projected index accounts for active turn (+1) + queued (+2) = 3.
      expect(
        q.projectedIndex(
          currentIndex: 0,
          activeCompletingTurn: true,
          activeBackward: false,
        ),
        equals(3),
      );

      // Simulate landing turn 0 -> 1, then draining the two queued turns: 1 -> 2 -> 3.
      var pos = 1;
      final next1 = q.dequeueNext(currentIndex: pos, maxIndex: 10);
      expect(next1, isFalse);
      pos++;
      final next2 = q.dequeueNext(currentIndex: pos, maxIndex: 10);
      expect(next2, isFalse);
      pos++;
      final next3 = q.dequeueNext(currentIndex: pos, maxIndex: 10);
      expect(next3, isNull);
      expect(pos, equals(3));
    },
  );

  test('opposite input mid-animation drains queue first, then reverses active turn', () {
    final q = PageTurnQueue();

    // Start forward turn 2 -> 3, queue one more forward turn (projected = 4).
    q.requestTurn(
      backward: false,
      currentIndex: 2,
      maxIndex: 10,
      isAnimating: false,
      activeCompletingTurn: false,
      activeBackward: false,
      nowMs: 100,
    );
    q.requestTurn(
      backward: false,
      currentIndex: 2,
      maxIndex: 10,
      isAnimating: true,
      activeCompletingTurn: true,
      activeBackward: false,
      nowMs: 200,
    );
    expect(q.queuedDelta, equals(1));

    // Opposite (backward) tap pops the queued forward turn first.
    final rev1 = q.requestTurn(
      backward: true,
      currentIndex: 2,
      maxIndex: 10,
      isAnimating: true,
      activeCompletingTurn: true,
      activeBackward: false,
      nowMs: 250,
    );
    expect(rev1, equals(TurnRequestAction.decrementedQueue));
    expect(q.queuedDelta, equals(0));

    // Second opposite tap reverses the active turn back to 0.0 (stay on 2).
    final rev2 = q.requestTurn(
      backward: true,
      currentIndex: 2,
      maxIndex: 10,
      isAnimating: true,
      activeCompletingTurn: true,
      activeBackward: false,
      nowMs: 300,
    );
    expect(rev2, equals(TurnRequestAction.reverseCurrentToZero));
    expect(q.queuedDelta, equals(0));
  });

  test('queue respects book bounds, maxQueuedTurns cap, and rapid-window decay', () {
    final q = PageTurnQueue(maxQueuedTurns: 3, rapidWindowMs: 500);

    // At maxIndex - 1: 1 active turn reaches maxIndex; 2nd forward tap ignored.
    expect(
      q.requestTurn(
        backward: false,
        currentIndex: 4,
        maxIndex: 5,
        isAnimating: false,
        activeCompletingTurn: false,
        activeBackward: false,
        nowMs: 100,
      ),
      equals(TurnRequestAction.startNew),
    );
    expect(
      q.requestTurn(
        backward: false,
        currentIndex: 4,
        maxIndex: 5,
        isAnimating: true,
        activeCompletingTurn: true,
        activeBackward: false,
        nowMs: 150,
      ),
      equals(TurnRequestAction.ignored),
    );

    // Queue cap prevents runaway key-repeat backlog.
    q.reset();
    q.requestTurn(
      backward: false,
      currentIndex: 0,
      maxIndex: 100,
      isAnimating: false,
      activeCompletingTurn: false,
      activeBackward: false,
      nowMs: 1000,
    );
    for (var i = 0; i < 10; i++) {
      q.requestTurn(
        backward: false,
        currentIndex: 0,
        maxIndex: 100,
        isAnimating: true,
        activeCompletingTurn: true,
        activeBackward: false,
        nowMs: 1050 + i * 30,
      );
    }
    expect(q.queuedDelta, equals(3));
    expect(q.speedLevel, equals(4));

    // After rapidWindowMs idle pause, speed resets back to relaxed level 0.
    q.clearQueue();
    q.requestTurn(
      backward: false,
      currentIndex: 10,
      maxIndex: 100,
      isAnimating: false,
      activeCompletingTurn: false,
      activeBackward: false,
      nowMs: 5000,
    );
    expect(q.speedLevel, equals(0));
  });
}
