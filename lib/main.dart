import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart' show ValueListenable, kIsWeb;
import 'package:flutter/physics.dart';
import 'package:flutter/services.dart' show LogicalKeyboardKey, rootBundle;
import 'package:material_ui/material_ui.dart';

import 'src/benchmark/benchmark_harness.dart';
import 'src/benchmark/gpu_timeline.dart';
import 'src/corpus/gutenberg_loader.dart';
import 'src/font/hb_font_engine.dart';
import 'src/gpu/page_curl_renderer.dart';
import 'src/gpu/page_turn_queue.dart';
import 'src/layout/page_layouter.dart';
import 'src/slug/slug_baker.dart';

void main(List<String> args) {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(GpuTextApp(gpuAdapterLabel: _parseGpuAdapterArg(args)));
}

String _parseGpuAdapterArg(List<String> args) {
  const prefix = '--gpu-adapter=';
  for (final arg in args.reversed) {
    if (arg.startsWith(prefix) && arg.length > prefix.length) {
      return arg.substring(prefix.length);
    }
  }
  return 'default';
}

final class GpuTextApp extends StatelessWidget {
  const GpuTextApp({super.key, this.gpuAdapterLabel = 'default'});

  final String gpuAdapterLabel;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'gpu_text — Pure GPU Slug + HarfBuzz',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(useMaterial3: true).copyWith(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFFD4A559),
          brightness: Brightness.dark,
        ),
        scaffoldBackgroundColor: const Color(0xFF1A1714),
      ),
      home: BookReaderScreen(gpuAdapterLabel: gpuAdapterLabel),
    );
  }
}

final class BookReaderScreen extends StatefulWidget {
  const BookReaderScreen({super.key, this.gpuAdapterLabel = 'default'});

  final String gpuAdapterLabel;

  @override
  State<BookReaderScreen> createState() => _BookReaderScreenState();
}

final class _BookReaderScreenState extends State<BookReaderScreen>
    with TickerProviderStateMixin {
  static const String _fontAssetPath = 'assets/fonts/EBGaramond.ttf';
  static const int _hudSweepThrottleStride = 30;

  HbFontEngine? _fontEngine;
  PageCurlRenderer? _renderer;
  BookDocument? _document;
  ColdPipelineStats? _coldStats;
  BenchmarkResult? _benchmarkResult;
  BenchmarkHarness? _benchmarkHarness;

  final ValueNotifier<PageCurlParams> _curlNotifier = ValueNotifier(
    const PageCurlParams(
      frontPageIndex: 0,
      backPageIndex: 2,
      versoPageIndex: 1,
      twoPageSpread: true,
      progress: 0.28,
      angleDeg: 12.0,
      baseRadius: 58.0,
    ),
  );
  final ValueNotifier<int> _benchmarkStepNotifier = ValueNotifier<int>(0);
  final ValueNotifier<(int, int)> _fbSizeNotifier = ValueNotifier<(int, int)>((
    0,
    0,
  ));
  final GpuCompletionTracker _gpuTracker = GpuCompletionTracker();

  String? _initError;
  bool _loading = true;
  bool _loadingLiveCorpus = false;

  bool _twoPageSpread = true;
  int _currentPage = 0;
  int _spreadIndex = 0;
  double _curlProgress = 0.28;
  double _curlAngleDeg = 12.0;
  double _curlRadius = 58.0;
  double _zoom = 1.0;
  Offset _zoomPan = Offset.zero;
  bool _showVersoText = true;
  bool _opticalStemBoost = true;
  bool _showHud = true;
  bool _panLensMode = false;

  // Bidirectional drag state: false = right-to-left forward, true = left-to-right backward.
  bool _turningBackward = false;
  bool _dragDirectionLocked = false;
  double _dragAccumDx = 0.0;

  // Last known viewport geometry for pre-sweep swapchain warm-up.
  Size _lastViewportSize = const Size(1280, 720);
  double _lastDevicePixelRatio = 1.0;

  // Spring settle controller and rapid-turn queue for drag release, arrows, and < / >.
  late final AnimationController _settleController;
  final PageTurnQueue _turnQueue = PageTurnQueue();
  final Stopwatch _turnClock = Stopwatch()..start();
  double _settleStart = 0.0;
  double _settleTarget = 0.0;
  bool _settleCompletesTurn = false;

  @override
  void initState() {
    super.initState();
    _settleController = AnimationController.unbounded(vsync: this)
      ..addListener(_onSettleTick);
    unawaited(_initializeEngine(loadLive: false));
  }

  @override
  void dispose() {
    _benchmarkHarness?.cancel();
    _settleController.dispose();
    _curlNotifier.dispose();
    _benchmarkStepNotifier.dispose();
    _fbSizeNotifier.dispose();
    _renderer?.dispose();
    _fontEngine?.dispose();
    super.dispose();
  }

  Future<void> _initializeEngine({required bool loadLive}) async {
    if (loadLive && (_loading || _loadingLiveCorpus)) return;
    if (loadLive) {
      _benchmarkHarness?.cancel();
      _benchmarkHarness = null;
      _settleController.stop();
      _settleCompletesTurn = false;
      _turnQueue.reset();
    }

    setState(() {
      if (loadLive) {
        _loadingLiveCorpus = true;
      } else {
        _loading = true;
      }
      _initError = null;
    });

    HbFontEngine? newEngine;
    PageCurlRenderer? newRenderer;
    try {
      final fontBytesData = await rootBundle.load(_fontAssetPath);
      final fontBytes = fontBytesData.buffer.asUint8List(
        fontBytesData.offsetInBytes,
        fontBytesData.lengthInBytes,
      );

      final doc = loadLive
          ? await GutenbergLoader.loadLiveOrCached()
          : await GutenbergLoader.loadBundledAsset();

      final engine = await HbFontEngine.loadFromBytes(fontBytes);
      newEngine = engine;

      const layoutConfig = PageLayoutConfig();
      final book = GpuTimeline.run(
        'gpu_text.paginate',
        () => PageLayouter.paginate(doc, engine, config: layoutConfig),
      );

      final bakeSw = Stopwatch()..start();
      final atlas = GpuTimeline.run(
        'gpu_text.bakeSlugAtlas',
        () =>
            SlugBaker(bandCount: kSlugBandCount)
                .bake(engine, book.uniqueGlyphIds),
      );
      bakeSw.stop();

      final renderer = await PageCurlRenderer.create(atlas: atlas, book: book);
      newRenderer = renderer;

      // Pre-build the opening 10 pages (Spreads 0..4) so interactive turns and
      // 600-frame sweeps avoid mid-turn mesh build stalls.
      final prebuildCount = math.min(10, book.pages.length);
      final prebuildMs = renderer.prebuildPages(
        List<int>.generate(prebuildCount, (i) => i),
      );
      final perPageMeshMs = prebuildCount > 0
          ? prebuildMs / prebuildCount
          : 0.0;

      if (!mounted) {
        newRenderer.dispose();
        newRenderer = null;
        newEngine.dispose();
        newEngine = null;
        return;
      }

      // Pre-link GLES/Impeller/WebGL2 shader pipelines while the loading
      // indicator is still active so the first interactive PAINT frame renders
      // without stall.
      renderer.warmUp(swapchainFrames: 1);

      final prevEngine = _fontEngine;
      final prevRenderer = _renderer;
      _fontEngine = engine;
      newEngine = null;
      _document = doc;
      _renderer = renderer;
      newRenderer = null;
      _currentPage = 0;
      _spreadIndex = 0;
      _turningBackward = false;
      _dragDirectionLocked = false;
      _settleCompletesTurn = false;
      _turnQueue.reset();
      _curlNotifier.value = _buildCurlParamsFor(renderer);

      setState(() {
        _coldStats = ColdPipelineStats(
          fontAndAtlasBakeMs: bakeSw.elapsedMicroseconds / 1000.0,
          pageLayoutMs: book.layoutDurationMs,
          pageMeshBuildMs: perPageMeshMs,
          pageCount: book.pages.length,
          totalCharacters: book.totalCharacters,
          uniqueGlyphCount: atlas.glyphCount,
          totalCurves: atlas.totalCurves,
          curveTexWidth: atlas.curveTexWidth,
          curveTexHeight: atlas.curveTexHeight,
          bandTexWidth: atlas.bandTexWidth,
          bandTexHeight: atlas.bandTexHeight,
        );
        _loading = false;
        _loadingLiveCorpus = false;
      });
      prevRenderer?.dispose();
      prevEngine?.dispose();
    } catch (err, stack) {
      newRenderer?.dispose();
      newEngine?.dispose();
      debugPrint('gpu_text init error: $err\n$stack');
      if (!mounted) return;
      setState(() {
        _initError = err.toString();
        _loading = false;
        _loadingLiveCorpus = false;
      });
    }
  }

  void _pushCurlParams() {
    final renderer = _renderer;
    if (renderer == null) return;
    _curlNotifier.value = _buildCurlParamsFor(renderer);
  }

  void _onFramebufferResized(int physW, int physH) {
    final next = (physW, physH);
    if (_fbSizeNotifier.value == next) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && _fbSizeNotifier.value != next) {
        _fbSizeNotifier.value = next;
      }
    });
  }

  int get _activePosition => _twoPageSpread ? _spreadIndex : _currentPage;

  int _maxPosition(int pageCount) => _twoPageSpread
      ? PageCurlShared.maxSpreadIndex(pageCount)
      : math.max(0, pageCount - 1);

  bool _canTurnForward(int pageCount) {
    if (pageCount <= 1) return false;
    return _activePosition < _maxPosition(pageCount);
  }

  bool _canTurnBackward(int pageCount) {
    if (pageCount <= 1) return false;
    return _activePosition > 0;
  }

  bool _canIssueTurn({required bool backward, required int pageCount}) {
    if (pageCount <= 1) return false;
    final projected = _turnQueue.projectedIndex(
      currentIndex: _activePosition,
      activeCompletingTurn:
          _settleController.isAnimating && _settleCompletesTurn,
      activeBackward: _turningBackward,
    );
    return backward ? projected > 0 : projected < _maxPosition(pageCount);
  }

  void _commitActivePositionStep({
    required bool backward,
    required int pageCount,
  }) {
    if (_twoPageSpread) {
      final maxSpread = PageCurlShared.maxSpreadIndex(pageCount);
      _spreadIndex = (_spreadIndex + (backward ? -1 : 1)).clamp(0, maxSpread);
    } else {
      _currentPage = (_currentPage + (backward ? -1 : 1)).clamp(
        0,
        math.max(0, pageCount - 1),
      );
    }
  }

  void _commitInFlightTurnIfCompleting(int pageCount) {
    if (!_settleController.isAnimating || !_settleCompletesTurn) return;
    _settleController.stop();
    _commitActivePositionStep(backward: _turningBackward, pageCount: pageCount);
    _settleCompletesTurn = false;
    _turningBackward = false;
    _dragDirectionLocked = false;
    _curlProgress = 0.0;
    _turnQueue.clearQueue();
    _pushCurlParams();
    setState(() {});
  }

  void _triggerAnimatedTurn({required bool backward}) {
    if (_loading ||
        _loadingLiveCorpus ||
        (_benchmarkHarness?.isRunning ?? false)) {
      return;
    }
    final pageCount = _renderer?.book.pages.length ?? 0;
    final action = _turnQueue.requestTurn(
      backward: backward,
      currentIndex: _activePosition,
      maxIndex: _maxPosition(pageCount),
      isAnimating: _settleController.isAnimating,
      activeCompletingTurn: _settleCompletesTurn,
      activeBackward: _turningBackward,
      nowMs: _turnClock.elapsedMilliseconds,
    );

    switch (action) {
      case TurnRequestAction.ignored:
        return;
      case TurnRequestAction.startNew:
        final continuePartial =
            !_settleController.isAnimating &&
            _turningBackward == backward &&
            _curlProgress > 0.02;
        _settleController.stop();
        _turningBackward = backward;
        _dragDirectionLocked = false;
        if (!continuePartial) {
          _curlProgress = 0.02;
          _curlAngleDeg = 10.0;
        }
        _pushCurlParams();
        final profile = _turnQueue.currentProfile;
        _animateSettleTo(
          1.0,
          completesTurn: true,
          velocity: profile.minVelocity,
          stiffness: profile.stiffness,
          dampingRatio: profile.dampingRatio,
        );
      case TurnRequestAction.accelerateCurrent:
        final profile = _turnQueue.currentProfile;
        final boostedVelocity = math.max(
          _settleController.velocity,
          profile.minVelocity,
        );
        _animateSettleTo(
          1.0,
          completesTurn: true,
          velocity: boostedVelocity,
          stiffness: profile.stiffness,
          dampingRatio: profile.dampingRatio,
        );
      case TurnRequestAction.reverseCurrentToZero:
        _animateSettleTo(
          0.0,
          completesTurn: false,
          velocity: math.min(_settleController.velocity, -3.5),
          stiffness: 520.0,
          dampingRatio: 1.0,
        );
      case TurnRequestAction.decrementedQueue:
        break;
    }
    setState(() {});
  }

  void _setTwoPageSpread(bool twoUp) {
    if (_twoPageSpread == twoUp) return;
    final pageCount = _renderer?.book.pages.length ?? 0;
    _commitInFlightTurnIfCompleting(pageCount);
    _settleController.stop();
    _settleCompletesTurn = false;
    _turnQueue.reset();
    setState(() {
      _twoPageSpread = twoUp;
      if (twoUp) {
        _spreadIndex = PageCurlShared.spreadForPage(_currentPage, pageCount);
      } else {
        final (left, right) = PageCurlShared.spreadPages(
          _spreadIndex,
          pageCount,
        );
        _currentPage = left ?? right ?? 0;
      }
      _turningBackward = false;
      _dragDirectionLocked = false;
      _curlProgress = 0.0;
    });
    _pushCurlParams();
  }

  void _onSettleTick() {
    if (!mounted) return;
    final rawVal = _settleController.value;
    final val = rawVal.clamp(0.0, 1.0);
    _curlProgress = val;
    _pushCurlParams();

    final finished = _settleCompletesTurn
        ? (rawVal >= 0.992 ||
              ((val - _settleTarget).abs() < 0.005 &&
                  _settleController.velocity.abs() < 0.08))
        : (rawVal <= 0.008 ||
              ((val - _settleTarget).abs() < 0.005 &&
                  _settleController.velocity.abs() < 0.08));
    if (!finished) return;

    _settleController.stop();
    final pageCount = _renderer?.book.pages.length ?? 1;
    final prevPage = _currentPage;
    final prevSpread = _spreadIndex;
    final completed = _settleCompletesTurn;
    final completedBackward = _turningBackward;

    if (completed) {
      _commitActivePositionStep(
        backward: completedBackward,
        pageCount: pageCount,
      );
    }

    final nextQueuedBackward = _turnQueue.dequeueNext(
      currentIndex: _activePosition,
      maxIndex: _maxPosition(pageCount),
    );
    if (nextQueuedBackward != null) {
      _turningBackward = nextQueuedBackward;
      _dragDirectionLocked = false;
      _curlProgress = 0.02;
      _curlAngleDeg = 10.0;
      _pushCurlParams();
      if (_currentPage != prevPage || _spreadIndex != prevSpread) {
        setState(() {});
      }
      final profile = _turnQueue.currentProfile;
      _animateSettleTo(
        1.0,
        completesTurn: true,
        velocity: profile.minVelocity,
        stiffness: profile.stiffness,
        dampingRatio: profile.dampingRatio,
      );
      return;
    }

    _settleCompletesTurn = false;
    _turningBackward = false;
    _dragDirectionLocked = false;
    _curlProgress = 0.0;
    _pushCurlParams();
    if (_currentPage != prevPage || _spreadIndex != prevSpread || completed) {
      setState(() {});
    }
  }

  void _animateSettleTo(
    double target, {
    required bool completesTurn,
    double velocity = 0.0,
    double stiffness = 280.0,
    double dampingRatio = 1.0,
  }) {
    _settleStart = _curlProgress;
    _settleTarget = target;
    _settleCompletesTurn = completesTurn;

    final spring = SpringDescription.withDampingRatio(
      mass: 1.0,
      stiffness: stiffness,
      ratio: dampingRatio,
    );
    final sim = SpringSimulation(spring, _settleStart, _settleTarget, velocity);
    _settleController.animateWith(sim);
  }

  void _onDragStart(DragStartDetails details, Size viewportSize) {
    if (_benchmarkHarness?.isRunning ?? false) return;

    if (_zoom > 1.05 && _panLensMode) {
      return;
    }

    final pageCount = _renderer?.book.pages.length ?? 0;
    if (_settleController.isAnimating && _settleCompletesTurn) {
      // Finish the in-flight turn immediately so a rapid follow-up swipe grabs
      // the next page instead of cancelling the previous turn.
      _commitInFlightTurnIfCompleting(pageCount);
    } else {
      _settleController.stop();
      _settleCompletesTurn = false;
      _turnQueue.clearQueue();
    }

    _dragAccumDx = 0.0;
    // Continue an active partial curl (e.g. from the Curl t slider); otherwise
    // lock forward/backward direction on the first horizontal movement.
    _dragDirectionLocked = _curlProgress > 0.02;
  }

  void _onDragUpdate(DragUpdateDetails details, Size viewportSize) {
    if (_benchmarkHarness?.isRunning ?? false) return;

    if (_zoom > 1.05 && _panLensMode) {
      _zoomPan -= details.delta / _zoom;
      _pushCurlParams();
      return;
    }

    final pageCount = _renderer?.book.pages.length ?? 0;
    final dx = details.delta.dx;

    if (!_dragDirectionLocked) {
      _dragAccumDx += dx;
      if (_dragAccumDx.abs() < 2.0) return;
      if (_dragAccumDx < 0.0) {
        if (!_canTurnForward(pageCount)) return;
        _turningBackward = false;
      } else {
        if (!_canTurnBackward(pageCount)) return;
        _turningBackward = true;
      }
      _dragDirectionLocked = true;
    }

    final dragSpan = math.max(
      viewportSize.width * (_twoPageSpread ? 0.52 : 0.58),
      160.0,
    );
    final deltaProgress = _turningBackward ? (dx / dragSpan) : (-dx / dragSpan);
    final rawNext = _curlProgress + deltaProgress;

    if (rawNext < 0.0) {
      final canFlip = _turningBackward
          ? _canTurnForward(pageCount)
          : _canTurnBackward(pageCount);
      if (canFlip) {
        _turningBackward = !_turningBackward;
        _curlProgress = (-rawNext).clamp(0.0, 1.0);
      } else {
        _curlProgress = 0.0;
      }
    } else {
      _curlProgress = rawNext.clamp(0.0, 1.0);
    }

    final normY =
        (details.localPosition.dy / math.max(viewportSize.height, 1.0)).clamp(
          0.0,
          1.0,
        );
    final targetAngle = ((normY - 0.5) * 44.0).clamp(-25.0, 25.0);
    _curlAngleDeg = _curlAngleDeg * 0.8 + targetAngle * 0.2;
    _pushCurlParams();
  }

  void _onDragCancel() {
    if (_benchmarkHarness?.isRunning ?? false) return;
    if (_zoom > 1.05 && _panLensMode) return;
    if (!_dragDirectionLocked) return;
    _dragDirectionLocked = false;
    _animateSettleTo(0.0, completesTurn: false);
  }

  void _onDragEnd(DragEndDetails details, Size viewportSize) {
    if (_benchmarkHarness?.isRunning ?? false) return;
    if (_zoom > 1.05 && _panLensMode) return;
    if (!_dragDirectionLocked) return;

    final pageCount = _renderer?.book.pages.length ?? 0;
    final vx = details.velocity.pixelsPerSecond.dx;
    final dragSpan = math.max(
      viewportSize.width * (_twoPageSpread ? 0.52 : 0.58),
      160.0,
    );
    final signedVx = _turningBackward ? vx : -vx;
    final velocityInT = (signedVx / dragSpan).clamp(-6.0, 6.0);
    final canComplete = _turningBackward
        ? _canTurnBackward(pageCount)
        : _canTurnForward(pageCount);
    final completeTurn =
        canComplete &&
        (signedVx > 280.0 || (_curlProgress > 0.34 && signedVx > -260.0));

    if (completeTurn) {
      _turnQueue.noteSwipeCompletion(
        backward: _turningBackward,
        nowMs: _turnClock.elapsedMilliseconds,
      );
      final profile = _turnQueue.currentProfile;
      _animateSettleTo(
        1.0,
        completesTurn: true,
        velocity: math.max(velocityInT, profile.minVelocity),
        stiffness: profile.stiffness,
        dampingRatio: profile.dampingRatio,
      );
    } else {
      _animateSettleTo(
        0.0,
        completesTurn: false,
        velocity: velocityInT,
        stiffness: 340.0,
        dampingRatio: 1.0,
      );
    }
  }

  void _toggleBenchmark() {
    if (_loading || _loadingLiveCorpus) return;

    final active = _benchmarkHarness;
    if (active != null && active.isRunning) {
      active.cancel();
      setState(() {
        _benchmarkHarness = null;
      });
      return;
    }

    final renderer = _renderer;
    if (renderer == null) return;
    final pageCount = renderer.book.pages.length;
    final maxTurns = _twoPageSpread
        ? PageCurlShared.maxSpreadIndex(pageCount)
        : math.max(0, pageCount - 1);
    final pagesToSweep = math.min(4, math.max(1, maxTurns));

    _settleController.stop();
    _settleCompletesTurn = false;
    _turnQueue.reset();
    _turningBackward = false;
    _dragDirectionLocked = false;

    // Pre-build every page touched during the sweep so timed frames never stall
    // on lazy vertex buffer uploads.
    final neededPages = _twoPageSpread
        ? math.min(pageCount, pagesToSweep * 2 + 2)
        : math.min(pageCount, pagesToSweep + 2);
    renderer.prebuildPages(List<int>.generate(neededPages, (i) => i));

    // Prime every slot of the bounded color ring at full viewport dimensions so
    // lazy GLES TexImage2DInitialization finishes before timed sweep starts.
    if (_lastViewportSize.width > 1.0 && _lastViewportSize.height > 1.0) {
      renderer.warmUp(
        logicalSize: _lastViewportSize,
        devicePixelRatio: _lastDevicePixelRatio,
        swapchainFrames: PageCurlRenderer.colorRingLength,
      );
    }

    _benchmarkStepNotifier.value = 0;

    final harness = BenchmarkHarness(
      totalFrames: 600,
      pagesToSweep: pagesToSweep,
      gpuTracker: _gpuTracker,
      onStep: (pageOffset, progress, angleDeg, frameIdx) {
        if (!mounted) return;
        if (_twoPageSpread) {
          _spreadIndex = pageOffset % math.max(1, maxTurns);
        } else {
          _currentPage = pageOffset % math.max(1, pageCount - 1);
        }
        _turningBackward = false;
        _curlProgress = progress;
        _curlAngleDeg = angleDeg;
        _pushCurlParams();

        final stepNum = frameIdx + 1;
        if (frameIdx == 0 ||
            stepNum % _hudSweepThrottleStride == 0 ||
            stepNum == 600) {
          _benchmarkStepNotifier.value = stepNum;
        }
      },
      onComplete: (result) {
        if (!mounted) return;
        _curlProgress = 0.28;
        _curlAngleDeg = 12.0;
        _pushCurlParams();
        setState(() {
          _benchmarkResult = result;
          _benchmarkHarness = null;
        });
      },
    );

    setState(() {
      _benchmarkResult = null;
      _showHud = true;
      _benchmarkHarness = harness;
    });
    harness.start(this);
  }

  PageCurlParams _buildCurlParamsFor(PageCurlRenderer renderer) {
    final pageCount = renderer.book.pages.length;
    if (pageCount == 0) {
      return const PageCurlParams(frontPageIndex: null, backPageIndex: null);
    }

    if (_twoPageSpread) {
      final maxSpread = PageCurlShared.maxSpreadIndex(pageCount);
      final k = _spreadIndex.clamp(0, maxSpread);
      final (leftK, rightK) = PageCurlShared.spreadPages(k, pageCount);

      if (_turningBackward && k > 0) {
        final (leftPrev, rightPrev) = PageCurlShared.spreadPages(
          k - 1,
          pageCount,
        );
        return PageCurlParams(
          frontPageIndex: leftK,
          backPageIndex: leftPrev,
          versoPageIndex: rightPrev,
          staticPageIndex: rightK,
          twoPageSpread: true,
          turningBackward: true,
          progress: _curlProgress,
          angleDeg: _curlAngleDeg,
          baseRadius: _curlRadius,
          zoom: _zoom,
          zoomPan: _zoomPan,
          showVersoText: _showVersoText,
          opticalStemBoost: _opticalStemBoost,
        );
      }

      final (leftNext, rightNext) = (k < maxSpread)
          ? PageCurlShared.spreadPages(k + 1, pageCount)
          : (null, null);
      return PageCurlParams(
        frontPageIndex: rightK,
        backPageIndex: rightNext,
        versoPageIndex: leftNext,
        staticPageIndex: leftK,
        twoPageSpread: true,
        turningBackward: false,
        progress: _curlProgress,
        angleDeg: _curlAngleDeg,
        baseRadius: _curlRadius,
        zoom: _zoom,
        zoomPan: _zoomPan,
        showVersoText: _showVersoText,
        opticalStemBoost: _opticalStemBoost,
      );
    }

    final lastIdx = pageCount - 1;
    final cur = _currentPage.clamp(0, lastIdx);
    if (_turningBackward && cur > 0) {
      return PageCurlParams(
        frontPageIndex: cur,
        backPageIndex: cur - 1,
        versoPageIndex: cur - 1,
        twoPageSpread: false,
        turningBackward: true,
        progress: _curlProgress,
        angleDeg: _curlAngleDeg,
        baseRadius: _curlRadius,
        zoom: _zoom,
        zoomPan: _zoomPan,
        showVersoText: _showVersoText,
        opticalStemBoost: _opticalStemBoost,
      );
    }

    final nextIdx = (cur + 1 < pageCount) ? (cur + 1) : null;
    return PageCurlParams(
      frontPageIndex: cur,
      backPageIndex: nextIdx,
      versoPageIndex: nextIdx,
      twoPageSpread: false,
      turningBackward: false,
      progress: _curlProgress,
      angleDeg: _curlAngleDeg,
      baseRadius: _curlRadius,
      zoom: _zoom,
      zoomPan: _zoomPan,
      showVersoText: _showVersoText,
      opticalStemBoost: _opticalStemBoost,
    );
  }

  String _formatPageIndicator(int pageCount) {
    if (pageCount <= 0) return 'Page —';
    if (!_twoPageSpread) {
      return 'Page ${_currentPage + 1} / $pageCount';
    }
    final (left, right) = PageCurlShared.spreadPages(_spreadIndex, pageCount);
    if (left != null && right != null) {
      return 'Pages ${left + 1}–${right + 1} / $pageCount';
    }
    final single = right ?? left ?? 0;
    return 'Page ${single + 1} / $pageCount';
  }

  @override
  Widget build(BuildContext context) {
    final renderer = _renderer;
    final pageCount = renderer?.book.pages.length ?? 0;
    final benchmarkRunning = _benchmarkHarness?.isRunning ?? false;

    return CallbackShortcuts(
      bindings: {
        const SingleActivator(LogicalKeyboardKey.arrowRight): () =>
            _triggerAnimatedTurn(backward: false),
        const SingleActivator(LogicalKeyboardKey.arrowLeft): () =>
            _triggerAnimatedTurn(backward: true),
      },
      child: Focus(
        autofocus: true,
        child: Scaffold(
          body: SafeArea(
            child: Column(
              children: [
                _buildTopBar(pageCount, benchmarkRunning),
                Expanded(
                  child: Stack(
                    children: [
                      Positioned.fill(child: _buildViewport(renderer)),
                      if (_showHud && _coldStats != null)
                        Positioned(
                          top: 12,
                          right: 12,
                          child: _BenchmarkHudPanel(
                            stats: _coldStats!,
                            result: _benchmarkResult,
                            sourceLabel: _document?.sourceLabel ?? '',
                            gpuAdapterLabel:
                                renderer?.gpuRendererName ??
                                widget.gpuAdapterLabel,
                            benchmarkRunning: benchmarkRunning,
                            benchmarkStepListenable: _benchmarkStepNotifier,
                            fbSizeListenable: _fbSizeNotifier,
                          ),
                        ),
                    ],
                  ),
                ),
                _buildControlDock(pageCount, benchmarkRunning),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildTopBar(int pageCount, bool benchmarkRunning) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      decoration: const BoxDecoration(
        color: Color(0xFF14110F),
        border: Border(bottom: BorderSide(color: Color(0xFF2D2620))),
      ),
      child: Wrap(
        spacing: 10,
        runSpacing: 6,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          const Text(
            'gpu_text',
            style: TextStyle(
              fontWeight: FontWeight.w700,
              fontSize: 15,
              color: Color(0xFFEBD9B7),
              letterSpacing: 0.4,
            ),
          ),
          const Text(
            kIsWeb
                ? 'Slug WebGL2 Vector Text + HarfBuzz WASM'
                : 'Slug GPU Vector Text + HarfBuzz FFI',
            style: TextStyle(fontSize: 12, color: Color(0xFF9C9082)),
          ),
          const SizedBox(width: 8),
          _SpreadModeButtonGroup(
            twoPageSpread: _twoPageSpread,
            enabled: !benchmarkRunning,
            onSelected: _setTwoPageSpread,
          ),
          _ZoomButtonGroup(
            zoom: _zoom,
            onSelected: (z) {
              setState(() {
                _zoom = z;
                if (z <= 1.05) {
                  _zoomPan = Offset.zero;
                  _panLensMode = false;
                }
              });
              _pushCurlParams();
            },
          ),
          if (_zoom > 1.05)
            FilterChip(
              label: Text(_panLensMode ? 'Drag: Pan Lens' : 'Drag: Curl Page'),
              selected: _panLensMode,
              visualDensity: VisualDensity.compact,
              onSelected: (v) => setState(() => _panLensMode = v),
            ),
          FilterChip(
            label: Text(
              _showVersoText
                  ? 'Verso: Book Leaf Text'
                  : 'Verso: Translucent Back',
            ),
            selected: _showVersoText,
            visualDensity: VisualDensity.compact,
            onSelected: (v) {
              setState(() => _showVersoText = v);
              _pushCurlParams();
            },
          ),
          FilterChip(
            label: const Text('Optical Stem'),
            selected: _opticalStemBoost,
            visualDensity: VisualDensity.compact,
            onSelected: (v) {
              setState(() => _opticalStemBoost = v);
              _pushCurlParams();
            },
          ),
          FilterChip(
            label: const Text('HUD'),
            selected: _showHud,
            visualDensity: VisualDensity.compact,
            onSelected: (v) => setState(() => _showHud = v),
          ),
          FilledButton.tonalIcon(
            onPressed: (_loading || _loadingLiveCorpus)
                ? null
                : _toggleBenchmark,
            icon: Icon(benchmarkRunning ? Icons.stop : Icons.speed, size: 16),
            label: Text(benchmarkRunning ? 'Stop Sweep' : '600-Frame Sweep'),
          ),
          OutlinedButton.icon(
            onPressed: (_loading || _loadingLiveCorpus || benchmarkRunning)
                ? null
                : () => unawaited(_initializeEngine(loadLive: true)),
            icon: _loadingLiveCorpus
                ? const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.cloud_download_outlined, size: 16),
            label: const Text('Fetch Gutenberg #77600'),
          ),
        ],
      ),
    );
  }

  Widget _buildViewport(PageCurlRenderer? renderer) {
    if (_loading) {
      return const Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 14),
            Text('Shaping Maltese Falcon & baking Slug GPU atlas...'),
          ],
        ),
      );
    }

    if (_initError != null || renderer == null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            'Renderer initialization failed:\n${_initError ?? "Unknown error"}\n\n'
            '${kIsWeb ? 'Note: Web mode requires WebGL2 + OffscreenCanvas.' : 'Note: flutter_gpu requires Impeller (--enable-impeller).'}',
            textAlign: TextAlign.center,
            style: const TextStyle(color: Color(0xFFFFB4A9)),
          ),
        ),
      );
    }

    final dpr = MediaQuery.devicePixelRatioOf(context);
    _lastDevicePixelRatio = dpr;

    return LayoutBuilder(
      builder: (context, constraints) {
        final size = constraints.biggest;
        _lastViewportSize = size;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onPanStart: (d) => _onDragStart(d, size),
          onPanUpdate: (d) => _onDragUpdate(d, size),
          onPanEnd: (d) => _onDragEnd(d, size),
          onPanCancel: _onDragCancel,
          child: RepaintBoundary(
            child: CustomPaint(
              size: size,
              painter: _GpuPageCurlPainter(
                renderer: renderer,
                devicePixelRatio: dpr,
                paramsListenable: _curlNotifier,
                gpuTracker: _gpuTracker,
                onFramebufferSize: _onFramebufferResized,
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildControlDock(int pageCount, bool benchmarkRunning) {
    // Bypass ValueListenableBuilder subscription completely while the 600-frame
    // sweep runs so Material sliders incur zero BUILD/LAYOUT frames.
    if (benchmarkRunning) {
      return _buildControlDockContainer(
        pageCount: pageCount,
        benchmarkRunning: true,
        params: _curlNotifier.value,
      );
    }

    return ValueListenableBuilder<PageCurlParams>(
      valueListenable: _curlNotifier,
      builder: (context, params, _) {
        return _buildControlDockContainer(
          pageCount: pageCount,
          benchmarkRunning: false,
          params: params,
        );
      },
    );
  }

  Widget _buildControlDockContainer({
    required int pageCount,
    required bool benchmarkRunning,
    required PageCurlParams params,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      decoration: const BoxDecoration(
        color: Color(0xFF14110F),
        border: Border(top: BorderSide(color: Color(0xFF2D2620))),
      ),
      child: Row(
        children: [
          IconButton(
            tooltip: _twoPageSpread ? 'Previous Spread' : 'Previous Page',
            onPressed:
                (!benchmarkRunning &&
                    _canIssueTurn(backward: true, pageCount: pageCount))
                ? () => _triggerAnimatedTurn(backward: true)
                : null,
            icon: const Icon(Icons.chevron_left),
          ),
          Text(
            _formatPageIndicator(pageCount),
            style: const TextStyle(
              fontFeatures: [FontFeature.tabularFigures()],
              fontSize: 13,
            ),
          ),
          IconButton(
            tooltip: _twoPageSpread ? 'Next Spread' : 'Next Page',
            onPressed:
                (!benchmarkRunning &&
                    _canIssueTurn(backward: false, pageCount: pageCount))
                ? () => _triggerAnimatedTurn(backward: false)
                : null,
            icon: const Icon(Icons.chevron_right),
          ),
          const SizedBox(width: 14),
          Expanded(
            flex: 3,
            child: _LabeledSlider(
              label: 'Curl t',
              valueLabel: params.progress.toStringAsFixed(2),
              value: params.progress,
              min: 0.0,
              max: 1.0,
              onChanged: benchmarkRunning
                  ? null
                  : (v) {
                      _settleController.stop();
                      _settleCompletesTurn = false;
                      _turnQueue.reset();
                      if (!_canTurnForward(pageCount) &&
                          _canTurnBackward(pageCount)) {
                        _turningBackward = true;
                      } else if (!_canTurnBackward(pageCount)) {
                        _turningBackward = false;
                      }
                      _curlProgress = v;
                      _pushCurlParams();
                    },
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            flex: 2,
            child: _LabeledSlider(
              label: 'Angle',
              valueLabel: '${params.angleDeg.toStringAsFixed(0)}°',
              value: params.angleDeg,
              min: -25.0,
              max: 25.0,
              onChanged: benchmarkRunning
                  ? null
                  : (v) {
                      _curlAngleDeg = v;
                      _pushCurlParams();
                    },
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            flex: 2,
            child: _LabeledSlider(
              label: 'Radius',
              valueLabel: '${params.baseRadius.toStringAsFixed(0)}px',
              value: params.baseRadius,
              min: 20.0,
              max: 120.0,
              onChanged: benchmarkRunning
                  ? null
                  : (v) {
                      _curlRadius = v;
                      _pushCurlParams();
                    },
            ),
          ),
        ],
      ),
    );
  }
}

/// Pure GPU `CustomPainter` driven directly by `paramsListenable` — zero
/// Flutter text rasterizer calls and zero widget-tree rebuilds per frame.
final class _GpuPageCurlPainter extends CustomPainter {
  const _GpuPageCurlPainter({
    required this.renderer,
    required this.devicePixelRatio,
    required this.paramsListenable,
    required this.gpuTracker,
    required this.onFramebufferSize,
  }) : super(repaint: paramsListenable);

  final PageCurlRenderer renderer;
  final double devicePixelRatio;
  final ValueListenable<PageCurlParams> paramsListenable;
  final GpuCompletionTracker gpuTracker;
  final void Function(int width, int height) onFramebufferSize;

  @override
  void paint(Canvas canvas, Size size) {
    final ui.Image? image = renderer.renderFrame(
      logicalSize: size,
      devicePixelRatio: devicePixelRatio,
      params: paramsListenable.value,
      gpuTracker: gpuTracker,
    );
    if (image == null) return;

    try {
      onFramebufferSize(image.width, image.height);

      final src = Rect.fromLTWH(
        0,
        0,
        image.width.toDouble(),
        image.height.toDouble(),
      );
      final dst = Offset.zero & size;
      canvas.drawImageRect(
        image,
        src,
        dst,
        Paint()..filterQuality = FilterQuality.none,
      );
    } finally {
      // Canvas.drawImageRect retains the engine DlImage synchronously; release
      // the Dart handle immediately to avoid piling up undisposed images.
      image.dispose();
    }
  }

  @override
  bool shouldRepaint(covariant _GpuPageCurlPainter oldDelegate) {
    return oldDelegate.renderer != renderer ||
        oldDelegate.devicePixelRatio != devicePixelRatio ||
        oldDelegate.paramsListenable != paramsListenable;
  }
}

final class _SpreadModeButtonGroup extends StatelessWidget {
  const _SpreadModeButtonGroup({
    required this.twoPageSpread,
    required this.enabled,
    required this.onSelected,
  });

  final bool twoPageSpread;
  final bool enabled;
  final ValueChanged<bool> onSelected;

  @override
  Widget build(BuildContext context) {
    return SegmentedButton<bool>(
      showSelectedIcon: false,
      style: SegmentedButton.styleFrom(
        visualDensity: VisualDensity.compact,
        textStyle: const TextStyle(fontSize: 12),
      ),
      segments: const [
        ButtonSegment(value: false, label: Text('1-Up')),
        ButtonSegment(value: true, label: Text('2-Up')),
      ],
      selected: {twoPageSpread},
      onSelectionChanged: enabled ? (s) => onSelected(s.first) : null,
    );
  }
}

final class _ZoomButtonGroup extends StatelessWidget {
  const _ZoomButtonGroup({required this.zoom, required this.onSelected});

  final double zoom;
  final ValueChanged<double> onSelected;

  @override
  Widget build(BuildContext context) {
    return SegmentedButton<double>(
      showSelectedIcon: false,
      style: SegmentedButton.styleFrom(
        visualDensity: VisualDensity.compact,
        textStyle: const TextStyle(fontSize: 12),
      ),
      segments: const [
        ButtonSegment(value: 1.0, label: Text('1x')),
        ButtonSegment(value: 2.5, label: Text('2.5x')),
        ButtonSegment(value: 6.0, label: Text('6x')),
      ],
      selected: {zoom},
      onSelectionChanged: (s) => onSelected(s.first),
    );
  }
}

final class _LabeledSlider extends StatelessWidget {
  const _LabeledSlider({
    required this.label,
    required this.valueLabel,
    required this.value,
    required this.min,
    required this.max,
    required this.onChanged,
  });

  final String label;
  final String valueLabel;
  final double value;
  final double min;
  final double max;
  final ValueChanged<double>? onChanged;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Text(
          '$label ',
          style: const TextStyle(fontSize: 12, color: Color(0xFFB7A99A)),
        ),
        SizedBox(
          width: 40,
          child: Text(
            valueLabel,
            style: const TextStyle(
              fontSize: 12,
              fontFeatures: [FontFeature.tabularFigures()],
              color: Color(0xFFEBD9B7),
            ),
          ),
        ),
        Expanded(
          child: SliderTheme(
            data: SliderTheme.of(context).copyWith(
              trackHeight: 2.5,
              thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 6),
            ),
            child: Slider(
              value: value.clamp(min, max),
              min: min,
              max: max,
              onChanged: onChanged,
            ),
          ),
        ),
      ],
    );
  }
}

final class _BenchmarkHudPanel extends StatelessWidget {
  const _BenchmarkHudPanel({
    required this.stats,
    required this.result,
    required this.sourceLabel,
    required this.gpuAdapterLabel,
    required this.benchmarkRunning,
    required this.benchmarkStepListenable,
    required this.fbSizeListenable,
  });

  final ColdPipelineStats stats;
  final BenchmarkResult? result;
  final String sourceLabel;
  final String gpuAdapterLabel;
  final bool benchmarkRunning;
  final ValueListenable<int> benchmarkStepListenable;
  final ValueListenable<(int, int)> fbSizeListenable;

  @override
  Widget build(BuildContext context) {
    const mono = TextStyle(
      fontSize: 11.5,
      height: 1.38,
      fontFamily: 'Consolas',
      color: Color(0xFFE7DFD5),
      fontFeatures: [FontFeature.tabularFigures()],
    );

    return IgnorePointer(
      child: ListenableBuilder(
        listenable: Listenable.merge([
          benchmarkStepListenable,
          fbSizeListenable,
        ]),
        builder: (context, _) {
          final (fbW, fbH) = fbSizeListenable.value;
          final step = benchmarkStepListenable.value;

          return Container(
            width: 332,
            padding: const EdgeInsets.all(10),
            decoration: BoxDecoration(
              color: const Color(0xCC12100E),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: const Color(0xFF3A3129)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text(
                  'GPU SLUG TELEMETRY',
                  style: TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.8,
                    color: Color(0xFFD4A559),
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  'Corpus   : $sourceLabel\n'
                  'GPU      : $gpuAdapterLabel\n'
                  'Pages    : ${stats.pageCount} (${stats.totalCharacters} chars)\n'
                  'FB Res   : ${fbW}x$fbH px\n'
                  'Atlas    : ${stats.uniqueGlyphCount} glyphs, ${stats.totalCurves} curves\n'
                  'CurveTex : ${stats.curveTexWidth}x${stats.curveTexHeight} RGBA32F\n'
                  'BandTex  : ${stats.bandTexWidth}x${stats.bandTexHeight} RGBA8\n'
                  'ColdBake : ${stats.fontAndAtlasBakeMs.toStringAsFixed(2)} ms\n'
                  'Layout   : ${stats.avgPerPageLayoutMs.toStringAsFixed(2)} ms/pg\n'
                  'MeshBld  : ${stats.pageMeshBuildMs.toStringAsFixed(2)} ms/pg',
                  style: mono,
                ),
                if (benchmarkRunning) ...[
                  const Divider(height: 12, color: Color(0xFF3A3129)),
                  Text(
                    'SWEEP RUNNING: $step / 600 frames...',
                    style: mono.copyWith(color: const Color(0xFFFFD180)),
                  ),
                ] else if (result != null) ...[
                  const Divider(height: 12, color: Color(0xFF3A3129)),
                  Text(
                    '600-FRAME SWEEP (${result!.pagesSwept} pages)\n'
                    'Eff FPS  : ${result!.effectiveFps.toStringAsFixed(1)} fps\n'
                    'Build ms : p50=${result!.buildP50Ms.toStringAsFixed(2)} '
                    'p95=${result!.buildP95Ms.toStringAsFixed(2)} '
                    'p99=${result!.buildP99Ms.toStringAsFixed(2)}\n'
                    'Raster ms: p50=${result!.rasterP50Ms.toStringAsFixed(2)} '
                    'p95=${result!.rasterP95Ms.toStringAsFixed(2)} '
                    'p99=${result!.rasterP99Ms.toStringAsFixed(2)}\n'
                    'GPU ms   : p50=${result!.gpuP50Ms.toStringAsFixed(2)} '
                    'p95=${result!.gpuP95Ms.toStringAsFixed(2)} '
                    'p99=${result!.gpuP99Ms.toStringAsFixed(2)}',
                    style: mono.copyWith(color: const Color(0xFFA7E8B5)),
                  ),
                ],
              ],
            ),
          );
        },
      ),
    );
  }
}
