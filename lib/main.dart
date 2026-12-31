import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart' show ValueListenable, kIsWeb;
import 'package:flutter/physics.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:material_ui/material_ui.dart';

import 'src/benchmark/benchmark_harness.dart';
import 'src/benchmark/gpu_timeline.dart';
import 'src/corpus/gutenberg_loader.dart';
import 'src/font/hb_font_engine.dart';
import 'src/gpu/page_curl_renderer.dart';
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
      backPageIndex: 1,
      versoPageIndex: 1,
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

  int _currentPage = 0;
  double _curlProgress = 0.28;
  double _curlAngleDeg = 12.0;
  double _curlRadius = 58.0;
  double _zoom = 1.0;
  Offset _zoomPan = Offset.zero;
  bool _showVersoText = true;
  bool _opticalStemBoost = true;
  bool _showHud = true;
  bool _panLensMode = false;

  // Turn-direction state when pulling backward from the left margin.
  bool _pullingPreviousPage = false;

  // Last known viewport geometry for pre-sweep swapchain warm-up.
  Size _lastViewportSize = const Size(1280, 720);
  double _lastDevicePixelRatio = 1.0;

  // Spring settle controller for drag release.
  late final AnimationController _settleController;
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
        () => PageLayouter.paginate(
          doc,
          engine,
          config: layoutConfig,
          maxPages: 32,
        ),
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

      // Pre-build the first 6 pages so multi-page curl sweeps avoid mid-sweep
      // mesh build stalls, and record average per-page build time.
      final prebuildCount = math.min(6, book.pages.length);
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
      _pullingPreviousPage = false;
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

  void _onSettleTick() {
    if (!mounted) return;
    final val = _settleController.value.clamp(0.0, 1.0);
    _curlProgress = val;
    _pushCurlParams();

    if ((val - _settleTarget).abs() < 0.004 &&
        _settleController.velocity.abs() < 0.05) {
      _settleController.stop();
      final prevPage = _currentPage;
      if (_settleCompletesTurn) {
        final pageCount = _renderer?.book.pages.length ?? 1;
        if (_pullingPreviousPage) {
          _currentPage = math.max(0, _currentPage - 1);
        } else if (_currentPage + 1 < pageCount) {
          _currentPage++;
        }
      }
      _pullingPreviousPage = false;
      _curlProgress = 0.0;
      _pushCurlParams();
      if (_currentPage != prevPage) {
        setState(() {});
      }
    }
  }

  void _animateSettleTo(
    double target, {
    required bool completesTurn,
    double velocity = 0.0,
  }) {
    _settleStart = _curlProgress;
    _settleTarget = target;
    _settleCompletesTurn = completesTurn;

    final spring = SpringDescription.withDampingRatio(
      mass: 1.0,
      stiffness: 240.0,
      ratio: 0.92,
    );
    final sim = SpringSimulation(spring, _settleStart, _settleTarget, velocity);
    _settleController.animateWith(sim);
  }

  void _onDragStart(DragStartDetails details, Size viewportSize) {
    if (_benchmarkHarness?.isRunning ?? false) return;
    _settleController.stop();

    if (_zoom > 1.05 && _panLensMode) {
      return;
    }

    final local = details.localPosition;
    if (local.dx < viewportSize.width * 0.22 && _currentPage > 0) {
      _pullingPreviousPage = true;
      _curlProgress = 0.96;
      _pushCurlParams();
    } else {
      _pullingPreviousPage = false;
    }
  }

  void _onDragUpdate(DragUpdateDetails details, Size viewportSize) {
    if (_benchmarkHarness?.isRunning ?? false) return;

    if (_zoom > 1.05 && _panLensMode) {
      _zoomPan -= details.delta / _zoom;
      _pushCurlParams();
      return;
    }

    final local = details.localPosition;
    final normX = (local.dx / math.max(viewportSize.width, 1.0)).clamp(
      0.0,
      1.0,
    );
    final normY = (local.dy / math.max(viewportSize.height, 1.0)).clamp(
      0.0,
      1.0,
    );

    final dragDeltaProgress =
        -details.delta.dx / math.max(viewportSize.width * 0.62, 160.0);
    final nextProgress = (_curlProgress + dragDeltaProgress).clamp(0.0, 1.0);
    final targetAngle = ((normY - 0.5) * 44.0).clamp(-25.0, 25.0);

    _curlProgress = _pullingPreviousPage
        ? (1.0 - normX * 1.15).clamp(0.0, 1.0)
        : nextProgress;
    _curlAngleDeg = _curlAngleDeg * 0.8 + targetAngle * 0.2;
    _pushCurlParams();
  }

  void _onDragEnd(DragEndDetails details, Size viewportSize) {
    if (_benchmarkHarness?.isRunning ?? false) return;
    if (_zoom > 1.05 && _panLensMode) return;

    final vx = details.velocity.pixelsPerSecond.dx;
    final pageCount = _renderer?.book.pages.length ?? 1;

    if (_pullingPreviousPage) {
      final completeBack = _curlProgress < 0.62 || vx > 320.0;
      _animateSettleTo(
        completeBack ? 0.0 : 1.0,
        completesTurn: completeBack,
        velocity: (-vx / math.max(viewportSize.width, 1.0)).clamp(-6.0, 6.0),
      );
    } else {
      final canAdvance = _currentPage + 1 < pageCount;
      final completeForward =
          canAdvance && (_curlProgress > 0.36 || vx < -320.0);
      _animateSettleTo(
        completeForward ? 1.0 : 0.0,
        completesTurn: completeForward,
        velocity: (-vx / math.max(viewportSize.width, 1.0)).clamp(-6.0, 6.0),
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
    final pagesToSweep = math.min(4, math.max(1, pageCount - 1));

    _settleController.stop();
    _pullingPreviousPage = false;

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
        _currentPage = pageOffset % math.max(1, pageCount - 1);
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
    final lastIdx = math.max(0, renderer.book.pages.length - 1);

    final int frontIdx;
    final int backIdx;
    if (_pullingPreviousPage && _currentPage > 0) {
      frontIdx = _currentPage - 1;
      backIdx = _currentPage;
    } else {
      frontIdx = _currentPage.clamp(0, lastIdx);
      backIdx = math.min(frontIdx + 1, lastIdx);
    }

    final versoIdx = (frontIdx + 1).clamp(0, lastIdx);

    return PageCurlParams(
      frontPageIndex: frontIdx,
      backPageIndex: backIdx,
      versoPageIndex: versoIdx,
      progress: _curlProgress,
      angleDeg: _curlAngleDeg,
      baseRadius: _curlRadius,
      zoom: _zoom,
      zoomPan: _zoomPan,
      showVersoText: _showVersoText,
      opticalStemBoost: _opticalStemBoost,
    );
  }

  @override
  Widget build(BuildContext context) {
    final renderer = _renderer;
    final pageCount = renderer?.book.pages.length ?? 0;
    final benchmarkRunning = _benchmarkHarness?.isRunning ?? false;

    return Scaffold(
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
                            renderer?.gpuRendererName ?? widget.gpuAdapterLabel,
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
            tooltip: 'Previous Page',
            onPressed: (!benchmarkRunning && _currentPage > 0)
                ? () {
                    setState(() {
                      _currentPage--;
                      _curlProgress = 0.0;
                    });
                    _pushCurlParams();
                  }
                : null,
            icon: const Icon(Icons.chevron_left),
          ),
          Text(
            pageCount > 0 ? 'Page ${_currentPage + 1} / $pageCount' : 'Page —',
            style: const TextStyle(
              fontFeatures: [FontFeature.tabularFigures()],
              fontSize: 13,
            ),
          ),
          IconButton(
            tooltip: 'Next Page',
            onPressed: (!benchmarkRunning && _currentPage + 1 < pageCount)
                ? () {
                    setState(() {
                      _currentPage++;
                      _curlProgress = 0.0;
                    });
                    _pushCurlParams();
                  }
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
                      _pullingPreviousPage = false;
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
