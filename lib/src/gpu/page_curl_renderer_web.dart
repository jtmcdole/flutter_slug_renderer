import 'dart:async';
import 'dart:js_interop';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'dart:ui_web' as ui_web;

import 'package:flutter/services.dart' show rootBundle;
import 'package:vector_math/vector_math.dart' as vm;
import 'package:web/web.dart' as web;

import '../benchmark/gpu_timeline.dart';
import '../layout/page_layouter.dart';
import '../slug/slug_baker.dart';
import 'page_curl_types.dart';

final class _WebGlPageMesh {
  const _WebGlPageMesh({
    required this.vao,
    required this.vertexBuffer,
    required this.indexBuffer,
    required this.indexCount,
    required this.glyphCount,
  });

  final web.WebGLVertexArrayObject? vao;
  final web.WebGLBuffer? vertexBuffer;
  final web.WebGLBuffer? indexBuffer;
  final int indexCount;
  final int glyphCount;
}

final class _ShaderSources {
  const _ShaderSources({
    required this.paperVert,
    required this.paperFrag,
    required this.slugVert,
    required this.slugFrag,
  });

  final String paperVert;
  final String paperFrag;
  final String slugVert;
  final String slugFrag;
}

/// Pure WebGL2 `OffscreenCanvas` renderer for Flutter Web (CanvasKit & Skwasm)
/// mirroring the native `flutter_gpu` Slug + 3D cylindrical page-turn pipeline
/// with zero PlatformViews and zero Flutter `Paragraph` / text rasterization.
///
/// Compiles the exact same single-source GLSL shaders as `#version 300 es`,
/// runs front-to-back 3-bit hardware stencil culling, uploads `RGBA32F` curve
/// and `RGBA8` band atlases, and exports each frame synchronously via
/// `OffscreenCanvas.transferToImageBitmap` + `ui_web.createImageFromImageBitmap`.
final class PageCurlRenderer {
  PageCurlRenderer._({
    required this.atlas,
    required this.book,
    required this._canvas,
    required this._gl,
    required this._sources,
    required this._gpuRendererName,
  }) {
    _uniformByteData = ByteData.sublistView(_uniformBytes);
    _contextLostHandler = _onContextLost.toJS;
    _contextRestoredHandler = _onContextRestored.toJS;
    _canvas.addEventListener('webglcontextlost', _contextLostHandler);
    _canvas.addEventListener('webglcontextrestored', _contextRestoredHandler);
    _initGpuResources();
  }

  static const int colorRingLength = 1;
  static const int _uboBindingPoint = 0;

  static const String _mathAsset = 'shaders/page_curl_math.glsl';
  static const String _paperVertAsset = 'shaders/paper_sheet.vert';
  static const String _paperFragAsset = 'shaders/paper_sheet.frag';
  static const String _slugVertAsset = 'shaders/slug_text.vert';
  static const String _slugFragAsset = 'shaders/slug_text.frag';

  /// Loads single-source GLSL shaders, creates a reusable `OffscreenCanvas`
  /// WebGL2 context with hardware stencil, and uploads the Slug atlases.
  static Future<PageCurlRenderer> create({
    required SlugAtlas atlas,
    required PaginatedBook book,
  }) async {
    final shaderFiles = await Future.wait<String>([
      rootBundle.loadString(_mathAsset),
      rootBundle.loadString(_paperVertAsset),
      rootBundle.loadString(_paperFragAsset),
      rootBundle.loadString(_slugVertAsset),
      rootBundle.loadString(_slugFragAsset),
    ]);

    final sharedMath = _prepareSharedMath(shaderFiles[0]);
    final sources = _ShaderSources(
      paperVert: _translateToGles300(shaderFiles[1], sharedMath),
      paperFrag: _translateToGles300(shaderFiles[2], sharedMath),
      slugVert: _translateToGles300(shaderFiles[3], sharedMath),
      slugFrag: _translateToGles300(shaderFiles[4], sharedMath),
    );

    final canvas = web.OffscreenCanvas(1, 1);
    final attrs = web.WebGLContextAttributes(
      alpha: true,
      depth: false,
      stencil: true,
      antialias: false,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    );
    final rawContext = canvas.getContext('webgl2', attrs);
    if (rawContext == null || !rawContext.isA<web.WebGL2RenderingContext>()) {
      throw StateError(
        'WebGL2 OffscreenCanvas context unavailable in this browser.',
      );
    }
    final gl = rawContext as web.WebGL2RenderingContext;
    if (gl.isContextLost()) {
      throw StateError('WebGL2 context was lost during initialization.');
    }

    final gpuName = _queryGpuRenderer(gl);
    return PageCurlRenderer._(
      atlas: atlas,
      book: book,
      canvas: canvas,
      gl: gl,
      sources: sources,
      gpuRendererName: gpuName,
    );
  }

  static String _prepareSharedMath(String raw) {
    return raw.replaceFirst(
      'uniform FrameUniforms {',
      'layout(std140) uniform FrameUniforms {',
    );
  }

  static String _translateToGles300(String raw, String sharedMath) {
    const header =
        '#version 300 es\n'
        'precision highp float;\n'
        'precision highp int;\n'
        'precision highp sampler2D;\n';
    return raw
        .replaceFirst('#version 460 core', header)
        .replaceFirst('#include <page_curl_math.glsl>', sharedMath);
  }

  static String? _queryGpuRenderer(web.WebGL2RenderingContext gl) {
    try {
      final debugExt = gl.getExtension('WEBGL_debug_renderer_info');
      final raw = debugExt != null
          ? gl.getParameter(
              web.WEBGL_debug_renderer_info.UNMASKED_RENDERER_WEBGL,
            )
          : gl.getParameter(web.WebGL2RenderingContext.RENDERER);
      if (raw != null && raw.isA<JSString>()) {
        final text = (raw as JSString).toDart.trim();
        if (text.isNotEmpty) {
          return 'WebGL2 · $text';
        }
      }
    } on Object {
      // Browsers may mask renderer strings for privacy.
    }
    return 'WebGL2 OffscreenCanvas';
  }

  final SlugAtlas atlas;
  final PaginatedBook book;

  final web.OffscreenCanvas _canvas;
  final web.WebGL2RenderingContext _gl;
  final _ShaderSources _sources;
  final String? _gpuRendererName;

  final Uint8List _uniformBytes = Uint8List(
    FrameUniformOffsets.std140.totalSize,
  );
  late final ByteData _uniformByteData;

  late final JSExportedDartFunction _contextLostHandler;
  late final JSExportedDartFunction _contextRestoredHandler;

  web.WebGLProgram? _paperProgram;
  web.WebGLProgram? _slugProgram;
  web.WebGLBuffer? _ubo;
  web.WebGLTexture? _curveTexture;
  web.WebGLTexture? _bandTexture;

  web.WebGLVertexArrayObject? _flatPaperVao;
  web.WebGLBuffer? _flatPaperVerts;
  web.WebGLBuffer? _flatPaperIndices;
  int _flatPaperIndexCount = 0;

  web.WebGLVertexArrayObject? _gridPaperVao;
  web.WebGLBuffer? _gridPaperVerts;
  web.WebGLBuffer? _gridPaperIndices;
  int _gridPaperIndexCount = 0;

  final Map<int, _WebGlPageMesh> _flatNormalMeshes = {};
  final Map<int, _WebGlPageMesh> _curledNormalMeshes = {};
  final Map<int, _WebGlPageMesh> _versoMeshes = {};

  bool _hasTimerQueryExt = false;
  web.WebGLQuery? _pendingTimerQuery;
  GpuCompletionTracker? _pendingTimerTracker;
  int _pendingTimerSessionId = 0;

  int _fbWidth = 0;
  int _fbHeight = 0;
  bool _contextLost = false;
  bool _disposed = false;

  double _lastMeshBuildMs = 0.0;
  double get lastMeshBuildMs => _lastMeshBuildMs;

  int get framebufferWidth => _fbWidth;
  int get framebufferHeight => _fbHeight;
  String? get gpuRendererName => _gpuRendererName;

  bool get _isContextUnavailable =>
      _disposed || _contextLost || _gl.isContextLost();

  void _onContextLost(web.Event event) {
    event.preventDefault();
    _contextLost = true;
    _releaseGpuResources(deleteObjects: false);
  }

  void _onContextRestored(web.Event event) {
    if (_disposed) return;
    _contextLost = false;
    _initGpuResources();
  }

  void _initGpuResources() {
    final gl = _gl;
    gl.disable(web.WebGL2RenderingContext.DEPTH_TEST);
    gl.disable(web.WebGL2RenderingContext.CULL_FACE);
    gl.disable(web.WebGL2RenderingContext.SCISSOR_TEST);
    gl.pixelStorei(web.WebGL2RenderingContext.UNPACK_ALIGNMENT, 1);

    _hasTimerQueryExt =
        gl.getExtension('EXT_disjoint_timer_query_webgl2') != null;

    _paperProgram = _linkProgram(
      vertSource: _sources.paperVert,
      fragSource: _sources.paperFrag,
      attribLocations: const {'a_uv': 0},
      label: 'PaperSheet',
    );
    _slugProgram = _linkProgram(
      vertSource: _sources.slugVert,
      fragSource: _sources.slugFrag,
      attribLocations: const {
        'a_pagePos': 0,
        'a_emCoord': 1,
        'a_dilateDir': 2,
        'a_glyphMetrics': 3,
        'a_bandTransform': 4,
        'a_bandMeta': 5,
      },
      label: 'SlugText',
    );

    gl.useProgram(_slugProgram);
    final curveLoc = gl.getUniformLocation(_slugProgram!, 'u_curveTex');
    final bandLoc = gl.getUniformLocation(_slugProgram!, 'u_bandTex');
    if (curveLoc != null) gl.uniform1i(curveLoc, 0);
    if (bandLoc != null) gl.uniform1i(bandLoc, 1);
    gl.useProgram(null);

    _ubo = gl.createBuffer();
    gl.bindBuffer(web.WebGL2RenderingContext.UNIFORM_BUFFER, _ubo);
    gl.bufferData(
      web.WebGL2RenderingContext.UNIFORM_BUFFER,
      _uniformBytes.toJS,
      web.WebGL2RenderingContext.DYNAMIC_DRAW,
    );
    gl.bindBufferBase(
      web.WebGL2RenderingContext.UNIFORM_BUFFER,
      _uboBindingPoint,
      _ubo,
    );
    gl.bindBuffer(web.WebGL2RenderingContext.UNIFORM_BUFFER, null);

    _uploadAtlasTextures();
    _initPaperMeshes();
  }

  web.WebGLProgram _linkProgram({
    required String vertSource,
    required String fragSource,
    required Map<String, int> attribLocations,
    required String label,
  }) {
    final gl = _gl;
    final vs = _compileShader(
      web.WebGL2RenderingContext.VERTEX_SHADER,
      vertSource,
      '$label.vert',
    );
    final fs = _compileShader(
      web.WebGL2RenderingContext.FRAGMENT_SHADER,
      fragSource,
      '$label.frag',
    );
    final program = gl.createProgram();
    if (program == null) {
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      throw StateError('WebGL2 failed to create $label program.');
    }

    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    for (final entry in attribLocations.entries) {
      gl.bindAttribLocation(program, entry.value, entry.key);
    }
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!_asJsBool(
      gl.getProgramParameter(program, web.WebGL2RenderingContext.LINK_STATUS),
    )) {
      final log = gl.getProgramInfoLog(program) ?? 'Unknown link error';
      gl.deleteProgram(program);
      throw StateError('WebGL2 $label link failed: $log');
    }

    final blockIdx = gl.getUniformBlockIndex(program, 'FrameUniforms');
    if (blockIdx != web.WebGL2RenderingContext.INVALID_INDEX) {
      gl.uniformBlockBinding(program, blockIdx, _uboBindingPoint);
    }
    return program;
  }

  web.WebGLShader _compileShader(int type, String source, String label) {
    final gl = _gl;
    final shader = gl.createShader(type);
    if (shader == null) {
      throw StateError('WebGL2 failed to allocate shader for $label.');
    }
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!_asJsBool(
      gl.getShaderParameter(shader, web.WebGL2RenderingContext.COMPILE_STATUS),
    )) {
      final log = gl.getShaderInfoLog(shader) ?? 'Unknown compile error';
      gl.deleteShader(shader);
      throw StateError('WebGL2 $label compile failed: $log');
    }
    return shader;
  }

  void _uploadAtlasTextures() {
    final gl = _gl;

    _curveTexture = gl.createTexture();
    gl.activeTexture(web.WebGL2RenderingContext.TEXTURE0);
    gl.bindTexture(web.WebGL2RenderingContext.TEXTURE_2D, _curveTexture);
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_MIN_FILTER,
      web.WebGL2RenderingContext.NEAREST,
    );
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_MAG_FILTER,
      web.WebGL2RenderingContext.NEAREST,
    );
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_WRAP_S,
      web.WebGL2RenderingContext.CLAMP_TO_EDGE,
    );
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_WRAP_T,
      web.WebGL2RenderingContext.CLAMP_TO_EDGE,
    );
    gl.texImage2D(
      web.WebGL2RenderingContext.TEXTURE_2D,
      0,
      web.WebGL2RenderingContext.RGBA32F,
      atlas.curveTexWidth.toJS,
      atlas.curveTexHeight.toJS,
      0.toJS,
      web.WebGL2RenderingContext.RGBA,
      web.WebGL2RenderingContext.FLOAT,
      atlas.curveData.toJS,
    );

    _bandTexture = gl.createTexture();
    gl.activeTexture(web.WebGL2RenderingContext.TEXTURE1);
    gl.bindTexture(web.WebGL2RenderingContext.TEXTURE_2D, _bandTexture);
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_MIN_FILTER,
      web.WebGL2RenderingContext.NEAREST,
    );
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_MAG_FILTER,
      web.WebGL2RenderingContext.NEAREST,
    );
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_WRAP_S,
      web.WebGL2RenderingContext.CLAMP_TO_EDGE,
    );
    gl.texParameteri(
      web.WebGL2RenderingContext.TEXTURE_2D,
      web.WebGL2RenderingContext.TEXTURE_WRAP_T,
      web.WebGL2RenderingContext.CLAMP_TO_EDGE,
    );
    gl.texImage2D(
      web.WebGL2RenderingContext.TEXTURE_2D,
      0,
      web.WebGL2RenderingContext.RGBA8,
      atlas.bandTexWidth.toJS,
      atlas.bandTexHeight.toJS,
      0.toJS,
      web.WebGL2RenderingContext.RGBA,
      web.WebGL2RenderingContext.UNSIGNED_BYTE,
      atlas.bandData.toJS,
    );
  }

  void _initPaperMeshes() {
    final (flatVerts, flatIdx) = PageCurlShared.buildPaperGrid(1, 1);
    final (flatVao, flatVb, flatIb) = _createPaperVao(flatVerts, flatIdx);
    _flatPaperVao = flatVao;
    _flatPaperVerts = flatVb;
    _flatPaperIndices = flatIb;
    _flatPaperIndexCount = flatIdx.length;

    final (gridVerts, gridIdx) = PageCurlShared.buildPaperGrid(64, 64);
    final (gridVao, gridVb, gridIb) = _createPaperVao(gridVerts, gridIdx);
    _gridPaperVao = gridVao;
    _gridPaperVerts = gridVb;
    _gridPaperIndices = gridIb;
    _gridPaperIndexCount = gridIdx.length;
  }

  (web.WebGLVertexArrayObject?, web.WebGLBuffer?, web.WebGLBuffer?)
  _createPaperVao(Float32List verts, Uint16List indices) {
    final gl = _gl;
    final vao = gl.createVertexArray();
    final vb = gl.createBuffer();
    final ib = gl.createBuffer();

    gl.bindVertexArray(vao);
    gl.bindBuffer(web.WebGL2RenderingContext.ARRAY_BUFFER, vb);
    gl.bufferData(
      web.WebGL2RenderingContext.ARRAY_BUFFER,
      verts.toJS,
      web.WebGL2RenderingContext.STATIC_DRAW,
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, web.WebGL2RenderingContext.FLOAT, false, 8, 0);

    gl.bindBuffer(web.WebGL2RenderingContext.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(
      web.WebGL2RenderingContext.ELEMENT_ARRAY_BUFFER,
      indices.toJS,
      web.WebGL2RenderingContext.STATIC_DRAW,
    );

    gl.bindVertexArray(null);
    gl.bindBuffer(web.WebGL2RenderingContext.ARRAY_BUFFER, null);
    gl.bindBuffer(web.WebGL2RenderingContext.ELEMENT_ARRAY_BUFFER, null);
    return (vao, vb, ib);
  }

  /// Pre-builds and uploads flat (`1x1`), curled (`4x1`), and verso (`4x1`)
  /// GPU glyph meshes for [pageIndices] and returns elapsed milliseconds.
  double prebuildPages(Iterable<int> pageIndices) {
    if (_isContextUnavailable) return 0.0;
    return GpuTimeline.run('gpu_text.prebuildPages', () {
      final sw = Stopwatch()..start();
      for (final idx in pageIndices) {
        if (idx >= 0 && idx < book.pages.length) {
          _getOrBuildFlatMesh(idx);
          _getOrBuildCurledMesh(idx, mirrorHorizontally: false);
          _getOrBuildCurledMesh(idx, mirrorHorizontally: true);
        }
      }
      sw.stop();
      _lastMeshBuildMs = sw.elapsedMicroseconds / 1000.0;
      return _lastMeshBuildMs;
    });
  }

  /// Pre-links WebGL2 shader programs and warms up the OffscreenCanvas.
  void warmUp({
    ui.Size logicalSize = const ui.Size(64, 64),
    double devicePixelRatio = 1.0,
    int swapchainFrames = 1,
  }) {
    if (_isContextUnavailable ||
        book.pages.isEmpty ||
        logicalSize.width <= 1.0 ||
        logicalSize.height <= 1.0) {
      return;
    }
    GpuTimeline.run('gpu_text.warmUp', () {
      final backIdx = math.min(1, book.pages.length - 1);
      final dummyParams = PageCurlParams(
        frontPageIndex: 0,
        backPageIndex: backIdx,
        versoPageIndex: backIdx,
        progress: 0.35,
        angleDeg: 12.0,
        baseRadius: 56.0,
      );
      final image = renderFrame(
        logicalSize: logicalSize,
        devicePixelRatio: devicePixelRatio,
        params: dummyParams,
      );
      image?.dispose();
    });
  }

  /// Renders the 3-layer 3D page turn at native physical framebuffer dimensions
  /// on WebGL2 and synchronously exports a premultiplied [ui.Image].
  ui.Image? renderFrame({
    required ui.Size logicalSize,
    required double devicePixelRatio,
    required PageCurlParams params,
    GpuCompletionTracker? gpuTracker,
  }) {
    if (_isContextUnavailable ||
        logicalSize.width <= 1.0 ||
        logicalSize.height <= 1.0) {
      return null;
    }

    return GpuTimeline.run('gpu_text.renderFrame', () {
      final physW = math.max(1, (logicalSize.width * devicePixelRatio).ceil());
      final physH = math.max(1, (logicalSize.height * devicePixelRatio).ceil());
      _ensureCanvasSize(physW, physH);

      _pollTimerQuery();
      final query = _beginTimerQuery(gpuTracker);

      final gl = _gl;
      gl.viewport(0, 0, physW, physH);
      gl.enable(web.WebGL2RenderingContext.STENCIL_TEST);
      gl.stencilMask(0xFF);
      gl.clearColor(
        PageCurlShared.deskClearColor.x,
        PageCurlShared.deskClearColor.y,
        PageCurlShared.deskClearColor.z,
        PageCurlShared.deskClearColor.w,
      );
      gl.clearStencil(0);
      gl.clear(
        web.WebGL2RenderingContext.COLOR_BUFFER_BIT |
            web.WebGL2RenderingContext.STENCIL_BUFFER_BIT,
      );

      gl.activeTexture(web.WebGL2RenderingContext.TEXTURE0);
      gl.bindTexture(web.WebGL2RenderingContext.TEXTURE_2D, _curveTexture);
      gl.activeTexture(web.WebGL2RenderingContext.TEXTURE1);
      gl.bindTexture(web.WebGL2RenderingContext.TEXTURE_2D, _bandTexture);

      final geom = PageCurlShared.computeFrameGeometry(
        book: book,
        logicalSize: logicalSize,
        physW: physW,
        physH: physH,
        params: params,
      );
      if (geom.isCurling) {
        _encodeCurlingLayers(geom, params);
      } else {
        _encodeFlatLayer(geom, params);
      }

      gl.bindVertexArray(null);
      gl.useProgram(null);
      _endTimerQuery(query, gpuTracker);

      return _exportCanvasImageSync();
    });
  }

  void _ensureCanvasSize(int physW, int physH) {
    if (_fbWidth == physW && _fbHeight == physH) return;
    _canvas.width = physW;
    _canvas.height = physH;
    _fbWidth = physW;
    _fbHeight = physH;
  }

  void _encodeCurlingLayers(FrameGeometry geom, PageCurlParams params) {
    final gl = _gl;
    final frontIdx = params.frontPageIndex;
    final backIdx = params.backPageIndex;
    final versoIdx = params.versoPageIndex;
    final staticIdx = params.staticPageIndex;

    // Layer 3 (Topmost): Overturned Back/Verso Flap (stencil bit 0x01)
    GpuTimeline.run('gpu_text.encodeLayer3', () {
      _uploadUniforms(
        geom: geom,
        curlActive: 1.0,
        layerMode: 2.0,
        inkColor: params.showVersoText
            ? PageCurlShared.inkDark
            : PageCurlShared.inkBleedThrough,
        paperColor: geom.versoPaperColor,
      );
      gl.stencilFunc(
        web.WebGL2RenderingContext.ALWAYS,
        PageCurlShared.stencilMaskL3,
        0x00,
      );
      gl.stencilMask(PageCurlShared.stencilMaskL3);
      gl.stencilOp(
        web.WebGL2RenderingContext.KEEP,
        web.WebGL2RenderingContext.KEEP,
        web.WebGL2RenderingContext.REPLACE,
      );
      _drawPaper(_gridPaperVao, _gridPaperIndexCount);

      _setSlugStencilTest(PageCurlShared.stencilMaskL3);
      if (params.showVersoText) {
        if (versoIdx != null && versoIdx >= 0 && versoIdx < book.pages.length) {
          final versoMesh = _getOrBuildCurledMesh(
            versoIdx,
            mirrorHorizontally: true,
          );
          _drawSlugMesh(versoMesh);
        }
      } else if (frontIdx != null &&
          frontIdx >= 0 &&
          frontIdx < book.pages.length) {
        final bleedMesh = _getOrBuildCurledMesh(
          frontIdx,
          mirrorHorizontally: false,
        );
        _drawSlugMesh(bleedMesh);
      }
    });

    // Layer 2 (Middle): Foreground Front Face of Turning Leaf (stencil bit 0x02)
    if (frontIdx != null && frontIdx >= 0 && frontIdx < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer2', () {
        _uploadUniforms(
          geom: geom,
          curlActive: 1.0,
          layerMode: 1.0,
          inkColor: PageCurlShared.inkDark,
          paperColor: PageCurlShared.frontPaperColor,
          landingBlendOverride: 0.0,
        );
        gl.stencilFunc(
          web.WebGL2RenderingContext.EQUAL,
          PageCurlShared.stencilMaskL2,
          PageCurlShared.stencilMaskL3,
        );
        gl.stencilMask(PageCurlShared.stencilMaskL2);
        gl.stencilOp(
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.REPLACE,
        );
        _drawPaper(_gridPaperVao, _gridPaperIndexCount);

        _setSlugStencilTest(PageCurlShared.stencilMaskL2);
        final frontMesh = _getOrBuildCurledMesh(
          frontIdx,
          mirrorHorizontally: false,
        );
        _drawSlugMesh(frontMesh);
      });
    }

    // Layer 1 (Under Turning Side): Revealed Background Page (flat 1x1, bit 0x04)
    if (backIdx != null && backIdx >= 0 && backIdx < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer1', () {
        _uploadUniforms(
          geom: geom,
          curlActive: 0.0,
          layerMode: 0.0,
          inkColor: PageCurlShared.inkDark,
          paperColor: PageCurlShared.frontPaperColor,
          landingBlendOverride: 0.0,
        );
        gl.stencilFunc(
          web.WebGL2RenderingContext.EQUAL,
          PageCurlShared.stencilMaskL1,
          PageCurlShared.stencilMaskL3 | PageCurlShared.stencilMaskL2,
        );
        gl.stencilMask(PageCurlShared.stencilMaskL1);
        gl.stencilOp(
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.REPLACE,
        );
        _drawPaper(_flatPaperVao, _flatPaperIndexCount);

        _setSlugStencilTest(PageCurlShared.stencilMaskL1);
        final backMesh = _getOrBuildFlatMesh(backIdx);
        _drawSlugMesh(backMesh);
      });
    }

    // Layer 0 (Opposite Spread Side): Static Page Underneath Landing Flap (bit 0x08)
    if (params.twoPageSpread &&
        staticIdx != null &&
        staticIdx >= 0 &&
        staticIdx < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer0', () {
        _uploadUniforms(
          geom: geom,
          curlActive: 0.0,
          layerMode: 1.0,
          inkColor: PageCurlShared.inkDark,
          paperColor: PageCurlShared.frontPaperColor,
          pageOffsetXOverride: geom.staticPageOffsetX,
          curlOriginXOverride: geom.staticCurlOriginX,
          spineOnRightOverride: geom.staticSpineOnRight,
          landingBlendOverride: 0.0,
        );
        gl.stencilFunc(
          web.WebGL2RenderingContext.EQUAL,
          PageCurlShared.stencilMaskL0,
          PageCurlShared.stencilMaskL3 |
              PageCurlShared.stencilMaskL2 |
              PageCurlShared.stencilMaskL1,
        );
        gl.stencilMask(PageCurlShared.stencilMaskL0);
        gl.stencilOp(
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.REPLACE,
        );
        _drawPaper(_flatPaperVao, _flatPaperIndexCount);

        _setSlugStencilTest(PageCurlShared.stencilMaskL0);
        final staticMesh = _getOrBuildFlatMesh(staticIdx);
        _drawSlugMesh(staticMesh);
      });
    }
  }

  void _encodeFlatLayer(FrameGeometry geom, PageCurlParams params) {
    final gl = _gl;
    final frontIdx = params.frontPageIndex;
    final staticIdx = params.staticPageIndex;

    if (frontIdx != null && frontIdx >= 0 && frontIdx < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer2Flat', () {
        _uploadUniforms(
          geom: geom,
          curlActive: 0.0,
          layerMode: 1.0,
          inkColor: PageCurlShared.inkDark,
          paperColor: PageCurlShared.frontPaperColor,
          landingBlendOverride: 0.0,
          maxCurlSOverride: 0.0,
        );
        gl.stencilFunc(
          web.WebGL2RenderingContext.EQUAL,
          PageCurlShared.stencilMaskL2,
          PageCurlShared.stencilMaskL3,
        );
        gl.stencilMask(PageCurlShared.stencilMaskL2);
        gl.stencilOp(
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.REPLACE,
        );
        _drawPaper(_flatPaperVao, _flatPaperIndexCount);

        _setSlugStencilTest(PageCurlShared.stencilMaskL2);
        final frontMesh = _getOrBuildFlatMesh(frontIdx);
        _drawSlugMesh(frontMesh);
      });
    }

    if (params.twoPageSpread &&
        staticIdx != null &&
        staticIdx >= 0 &&
        staticIdx < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer0Flat', () {
        _uploadUniforms(
          geom: geom,
          curlActive: 0.0,
          layerMode: 1.0,
          inkColor: PageCurlShared.inkDark,
          paperColor: PageCurlShared.frontPaperColor,
          pageOffsetXOverride: geom.staticPageOffsetX,
          curlOriginXOverride: geom.staticCurlOriginX,
          spineOnRightOverride: geom.staticSpineOnRight,
          landingBlendOverride: 0.0,
          maxCurlSOverride: 0.0,
        );
        gl.stencilFunc(
          web.WebGL2RenderingContext.EQUAL,
          PageCurlShared.stencilMaskL0,
          PageCurlShared.stencilMaskL3 |
              PageCurlShared.stencilMaskL2 |
              PageCurlShared.stencilMaskL1,
        );
        gl.stencilMask(PageCurlShared.stencilMaskL0);
        gl.stencilOp(
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.KEEP,
          web.WebGL2RenderingContext.REPLACE,
        );
        _drawPaper(_flatPaperVao, _flatPaperIndexCount);

        _setSlugStencilTest(PageCurlShared.stencilMaskL0);
        final staticMesh = _getOrBuildFlatMesh(staticIdx);
        _drawSlugMesh(staticMesh);
      });
    }
  }

  void _setSlugStencilTest(int refMask) {
    final gl = _gl;
    gl.stencilFunc(web.WebGL2RenderingContext.EQUAL, refMask, 0xFF);
    gl.stencilMask(0x00);
    gl.stencilOp(
      web.WebGL2RenderingContext.KEEP,
      web.WebGL2RenderingContext.KEEP,
      web.WebGL2RenderingContext.KEEP,
    );
  }

  void _uploadUniforms({
    required FrameGeometry geom,
    required double curlActive,
    required double layerMode,
    required vm.Vector4 inkColor,
    required vm.Vector4 paperColor,
    double? pageOffsetXOverride,
    double? curlOriginXOverride,
    double? spineOnRightOverride,
    double? landingBlendOverride,
    double? maxCurlSOverride,
  }) {
    PageCurlShared.packFrameUniforms(
      data: _uniformByteData,
      off: FrameUniformOffsets.std140,
      geom: geom,
      curlActive: curlActive,
      layerMode: layerMode,
      inkColor: inkColor,
      paperColor: paperColor,
      pageOffsetXOverride: pageOffsetXOverride,
      curlOriginXOverride: curlOriginXOverride,
      spineOnRightOverride: spineOnRightOverride,
      landingBlendOverride: landingBlendOverride,
      maxCurlSOverride: maxCurlSOverride,
    );
    final gl = _gl;
    gl.bindBuffer(web.WebGL2RenderingContext.UNIFORM_BUFFER, _ubo);
    gl.bufferSubData(
      web.WebGL2RenderingContext.UNIFORM_BUFFER,
      0,
      _uniformBytes.toJS,
    );
  }

  void _drawPaper(web.WebGLVertexArrayObject? vao, int indexCount) {
    final gl = _gl;
    gl.disable(web.WebGL2RenderingContext.BLEND);
    gl.useProgram(_paperProgram);
    gl.bindVertexArray(vao);
    gl.drawElements(
      web.WebGL2RenderingContext.TRIANGLES,
      indexCount,
      web.WebGL2RenderingContext.UNSIGNED_SHORT,
      0,
    );
  }

  void _drawSlugMesh(_WebGlPageMesh mesh) {
    if (mesh.indexCount == 0 || mesh.vao == null) return;
    final gl = _gl;
    gl.enable(web.WebGL2RenderingContext.BLEND);
    gl.blendFuncSeparate(
      web.WebGL2RenderingContext.ONE,
      web.WebGL2RenderingContext.ONE_MINUS_SRC_ALPHA,
      web.WebGL2RenderingContext.ONE,
      web.WebGL2RenderingContext.ONE_MINUS_SRC_ALPHA,
    );
    gl.useProgram(_slugProgram);
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(
      web.WebGL2RenderingContext.TRIANGLES,
      mesh.indexCount,
      web.WebGL2RenderingContext.UNSIGNED_INT,
      0,
    );
  }

  void _deleteWebGlMesh(_WebGlPageMesh mesh) {
    if (_isContextUnavailable) return;
    final gl = _gl;
    if (mesh.vao != null) gl.deleteVertexArray(mesh.vao);
    if (mesh.vertexBuffer != null) gl.deleteBuffer(mesh.vertexBuffer);
    if (mesh.indexBuffer != null) gl.deleteBuffer(mesh.indexBuffer);
  }

  _WebGlPageMesh _getOrBuildFlatMesh(int pageIndex) {
    final cached = _flatNormalMeshes.remove(pageIndex);
    if (cached != null) {
      _flatNormalMeshes[pageIndex] = cached;
      return cached;
    }
    final built = _buildAndUploadPageMesh(
      pageIndex,
      mirrorHorizontally: false,
      horizontalSubdivisions: PageGlyphMesh.flatSubdivisions,
    );
    if (_flatNormalMeshes.length >= PageCurlShared.maxCachedPageMeshes) {
      final evicted = _flatNormalMeshes.remove(_flatNormalMeshes.keys.first);
      if (evicted != null) _deleteWebGlMesh(evicted);
    }
    _flatNormalMeshes[pageIndex] = built;
    return built;
  }

  _WebGlPageMesh _getOrBuildCurledMesh(
    int pageIndex, {
    required bool mirrorHorizontally,
  }) {
    final cache = mirrorHorizontally ? _versoMeshes : _curledNormalMeshes;
    final cached = cache.remove(pageIndex);
    if (cached != null) {
      cache[pageIndex] = cached;
      return cached;
    }
    final built = _buildAndUploadPageMesh(
      pageIndex,
      mirrorHorizontally: mirrorHorizontally,
      horizontalSubdivisions: PageGlyphMesh.stripSubdivisions,
    );
    if (cache.length >= PageCurlShared.maxCachedPageMeshes) {
      final evicted = cache.remove(cache.keys.first);
      if (evicted != null) _deleteWebGlMesh(evicted);
    }
    cache[pageIndex] = built;
    return built;
  }

  _WebGlPageMesh _buildAndUploadPageMesh(
    int pageIndex, {
    required bool mirrorHorizontally,
    required int horizontalSubdivisions,
  }) {
    final sw = Stopwatch()..start();
    final mesh = PageLayouter.buildPageMesh(
      book.pages[pageIndex],
      atlas,
      pageWidth: book.config.pageWidth,
      mirrorHorizontally: mirrorHorizontally,
      horizontalSubdivisions: horizontalSubdivisions,
    );

    if (mesh.isEmpty) {
      sw.stop();
      _lastMeshBuildMs = sw.elapsedMicroseconds / 1000.0;
      return const _WebGlPageMesh(
        vao: null,
        vertexBuffer: null,
        indexBuffer: null,
        indexCount: 0,
        glyphCount: 0,
      );
    }

    final gl = _gl;
    final vao = gl.createVertexArray();
    final vb = gl.createBuffer();
    final ib = gl.createBuffer();

    gl.bindVertexArray(vao);
    gl.bindBuffer(web.WebGL2RenderingContext.ARRAY_BUFFER, vb);
    gl.bufferData(
      web.WebGL2RenderingContext.ARRAY_BUFFER,
      mesh.vertices.toJS,
      web.WebGL2RenderingContext.STATIC_DRAW,
    );

    const stride = PageGlyphMesh.bytesPerVertex;
    // 0: a_pagePos (vec2 @ 0)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(
      0,
      2,
      web.WebGL2RenderingContext.FLOAT,
      false,
      stride,
      0,
    );
    // 1: a_emCoord (vec2 @ 8)
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(
      1,
      2,
      web.WebGL2RenderingContext.FLOAT,
      false,
      stride,
      8,
    );
    // 2: a_dilateDir (vec2 @ 16)
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(
      2,
      2,
      web.WebGL2RenderingContext.FLOAT,
      false,
      stride,
      16,
    );
    // 3: a_glyphMetrics (vec2 @ 24)
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(
      3,
      2,
      web.WebGL2RenderingContext.FLOAT,
      false,
      stride,
      24,
    );
    // 4: a_bandTransform (vec4 @ 32)
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(
      4,
      4,
      web.WebGL2RenderingContext.FLOAT,
      false,
      stride,
      32,
    );
    // 5: a_bandMeta (vec4 @ 48)
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(
      5,
      4,
      web.WebGL2RenderingContext.FLOAT,
      false,
      stride,
      48,
    );

    gl.bindBuffer(web.WebGL2RenderingContext.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(
      web.WebGL2RenderingContext.ELEMENT_ARRAY_BUFFER,
      mesh.indices.toJS,
      web.WebGL2RenderingContext.STATIC_DRAW,
    );

    gl.bindVertexArray(null);
    gl.bindBuffer(web.WebGL2RenderingContext.ARRAY_BUFFER, null);
    gl.bindBuffer(web.WebGL2RenderingContext.ELEMENT_ARRAY_BUFFER, null);

    sw.stop();
    _lastMeshBuildMs = sw.elapsedMicroseconds / 1000.0;
    return _WebGlPageMesh(
      vao: vao,
      vertexBuffer: vb,
      indexBuffer: ib,
      indexCount: mesh.indexCount,
      glyphCount: mesh.glyphCount,
    );
  }

  ui.Image? _exportCanvasImageSync() {
    final bitmap = _canvas.transferToImageBitmap();
    try {
      final imageOrFuture = ui_web.createImageFromImageBitmap(bitmap);
      if (imageOrFuture is ui.Image) {
        return imageOrFuture;
      }
      unawaited(imageOrFuture.then((image) => image.dispose()));
      return null;
    } on Object {
      bitmap.close();
      return null;
    }
  }

  void _pollTimerQuery() {
    final query = _pendingTimerQuery;
    if (query == null || !_hasTimerQueryExt) return;
    final gl = _gl;
    final available = _asJsBool(
      gl.getQueryParameter(
        query,
        web.WebGL2RenderingContext.QUERY_RESULT_AVAILABLE,
      ),
    );
    if (!available) return;

    final disjoint = _asJsBool(
      gl.getParameter(web.EXT_disjoint_timer_query_webgl2.GPU_DISJOINT_EXT),
    );
    if (!disjoint) {
      final rawNs = gl.getQueryParameter(
        query,
        web.WebGL2RenderingContext.QUERY_RESULT,
      );
      if (rawNs != null && rawNs.isA<JSNumber>()) {
        final ms = (rawNs as JSNumber).toDartDouble / 1e6;
        _pendingTimerTracker?.recordLatencyMs(
          ms,
          sessionId: _pendingTimerSessionId,
        );
      }
    }

    gl.deleteQuery(query);
    _pendingTimerQuery = null;
    _pendingTimerTracker = null;
  }

  web.WebGLQuery? _beginTimerQuery(GpuCompletionTracker? tracker) {
    if (!_hasTimerQueryExt ||
        _pendingTimerQuery != null ||
        tracker == null ||
        !tracker.isActive) {
      return null;
    }
    final query = _gl.createQuery();
    if (query == null) return null;
    _gl.beginQuery(web.EXT_disjoint_timer_query_webgl2.TIME_ELAPSED_EXT, query);
    return query;
  }

  void _endTimerQuery(web.WebGLQuery? query, GpuCompletionTracker? tracker) {
    if (query == null) return;
    _gl.endQuery(web.EXT_disjoint_timer_query_webgl2.TIME_ELAPSED_EXT);
    _pendingTimerQuery = query;
    _pendingTimerTracker = tracker;
    _pendingTimerSessionId = tracker?.sessionId ?? 0;
  }

  /// Releases WebGL2 programs, VAOs, VBOs, textures, and context listeners.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _canvas.removeEventListener('webglcontextlost', _contextLostHandler);
    _canvas.removeEventListener(
      'webglcontextrestored',
      _contextRestoredHandler,
    );
    _releaseGpuResources(deleteObjects: !_gl.isContextLost());
  }

  void _releaseGpuResources({required bool deleteObjects}) {
    final gl = _gl;
    if (deleteObjects) {
      if (_pendingTimerQuery != null) gl.deleteQuery(_pendingTimerQuery);
      for (final map in [
        _flatNormalMeshes,
        _curledNormalMeshes,
        _versoMeshes,
      ]) {
        for (final m in map.values) {
          if (m.vao != null) gl.deleteVertexArray(m.vao);
          if (m.vertexBuffer != null) gl.deleteBuffer(m.vertexBuffer);
          if (m.indexBuffer != null) gl.deleteBuffer(m.indexBuffer);
        }
      }
      if (_flatPaperVao != null) gl.deleteVertexArray(_flatPaperVao);
      if (_flatPaperVerts != null) gl.deleteBuffer(_flatPaperVerts);
      if (_flatPaperIndices != null) gl.deleteBuffer(_flatPaperIndices);
      if (_gridPaperVao != null) gl.deleteVertexArray(_gridPaperVao);
      if (_gridPaperVerts != null) gl.deleteBuffer(_gridPaperVerts);
      if (_gridPaperIndices != null) gl.deleteBuffer(_gridPaperIndices);
      if (_curveTexture != null) gl.deleteTexture(_curveTexture);
      if (_bandTexture != null) gl.deleteTexture(_bandTexture);
      if (_ubo != null) gl.deleteBuffer(_ubo);
      if (_paperProgram != null) gl.deleteProgram(_paperProgram);
      if (_slugProgram != null) gl.deleteProgram(_slugProgram);
    }
    _pendingTimerQuery = null;
    _pendingTimerTracker = null;
    _flatNormalMeshes.clear();
    _curledNormalMeshes.clear();
    _versoMeshes.clear();
    _flatPaperVao = null;
    _flatPaperVerts = null;
    _flatPaperIndices = null;
    _gridPaperVao = null;
    _gridPaperVerts = null;
    _gridPaperIndices = null;
    _curveTexture = null;
    _bandTexture = null;
    _ubo = null;
    _paperProgram = null;
    _slugProgram = null;
  }

  static bool _asJsBool(JSAny? value) {
    if (value == null) return false;
    if (value.isA<JSBoolean>()) return (value as JSBoolean).toDart;
    if (value.isA<JSNumber>()) return (value as JSNumber).toDartInt != 0;
    return false;
  }
}
