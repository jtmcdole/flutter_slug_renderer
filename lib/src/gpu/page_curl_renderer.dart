import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

import '../benchmark/gpu_timeline.dart';
import '../layout/page_layouter.dart';
import '../slug/slug_baker.dart';

/// Immutable parameters describing the current 3D page-curl camera & fold state.
final class PageCurlParams {
  const PageCurlParams({
    required this.frontPageIndex,
    required this.backPageIndex,
    this.versoPageIndex,
    this.progress = 0.0,
    this.angleDeg = 12.0,
    this.baseRadius = 56.0,
    this.zoom = 1.0,
    this.zoomPan = ui.Offset.zero,
    this.showVersoText = true,
    this.opticalStemBoost = true,
  });

  final int frontPageIndex;
  final int backPageIndex;
  final int? versoPageIndex;

  /// Curl progress in `[0.0, 1.0]`.
  final double progress;

  /// Fold axis tilt angle in degrees (`[-25, +25]`).
  final double angleDeg;

  /// Base cylinder radius in logical page pixels (`[20, 120]`).
  final double baseRadius;

  /// Crispness Inspector camera magnification (`1.0`, `2.5`, `6.0`).
  final double zoom;

  /// Optional pan offset in logical page pixels when zoomed.
  final ui.Offset zoomPan;

  /// `true` = Book Leaf Verso Text; `false` = Translucent Paper Back bleed-through.
  final bool showVersoText;

  /// Enables subtle optical stem weight enhancement in `slug_text.frag`.
  final bool opticalStemBoost;

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other is PageCurlParams &&
            other.frontPageIndex == frontPageIndex &&
            other.backPageIndex == backPageIndex &&
            other.versoPageIndex == versoPageIndex &&
            other.progress == progress &&
            other.angleDeg == angleDeg &&
            other.baseRadius == baseRadius &&
            other.zoom == zoom &&
            other.zoomPan == zoomPan &&
            other.showVersoText == showVersoText &&
            other.opticalStemBoost == opticalStemBoost);
  }

  @override
  int get hashCode => Object.hash(
    frontPageIndex,
    backPageIndex,
    versoPageIndex,
    progress,
    angleDeg,
    baseRadius,
    zoom,
    zoomPan,
    showVersoText,
    opticalStemBoost,
  );
}

final class _GpuPageMesh {
  const _GpuPageMesh({
    required this.vertexBuffer,
    required this.indexBuffer,
    required this.indexCount,
    required this.glyphCount,
  });

  final gpu.DeviceBuffer vertexBuffer;
  final gpu.DeviceBuffer indexBuffer;
  final int indexCount;
  final int glyphCount;
}

final class _FrameUniformOffsets {
  const _FrameUniformOffsets({
    required this.totalSize,
    required this.viewportAndZoom,
    required this.camAndFb,
    required this.curlGeom,
    required this.curlParams,
    required this.pageRect,
    required this.inkColor,
    required this.paperColor,
  });

  factory _FrameUniformOffsets.fromSlot(gpu.UniformSlot slot) {
    final size = slot.sizeInBytes ?? 112;
    return _FrameUniformOffsets(
      totalSize: math.max(size, 112),
      viewportAndZoom: slot.getMemberOffsetInBytes('u_viewportAndZoom') ?? 0,
      camAndFb: slot.getMemberOffsetInBytes('u_camAndFb') ?? 16,
      curlGeom: slot.getMemberOffsetInBytes('u_curlGeom') ?? 32,
      curlParams: slot.getMemberOffsetInBytes('u_curlParams') ?? 48,
      pageRect: slot.getMemberOffsetInBytes('u_pageRect') ?? 64,
      inkColor: slot.getMemberOffsetInBytes('u_inkColor') ?? 80,
      paperColor: slot.getMemberOffsetInBytes('u_paperColor') ?? 96,
    );
  }

  final int totalSize;
  final int viewportAndZoom;
  final int camAndFb;
  final int curlGeom;
  final int curlParams;
  final int pageRect;
  final int inkColor;
  final int paperColor;
}

final class _FrameGeometry {
  const _FrameGeometry({
    required this.logicalW,
    required this.logicalH,
    required this.physW,
    required this.physH,
    required this.effectiveZoom,
    required this.camCenterX,
    required this.camCenterY,
    required this.curlOriginX,
    required this.curlOriginY,
    required this.dirX,
    required this.dirY,
    required this.effectiveRadius,
    required this.maxCurlS,
    required this.pageOffsetX,
    required this.pageOffsetY,
    required this.pageW,
    required this.pageH,
    required this.opticalBoost,
    required this.isCurling,
  });

  final double logicalW;
  final double logicalH;
  final double physW;
  final double physH;
  final double effectiveZoom;
  final double camCenterX;
  final double camCenterY;
  final double curlOriginX;
  final double curlOriginY;
  final double dirX;
  final double dirY;
  final double effectiveRadius;
  final double maxCurlS;
  final double pageOffsetX;
  final double pageOffsetY;
  final double pageW;
  final double pageH;
  final double opticalBoost;
  final bool isCurling;
}

/// Pure `flutter_gpu` renderer that draws paper geometry and Slug GPU vector
/// glyphs directly onto a 3D cylindrical page-turn mesh at native physical
/// framebuffer resolution — zero `Canvas.drawParagraph` or Flutter text engine.
///
/// Uses front-to-back (`L3 -> L2 -> L1`) 3-bit hardware stencil culling so
/// hidden layers never run `slug_text.frag`, stages atlas textures into
/// `StorageMode.devicePrivate` VRAM, binds them via a cached `BindingSet`,
/// and routes planar layers to `1x1` flat glyph quad meshes.
final class PageCurlRenderer {
  PageCurlRenderer._({
    required this.atlas,
    required this.book,
    required this._shaderLibrary,
    required gpu.RenderPipeline paperPipeline,
    required gpu.RenderPipeline slugPipeline,
    required this._curveTexture,
    required this._bandTexture,
    required this._flatPaperVerts,
    required this._flatPaperIndices,
    required this._flatPaperIndexCount,
    required this._gridPaperVerts,
    required this._gridPaperIndices,
    required this._gridPaperIndexCount,
    required this._colorFormat,
    required this._depthFormat,
  }) : _paperPipeline = paperPipeline,
       _slugPipeline = slugPipeline,
       _hostBuffer = gpu.gpuContext.createHostBuffer(),
       _paperVertUniformSlot = paperPipeline.vertexShader.getUniformSlot(
         'FrameUniforms',
       ),
       _paperFragUniformSlot = paperPipeline.fragmentShader.getUniformSlot(
         'FrameUniforms',
       ),
       _slugVertUniformSlot = slugPipeline.vertexShader.getUniformSlot(
         'FrameUniforms',
       ),
       _slugFragUniformSlot = slugPipeline.fragmentShader.getUniformSlot(
         'FrameUniforms',
       ),
       _curveTexSlot = slugPipeline.fragmentShader.getUniformSlot('u_curveTex'),
       _bandTexSlot = slugPipeline.fragmentShader.getUniformSlot('u_bandTex'),
       _uniformOffsets = _FrameUniformOffsets.fromSlot(
         slugPipeline.vertexShader.getUniformSlot('FrameUniforms'),
       ) {
    _uniformScratch = ByteData(_uniformOffsets.totalSize);
    _slugTextureBindingSet = gpu.gpuContext.createBindingSet(
      textures: {
        _curveTexSlot: gpu.TextureBinding(
          _curveTexture,
          sampler: _nearestSampler,
        ),
        _bandTexSlot: gpu.TextureBinding(
          _bandTexture,
          sampler: _nearestSampler,
        ),
      },
    );
  }

  static const String shaderBundleAssetPath =
      'build/shaderbundles/gpu_text.shaderbundle';

  /// Fixed round-robin color render-target ring size (matches `HostBuffer`'s
  /// 4-frame rotation and avoids Flutter 3.50 `GpuImageSurface` unbounded pool
  /// growth under low-allocation render loops — flutter/flutter#197643).
  static const int colorRingLength = 4;

  static const double _camDist = 1800.0;

  // Disjoint 3-bit hardware stencil masks for Front-to-Back (L3 -> L2 -> L1).
  static const int _stencilMaskL3 = 0x01;
  static const int _stencilMaskL2 = 0x02;
  static const int _stencilMaskL1 = 0x04;

  static final gpu.StencilConfig _paperL3StencilConfig = gpu.StencilConfig(
    compareFunction: gpu.CompareFunction.always,
    readMask: 0x00,
    writeMask: _stencilMaskL3,
    depthStencilPassOperation: gpu.StencilOperation.setToReferenceValue,
  );

  // Tests ONLY higher-layer bit(s) == 0 via (ref & higherMask) == 0 while
  // writing only this layer's bit, so overlapping same-layer triangles on the
  // perspective silhouette ridge overwrite idempotently in grid draw order.
  static final gpu.StencilConfig _paperL2StencilConfig = gpu.StencilConfig(
    compareFunction: gpu.CompareFunction.equal,
    readMask: _stencilMaskL3,
    writeMask: _stencilMaskL2,
    depthStencilPassOperation: gpu.StencilOperation.setToReferenceValue,
  );

  static final gpu.StencilConfig _paperL1StencilConfig = gpu.StencilConfig(
    compareFunction: gpu.CompareFunction.equal,
    readMask: _stencilMaskL3 | _stencilMaskL2,
    writeMask: _stencilMaskL1,
    depthStencilPassOperation: gpu.StencilOperation.setToReferenceValue,
  );

  static final gpu.StencilConfig _slugStencilTestConfig = gpu.StencilConfig(
    compareFunction: gpu.CompareFunction.equal,
    readMask: 0xFF,
    writeMask: 0x00,
    depthStencilPassOperation: gpu.StencilOperation.keep,
  );

  static final gpu.SamplerOptions _nearestSampler = gpu.SamplerOptions(
    minFilter: gpu.MinMagFilter.nearest,
    magFilter: gpu.MinMagFilter.nearest,
    mipFilter: gpu.MipFilter.nearest,
    widthAddressMode: gpu.SamplerAddressMode.clampToEdge,
    heightAddressMode: gpu.SamplerAddressMode.clampToEdge,
  );

  static final gpu.ColorBlendEquation _premultipliedSourceOver =
      gpu.ColorBlendEquation(
        colorBlendOperation: gpu.BlendOperation.add,
        sourceColorBlendFactor: gpu.BlendFactor.one,
        destinationColorBlendFactor: gpu.BlendFactor.oneMinusSourceAlpha,
        alphaBlendOperation: gpu.BlendOperation.add,
        sourceAlphaBlendFactor: gpu.BlendFactor.one,
        destinationAlphaBlendFactor: gpu.BlendFactor.oneMinusSourceAlpha,
      );

  // Warm library desk (#231F1C), cream paper (#FAF6EE), charcoal ink (#1E1A16).
  static final vm.Vector4 _deskClearColor = vm.Vector4(
    0.137,
    0.122,
    0.110,
    1.0,
  );
  static final vm.Vector4 _frontPaperColor = vm.Vector4(
    0.980,
    0.965,
    0.933,
    1.0,
  );
  static final vm.Vector4 _versoPaperColor = vm.Vector4(
    0.953,
    0.925,
    0.878,
    1.0,
  );
  static final vm.Vector4 _inkDark = vm.Vector4(0.118, 0.102, 0.086, 1.0);
  static final vm.Vector4 _inkBleedThrough = vm.Vector4(0.16, 0.14, 0.12, 0.14);

  /// Initializes pipelines, stages Slug atlas textures, and builds paper meshes.
  static Future<PageCurlRenderer> create({
    required SlugAtlas atlas,
    required PaginatedBook book,
  }) async {
    final lib = await gpu.ShaderLibrary.fromAsset(shaderBundleAssetPath);
    if (lib == null) {
      throw StateError(
        'Failed to load flutter_gpu shader library from $shaderBundleAssetPath',
      );
    }

    final paperVert = lib['PaperSheetVertex'];
    final paperFrag = lib['PaperSheetFragment'];
    final slugVert = lib['SlugTextVertex'];
    final slugFrag = lib['SlugTextFragment'];

    if (paperVert == null ||
        paperFrag == null ||
        slugVert == null ||
        slugFrag == null) {
      throw StateError(
        'Missing shader entrypoint(s) in $shaderBundleAssetPath',
      );
    }

    final paperPipeline = gpu.gpuContext.createRenderPipeline(
      paperVert,
      paperFrag,
      vertexLayout: _paperVertexLayout(),
    );
    final slugPipeline = gpu.gpuContext.createRenderPipeline(
      slugVert,
      slugFrag,
      vertexLayout: _slugVertexLayout(),
    );

    final (curveTexture, bandTexture) = _uploadAtlasTextures(atlas);

    final (flatVertsData, flatIdxData) = _buildPaperGrid(1, 1);
    final flatPaperVerts = gpu.gpuContext.createDeviceBufferWithCopy(
      flatVertsData.buffer.asByteData(),
    );
    final flatPaperIndices = gpu.gpuContext.createDeviceBufferWithCopy(
      flatIdxData.buffer.asByteData(),
    );

    final (gridVertsData, gridIdxData) = _buildPaperGrid(64, 64);
    final gridPaperVerts = gpu.gpuContext.createDeviceBufferWithCopy(
      gridVertsData.buffer.asByteData(),
    );
    final gridPaperIndices = gpu.gpuContext.createDeviceBufferWithCopy(
      gridIdxData.buffer.asByteData(),
    );

    final defaultColor = gpu.gpuContext.defaultColorFormat;
    final colorFormat = defaultColor == gpu.PixelFormat.unknown
        ? gpu.PixelFormat.r8g8b8a8UNormInt
        : defaultColor;

    // Retain combined depth+stencil format so DepthStencilAttachment binds
    // validly on ANGLE/GLES, Metal, and Vulkan.
    final defaultDepth = gpu.gpuContext.defaultDepthStencilFormat;
    final depthFormat = defaultDepth == gpu.PixelFormat.unknown
        ? gpu.PixelFormat.d32FloatS8UInt
        : defaultDepth;

    return PageCurlRenderer._(
      atlas: atlas,
      book: book,
      shaderLibrary: lib,
      paperPipeline: paperPipeline,
      slugPipeline: slugPipeline,
      curveTexture: curveTexture,
      bandTexture: bandTexture,
      flatPaperVerts: flatPaperVerts,
      flatPaperIndices: flatPaperIndices,
      flatPaperIndexCount: flatIdxData.length,
      gridPaperVerts: gridPaperVerts,
      gridPaperIndices: gridPaperIndices,
      gridPaperIndexCount: gridIdxData.length,
      colorFormat: colorFormat,
      depthFormat: depthFormat,
    );
  }

  static gpu.VertexLayout _paperVertexLayout() {
    return const gpu.VertexLayout(
      buffers: [
        gpu.VertexBuffer(
          strideInBytes: 8,
          attributes: [
            gpu.VertexAttribute(
              name: 'a_uv',
              format: gpu.VertexFormat.float32x2,
              offsetInBytes: 0,
            ),
          ],
        ),
      ],
    );
  }

  static gpu.VertexLayout _slugVertexLayout() {
    return const gpu.VertexLayout(
      buffers: [
        gpu.VertexBuffer(
          strideInBytes: PageGlyphMesh.bytesPerVertex,
          attributes: [
            gpu.VertexAttribute(
              name: 'a_pagePos',
              format: gpu.VertexFormat.float32x2,
              offsetInBytes: 0,
            ),
            gpu.VertexAttribute(
              name: 'a_emCoord',
              format: gpu.VertexFormat.float32x2,
              offsetInBytes: 8,
            ),
            gpu.VertexAttribute(
              name: 'a_dilateDir',
              format: gpu.VertexFormat.float32x2,
              offsetInBytes: 16,
            ),
            gpu.VertexAttribute(
              name: 'a_glyphMetrics',
              format: gpu.VertexFormat.float32x2,
              offsetInBytes: 24,
            ),
            gpu.VertexAttribute(
              name: 'a_bandTransform',
              format: gpu.VertexFormat.float32x4,
              offsetInBytes: 32,
            ),
            gpu.VertexAttribute(
              name: 'a_bandMeta',
              format: gpu.VertexFormat.float32x4,
              offsetInBytes: 48,
            ),
          ],
        ),
      ],
    );
  }

  /// Stages `u_curveTex` and `u_bandTex` into `StorageMode.devicePrivate` VRAM
  /// via a single batched blit command buffer, falling back to `hostVisible` if
  /// the active backend rejects `devicePrivate` staging.
  static (gpu.Texture, gpu.Texture) _uploadAtlasTextures(SlugAtlas atlas) {
    final curveBytes = atlas.curveData.buffer.asByteData(
      atlas.curveData.offsetInBytes,
      atlas.curveData.lengthInBytes,
    );
    final bandBytes = atlas.bandData.buffer.asByteData(
      atlas.bandData.offsetInBytes,
      atlas.bandData.lengthInBytes,
    );

    try {
      final curveTex = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        atlas.curveTexWidth,
        atlas.curveTexHeight,
        format: gpu.PixelFormat.r32g32b32a32Float,
        enableRenderTargetUsage: false,
        enableShaderReadUsage: true,
      );
      final bandTex = gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        atlas.bandTexWidth,
        atlas.bandTexHeight,
        format: gpu.PixelFormat.r8g8b8a8UNormInt,
        enableRenderTargetUsage: false,
        enableShaderReadUsage: true,
      );

      final curveStage = gpu.gpuContext.createDeviceBufferWithCopy(curveBytes);
      final bandStage = gpu.gpuContext.createDeviceBufferWithCopy(bandBytes);

      final initCmd = gpu.gpuContext.createCommandBuffer();
      initCmd.copyBufferToTexture(
        gpu.BufferView(
          curveStage,
          offsetInBytes: 0,
          lengthInBytes: curveStage.sizeInBytes,
        ),
        gpu.TextureRegion(curveTex),
      );
      initCmd.copyBufferToTexture(
        gpu.BufferView(
          bandStage,
          offsetInBytes: 0,
          lengthInBytes: bandStage.sizeInBytes,
        ),
        gpu.TextureRegion(bandTex),
      );
      initCmd.submit();
      return (curveTex, bandTex);
    } on Exception {
      final curveTex = gpu.gpuContext.createTexture(
        gpu.StorageMode.hostVisible,
        atlas.curveTexWidth,
        atlas.curveTexHeight,
        format: gpu.PixelFormat.r32g32b32a32Float,
        enableRenderTargetUsage: false,
        enableShaderReadUsage: true,
      )..overwrite(curveBytes);
      final bandTex = gpu.gpuContext.createTexture(
        gpu.StorageMode.hostVisible,
        atlas.bandTexWidth,
        atlas.bandTexHeight,
        format: gpu.PixelFormat.r8g8b8a8UNormInt,
        enableRenderTargetUsage: false,
        enableShaderReadUsage: true,
      )..overwrite(bandBytes);
      return (curveTex, bandTex);
    }
  }

  final SlugAtlas atlas;
  final PaginatedBook book;

  // Keep ShaderLibrary strongly referenced for pipeline lifetime.
  // ignore: unused_field
  final gpu.ShaderLibrary _shaderLibrary;
  final gpu.RenderPipeline _paperPipeline;
  final gpu.RenderPipeline _slugPipeline;
  final gpu.Texture _curveTexture;
  final gpu.Texture _bandTexture;

  final gpu.DeviceBuffer _flatPaperVerts;
  final gpu.DeviceBuffer _flatPaperIndices;
  final int _flatPaperIndexCount;

  final gpu.DeviceBuffer _gridPaperVerts;
  final gpu.DeviceBuffer _gridPaperIndices;
  final int _gridPaperIndexCount;

  final gpu.PixelFormat _colorFormat;
  final gpu.PixelFormat _depthFormat;
  final gpu.HostBuffer _hostBuffer;

  final gpu.UniformSlot _paperVertUniformSlot;
  final gpu.UniformSlot _paperFragUniformSlot;
  final gpu.UniformSlot _slugVertUniformSlot;
  final gpu.UniformSlot _slugFragUniformSlot;
  final gpu.UniformSlot _curveTexSlot;
  final gpu.UniformSlot _bandTexSlot;
  final _FrameUniformOffsets _uniformOffsets;

  late final ByteData _uniformScratch;
  late final gpu.BindingSet _slugTextureBindingSet;

  List<gpu.Texture> _colorRing = const [];
  int _colorRingCursor = 0;
  gpu.Texture? _depthTexture;
  int _fbWidth = 0;
  int _fbHeight = 0;

  final Map<int, _GpuPageMesh> _flatNormalMeshes = {};
  final Map<int, _GpuPageMesh> _curledNormalMeshes = {};
  final Map<int, _GpuPageMesh> _versoMeshes = {};

  double _lastMeshBuildMs = 0.0;
  double get lastMeshBuildMs => _lastMeshBuildMs;

  int get framebufferWidth => _fbWidth;
  int get framebufferHeight => _fbHeight;

  /// Pre-builds and uploads flat (`1x1`), curled (`4x1`), and verso (`4x1`)
  /// GPU glyph meshes for [pageIndices] and returns elapsed milliseconds.
  double prebuildPages(Iterable<int> pageIndices) {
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

  /// Pre-links GLES/Impeller shader programs and initializes [swapchainFrames]
  /// ring-buffer color textures so the first interactive frame and benchmark
  /// sweep run without lazy `TexImage2DInitialization` stalls.
  void warmUp({
    ui.Size logicalSize = const ui.Size(64, 64),
    double devicePixelRatio = 1.0,
    int swapchainFrames = colorRingLength,
  }) {
    if (book.pages.isEmpty ||
        logicalSize.width <= 1.0 ||
        logicalSize.height <= 1.0 ||
        swapchainFrames <= 0) {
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
      for (var i = 0; i < swapchainFrames; i++) {
        final image = renderFrame(
          logicalSize: logicalSize,
          devicePixelRatio: devicePixelRatio,
          params: dummyParams,
        );
        image?.dispose();
      }
    });
  }

  /// Renders the 3-layer 3D page turn at native physical framebuffer dimensions
  /// (`ceil(logicalSize * dpr)`) into the next slot of the bounded color ring
  /// and returns a GPU-backed [ui.Image].
  ///
  /// Callers own the returned [ui.Image] handle and must call `dispose()` once
  /// it has been recorded into a `Canvas` or is no longer needed.
  ui.Image? renderFrame({
    required ui.Size logicalSize,
    required double devicePixelRatio,
    required PageCurlParams params,
    GpuCompletionTracker? gpuTracker,
  }) {
    if (logicalSize.width <= 1.0 || logicalSize.height <= 1.0) {
      return null;
    }

    return GpuTimeline.run('gpu_text.renderFrame', () {
      final physW = math.max(1, (logicalSize.width * devicePixelRatio).ceil());
      final physH = math.max(1, (logicalSize.height * devicePixelRatio).ceil());
      _ensureRenderTargets(physW, physH);

      _hostBuffer.reset();

      final colorTexture = _colorRing[_colorRingCursor];
      _colorRingCursor = (_colorRingCursor + 1) % _colorRing.length;

      final cmd = gpu.gpuContext.createCommandBuffer();

      final renderTarget = gpu.RenderTarget.singleColor(
        gpu.ColorAttachment(
          texture: colorTexture,
          loadAction: gpu.LoadAction.clear,
          storeAction: gpu.StoreAction.store,
          clearValue: _deskClearColor,
        ),
        depthStencilAttachment: gpu.DepthStencilAttachment(
          texture: _depthTexture!,
          depthLoadAction: gpu.LoadAction.clear,
          depthStoreAction: gpu.StoreAction.dontCare,
          depthClearValue: 1.0,
          stencilLoadAction: gpu.LoadAction.clear,
          stencilStoreAction: gpu.StoreAction.dontCare,
          stencilClearValue: 0,
        ),
      );

      final pass = cmd.createRenderPass(renderTarget);
      pass.setViewport(gpu.Viewport(x: 0, y: 0, width: physW, height: physH));
      pass.setDepthWriteEnable(false);
      pass.setDepthCompareOperation(gpu.CompareFunction.always);
      pass.setCullMode(gpu.CullMode.none);
      pass.setPrimitiveType(gpu.PrimitiveType.triangle);

      final geom = _computeFrameGeometry(logicalSize, physW, physH, params);
      if (geom.isCurling) {
        _encodeCurlingLayers(pass, geom, params);
      } else {
        _encodeFlatLayer(pass, geom, params);
      }

      _submitCommandBuffer(cmd, gpuTracker);
      return colorTexture.asImage();
    });
  }

  _FrameGeometry _computeFrameGeometry(
    ui.Size logicalSize,
    int physW,
    int physH,
    PageCurlParams params,
  ) {
    final pageW = book.config.pageWidth;
    final pageH = book.config.pageHeight;

    final availW = logicalSize.width * 0.88;
    final availH = logicalSize.height * 0.90;
    final fitScale = math.min(availW / (pageW * 1.18), availH / pageH);
    final effectiveZoom = params.zoom * fitScale;

    final pageOffsetX = (logicalSize.width - pageW) * 0.5 + pageW * 0.08;
    final pageOffsetY = (logicalSize.height - pageH) * 0.5;

    final t = params.progress.clamp(0.0, 1.0);
    final isCurling = t > 0.0005;

    final effectiveRadius = math.max(
      14.0,
      params.baseRadius * (0.48 + 0.52 * math.sin(math.pi * t)),
    );

    final angleRad = params.angleDeg.clamp(-30.0, 30.0) * (math.pi / 180.0);
    final dirX = math.cos(angleRad);
    final dirY = math.sin(angleRad);

    final c1 = pageW * dirX;
    final c2 = pageH * dirY;
    final c3 = c1 + c2;
    final projMin = math.min(math.min(0.0, c1), math.min(c2, c3));
    final projMax = math.max(math.max(0.0, c1), math.max(c2, c3));

    final endProj = projMin - pageW * 0.10;
    final originProj = projMax + (endProj - projMax) * t;

    final midProj = (pageW * 0.5) * dirX + (pageH * 0.5) * dirY;
    final shift = originProj - midProj;
    final curlOriginX = pageW * 0.5 + shift * dirX;
    final curlOriginY = pageH * 0.5 + shift * dirY;
    final maxCurlS = math.max(0.0, projMax - originProj);

    var camCenterX = logicalSize.width * 0.5;
    var camCenterY = logicalSize.height * 0.5;
    if (params.zoom > 1.05) {
      final ridgeLocalX = (curlOriginX + effectiveRadius * dirX).clamp(
        pageW * 0.12,
        pageW * 0.88,
      );
      final ridgeLocalY = (curlOriginY + effectiveRadius * dirY).clamp(
        pageH * 0.15,
        pageH * 0.85,
      );
      final blend = ((params.zoom - 1.0) / 1.5).clamp(0.0, 1.0);
      final targetX = pageOffsetX + ridgeLocalX;
      final targetY = pageOffsetY + ridgeLocalY;
      camCenterX =
          camCenterX + (targetX - camCenterX) * blend + params.zoomPan.dx;
      camCenterY =
          camCenterY + (targetY - camCenterY) * blend + params.zoomPan.dy;
    }

    return _FrameGeometry(
      logicalW: logicalSize.width,
      logicalH: logicalSize.height,
      physW: physW.toDouble(),
      physH: physH.toDouble(),
      effectiveZoom: effectiveZoom,
      camCenterX: camCenterX,
      camCenterY: camCenterY,
      curlOriginX: curlOriginX,
      curlOriginY: curlOriginY,
      dirX: dirX,
      dirY: dirY,
      effectiveRadius: effectiveRadius,
      maxCurlS: maxCurlS,
      pageOffsetX: pageOffsetX,
      pageOffsetY: pageOffsetY,
      pageW: pageW,
      pageH: pageH,
      opticalBoost: params.opticalStemBoost ? 1.0 : 0.0,
      isCurling: isCurling,
    );
  }

  /// Front-to-back (`L3 -> L2 -> L1`) encoding with 3-bit hardware stencil
  /// culling so hidden paper & Slug glyphs are rejected before fragment ALU.
  void _encodeCurlingLayers(
    gpu.RenderPass pass,
    _FrameGeometry geom,
    PageCurlParams params,
  ) {
    // Layer 3 (Topmost): Overturned Back/Verso Flap (stencil bit 0x01)
    GpuTimeline.run('gpu_text.encodeLayer3', () {
      final versoUniforms = _packUniforms(
        geom: geom,
        curlActive: 1.0,
        layerMode: 2.0,
        inkColor: params.showVersoText ? _inkDark : _inkBleedThrough,
        paperColor: _versoPaperColor,
      );
      pass.setStencilReference(_stencilMaskL3);
      pass.setStencilConfig(_paperL3StencilConfig);
      _drawPaper(
        pass: pass,
        verts: _gridPaperVerts,
        indices: _gridPaperIndices,
        indexCount: _gridPaperIndexCount,
        uniforms: versoUniforms,
      );

      pass.setStencilConfig(_slugStencilTestConfig);
      if (params.showVersoText) {
        final versoIdx = params.versoPageIndex ?? params.frontPageIndex;
        if (versoIdx >= 0 && versoIdx < book.pages.length) {
          final versoMesh = _getOrBuildCurledMesh(
            versoIdx,
            mirrorHorizontally: true,
          );
          _drawSlugMesh(pass: pass, mesh: versoMesh, uniforms: versoUniforms);
        }
      } else if (params.frontPageIndex < book.pages.length) {
        final bleedMesh = _getOrBuildCurledMesh(
          params.frontPageIndex,
          mirrorHorizontally: false,
        );
        _drawSlugMesh(pass: pass, mesh: bleedMesh, uniforms: versoUniforms);
      }
    });

    // Layer 2 (Middle): Foreground Front Face of Page N (stencil bit 0x02)
    if (params.frontPageIndex < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer2', () {
        final layer2Uniforms = _packUniforms(
          geom: geom,
          curlActive: 1.0,
          layerMode: 1.0,
          inkColor: _inkDark,
          paperColor: _frontPaperColor,
        );
        pass.setStencilReference(_stencilMaskL2);
        pass.setStencilConfig(_paperL2StencilConfig);
        _drawPaper(
          pass: pass,
          verts: _gridPaperVerts,
          indices: _gridPaperIndices,
          indexCount: _gridPaperIndexCount,
          uniforms: layer2Uniforms,
        );

        pass.setStencilConfig(_slugStencilTestConfig);
        final frontMesh = _getOrBuildCurledMesh(
          params.frontPageIndex,
          mirrorHorizontally: false,
        );
        _drawSlugMesh(pass: pass, mesh: frontMesh, uniforms: layer2Uniforms);
      });
    }

    // Layer 1 (Bottom): Revealed Background Page N+1 (flat 1x1 quads, bit 0x04)
    if (params.backPageIndex < book.pages.length) {
      GpuTimeline.run('gpu_text.encodeLayer1', () {
        final layer1Uniforms = _packUniforms(
          geom: geom,
          curlActive: 0.0,
          layerMode: 0.0,
          inkColor: _inkDark,
          paperColor: _frontPaperColor,
        );
        pass.setStencilReference(_stencilMaskL1);
        pass.setStencilConfig(_paperL1StencilConfig);
        _drawPaper(
          pass: pass,
          verts: _flatPaperVerts,
          indices: _flatPaperIndices,
          indexCount: _flatPaperIndexCount,
          uniforms: layer1Uniforms,
        );

        pass.setStencilConfig(_slugStencilTestConfig);
        final backMesh = _getOrBuildFlatMesh(params.backPageIndex);
        _drawSlugMesh(pass: pass, mesh: backMesh, uniforms: layer1Uniforms);
      });
    }
  }

  /// Fast path for uncurled resting pages: draws only Layer 2 using planar
  /// paper quad + `1x1` flat glyph quads (`-60%` verts, `-75%` tris).
  void _encodeFlatLayer(
    gpu.RenderPass pass,
    _FrameGeometry geom,
    PageCurlParams params,
  ) {
    if (params.frontPageIndex >= book.pages.length) return;
    GpuTimeline.run('gpu_text.encodeLayer2Flat', () {
      final layer2Uniforms = _packUniforms(
        geom: geom,
        curlActive: 0.0,
        layerMode: 1.0,
        inkColor: _inkDark,
        paperColor: _frontPaperColor,
      );
      pass.setStencilReference(_stencilMaskL2);
      pass.setStencilConfig(_paperL2StencilConfig);
      _drawPaper(
        pass: pass,
        verts: _flatPaperVerts,
        indices: _flatPaperIndices,
        indexCount: _flatPaperIndexCount,
        uniforms: layer2Uniforms,
      );

      pass.setStencilConfig(_slugStencilTestConfig);
      final frontMesh = _getOrBuildFlatMesh(params.frontPageIndex);
      _drawSlugMesh(pass: pass, mesh: frontMesh, uniforms: layer2Uniforms);
    });
  }

  void _submitCommandBuffer(
    gpu.CommandBuffer cmd,
    GpuCompletionTracker? gpuTracker,
  ) {
    GpuTimeline.run('gpu_text.submit', () {
      if (gpuTracker != null && gpuTracker.isActive) {
        final sessionId = gpuTracker.sessionId;
        final sw = Stopwatch()..start();
        cmd.submit(
          completionCallback: (bool success) {
            sw.stop();
            if (!success) return;
            gpuTracker.recordLatencyMs(
              sw.elapsedMicroseconds / 1000.0,
              sessionId: sessionId,
            );
          },
        );
      } else {
        cmd.submit();
      }
    });
  }

  gpu.BufferView _packUniforms({
    required _FrameGeometry geom,
    required double curlActive,
    required double layerMode,
    required vm.Vector4 inkColor,
    required vm.Vector4 paperColor,
  }) {
    final data = _uniformScratch;
    final off = _uniformOffsets;

    _writeVec4(
      data,
      off.viewportAndZoom,
      geom.logicalW,
      geom.logicalH,
      geom.effectiveZoom,
      _camDist,
    );
    _writeVec4(
      data,
      off.camAndFb,
      geom.camCenterX,
      geom.camCenterY,
      geom.physW,
      geom.physH,
    );
    _writeVec4(
      data,
      off.curlGeom,
      geom.curlOriginX,
      geom.curlOriginY,
      geom.dirX,
      geom.dirY,
    );
    _writeVec4(
      data,
      off.curlParams,
      geom.effectiveRadius,
      curlActive,
      layerMode,
      geom.maxCurlS,
    );
    _writeVec4(
      data,
      off.pageRect,
      geom.pageOffsetX,
      geom.pageOffsetY,
      geom.pageW,
      geom.pageH,
    );
    _writeVec4(
      data,
      off.inkColor,
      inkColor.x,
      inkColor.y,
      inkColor.z,
      inkColor.w,
    );
    _writeVec4(
      data,
      off.paperColor,
      paperColor.x,
      paperColor.y,
      paperColor.z,
      geom.opticalBoost,
    );
    return _hostBuffer.emplace(data);
  }

  static void _writeVec4(
    ByteData data,
    int offset,
    double x,
    double y,
    double z,
    double w,
  ) {
    data.setFloat32(offset + 0, x, Endian.little);
    data.setFloat32(offset + 4, y, Endian.little);
    data.setFloat32(offset + 8, z, Endian.little);
    data.setFloat32(offset + 12, w, Endian.little);
  }

  void _drawPaper({
    required gpu.RenderPass pass,
    required gpu.DeviceBuffer verts,
    required gpu.DeviceBuffer indices,
    required int indexCount,
    required gpu.BufferView uniforms,
  }) {
    pass.clearBindings();
    pass.bindPipeline(_paperPipeline);
    pass.setColorBlendEnable(false);
    pass.bindVertexBuffer(
      gpu.BufferView(verts, offsetInBytes: 0, lengthInBytes: verts.sizeInBytes),
    );
    pass.bindIndexBuffer(
      gpu.BufferView(
        indices,
        offsetInBytes: 0,
        lengthInBytes: indices.sizeInBytes,
      ),
      gpu.IndexType.int16,
    );
    pass.bindUniform(_paperVertUniformSlot, uniforms);
    pass.bindUniform(_paperFragUniformSlot, uniforms);
    pass.drawIndexed(indexCount);
  }

  void _drawSlugMesh({
    required gpu.RenderPass pass,
    required _GpuPageMesh mesh,
    required gpu.BufferView uniforms,
  }) {
    if (mesh.indexCount == 0) return;
    pass.clearBindings();
    pass.bindPipeline(_slugPipeline);
    pass.setColorBlendEnable(true);
    pass.setColorBlendEquation(_premultipliedSourceOver);
    pass.bindSet(_slugTextureBindingSet);
    pass.bindVertexBuffer(
      gpu.BufferView(
        mesh.vertexBuffer,
        offsetInBytes: 0,
        lengthInBytes: mesh.vertexBuffer.sizeInBytes,
      ),
    );
    pass.bindIndexBuffer(
      gpu.BufferView(
        mesh.indexBuffer,
        offsetInBytes: 0,
        lengthInBytes: mesh.indexBuffer.sizeInBytes,
      ),
      gpu.IndexType.int32,
    );
    pass.bindUniform(_slugVertUniformSlot, uniforms);
    pass.bindUniform(_slugFragUniformSlot, uniforms);
    pass.drawIndexed(mesh.indexCount);
  }

  void _ensureRenderTargets(int physW, int physH) {
    if (_colorRing.length == colorRingLength &&
        _depthTexture != null &&
        _fbWidth == physW &&
        _fbHeight == physH) {
      return;
    }

    // Bounded round-robin color ring keeps VRAM fixed and avoids Flutter 3.50
    // GpuImageSurface pool growth under low-GC loops (flutter/flutter#197643).
    _colorRing = List<gpu.Texture>.generate(
      colorRingLength,
      (_) => gpu.gpuContext.createTexture(
        gpu.StorageMode.devicePrivate,
        physW,
        physH,
        format: _colorFormat,
        enableRenderTargetUsage: true,
        enableShaderReadUsage: true,
      ),
      growable: false,
    );
    _colorRingCursor = 0;

    _depthTexture = gpu.gpuContext.createTexture(
      gpu.StorageMode.deviceTransient,
      physW,
      physH,
      format: _depthFormat,
      enableRenderTargetUsage: true,
      enableShaderReadUsage: false,
    );

    _fbWidth = physW;
    _fbHeight = physH;
  }

  _GpuPageMesh _getOrBuildFlatMesh(int pageIndex) {
    final cached = _flatNormalMeshes[pageIndex];
    if (cached != null) return cached;
    final built = _buildAndUploadPageMesh(
      pageIndex,
      mirrorHorizontally: false,
      horizontalSubdivisions: PageGlyphMesh.flatSubdivisions,
    );
    _flatNormalMeshes[pageIndex] = built;
    return built;
  }

  _GpuPageMesh _getOrBuildCurledMesh(
    int pageIndex, {
    required bool mirrorHorizontally,
  }) {
    final cache = mirrorHorizontally ? _versoMeshes : _curledNormalMeshes;
    final cached = cache[pageIndex];
    if (cached != null) return cached;
    final built = _buildAndUploadPageMesh(
      pageIndex,
      mirrorHorizontally: mirrorHorizontally,
      horizontalSubdivisions: PageGlyphMesh.stripSubdivisions,
    );
    cache[pageIndex] = built;
    return built;
  }

  _GpuPageMesh _buildAndUploadPageMesh(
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

    final gpuMesh = mesh.isEmpty
        ? _GpuPageMesh(
            vertexBuffer: _flatPaperVerts,
            indexBuffer: _flatPaperIndices,
            indexCount: 0,
            glyphCount: 0,
          )
        : _GpuPageMesh(
            vertexBuffer: gpu.gpuContext.createDeviceBufferWithCopy(
              mesh.vertices.buffer.asByteData(
                mesh.vertices.offsetInBytes,
                mesh.vertices.lengthInBytes,
              ),
            ),
            indexBuffer: gpu.gpuContext.createDeviceBufferWithCopy(
              mesh.indices.buffer.asByteData(
                mesh.indices.offsetInBytes,
                mesh.indices.lengthInBytes,
              ),
            ),
            indexCount: mesh.indexCount,
            glyphCount: mesh.glyphCount,
          );
    sw.stop();
    _lastMeshBuildMs = sw.elapsedMicroseconds / 1000.0;
    return gpuMesh;
  }

  static (Float32List, Uint16List) _buildPaperGrid(int cols, int rows) {
    final vertCount = (cols + 1) * (rows + 1);
    final vertices = Float32List(vertCount * 2);
    var v = 0;
    for (var r = 0; r <= rows; r++) {
      final tv = r / rows;
      for (var c = 0; c <= cols; c++) {
        final tu = c / cols;
        vertices[v++] = tu;
        vertices[v++] = tv;
      }
    }

    final indices = Uint16List(cols * rows * 6);
    var i = 0;
    final stride = cols + 1;
    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        final tl = r * stride + c;
        final tr = tl + 1;
        final bl = tl + stride;
        final br = bl + 1;
        indices[i++] = tl;
        indices[i++] = bl;
        indices[i++] = tr;
        indices[i++] = tr;
        indices[i++] = bl;
        indices[i++] = br;
      }
    }
    return (vertices, indices);
  }
}
