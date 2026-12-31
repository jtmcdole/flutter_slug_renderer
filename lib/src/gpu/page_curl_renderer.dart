import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_gpu/gpu.dart' as gpu;
import 'package:vector_math/vector_math.dart' as vm;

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

/// Pure `flutter_gpu` renderer that draws paper geometry and Slug GPU vector
/// glyphs directly onto a 3D cylindrical page-turn mesh at native physical
/// framebuffer resolution — zero `Canvas.drawParagraph` or Flutter text engine.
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
       );

  static const String shaderBundleAssetPath =
      'build/shaderbundles/gpu_text.shaderbundle';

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

  /// Initializes pipelines, uploads Slug curve/band textures, and builds paper meshes.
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

    final paperLayout = gpu.VertexLayout(
      buffers: [
        gpu.VertexBuffer(
          strideInBytes: 8,
          attributes: const [
            gpu.VertexAttribute(
              name: 'a_uv',
              format: gpu.VertexFormat.float32x2,
              offsetInBytes: 0,
            ),
          ],
        ),
      ],
    );

    final slugLayout = gpu.VertexLayout(
      buffers: [
        gpu.VertexBuffer(
          strideInBytes: PageGlyphMesh.bytesPerVertex,
          attributes: const [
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

    final paperPipeline = gpu.gpuContext.createRenderPipeline(
      paperVert,
      paperFrag,
      vertexLayout: paperLayout,
    );
    final slugPipeline = gpu.gpuContext.createRenderPipeline(
      slugVert,
      slugFrag,
      vertexLayout: slugLayout,
    );

    // Upload RGBA32F curve texture (width 4096) and RGBA8UNorm band texture (width 4096).
    final curveTexture = gpu.gpuContext.createTexture(
      gpu.StorageMode.hostVisible,
      atlas.curveTexWidth,
      atlas.curveTexHeight,
      format: gpu.PixelFormat.r32g32b32a32Float,
      enableRenderTargetUsage: false,
      enableShaderReadUsage: true,
    );
    curveTexture.overwrite(
      atlas.curveData.buffer.asByteData(
        atlas.curveData.offsetInBytes,
        atlas.curveData.lengthInBytes,
      ),
    );

    final bandTexture = gpu.gpuContext.createTexture(
      gpu.StorageMode.hostVisible,
      atlas.bandTexWidth,
      atlas.bandTexHeight,
      format: gpu.PixelFormat.r8g8b8a8UNormInt,
      enableRenderTargetUsage: false,
      enableShaderReadUsage: true,
    );
    bandTexture.overwrite(
      atlas.bandData.buffer.asByteData(
        atlas.bandData.offsetInBytes,
        atlas.bandData.lengthInBytes,
      ),
    );

    // Flat 1x1 paper quad for Layer 1 background page.
    final (flatVertsData, flatIdxData) = _buildPaperGrid(1, 1);
    final flatPaperVerts = gpu.gpuContext.createDeviceBufferWithCopy(
      flatVertsData.buffer.asByteData(),
    );
    final flatPaperIndices = gpu.gpuContext.createDeviceBufferWithCopy(
      flatIdxData.buffer.asByteData(),
    );

    // High-resolution 64x64 paper mesh for smooth 3D cylindrical curl on Layers 2 & 3.
    final (gridVertsData, gridIdxData) = _buildPaperGrid(64, 64);
    final gridPaperVerts = gpu.gpuContext.createDeviceBufferWithCopy(
      gridVertsData.buffer.asByteData(),
    );
    final gridPaperIndices = gpu.gpuContext.createDeviceBufferWithCopy(
      gridIdxData.buffer.asByteData(),
    );

    // Guard against PixelFormat.unknown on Metal P3 wide-gamut contexts.
    final defaultColor = gpu.gpuContext.defaultColorFormat;
    final colorFormat = defaultColor == gpu.PixelFormat.unknown
        ? gpu.PixelFormat.r8g8b8a8UNormInt
        : defaultColor;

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

  gpu.GpuImageSurface? _surface;
  gpu.Texture? _depthTexture;
  int _fbWidth = 0;
  int _fbHeight = 0;

  final Map<int, _GpuPageMesh> _normalMeshes = {};
  final Map<int, _GpuPageMesh> _versoMeshes = {};

  double _lastMeshBuildMs = 0.0;
  double get lastMeshBuildMs => _lastMeshBuildMs;

  int get framebufferWidth => _fbWidth;
  int get framebufferHeight => _fbHeight;

  /// Pre-builds and uploads GPU glyph meshes for the requested [pageIndices]
  /// and returns total CPU+upload build time in milliseconds.
  double prebuildPages(Iterable<int> pageIndices) {
    final sw = Stopwatch()..start();
    for (final idx in pageIndices) {
      if (idx >= 0 && idx < book.pages.length) {
        _getOrBuildPageMesh(idx, mirrorHorizontally: false);
        _getOrBuildPageMesh(idx, mirrorHorizontally: true);
      }
    }
    sw.stop();
    _lastMeshBuildMs = sw.elapsedMicroseconds / 1000.0;
    return _lastMeshBuildMs;
  }

  /// Renders the 3-layer 3D page turn at native physical framebuffer dimensions
  /// (`ceil(logicalSize * dpr)`) and returns the resulting GPU-backed [ui.Image].
  ui.Image? renderFrame({
    required ui.Size logicalSize,
    required double devicePixelRatio,
    required PageCurlParams params,
  }) {
    if (logicalSize.width <= 1.0 || logicalSize.height <= 1.0) {
      return null;
    }

    final physW = math.max(1, (logicalSize.width * devicePixelRatio).ceil());
    final physH = math.max(1, (logicalSize.height * devicePixelRatio).ceil());
    _ensureRenderTargets(physW, physH);

    _hostBuffer.reset();

    final surface = _surface!;
    final depthTexture = _depthTexture!;
    final frame = surface.acquireNextFrame();

    final cmd = gpu.gpuContext.createCommandBuffer();
    final renderTarget = gpu.RenderTarget.singleColor(
      gpu.ColorAttachment(
        texture: frame.colorTexture,
        loadAction: gpu.LoadAction.clear,
        storeAction: gpu.StoreAction.store,
        // Warm library desk backdrop (#231F1C)
        clearValue: vm.Vector4(0.137, 0.122, 0.110, 1.0),
      ),
      depthStencilAttachment: gpu.DepthStencilAttachment(
        texture: depthTexture,
        depthLoadAction: gpu.LoadAction.clear,
        depthStoreAction: gpu.StoreAction.dontCare,
        depthClearValue: 1.0,
        stencilLoadAction: gpu.LoadAction.dontCare,
        stencilStoreAction: gpu.StoreAction.dontCare,
      ),
    );

    final pass = cmd.createRenderPass(renderTarget);
    pass.setViewport(gpu.Viewport(x: 0, y: 0, width: physW, height: physH));
    pass.setDepthWriteEnable(false);
    pass.setDepthCompareOperation(gpu.CompareFunction.always);
    pass.setCullMode(gpu.CullMode.none);
    pass.setPrimitiveType(gpu.PrimitiveType.triangle);

    final pageW = book.config.pageWidth;
    final pageH = book.config.pageHeight;

    // Fit book page cleanly inside logical viewport with generous margin for
    // the overturned flap on the left when turning pages.
    final availW = logicalSize.width * 0.88;
    final availH = logicalSize.height * 0.90;
    final fitScale = math.min(availW / (pageW * 1.18), availH / pageH);
    final effectiveZoom = params.zoom * fitScale;

    // Place page slightly right-of-center so overturned flap stays visible.
    final pageOffsetX = (logicalSize.width - pageW) * 0.5 + pageW * 0.08;
    final pageOffsetY = (logicalSize.height - pageH) * 0.5;

    final t = params.progress.clamp(0.0, 1.0);
    final isCurling = t > 0.0005;

    // Dynamic cylinder radius: tighter at turn start/end, fuller mid-turn.
    final effectiveRadius = math.max(
      14.0,
      params.baseRadius * (0.48 + 0.52 * math.sin(math.pi * t)),
    );

    final angleRad = params.angleDeg.clamp(-30.0, 30.0) * (math.pi / 180.0);
    final dirX = math.cos(angleRad);
    final dirY = math.sin(angleRad);

    // Project all 4 page corners onto curlDir to sweep fold origin smoothly.
    final c0 = 0.0;
    final c1 = pageW * dirX;
    final c2 = pageH * dirY;
    final c3 = pageW * dirX + pageH * dirY;
    final projMin = math.min(math.min(c0, c1), math.min(c2, c3));
    final projMax = math.max(math.max(c0, c1), math.max(c2, c3));

    final startProj = projMax;
    final endProj = projMin - pageW * 0.10;
    final originProj = startProj + (endProj - startProj) * t;

    // Pick curlOrigin as the point along curlDir at projection originProj,
    // centered vertically near pageH/2 for intuitive geometry.
    final midProj = (pageW * 0.5) * dirX + (pageH * 0.5) * dirY;
    final shift = originProj - midProj;
    final curlOriginX = pageW * 0.5 + shift * dirX;
    final curlOriginY = pageH * 0.5 + shift * dirY;
    final maxCurlS = math.max(0.0, projMax - originProj);

    // Camera center: viewport center at 1x, tracking the live curl ridge when zoomed!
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

    const camDist = 1800.0;
    final opticalBoost = params.opticalStemBoost ? 1.0 : 0.0;

    gpu.BufferView packUniforms({
      required double curlActive,
      required double layerMode,
      required vm.Vector4 inkColor,
      required vm.Vector4 paperColor,
    }) {
      final data = ByteData(_uniformOffsets.totalSize);
      void writeVec4(int offset, double x, double y, double z, double w) {
        data.setFloat32(offset + 0, x, Endian.little);
        data.setFloat32(offset + 4, y, Endian.little);
        data.setFloat32(offset + 8, z, Endian.little);
        data.setFloat32(offset + 12, w, Endian.little);
      }

      writeVec4(
        _uniformOffsets.viewportAndZoom,
        logicalSize.width,
        logicalSize.height,
        effectiveZoom,
        camDist,
      );
      writeVec4(
        _uniformOffsets.camAndFb,
        camCenterX,
        camCenterY,
        physW.toDouble(),
        physH.toDouble(),
      );
      writeVec4(_uniformOffsets.curlGeom, curlOriginX, curlOriginY, dirX, dirY);
      writeVec4(
        _uniformOffsets.curlParams,
        effectiveRadius,
        curlActive,
        layerMode,
        maxCurlS,
      );
      writeVec4(
        _uniformOffsets.pageRect,
        pageOffsetX,
        pageOffsetY,
        pageW,
        pageH,
      );
      writeVec4(
        _uniformOffsets.inkColor,
        inkColor.x,
        inkColor.y,
        inkColor.z,
        inkColor.w,
      );
      writeVec4(
        _uniformOffsets.paperColor,
        paperColor.x,
        paperColor.y,
        paperColor.z,
        opticalBoost,
      );
      return _hostBuffer.emplace(data);
    }

    // Warm cream book paper (#FAF6EE) & deep charcoal ink (#1E1A16)
    final frontPaperColor = vm.Vector4(0.980, 0.965, 0.933, 1.0);
    final versoPaperColor = vm.Vector4(0.953, 0.925, 0.878, 1.0);
    final inkDark = vm.Vector4(0.118, 0.102, 0.086, 1.0);
    final inkBleedThrough = vm.Vector4(0.16, 0.14, 0.12, 0.14);

    void drawPaper({
      required gpu.DeviceBuffer verts,
      required gpu.DeviceBuffer indices,
      required int indexCount,
      required gpu.BufferView uniforms,
    }) {
      pass.clearBindings();
      pass.bindPipeline(_paperPipeline);
      pass.setColorBlendEnable(false);
      pass.bindVertexBuffer(
        gpu.BufferView(
          verts,
          offsetInBytes: 0,
          lengthInBytes: verts.sizeInBytes,
        ),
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

    void drawSlugMesh({
      required _GpuPageMesh mesh,
      required gpu.BufferView uniforms,
    }) {
      if (mesh.indexCount == 0) return;
      pass.clearBindings();
      pass.bindPipeline(_slugPipeline);
      pass.setColorBlendEnable(true);
      pass.setColorBlendEquation(_premultipliedSourceOver);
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
      pass.bindTexture(_curveTexSlot, _curveTexture, sampler: _nearestSampler);
      pass.bindTexture(_bandTexSlot, _bandTexture, sampler: _nearestSampler);
      pass.drawIndexed(mesh.indexCount);
    }

    // -------------------------------------------------------------------------
    // Layer 1: Revealed Background Page N+1 (flat at z = 0, with curl shadow)
    // -------------------------------------------------------------------------
    if (isCurling && params.backPageIndex < book.pages.length) {
      final layer1Uniforms = packUniforms(
        curlActive: 0.0,
        layerMode: 0.0,
        inkColor: inkDark,
        paperColor: frontPaperColor,
      );
      drawPaper(
        verts: _flatPaperVerts,
        indices: _flatPaperIndices,
        indexCount: _flatPaperIndexCount,
        uniforms: layer1Uniforms,
      );
      final backMesh = _getOrBuildPageMesh(
        params.backPageIndex,
        mirrorHorizontally: false,
      );
      drawSlugMesh(mesh: backMesh, uniforms: layer1Uniforms);
    }

    // -------------------------------------------------------------------------
    // Layer 2: Foreground Front Face of Page N (clipped to s <= pi * R / 2)
    // -------------------------------------------------------------------------
    if (params.frontPageIndex < book.pages.length) {
      final layer2Uniforms = packUniforms(
        curlActive: isCurling ? 1.0 : 0.0,
        layerMode: 1.0,
        inkColor: inkDark,
        paperColor: frontPaperColor,
      );
      drawPaper(
        verts: isCurling ? _gridPaperVerts : _flatPaperVerts,
        indices: isCurling ? _gridPaperIndices : _flatPaperIndices,
        indexCount: isCurling ? _gridPaperIndexCount : _flatPaperIndexCount,
        uniforms: layer2Uniforms,
      );
      final frontMesh = _getOrBuildPageMesh(
        params.frontPageIndex,
        mirrorHorizontally: false,
      );
      drawSlugMesh(mesh: frontMesh, uniforms: layer2Uniforms);
    }

    // -------------------------------------------------------------------------
    // Layer 3: Overturned Back/Verso Flap of Turning Leaf (clipped to s > pi*R/2)
    // -------------------------------------------------------------------------
    if (isCurling) {
      final versoUniforms = packUniforms(
        curlActive: 1.0,
        layerMode: 2.0,
        inkColor: params.showVersoText ? inkDark : inkBleedThrough,
        paperColor: versoPaperColor,
      );
      drawPaper(
        verts: _gridPaperVerts,
        indices: _gridPaperIndices,
        indexCount: _gridPaperIndexCount,
        uniforms: versoUniforms,
      );

      if (params.showVersoText) {
        final versoIdx = params.versoPageIndex ?? params.frontPageIndex;
        if (versoIdx >= 0 && versoIdx < book.pages.length) {
          final versoMesh = _getOrBuildPageMesh(
            versoIdx,
            mirrorHorizontally: true,
          );
          drawSlugMesh(mesh: versoMesh, uniforms: versoUniforms);
        }
      } else if (params.frontPageIndex < book.pages.length) {
        // Translucent paper back: subtle reverse bleed-through of front page ink.
        final bleedMesh = _getOrBuildPageMesh(
          params.frontPageIndex,
          mirrorHorizontally: false,
        );
        drawSlugMesh(mesh: bleedMesh, uniforms: versoUniforms);
      }
    }

    frame.present(cmd);
    cmd.submit();
    return surface.currentImage;
  }

  void _ensureRenderTargets(int physW, int physH) {
    if (_surface != null && _fbWidth == physW && _fbHeight == physH) {
      return;
    }

    if (_surface == null) {
      _surface = gpu.gpuContext.createImageSurface(
        physW,
        physH,
        format: _colorFormat,
      );
    } else {
      _surface!.resize(physW, physH);
    }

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

  _GpuPageMesh _getOrBuildPageMesh(
    int pageIndex, {
    required bool mirrorHorizontally,
  }) {
    final cache = mirrorHorizontally ? _versoMeshes : _normalMeshes;
    final cached = cache[pageIndex];
    if (cached != null) return cached;

    final sw = Stopwatch()..start();
    final mesh = PageLayouter.buildPageMesh(
      book.pages[pageIndex],
      atlas,
      pageWidth: book.config.pageWidth,
      mirrorHorizontally: mirrorHorizontally,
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
    cache[pageIndex] = gpuMesh;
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
