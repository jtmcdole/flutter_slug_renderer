#version 460 core

#include <page_curl_math.glsl>

in vec2 a_pagePos;
in vec2 a_emCoord;
in vec2 a_dilateDir;
in vec2 a_glyphMetrics;  // (fontSizePx, mirrorSign: +1 normal, -1 verso)
in vec4 a_bandTransform; // (bandScaleX, bandScaleY, bandOffsetX, bandOffsetY)
in vec4 a_bandMeta;      // (bandOriginX, bandOriginY, bandCount, flags)

out vec2 v_emCoord;
out vec4 v_bandTransform;
out vec4 v_bandMeta;
out float v_curlS;
out vec3 v_normal;
out vec2 v_pagePos;

vec2 toPixelPos(vec4 clip) {
  vec2 fbSize = max(u_frame.u_camAndFb.zw, vec2(1.0));
  return (clip.xy / max(clip.w, 1e-4)) * (0.5 * fbSize);
}

void main() {
  float curlActive = u_frame.u_curlParams.y;
  float fontSizePx = max(a_glyphMetrics.x, 1.0);
  float mirrorSign = (a_glyphMetrics.y < 0.0) ? -1.0 : 1.0;

  // Compute local projected Jacobian for post-projection ~0.75 device-pixel
  // outward dilation so grazing-angle glyphs on the curl horizon never clip.
  CurlSample baseSample = deformPagePoint(a_pagePos, curlActive);
  vec2 pix0 = toPixelPos(projectPagePos3(baseSample.pos3));

  const float eps = 0.25;
  vec2 pixX = toPixelPos(
    projectPagePos3(deformPagePoint(a_pagePos + vec2(eps, 0.0), curlActive).pos3)
  );
  vec2 pixY = toPixelPos(
    projectPagePos3(deformPagePoint(a_pagePos + vec2(0.0, eps), curlActive).pos3)
  );

  float pxPerPageX = max(length((pixX - pix0) / eps), 0.2);
  float pxPerPageY = max(length((pixY - pix0) / eps), 0.2);

  // Outward dilation in logical page pixels (clamped to prevent horizon blowup).
  float dilatePageX = (a_dilateDir.x * mirrorSign) * clamp(0.75 / pxPerPageX, 0.0, 2.5);
  // emY is Y-up while pageY is Y-down, so negate a_dilateDir.y for pageY.
  float dilatePageY = -a_dilateDir.y * clamp(0.75 / pxPerPageY, 0.0, 2.5);

  vec2 dilatedPagePos = a_pagePos + vec2(dilatePageX, dilatePageY);
  vec2 dilatedEmCoord = a_emCoord + vec2(dilatePageX * mirrorSign, -dilatePageY) / fontSizePx;

  CurlSample finalSample = deformPagePoint(dilatedPagePos, curlActive);

  v_emCoord = dilatedEmCoord;
  v_bandTransform = a_bandTransform;
  v_bandMeta = a_bandMeta;
  v_curlS = finalSample.s;
  v_normal = finalSample.normal;
  v_pagePos = dilatedPagePos;

  gl_Position = projectPagePos3(finalSample.pos3);
}
