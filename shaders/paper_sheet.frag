#version 460 core

#include <page_curl_math.glsl>

in vec2 v_pagePos;
in vec3 v_normal;
in float v_curlS;

out vec4 frag_color;

void main() {
  float R = max(u_frame.u_curlParams.x, 1.0);
  float curlActive = u_frame.u_curlParams.y;
  float layerMode = u_frame.u_curlParams.z;
  float horizonS = 0.5 * PI * R;

  if (curlActive > 0.5) {
    if (layerMode > 0.5 && layerMode < 1.5) {
      // Layer 2: foreground front face of turning page.
      if (v_curlS > horizonS) {
        discard;
      }
    } else if (layerMode > 1.5) {
      // Layer 3: overturned back/verso flap of turning page.
      if (v_curlS <= horizonS) {
        discard;
      }
    }
  }

  vec3 basePaper = u_frame.u_paperColor.rgb;

  // Subtle paper fiber grain (deterministic high-frequency hash, zero texture).
  vec2 grainCoord = floor(v_pagePos * 0.5);
  float grain = fract(sin(dot(grainCoord, vec2(12.9898, 78.233))) * 43758.5453);
  basePaper *= (0.992 + 0.016 * grain);

  float light = computePaperLighting(v_pagePos, v_normal, layerMode);

  // Subtle matte-satin ridge lift strictly on the curved outer cylinder crest
  // of Layer 3 (zero on the inner shadow pocket or flat regions).
  float ridgeSheen = 0.0;
  if (curlActive > 0.5 && layerMode > 1.5 && v_curlS < PI * R) {
    float theta = clamp(v_curlS / R, 0.5 * PI, PI);
    float crest = sin((theta - 0.5 * PI) * 2.0); // peaks gently mid-roll, 0 at ends
    ridgeSheen = max(crest, 0.0) * 0.022;
  }

  // Crisp subtle paper border vignette (1.5px edge bevel).
  vec2 pageSize = max(u_frame.u_pageRect.zw, vec2(1.0));
  float edgeDist = min(
    min(v_pagePos.x, pageSize.x - v_pagePos.x),
    min(v_pagePos.y, pageSize.y - v_pagePos.y)
  );
  float edgeShade = mix(0.92, 1.0, smoothstep(0.0, 2.5, edgeDist));

  vec3 color = clamp(basePaper * (light + ridgeSheen) * edgeShade, 0.0, 1.0);
  frag_color = vec4(color, 1.0);
}
