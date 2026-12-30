#version 450
/* towerbuilder vertex stage: pure transform+copy passthrough.  All lighting
 * is baked per-face on the CPU into the colour attribute (flat-shaded
 * low-poly look), so the GPU/CPU rasterisers only interpolate colour. */
layout(location = 0) in vec4 aPosition;
layout(location = 1) in vec4 aColor;
layout(set = 0, binding = 0) uniform UBO {
    mat4 uMVP;
};
layout(location = 0) out vec4 vColor;

void main()
{
    vColor = aColor;
    gl_Position = uMVP * aPosition;
}