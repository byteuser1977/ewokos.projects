#version 450
/* towerbuilder fragment stage: forward the interpolated vertex colour. */
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 fragColor;

void main()
{
    fragColor = vColor;
}