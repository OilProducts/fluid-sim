#version 450

layout(location = 0) in vec2 inQuad; // unit quad in NDC around origin

layout(location = 0) out vec3 vColor;

layout(set = 0, binding = 0) readonly buffer ParticleBuffer
{
    vec4 positions[];
};
layout(set = 0, binding = 1) readonly buffer VelocityBuffer
{
    vec4 velocities[];
};

layout(push_constant) uniform PushConstants
{
    mat4 viewProj;
    vec3 camRight;
    float pointScale;
    vec3 camUp;
    float _pad;
} pc;

void main()
{
    uint idx = gl_InstanceIndex;
    vec3 p = positions[idx].xyz;
    vec3 v = velocities[idx].xyz;

    // Billboard facing the camera using right/up vectors
    vec3 world = p + pc.camRight * (inQuad.x * pc.pointScale) + pc.camUp * (inQuad.y * pc.pointScale);
    vec4 clip = pc.viewProj * vec4(world, 1.0);

    gl_Position = clip;
    // Color by speed: remap speed into [0,1] and use a gradient
    float speed = length(v);
    float t = clamp(speed / 0.5, 0.0, 1.0);
    vec3 slow = vec3(0.4, 0.8, 1.0);
    vec3 fast = vec3(1.0, 0.3, 0.5);
    vColor = mix(slow, fast, t);
}
