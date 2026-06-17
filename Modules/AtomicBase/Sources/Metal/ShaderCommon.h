#pragma once
#include <metal_stdlib>
using namespace metal;

// Shared declarations for the split shader translation units (Forward / Shadows / Sky /
// Environment / EditorOverlays). SwiftPM links all .metal files into one default.metallib, so
// shared structs live here and cross-file helpers are declared here (defined in one .metal file,
// resolved at link time). Keep this lean — only what is genuinely used by more than one file.

constant float pi = 3.14159265359;

// Defined in Shaders.metal (forward pass); declared here for cross-file callers (e.g. the IBL
// prefilter in Environment.metal reuses the GGX normal distribution).
float distribution_ggx(float NdotH, float roughness);
