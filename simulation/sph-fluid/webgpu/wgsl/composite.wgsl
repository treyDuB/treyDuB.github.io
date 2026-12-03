// Full-screen composite shader blending scaled volumetric fluid over crisp full-DPR backdrop

@group(0) @binding(0) var compBgTex: texture_2d<f32>;
@group(0) @binding(1) var compVolTex: texture_2d<f32>;
@group(0) @binding(2) var compSampler: sampler;

struct CompOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn compositeVS(@builtin(vertex_index) vid: u32) -> CompOut {
    let posArr = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let p = posArr[vid];
    var out: CompOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn compositeFS(in: CompOut) -> @location(0) vec4<f32> {
    let bg = textureSample(compBgTex, compSampler, in.uv);
    let vol = textureSample(compVolTex, compSampler, in.uv);
    return vec4<f32>(mix(bg.rgb, vol.rgb, vol.a), 1.0);
}
