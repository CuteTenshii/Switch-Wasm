//! Backend-internal shaders for passes a Maxwell draw does not describe:
//! depth uploads, partial clears, and multisample resampling.

use switch_core::gpu::surface::{SampleGrid, MAX_SAMPLES};

/// A scan-out surface onto the canvas, one texel to a pixel: the queued window, flipped as the
/// producer asked, with alpha ignored. `fs_main` copies; `fs_fxaa` runs FXAA 3.11 (quality)
/// over the window, its taps kept inside it.
pub(crate) const SCAN_OUT_WGSL: &str = "\
struct Parameters {
  crop: vec2<i32>,
  size: vec2<i32>,
  flip: vec2<u32>,
  linear: u32,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: Parameters;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

fn fetch(at: vec2<i32>) -> vec3<f32> {
  let c = clamp(at, vec2<i32>(0), p.size - 1);
  let sx = p.crop.x + select(c.x, p.size.x - 1 - c.x, p.flip.x != 0u);
  let sy = p.crop.y + select(c.y, p.size.y - 1 - c.y, p.flip.y != 0u);
  return textureLoad(src, vec2<i32>(sx, sy), 0).rgb;
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(fetch(vec2<i32>(at.xy)), 1.0);
}

// Bilinear at `at`, in screen pixels with centres on halves. Flipping is linear, so filtering
// in screen space is filtering in the source.
fn tap(at: vec2<f32>) -> vec3<f32> {
  let corner = at - 0.5;
  let base = vec2<i32>(floor(corner));
  let f = corner - floor(corner);
  let top = mix(fetch(base), fetch(base + vec2<i32>(1, 0)), f.x);
  let bottom = mix(fetch(base + vec2<i32>(0, 1)), fetch(base + vec2<i32>(1, 1)), f.x);
  return mix(top, bottom, f.y);
}

// Edges are found on encoded values, as FXAA is tuned for; sqrt stands in for sRGB encoding.
fn luma(c: vec3<f32>) -> f32 {
  let encoded = select(c, sqrt(max(c, vec3<f32>(0.0))), p.linear != 0u);
  return dot(encoded, vec3<f32>(0.299, 0.587, 0.114));
}

const EDGE_THRESHOLD: f32 = 0.166;
const EDGE_THRESHOLD_MIN: f32 = 0.0833;
const SUBPIXEL: f32 = 0.75;
const STEPS: u32 = 10u;

@fragment
fn fs_fxaa(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
  let pixel = vec2<i32>(at.xy);
  let centre = fetch(pixel);
  let lc = luma(centre);
  let ln = luma(fetch(pixel + vec2<i32>(0, -1)));
  let ls = luma(fetch(pixel + vec2<i32>(0, 1)));
  let lw = luma(fetch(pixel + vec2<i32>(-1, 0)));
  let le = luma(fetch(pixel + vec2<i32>(1, 0)));
  let lowest = min(lc, min(min(ln, ls), min(lw, le)));
  let highest = max(lc, max(max(ln, ls), max(lw, le)));
  let range = highest - lowest;
  if (range < max(EDGE_THRESHOLD_MIN, highest * EDGE_THRESHOLD)) {
    return vec4<f32>(centre, 1.0);
  }
  let lnw = luma(fetch(pixel + vec2<i32>(-1, -1)));
  let lne = luma(fetch(pixel + vec2<i32>(1, -1)));
  let lsw = luma(fetch(pixel + vec2<i32>(-1, 1)));
  let lse = luma(fetch(pixel + vec2<i32>(1, 1)));
  let vertical_pair = ln + ls;
  let horizontal_pair = lw + le;
  let west_corners = lnw + lsw;
  let east_corners = lne + lse;
  let north_corners = lnw + lne;
  let south_corners = lsw + lse;
  let across_rows = abs(-2.0 * lw + west_corners) + abs(-2.0 * lc + vertical_pair) * 2.0
    + abs(-2.0 * le + east_corners);
  let across_columns = abs(-2.0 * ln + north_corners) + abs(-2.0 * lc + horizontal_pair) * 2.0
    + abs(-2.0 * ls + south_corners);
  // A horizontal edge separates rows: it is walked along x and blended across y.
  let horizontal = across_rows >= across_columns;
  let before = select(lw, ln, horizontal);
  let after = select(le, ls, horizontal);
  let gradient_before = before - lc;
  let gradient_after = after - lc;
  let steepest_before = abs(gradient_before) >= abs(gradient_after);
  let gradient = 0.25 * max(abs(gradient_before), abs(gradient_after));
  let step = select(1.0, -1.0, steepest_before);
  let local_average = 0.5 * (select(after, before, steepest_before) + lc);
  let across = select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), horizontal);
  let along = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), horizontal);
  let on_edge = at.xy + across * (step * 0.5);

  var steps = array<f32, 10>(1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
  var back = on_edge - along;
  var ahead = on_edge + along;
  var end_back = luma(tap(back)) - local_average;
  var end_ahead = luma(tap(ahead)) - local_average;
  var done_back = abs(end_back) >= gradient;
  var done_ahead = abs(end_ahead) >= gradient;
  for (var i = 0u; i < STEPS && !(done_back && done_ahead); i++) {
    if (!done_back) {
      back -= along * steps[i];
      end_back = luma(tap(back)) - local_average;
      done_back = abs(end_back) >= gradient;
    }
    if (!done_ahead) {
      ahead += along * steps[i];
      end_ahead = luma(tap(ahead)) - local_average;
      done_ahead = abs(end_ahead) >= gradient;
    }
  }
  let distance_back = dot(at.xy - back, along);
  let distance_ahead = dot(ahead - at.xy, along);
  let nearer_back = distance_back < distance_ahead;
  let nearest = min(distance_back, distance_ahead);
  let edge_offset = 0.5 - nearest / (distance_back + distance_ahead);
  // Blend only towards the end whose luma moves the way the centre's does.
  let end = select(end_ahead, end_back, nearer_back);
  let centre_darker = lc < local_average;
  let span_offset = select(0.0, edge_offset, (end < 0.0) != centre_darker);

  let average = (2.0 * (vertical_pair + horizontal_pair) + west_corners + east_corners) / 12.0;
  let contrast = clamp(abs(average - lc) / range, 0.0, 1.0);
  let smooth_contrast = (-2.0 * contrast + 3.0) * contrast * contrast;
  let subpixel_offset = smooth_contrast * smooth_contrast * SUBPIXEL;

  let offset = max(span_offset, subpixel_offset);
  return vec4<f32>(tap(at.xy + across * (offset * step)), 1.0);
}
";

/// A 2D engine blit, computing what `Engine2D` does per texel: `taps` and `blend` when
/// filtered, a clamped truncation when not.
pub(crate) const BLIT_WGSL: &str = "\
struct Parameters {
  origin: vec2<f32>,
  step: vec2<f32>,
  first: vec2<f32>,
  last: vec2<f32>,
  round: f32,
  srgb: u32,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: Parameters;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

fn to_srgb(v: vec3<f32>) -> vec3<f32> {
  return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}

fn to_linear(v: vec3<f32>) -> vec3<f32> {
  return select(pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v / 12.92, v <= vec3<f32>(0.04045));
}

// An sRGB target is rounded in sRGB and given back the linear value the device encodes onto it.
fn rounded(colour: vec4<f32>) -> vec4<f32> {
  if p.round == 0.0 {
    return colour;
  }
  if p.srgb == 0u {
    return floor(colour * p.round + 0.5) / p.round;
  }
  let stored = floor(clamp(vec4<f32>(to_srgb(colour.rgb), colour.a), vec4<f32>(0.0), vec4<f32>(1.0)) * p.round + 0.5) / p.round;
  return vec4<f32>(to_linear(stored.rgb), stored.a);
}

@fragment
fn fs_point(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
  let c = max(p.origin + p.step * (floor(at.xy) - p.first), vec2<f32>(0.0));
  return rounded(textureLoad(src, vec2<u32>(min(floor(c), p.last)), 0));
}

@fragment
fn fs_filtered(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
  let c = max(p.origin + p.step * (floor(at.xy) - p.first) - vec2<f32>(0.5), vec2<f32>(0.0));
  let whole = floor(c);
  let f = c - whole;
  let a = vec2<u32>(min(whole, p.last));
  let b = vec2<u32>(min(whole + vec2<f32>(1.0), p.last));
  let top = mix(textureLoad(src, a, 0), textureLoad(src, vec2<u32>(b.x, a.y), 0), f.x);
  let bottom = mix(textureLoad(src, vec2<u32>(a.x, b.y), 0), textureLoad(src, b, 0), f.x);
  return rounded(mix(top, bottom, f.y));
}
";

/// Writes an uploaded `r32float` texture into a depth surface as frag depth;
/// a copy cannot write `depth32float`.
pub(crate) const LOAD_DEPTH_WGSL: &str = "\
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  // One triangle covering the whole of clip space, out of three vertices and
  // no vertex buffer at all.
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
  return textureLoad(src, vec2<u32>(position.xy), 0).x;
}
";

/// A stencil aspect drawn into another, one bit a draw since a fragment cannot write stencil:
/// `bit` 0 replaces every texel's stencil with the reference, any other discards where the
/// source lacks it, so a reference of all ones under a write mask of that bit sets it. Source
/// texels are picked as `PACKED_DEPTH_WGSL`'s `fs_blit_depth` picks them.
pub(crate) const COPY_STENCIL_WGSL: &str = "\
@group(0) @binding(0) var src: texture_2d<u32>;
struct Blit {
  origin: vec2<f32>,
  step: vec2<f32>,
  first: vec2<f32>,
  last: vec2<f32>,
}
@group(0) @binding(1) var<uniform> blit: Blit;
override bit: u32;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) {
  let c = max(blit.origin + blit.step * (floor(position.xy) - blit.first), vec2<f32>(0.0));
  let at = vec2<u32>(min(floor(c), blit.last));
  if (bit != 0u && (textureLoad(src, at, 0).x & bit) == 0u) {
    discard;
  }
}
";

/// The units of a held surface written where their guest addresses fall in another image
/// starting at the same address with other rows, both the same bytes a unit: `dest` holds the
/// image's layer as linear rows of guest memory's bytes, `held` the surface's. A layout is
/// pitch-linear when its pitch is set, else block-linear one GOB deep, as `Layout::offset` reads it.
pub(crate) const REMAP_HELD_WGSL: &str = "\
struct Remap {
  unit_words: u32,
  dest_units: u32,
  dest_rows: u32,
  dest_width: u32,
  dest_gobs: u32,
  dest_pitch: u32,
  dest_padded: u32,
  held_width: u32,
  held_gobs: u32,
  held_pitch: u32,
  held_padded: u32,
  held_span: u32,
  held_row_bytes: u32,
  held_rows: u32,
}
@group(0) @binding(0) var<uniform> p: Remap;
@group(0) @binding(1) var<storage, read> held: array<u32>;
@group(0) @binding(2) var<storage, read_write> dest: array<u32>;

fn offset(x: u32, y: u32, width: u32, gobs: u32, pitch: u32) -> u32 {
  if (pitch != 0u) { return y * pitch + x; }
  let block_row = max((width + 63u) / 64u, 1u) * 512u * gobs;
  let rows_per_block = 8u * gobs;
  let row = (y / rows_per_block) * block_row + ((y % rows_per_block) / 8u) * 512u
    + ((y % 8u) / 2u) * 64u + (y % 2u) * 16u;
  let in_gob = x % 64u;
  return row + (x / 64u) * 512u * gobs + (in_gob / 32u) * 256u + ((in_gob % 32u) / 16u) * 32u
    + in_gob % 16u;
}

// The (x in bytes, y) that `offset` puts at `o`.
fn position(o: u32, width: u32, gobs: u32, pitch: u32) -> vec2<u32> {
  if (pitch != 0u) { return vec2<u32>(o % pitch, o / pitch); }
  let block = 512u * gobs;
  let block_row = max((width + 63u) / 64u, 1u) * block;
  let r = o % block_row;
  let g = r % 512u;
  let x = (r / block) * 64u + (g / 256u) * 32u + ((g / 32u) % 2u) * 16u + g % 16u;
  let y = (o / block_row) * 8u * gobs + ((r % block) / 512u) * 8u + ((g / 64u) % 4u) * 2u
    + (g / 16u) % 2u;
  return vec2<u32>(x, y);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.dest_units || id.y >= p.dest_rows) { return; }
  let unit = p.unit_words * 4u;
  let o = offset(id.x * unit, id.y, p.dest_width, p.dest_gobs, p.dest_pitch);
  if (o >= p.held_span) { return; }
  let at = position(o, p.held_width, p.held_gobs, p.held_pitch);
  if (at.x >= p.held_row_bytes || at.y >= p.held_rows) { return; }
  let source = (at.y * p.held_padded + at.x) / 4u;
  let into = (id.y * p.dest_padded + id.x * unit) / 4u;
  for (var i = 0u; i < p.unit_words; i++) {
    dest[into + i] = held[source + i];
  }
}
";

/// A depth surface's values written as the red of a colour target.
pub(crate) const DEPTH_TO_COLOUR_WGSL: &str = "\
@group(0) @binding(0) var src: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(textureLoad(src, vec2<u32>(position.xy), 0), 0.0, 0.0, 1.0);
}
";

/// An `S8D24` image's words, uploaded as they are, as the rasterizer reads them: the stencil's
/// bits in red and the unorm depth in green. `fs_held` takes the depth from a held
/// `depth32float` instead, as guest memory would hold it.
/// `fs_blit` is the 2D engine's move of those words into an 8-bit surface, byte for byte, and
/// `fs_blit_depth` the depth of the same move into a held `S8D24` surface.
/// The integer arithmetic reproduces both conversions exactly; floats would round.
pub(crate) const PACKED_DEPTH_WGSL: &str = "\
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var words: texture_2d<u32>;

struct Blit {
  origin: vec2<f32>,
  step: vec2<f32>,
  first: vec2<f32>,
  last: vec2<f32>,
  bgra: u32,
}
@group(0) @binding(2) var<uniform> blit: Blit;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

// `DepthLayout::encode_depth`'s round(d * (2^24 - 1)), with d = m * 2^-k and the product in 48 bits.
fn unorm24(d: f32) -> u32 {
  if (!(d > 0.0)) { return 0u; }
  if (d >= 1.0) { return 0xffffffu; }
  let bits = bitcast<u32>(d);
  let exponent = (bits >> 23u) & 0xffu;
  let k = 150u - exponent;
  if (exponent == 0u || k >= 49u) { return 0u; }
  let m = (bits & 0x7fffffu) | 0x800000u;
  var lo = m << 24u;
  var hi = (m >> 8u) - select(0u, 1u, lo < m);
  lo = lo - m;
  if (k <= 32u) {
    let sum = lo + (1u << (k - 1u));
    hi = hi + select(0u, 1u, sum < lo);
    lo = sum;
  } else {
    hi = hi + (1u << (k - 33u));
  }
  if (k < 32u) { return (lo >> k) | (hi << (32u - k)); }
  return hi >> (k - 32u);
}

// `n / (2^24 - 1)` rounded to f32: its bits are n's 24 repeating, so after the leading one
// come n's lower bits, then n's top bit (a one) and more, which always rounds up.
fn from_unorm24(n: u32) -> f32 {
  if (n == 0u) { return 0.0; }
  if (n == 0xffffffu) { return 1.0; }
  let lz = countLeadingZeros(n) - 8u;
  let mantissa = (n << lz) + 1u;
  return bitcast<f32>(((126u - lz) << 23u) | (mantissa & 0x7fffffu));
}

@fragment
fn fs_words(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let word = textureLoad(words, vec2<u32>(position.xy), 0).x;
  return vec4<f32>(bitcast<f32>(word & 0xffu), from_unorm24(word >> 8u), 0.0, 1.0);
}

@fragment
fn fs_held(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let at = vec2<u32>(position.xy);
  let stencil = textureLoad(words, at, 0).x & 0xffu;
  let d = textureLoad(depth, at, 0);
  return vec4<f32>(bitcast<f32>(stencil), from_unorm24(unorm24(d)), 0.0, 1.0);
}

// `BLIT_WGSL`'s `fs_point` texel; a BGRA target takes the word's first byte as blue. Here
// `words` holds only the stencil bytes the blit picks, one per destination texel.
@fragment
fn fs_blit(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let c = max(blit.origin + blit.step * (floor(position.xy) - blit.first), vec2<f32>(0.0));
  let at = vec2<u32>(min(floor(c), blit.last));
  let stencil = textureLoad(words, vec2<u32>(floor(position.xy) - blit.first), 0).x & 0xffu;
  let word = stencil | (unorm24(textureLoad(depth, at, 0)) << 8u);
  let bytes = unpack4x8unorm(word);
  return select(bytes, bytes.zyxw, blit.bgra != 0u);
}

// `fs_blit` with `words` the source's stencil aspect, read where its depth is.
@fragment
fn fs_blit_held(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let c = max(blit.origin + blit.step * (floor(position.xy) - blit.first), vec2<f32>(0.0));
  let at = vec2<u32>(min(floor(c), blit.last));
  let stencil = textureLoad(words, at, 0).x & 0xffu;
  let word = stencil | (unorm24(textureLoad(depth, at, 0)) << 8u);
  let bytes = unpack4x8unorm(word);
  return select(bytes, bytes.zyxw, blit.bgra != 0u);
}

// `fs_blit` into a held `S8D24` surface: the depth the moved word holds.
@fragment
fn fs_blit_depth(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
  let c = max(blit.origin + blit.step * (floor(position.xy) - blit.first), vec2<f32>(0.0));
  let at = vec2<u32>(min(floor(c), blit.last));
  return from_unorm24(unorm24(textureLoad(depth, at, 0)));
}
";

/// A partial clear: a fullscreen triangle under a scissor, for rectangles or
/// channel masks a load operation cannot express.
pub(crate) const CLEAR_RECT_WGSL: &str = "\
struct Clear {
  color: vec4<f32>,
  depth: f32,
}
@group(0) @binding(0) var<uniform> clear: Clear;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_color() -> @location(0) vec4<f32> {
  return clear.color;
}

@fragment
fn fs_depth() -> @builtin(frag_depth) f32 {
  return clear.depth;
}
";

/// The WGSL that moves a multisampled surface between Maxwell's spatial
/// layout (a `samples_x` by `samples_y` texel tile per pixel, as guest memory
/// holds it) and a device multisample texture: `gather` in, `scatter` out.
pub(crate) fn resample_wgsl(sampled: &str, load: &str, depth: bool) -> String {
    let output = if depth {
        "@builtin(frag_depth) f32"
    } else {
        "@location(0) vec4<f32>"
    };
    format!(
        "\
struct Grid {{
  size: vec2<u32>,
  // Which texel of a pixel's tile holds each sample, as x and y.
  slot_x: array<u32, 16>,
  slot_y: array<u32, 16>,
  // The inverse: which sample each texel of the tile holds.
  sample_of_slot: array<u32, 16>,
}}
@group(0) @binding(0) var<storage, read> grid: Grid;
@group(0) @binding(1) var src: {sampled};

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {{
  let x = f32(i32(vertex) / 2) * 4.0 - 1.0;
  let y = f32(i32(vertex) & 1) * 4.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}}

// Into the companion: this fragment is one pixel, and `sample` says which of
// its samples. The texel it comes from is that sample's slot in the tile.
@fragment
fn fs_gather(
  @builtin(position) position: vec4<f32>,
  @builtin(sample_index) sample: u32,
) -> {output} {{
  let pixel = vec2<u32>(position.xy);
  let slot = vec2<u32>(grid.slot_x[sample], grid.slot_y[sample]);
  let texel = pixel * grid.size + slot;
  return {load};
}}

// The same fragment for a companion that has one sample per pixel: every
// texel of the tile holds the same value, so sample 0's slot is the one to
// read and `sample_index` means nothing.
@fragment
fn fs_gather_flat(@builtin(position) position: vec4<f32>) -> {output} {{
  let pixel = vec2<u32>(position.xy);
  let slot = vec2<u32>(grid.slot_x[0], grid.slot_y[0]);
  let texel = pixel * grid.size + slot;
  let sample = 0u;
  // Named whether or not this direction's load reads it, so that one text
  // serves all four: a phony assignment is what WGSL has for saying so.
  _ = sample;
  return {load};
}}

// Out of the companion: this fragment is one texel of the expanded surface,
// and which sample it holds is its place in its pixel's tile.
@fragment
fn fs_scatter(@builtin(position) position: vec4<f32>) -> {output} {{
  let texel = vec2<u32>(position.xy);
  let pixel = texel / grid.size;
  let slot = texel % grid.size;
  let sample = grid.sample_of_slot[slot.y * grid.size.x + slot.x];
  _ = sample;
  return {load};
}}
"
    )
}

/// What a resampling pipeline is built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResampleKey {
    /// Which fragment entry point of [`resample_wgsl`] runs.
    pub(crate) entry: &'static str,
    /// The destination's format, which is also the source's.
    pub(crate) dst: wgpu::TextureFormat,
    /// The destination's sample count.
    pub(crate) samples: u32,
    /// Whether the source is a device multisample texture.
    pub(crate) ms_source: bool,
    pub(crate) depth: bool,
}

/// The grid, as the storage buffer [`resample_wgsl`] reads.
pub(crate) fn grid_bytes(grid: SampleGrid) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 3 * 16 * 4);
    out.extend_from_slice(&grid.samples_x.to_le_bytes());
    out.extend_from_slice(&grid.samples_y.to_le_bytes());
    for sample in 0..MAX_SAMPLES as u32 {
        let (x, _) = grid.slot(sample.min(grid.count() - 1));
        out.extend_from_slice(&x.to_le_bytes());
    }
    for sample in 0..MAX_SAMPLES as u32 {
        let (_, y) = grid.slot(sample.min(grid.count() - 1));
        out.extend_from_slice(&y.to_le_bytes());
    }
    for sample in grid.sample_of_slot() {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}
