// gpu.mjs — a WebGPU backend for the training engine. Only the matrix multiply runs on the GPU (the one primitive every layer, forward
// and backward, goes through); loss functions, optimiser and data stay in the gated JS kernels. Works in a page or a Worker.
// Same contract as nn.mjs's cpuBackend: gemm(A, B, M, K, N, tA, tB) → Promise<Float32Array>.
const WGSL = `
struct Dims { M: u32, K: u32, N: u32, tA: u32, tB: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> Bm: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x; let row = gid.y;
  if (row >= d.M || col >= d.N) { return; }
  var s: f32 = 0.0;
  for (var k: u32 = 0u; k < d.K; k = k + 1u) {
    var a: f32; var b: f32;
    if (d.tA == 1u) { a = A[k * d.M + row]; } else { a = A[row * d.K + k]; }
    if (d.tB == 1u) { b = Bm[col * d.K + k]; } else { b = Bm[k * d.N + col]; }
    s = s + a * b;
  }
  C[row * d.N + col] = s;
}`;
export async function makeGpuBackend() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter(); if (!adapter) return null;
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: WGSL });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const U = GPUBufferUsage;
  const upload = (arr, usage) => { const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage, mappedAtCreation: true }); new Float32Array(b.getMappedRange()).set(arr); b.unmap(); return b; };
  const be = {
    name: 'webgpu',
    async gemm(A, B, M, K, N, tA = false, tB = false) {
      const bA = upload(A, U.STORAGE), bB = upload(B, U.STORAGE);
      const bytes = M * N * 4, bC = device.createBuffer({ size: Math.max(16, bytes), usage: U.STORAGE | U.COPY_SRC }), bR = device.createBuffer({ size: Math.max(16, bytes), usage: U.MAP_READ | U.COPY_DST });
      const dims = new Uint32Array([M, K, N, tA ? 1 : 0, tB ? 1 : 0, 0, 0, 0]);
      const bD = device.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST, mappedAtCreation: true }); new Uint32Array(bD.getMappedRange()).set(dims); bD.unmap();
      const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bA } }, { binding: 1, resource: { buffer: bB } }, { binding: 2, resource: { buffer: bC } }, { binding: 3, resource: { buffer: bD } }] });
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(N / 8), Math.ceil(M / 8)); pass.end();
      enc.copyBufferToBuffer(bC, 0, bR, 0, bytes); device.queue.submit([enc.finish()]);
      await bR.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(bR.getMappedRange().slice(0, bytes)); bR.unmap();
      for (const b of [bA, bB, bC, bR, bD]) b.destroy();
      return out;
    },
    device,
  };
  // self-test: the GPU must agree with a tiny CPU product before we trust it with training
  const t = await be.gemm(Float32Array.from([1, 2, 3, 4]), Float32Array.from([5, 6, 7, 8]), 2, 2, 2, false, false);
  if (Math.abs(t[0] - 19) > 1e-4 || Math.abs(t[3] - 50) > 1e-4) return null;
  return be;
}
