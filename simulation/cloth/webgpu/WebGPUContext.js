/**
 * WebGPU device initialization, capability probing, and buffer/shader helpers for Cloth Simulation.
 */

export async function initWebGPUContext(canvas) {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return null;
  }

  let adapter = null;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (err) {
    console.warn('WebGPU adapter request failed:', err);
    return null;
  }
  if (!adapter) {
    return null;
  }

  const requiredFeatures = [];
  if (adapter.features.has('timestamp-query')) {
    requiredFeatures.push('timestamp-query');
  }

  const limits = adapter.limits;
  const requiredLimits = {
    maxStorageBufferBindingSize: Math.min(limits.maxStorageBufferBindingSize, 128 * 1024 * 1024),
    maxBufferSize: Math.min(limits.maxBufferSize, 256 * 1024 * 1024),
    maxComputeInvocationsPerWorkgroup: Math.min(limits.maxComputeInvocationsPerWorkgroup, 256),
    maxComputeWorkgroupSizeX: Math.min(limits.maxComputeWorkgroupSizeX, 256),
    maxStorageBuffersPerShaderStage: Math.min(limits.maxStorageBuffersPerShaderStage, 8),
  };

  let device = null;
  try {
    device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits,
    });
  } catch (err) {
    console.warn('WebGPU device request failed:', err);
    return null;
  }

  const context = canvas.getContext('webgpu');
  if (!context) {
    device.destroy();
    return null;
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    alphaMode: 'premultiplied',
  });

  const validationErrors = [];
  device.onuncapturederror = (event) => {
    const msg = event?.error?.message || String(event?.error || 'Unknown WebGPU error');
    validationErrors.push(msg);
    console.error('[Cloth WebGPU Error]', msg);
  };

  return {
    adapter,
    device,
    context,
    format,
    hasTimestampQuery: requiredFeatures.includes('timestamp-query'),
    validationErrors,
  };
}

export function createStorageBuffer(device, sizeBytes, usage = 0, label = '') {
  const alignedSize = Math.max(16, Math.ceil(sizeBytes / 16) * 16);
  return device.createBuffer({
    label,
    size: alignedSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | usage,
  });
}

export function createUniformBuffer(device, sizeBytes, label = '') {
  const alignedSize = Math.max(16, Math.ceil(sizeBytes / 16) * 16);
  return device.createBuffer({
    label,
    size: alignedSize,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
}

export function createBufferWithData(device, typedArray, usage, label = '') {
  const byteLen = Math.max(16, Math.ceil(typedArray.byteLength / 16) * 16);
  const buf = device.createBuffer({
    label,
    size: byteLen,
    usage: usage | GPUBufferUsage.COPY_DST,
  });
  if (typedArray.byteLength > 0) {
    device.queue.writeBuffer(buf, 0, typedArray);
  }
  return buf;
}

export function createShaderModule(device, commonSource, moduleSource, label = '') {
  const mod = device.createShaderModule({
    label,
    code: commonSource ? `${commonSource}\n${moduleSource}` : moduleSource,
  });
  if (typeof mod.getCompilationInfo === 'function') {
    device.__shaderCompilePromises = device.__shaderCompilePromises || [];
    const p = mod.getCompilationInfo().then((info) => {
      for (const msg of info.messages) {
        if (msg.type === 'error') {
          const text = `[WGSL ${label}:${msg.lineNum}:${msg.linePos}] ${msg.message}`;
          console.error(text);
          if (typeof window !== 'undefined') {
            window.__wgslErrors = window.__wgslErrors || [];
            window.__wgslErrors.push(text);
            const note = document.getElementById('wasm-note');
            if (note) {
              note.hidden = false;
              note.textContent = window.__wgslErrors.slice(0, 3).join(' | ');
            }
          }
        }
      }
    });
    device.__shaderCompilePromises.push(p);
  }
  return mod;
}

/**
 * Compile a map of { key: GPUComputePipelineDescriptor } concurrently via createComputePipelineAsync.
 */
export async function createComputePipelinesAsync(device, specs, onProgress) {
  const entries = Object.entries(specs);
  const total = entries.length;
  let completed = 0;
  const results = await Promise.all(
    entries.map(async ([key, desc]) => {
      const pipeline = await device.createComputePipelineAsync(desc);
      completed += 1;
      if (onProgress) onProgress(completed, total, key);
      return [key, pipeline];
    })
  );
  return Object.fromEntries(results);
}

/**
 * Compile a map of { key: GPURenderPipelineDescriptor } concurrently via createRenderPipelineAsync.
 */
export async function createRenderPipelinesAsync(device, specs, onProgress) {
  const entries = Object.entries(specs);
  const total = entries.length;
  let completed = 0;
  const results = await Promise.all(
    entries.map(async ([key, desc]) => {
      const pipeline = await device.createRenderPipelineAsync(desc);
      completed += 1;
      if (onProgress) onProgress(completed, total, key);
      return [key, pipeline];
    })
  );
  return Object.fromEntries(results);
}
