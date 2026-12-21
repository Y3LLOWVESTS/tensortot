import Foundation
import Metal
import Accelerate

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void matvec(device const float *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant uint &cols [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[64];
    float sum = 0.0f;
    for (uint j = lane; j < cols; j += 64) sum += w[row * cols + j] * x[j];
    scratch[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 32; step > 0; step >>= 1) {
        if (lane < step) scratch[lane] += scratch[lane + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) y[row] = scratch[0];
}
"""
guard let device = MTLCreateSystemDefaultDevice() else { fatalError("Metal GPU unavailable") }
let queue = device.makeCommandQueue()!
let library = try device.makeLibrary(source: source, options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "matvec")!)
print("Device | \(device.name)")
print("FP32 synthetic matrix-vector | 64-thread cooperative row reduction | 16 independent operations | 20 rounds")
for (rows, cols) in [(864, 288), (768, 288), (288, 768)] {
    let w: [Float] = (0..<(rows*cols)).map { Float(($0 * 17 % 127) - 63) / 64 }
    let x: [Float] = (0..<cols).map { Float(($0 * 13 % 67) - 33) / 32 }
    var cpu = [Float](repeating: 0, count: rows)
    let wb = device.makeBuffer(bytes: w, length: w.count * 4, options: .storageModeShared)!
    let xb = device.makeBuffer(bytes: x, length: x.count * 4, options: .storageModeShared)!
    let yb = device.makeBuffer(length: rows * 4 * 16, options: .storageModeShared)!
    func cpuOnce() { w.withUnsafeBufferPointer { a in x.withUnsafeBufferPointer { b in cpu.withUnsafeMutableBufferPointer { c in cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(rows), Int32(cols), 1, a.baseAddress!, Int32(cols), b.baseAddress!, 1, 0, c.baseAddress!, 1) } } } }
    func gpuOnce(_ count: Int) -> Double {
        let command = queue.makeCommandBuffer()!
        let enc = command.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(wb, offset: 0, index: 0)
        enc.setBuffer(xb, offset: 0, index: 1)
        
        var n = UInt32(cols)
        enc.setBytes(&n, length: 4, index: 3)
        guard pipeline.maxTotalThreadsPerThreadgroup >= 64 else { fatalError("GPU does not support 64 threads per group") }
        for i in 0..<count {
            enc.setBuffer(yb, offset: i * rows * 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { fatalError("GPU failed: \(String(describing: command.error))") }
        return command.gpuEndTime > command.gpuStartTime ? (command.gpuEndTime - command.gpuStartTime) * 1e6 : -1
    }
    for _ in 0..<4 { cpuOnce(); _ = gpuOnce(1); _ = gpuOnce(16) }
    cpuOnce()
    _ = gpuOnce(16)
    let gpu = yb.contents().bindMemory(to: Float.self, capacity: rows * 16)
    var maxError: Float = 0
    for k in 0..<16 { for i in 0..<rows { maxError = max(maxError, abs(cpu[i] - gpu[k * rows + i])) } }
    guard maxError < 0.01 else { fatalError("Mismatch \(maxError)") }
    var single: UInt64 = 0, batched: UInt64 = 0, cpuTime: UInt64 = 0
    var singleDevice = 0.0, batchDevice = 0.0
    var timestamps = true
    for k in 0..<20 {
        let c = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<16 { cpuOnce() }
        cpuTime += DispatchTime.now().uptimeNanoseconds - c
        if k % 2 == 0 {
            let t = DispatchTime.now().uptimeNanoseconds
            for _ in 0..<16 { let d = gpuOnce(1); if d < 0 { timestamps = false } else { singleDevice += d } }
            single += DispatchTime.now().uptimeNanoseconds - t
            let u = DispatchTime.now().uptimeNanoseconds
            let d = gpuOnce(16); batched += DispatchTime.now().uptimeNanoseconds - u
            if d < 0 { timestamps = false } else { batchDevice += d }
        } else {
            let u = DispatchTime.now().uptimeNanoseconds
            let d = gpuOnce(16); batched += DispatchTime.now().uptimeNanoseconds - u
            if d < 0 { timestamps = false } else { batchDevice += d }
            let t = DispatchTime.now().uptimeNanoseconds
            for _ in 0..<16 { let d = gpuOnce(1); if d < 0 { timestamps = false } else { singleDevice += d } }
            single += DispatchTime.now().uptimeNanoseconds - t
        }
    }
    print(String(format: "%d x %d | CPU %.2f us/op | GPU separate %.2f us/op | GPU batched %.2f us/op | max error %.6g", rows, cols, Double(cpuTime)/320000, Double(single)/320000, Double(batched)/320000, maxError))
    if timestamps { print(String(format: "GPU timestamp | separate %.2f us/op | batch %.2f us/op", singleDevice/320, batchDevice/320)) }
    else { print("GPU timestamps unavailable") }
}
print("Synthetic independent FP32 operations. Batch results are not autoregressive token latency or TT40 throughput.")
