import Foundation
import Metal
import Accelerate

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void matvec(device const float *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant uint &cols [[buffer(3)]], uint r [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint j = 0; j < cols; ++j) s += w[r * cols + j] * x[j];
    y[r] = s;
}
"""
guard let device = MTLCreateSystemDefaultDevice() else { fatalError("Metal GPU unavailable") }
let queue = device.makeCommandQueue()!
let library = try device.makeLibrary(source: source, options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "matvec")!)
print("Device | \(device.name)")
print("FP32 synthetic matrix-vector | synchronous single-token latency | 100 measured iterations")
for (rows, cols) in [(864, 288), (768, 288), (288, 768)] {
    let w: [Float] = (0..<(rows*cols)).map { Float(($0 * 17 % 127) - 63) / 64 }
    let x: [Float] = (0..<cols).map { Float(($0 * 13 % 67) - 33) / 32 }
    var cpu = [Float](repeating: 0, count: rows)
    let wb = device.makeBuffer(bytes: w, length: w.count * 4, options: .storageModeShared)!
    let xb = device.makeBuffer(bytes: x, length: x.count * 4, options: .storageModeShared)!
    let yb = device.makeBuffer(length: rows * 4, options: .storageModeShared)!
    func cpuOnce() { w.withUnsafeBufferPointer { a in x.withUnsafeBufferPointer { b in cpu.withUnsafeMutableBufferPointer { c in cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(rows), Int32(cols), 1, a.baseAddress!, Int32(cols), b.baseAddress!, 1, 0, c.baseAddress!, 1) } } } }
    func gpuOnce() {
        let command = queue.makeCommandBuffer()!
        let enc = command.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(wb, offset: 0, index: 0)
        enc.setBuffer(xb, offset: 0, index: 1)
        enc.setBuffer(yb, offset: 0, index: 2)
        var n = UInt32(cols)
        enc.setBytes(&n, length: 4, index: 3)
        let threads = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        enc.dispatchThreads(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { fatalError("GPU failed: \(String(describing: command.error))") }
    }
    for _ in 0..<5 { cpuOnce(); gpuOnce() }
    let gpu = yb.contents().bindMemory(to: Float.self, capacity: rows)
    var maxError: Float = 0
    for i in 0..<rows { maxError = max(maxError, abs(cpu[i] - gpu[i])) }
    guard maxError < 0.01 else { fatalError("Mismatch \(maxError)") }
    var ct: UInt64 = 0, gt: UInt64 = 0
    for k in 0..<100 {
        if k % 2 == 0 { let t = DispatchTime.now().uptimeNanoseconds; cpuOnce(); ct += DispatchTime.now().uptimeNanoseconds-t; let u = DispatchTime.now().uptimeNanoseconds; gpuOnce(); gt += DispatchTime.now().uptimeNanoseconds-u }
        else { let u = DispatchTime.now().uptimeNanoseconds; gpuOnce(); gt += DispatchTime.now().uptimeNanoseconds-u; let t = DispatchTime.now().uptimeNanoseconds; cpuOnce(); ct += DispatchTime.now().uptimeNanoseconds-t }
    }
    print(String(format: "%d x %d | CPU %.2f us | GPU %.2f us | CPU/GPU %.3fx | max abs error %.6g", rows, cols, Double(ct)/100000, Double(gt)/100000, Double(ct)/Double(gt), maxError))
}
print("Synthetic FP32 operator only. Not TT40 throughput or exact model output.")
