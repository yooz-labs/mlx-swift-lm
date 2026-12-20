// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

final class LoRARuntimeSwapTests: XCTestCase {

    private final class TinyBlock: Module {
        @ModuleInfo var proj: Linear
        init(inDim: Int, outDim: Int, quantized: Bool) {
            let base = Linear(
                weight: MLXArray.ones([outDim, inDim], dtype: .bfloat16) * Float(0.25),
                bias: nil
            )
            if quantized {
                self._proj.wrappedValue = QuantizedLinear(
                    weight: base.weight, bias: nil, groupSize: 32, bits: 4
                )
            } else {
                self._proj.wrappedValue = base
            }
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
    }

    private final class TinyLoRAModel: Module, LanguageModel, LoRAModel {
        let layers: [TinyBlock]
        init(numLayers: Int, inDim: Int, outDim: Int, quantized: Bool) {
            self.layers = (0 ..< numLayers).map { _ in
                TinyBlock(inDim: inDim, outDim: outDim, quantized: quantized)
            }
        }
        var loraLayers: [Module] { layers }
        func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
            fatalError("unused in unit tests")
        }
        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            var h = inputs
            for layer in layers { h = layer(h) }
            return h
        }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    func testBF16DTypePreservedWithFP32AdapterWeights() {
        Device.withDefaultDevice(.cpu) {
            let base = Linear(weight: MLXArray.ones([8, 4], dtype: .bfloat16), bias: nil)
            let layer = LoRALinear(skeletonFor: base, rank: 2, scale: 2.0, dtype: .bfloat16, enabled: true)
            let fp32A = MLXArray.ones([4, 2], dtype: .float32) * Float(0.5)
            let fp32B = MLXArray.ones([2, 8], dtype: .float32) * Float(0.25)
            layer.setAdapterWeights(loraA: fp32A, loraB: fp32B, scale: 2.0)

            let x = MLXArray.ones([1, 4], dtype: .bfloat16)
            let y = layer(x)
            eval(y)
            XCTAssertEqual(y.dtype, .bfloat16, "FP32 adapter weights must not promote BF16 activations")
            XCTAssertEqual(y[0, 0].item(Float.self), 6.0, accuracy: 0.05)
        }
    }

    func testQLoRALinearBF16PreservedSwapFusedAndClear() {
        Device.withDefaultDevice(.cpu) {
            let w = MLXArray.ones([32, 32], dtype: .bfloat16) * Float(0.5)
            let qbase = QuantizedLinear(weight: w, bias: nil, groupSize: 32, bits: 4)
            let layer = QLoRALinear(skeletonFor: qbase, rank: 2, scale: 1.0, dtype: .bfloat16, enabled: false)

            let x = MLXArray.ones([1, 32], dtype: .bfloat16)
            let yBase = qbase(x)
            let yDisabled = layer(x)
            eval(yBase, yDisabled)
            XCTAssertEqual(yDisabled.dtype, .bfloat16)
            XCTAssertEqual(yDisabled[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)

            // Swap to rank-4 adapter (different rank than skeleton rank-2!)
            let a = MLXArray.ones([32, 4], dtype: .bfloat16) * Float(0.125)
            let b = MLXArray.ones([4, 32], dtype: .bfloat16) * Float(0.125)
            layer.setAdapterWeights(loraA: a, loraB: b, scale: 2.0)
            layer.loraEnabled = true

            let yEnabled = layer(x)
            eval(yEnabled)
            XCTAssertEqual(yEnabled.dtype, .bfloat16)
            XCTAssertEqual(
                yEnabled[0, 0].item(Float.self) - yBase[0, 0].item(Float.self),
                4.0,
                accuracy: 0.15
            )

            // fused() must bake in active override weights when enabled
            let fusedEnabled = layer.fused() as! QuantizedLinear
            let yFused = fusedEnabled(x)
            eval(yFused)
            XCTAssertEqual(yFused[0, 0].item(Float.self), yEnabled[0, 0].item(Float.self), accuracy: 0.5)

            // fused() when disabled must return unadapted base weights
            layer.loraEnabled = false
            let fusedDisabled = layer.fused() as! QuantizedLinear
            let yFusedDisabled = fusedDisabled(x)
            eval(yFusedDisabled)
            XCTAssertEqual(yFusedDisabled[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)

            // clearAdapterWeights restores @ParameterInfo (zeros) visibility
            layer.loraEnabled = true
            layer.clearAdapterWeights()
            let yCleared = layer(x)
            eval(yCleared)
            XCTAssertEqual(yCleared[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)
        }
    }

    func testScaleZeroShortCircuitsNaNAndFused() {
        Device.withDefaultDevice(.cpu) {
            let base = Linear(weight: MLXArray.ones([4, 4], dtype: .bfloat16), bias: nil)
            let layer = LoRALinear(skeletonFor: base, rank: 2, scale: 0.0, dtype: .bfloat16, enabled: true)
            let infA = MLXArray.full([4, 2], values: MLXArray(Float.infinity), dtype: .float32)
            let b = MLXArray.ones([2, 4], dtype: .float32)
            layer.setAdapterWeights(loraA: infA, loraB: b, scale: 0.0)

            let x = MLXArray.ones([1, 4], dtype: .bfloat16)
            let y = layer(x)
            eval(y)
            XCTAssertFalse(y[0, 0].item(Float.self).isNaN, "scale == 0 must short-circuit before 0 * inf")
            XCTAssertEqual(y[0, 0].item(Float.self), 4.0, accuracy: 1e-3)

            let fusedZero = layer.fused() as! Linear
            let yFusedZero = fusedZero(x)
            eval(yFusedZero)
            XCTAssertFalse(yFusedZero[0, 0].item(Float.self).isNaN)
            XCTAssertEqual(yFusedZero[0, 0].item(Float.self), 4.0, accuracy: 1e-3)
        }
    }

    func testInstallSkeletonAndValidateRejectsBadTargetsAndDoRA() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = TinyLoRAModel(numLayers: 2, inDim: 32, outDim: 32, quantized: true)

            XCTAssertThrowsError(
                try LoRAContainer.installSkeleton(into: model, numLayers: 1, keys: ["nonexistent"])
            )

            let handles = try LoRAContainer.installSkeleton(into: model, numLayers: 1, keys: ["proj"], rank: 2)
            XCTAssertEqual(handles.count, 1)
            XCTAssertEqual(handles[0].path, "layers.1.proj")
            XCTAssertTrue(handles[0].layer.supportsAdapterWeightSwap)
            let layerMap = Dictionary(uniqueKeysWithValues: handles.map { ($0.path, $0.layer) })

            let cfg = LoRAConfiguration(numLayers: 1, loraParameters: .init(rank: 2, scale: 1.0))

            let empty = LoRAPreloadedAdapter(configuration: cfg, weights: [:], effectiveScale: 1.0, dtype: .bfloat16)
            XCTAssertThrowsError(try LoRAContainer.validateAdapterWeights(empty, against: layerMap))

            let validPair = (
                a: MLXArray.zeros([32, 2], dtype: .bfloat16),
                b: MLXArray.zeros([2, 32], dtype: .bfloat16)
            )
            let nanScale = LoRAPreloadedAdapter(
                configuration: cfg,
                weights: ["layers.1.proj": validPair],
                effectiveScale: .nan,
                dtype: .bfloat16
            )
            XCTAssertThrowsError(try LoRAContainer.validateAdapterWeights(nanScale, against: layerMap))

            let mixedDType = LoRAPreloadedAdapter(
                configuration: cfg,
                weights: ["layers.1.proj": (a: MLXArray.zeros([32, 2], dtype: .float32), b: validPair.b)],
                effectiveScale: 1.0,
                dtype: .bfloat16
            )
            XCTAssertThrowsError(try LoRAContainer.validateAdapterWeights(mixedDType, against: layerMap))

            let doraLayer = DoRALinear.from(
                linear: Linear(weight: MLXArray.ones([32, 32], dtype: .bfloat16), bias: nil),
                rank: 2,
                scale: 1.0
            )
            XCTAssertFalse(doraLayer.supportsAdapterWeightSwap)
            let validPreloaded = LoRAPreloadedAdapter(
                configuration: cfg,
                weights: ["layers.1.proj": validPair],
                effectiveScale: 1.0,
                dtype: .bfloat16
            )
            XCTAssertThrowsError(
                try LoRAContainer.validateAdapterWeights(validPreloaded, against: ["layers.1.proj": doraLayer])
            )

            XCTAssertNoThrow(try LoRAContainer.validateAdapterWeights(validPreloaded, against: layerMap))
        }
    }
}
