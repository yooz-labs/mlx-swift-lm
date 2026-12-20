// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// Implementation of LoRA `Linear` replacement layer.
///
/// This layer implements the LoRA capabilities for `Linear` layers, specifically:
///
/// - converting `Linear` or `QuantizedLinear` layers to ``LoRALinear`` / ``QLoRALinear``
/// - converting ``LoRALinear`` back to `Linear` or `QuantizedLinear` via ``LoRALinear/fused()``
/// - implementing the LoRA evaluation
///
/// ``QLoRALinear`` is the equivalent class for `QuantizedLinear`.
///
/// This is not typically used directly -- `LoRATrain.convert(model:layers:)` is used to
/// add the adapter layers to a given model.
///
/// ### See Also
/// - [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
/// - [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
/// - ``QLoRALinear``
public class LoRALinear: Linear, LoRALayer {

    public private(set) var scale: Float
    private let baseScale: Float
    public var loraEnabled: Bool = true
    public var supportsAdapterWeightSwap: Bool { true }

    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray

    /// Optional runtime weight override used by `setAdapterWeights` so callers
    /// can hot-swap adapters (including across different ranks) in O(1) without
    /// violating `@ParameterInfo`'s immutable-binding contract.
    private var overrideLoraA: MLXArray?
    private var overrideLoraB: MLXArray?

    required public init(
        _ inputDimensions: Int, _ outputDimensions: Int, rank: Int = 8, bias: Bool = false,
        scale: Float = 20.0, linear: Linear
    ) {
        // Scale for low-rank update
        self.scale = scale
        self.baseScale = scale

        // Low rank lora weights
        let loraScale = 1 / sqrt(Float(inputDimensions))
        self._loraA.wrappedValue = MLXRandom.uniform(
            low: -loraScale, high: loraScale, [inputDimensions, rank])
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions])

        super.init(weight: linear.weight, bias: linear.bias)

        freeze()
    }

    /// Inference skeleton initializer: allocates zero tensors in `dtype` (defaults to
    /// `linear.weight.dtype`) with `loraEnabled` defaulting to `false` so runtime
    /// multi-adapter swapping does not generate random weights.
    public init(
        skeletonFor linear: Linear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) {
        let (outputDimensions, inputDimensions) = linear.shape
        let targetDType = dtype ?? linear.weight.dtype
        self.scale = scale
        self.baseScale = scale
        self.loraEnabled = enabled
        self._loraA.wrappedValue = MLXArray.zeros([inputDimensions, rank], dtype: targetDType)
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions], dtype: targetDType)

        super.init(weight: linear.weight, bias: linear.bias)

        freeze()
    }

    public static func skeleton(
        linear: Linear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) -> LoRALayer {
        if let linear = linear as? QuantizedLinear {
            return QLoRALinear.skeleton(
                linear: linear, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
        }
        return LoRALinear(
            skeletonFor: linear, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
    }

    /// Replace the active low-rank weight matrices and scale in O(1) for inference.
    ///
    /// - Important: Runtime overrides shadow `@ParameterInfo` (`loraA`/`loraB`) so
    ///   `parameters()`, `trainableParameters()`, and `update(parameters:)` continue to
    ///   see the original `@ParameterInfo` tensors until `clearAdapterWeights()` is called.
    ///   Callers must validate shapes and dtypes via `LoRAContainer.validateAdapterWeights`
    ///   prior to swapping. `loraEnabled` is unchanged by this call.
    public func setAdapterWeights(loraA: MLXArray, loraB: MLXArray, scale: Float) {
        self.overrideLoraA = loraA
        self.overrideLoraB = loraB
        self.scale = scale
    }

    /// Release any runtime override tensors and restore `@ParameterInfo` visibility and initial scale.
    public func clearAdapterWeights() {
        self.overrideLoraA = nil
        self.overrideLoraB = nil
        self.scale = baseScale
    }

    /// Freeze all parameters except the lora parameters
    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false)
        throws
    {
        // realize the keys and omit the lora parameters
        let keys =
            (keys ?? self.filterMap(filter: Self.filterLocalParameters).flattened().map { $0.0 })
            .filter {
                $0 != "lora_a" && $0 != "lora_b"
            }
        try super.freeze(recursive: recursive, keys: keys, strict: strict)
    }

    /// Convert a `Linear` or `QuantizedLinear` layer into a new `Linear` layer
    /// that implements the `LoRA` adapter.
    ///
    /// This is typically called via `LoRATrain.convert(model:layers:)`.
    ///
    /// ### See Also
    /// - ``QLoRALinear/from(linear:rank:scale:)``
    public static func from(linear: Linear, rank: Int = 8, scale: Float = 20.0) -> LoRALayer {
        if let linear = linear as? QuantizedLinear {
            return QLoRALinear.from(linear: linear, rank: rank, scale: scale)
        }
        let (outputDimensions, inputDimensions) = linear.shape
        return LoRALinear(
            inputDimensions, outputDimensions, rank: rank, scale: scale, linear: linear)
    }

    /// Convert back into a fused `Linear` layer.
    ///
    /// When `loraEnabled == false` or `scale == 0.0`, returns the unadapted base layer
    /// via `reverted()` instead of baking in inactive adapter weights.
    ///
    /// ### See Also
    /// - ``QLoRALinear/fused()``
    public func fused() -> Module {
        if !loraEnabled || scale == 0.0 {
            return reverted()
        }
        let dtype = weight.dtype
        let activeA = overrideLoraA ?? loraA
        let activeB = overrideLoraB ?? loraB
        let loraB = (scale * activeB.T).asType(dtype)
        let loraA = activeA.T.asType(dtype)
        return Linear(weight: weight + matmul(loraB, loraA), bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        if !loraEnabled || scale == 0.0 { return y }
        let activeA = overrideLoraA ?? self.loraA
        let activeB = overrideLoraB ?? self.loraB
        let xLora = x.dtype == activeA.dtype ? x : x.asType(activeA.dtype)
        let z = matmul(matmul(xLora, activeA), activeB)
        let scaled = scale == 1.0 ? z : scale * z
        return y + scaled.asType(y.dtype)
    }
}

/// Implementation of LoRA `QuantizedLinear` replacement layer.
///
/// See ``LoRALinear`` (equivalent class for `Linear` layers) for more information.
public class QLoRALinear: QuantizedLinear, LoRALayer {

    public private(set) var scale: Float
    private let baseScale: Float
    public var loraEnabled: Bool = true
    public var supportsAdapterWeightSwap: Bool { true }

    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray

    /// Optional runtime weight override used by `setAdapterWeights` so callers
    /// can hot-swap adapters (including across different ranks) in O(1) without
    /// violating `@ParameterInfo`'s immutable-binding contract.
    private var overrideLoraA: MLXArray?
    private var overrideLoraB: MLXArray?

    required public init(
        _ inputDimensions: Int, _ outputDimensions: Int, rank: Int = 8, bias: Bool = false,
        scale: Float = 20.0, linear: QuantizedLinear
    ) {

        // Scale for low-rank update
        self.scale = scale
        self.baseScale = scale

        // Low rank lora weights
        let loraScale = 1 / sqrt(Float(inputDimensions))
        self._loraA.wrappedValue = MLXRandom.uniform(
            low: -loraScale, high: loraScale, [inputDimensions, rank])
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions])

        super.init(
            weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)

        // start frozen except for the lora keys
        freeze()
    }

    /// Inference skeleton initializer: allocates zero tensors in `dtype` (defaults to
    /// `linear.scales.dtype`, e.g. `.bfloat16`) with `loraEnabled` defaulting to `false`.
    public init(
        skeletonFor linear: QuantizedLinear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) {
        let (outputDimensions, inputDimensions) = linear.shape
        let targetDType = dtype ?? linear.scales.dtype
        self.scale = scale
        self.baseScale = scale
        self.loraEnabled = enabled
        self._loraA.wrappedValue = MLXArray.zeros([inputDimensions, rank], dtype: targetDType)
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions], dtype: targetDType)

        super.init(
            weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)

        freeze()
    }

    public static func skeleton(
        linear: QuantizedLinear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) -> LoRALayer {
        QLoRALinear(
            skeletonFor: linear, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
    }

    /// Replace the active low-rank weight matrices and scale in O(1) for inference.
    ///
    /// - Important: Runtime overrides shadow `@ParameterInfo` (`loraA`/`loraB`) so
    ///   `parameters()`, `trainableParameters()`, and `update(parameters:)` continue to
    ///   see the original `@ParameterInfo` tensors until `clearAdapterWeights()` is called.
    ///   Callers must validate shapes and dtypes via `LoRAContainer.validateAdapterWeights`
    ///   prior to swapping. `loraEnabled` is unchanged by this call.
    public func setAdapterWeights(loraA: MLXArray, loraB: MLXArray, scale: Float) {
        self.overrideLoraA = loraA
        self.overrideLoraB = loraB
        self.scale = scale
    }

    /// Release any runtime override tensors and restore `@ParameterInfo` visibility and initial scale.
    public func clearAdapterWeights() {
        self.overrideLoraA = nil
        self.overrideLoraB = nil
        self.scale = baseScale
    }

    /// Freeze all parameters except the lora parameters
    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false)
        throws
    {
        // realize the keys and omit the lora parameters
        let keys =
            (keys ?? self.filterMap(filter: Self.filterLocalParameters).flattened().map { $0.0 })
            .filter {
                $0 != "lora_a" && $0 != "lora_b"
            }
        try super.freeze(recursive: recursive, keys: keys, strict: strict)
    }

    /// Convert a `QuantizedLinear` layer into a new `Linear` layer
    /// that implements the `LoRA` adapter.
    ///
    /// This is typically called via `LoRATrain.convert(model:layers:)`.
    ///
    /// ### See Also
    /// - ``LoRALinear/from(linear:rank:scale:)``
    public static func from(linear: QuantizedLinear, rank: Int = 8, scale: Float = 20.0)
        -> LoRALayer
    {
        let (outputDimensions, inputDimensions) = linear.shape
        return QLoRALinear(
            inputDimensions, outputDimensions, rank: rank, scale: scale, linear: linear)
    }

    /// Convert back into a fused `QuantizedLinear` layer.
    ///
    /// When `loraEnabled == false` or `scale == 0.0`, returns the unadapted base layer
    /// via `reverted()` instead of baking in inactive adapter weights.
    ///
    /// ### See Also
    /// - ``LoRALinear/fused()``
    public func fused() -> Module {
        if !loraEnabled || scale == 0.0 {
            return reverted()
        }
        let weight = dequantizedWeight
        let dtype = dequantizedWeight.dtype
        let activeA = overrideLoraA ?? loraA
        let activeB = overrideLoraB ?? loraB
        let loraB = (scale * activeB.T).asType(dtype)
        let loraA = activeA.T.asType(dtype)
        return QuantizedLinear(
            weight: weight + matmul(loraB, loraA),
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(scales.dtype))
        if !loraEnabled || scale == 0.0 { return y }
        let activeA = overrideLoraA ?? self.loraA
        let activeB = overrideLoraB ?? self.loraB
        let xLora = x.dtype == activeA.dtype ? x : x.asType(activeA.dtype)
        let z = matmul(matmul(xLora, activeA), activeB)
        let scaled = scale == 1.0 ? z : scale * z
        return y + scaled.asType(y.dtype)
    }
}
