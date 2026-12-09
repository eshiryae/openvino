#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"
#include "v1/elements/pyramid.hpp"

namespace {

using ov::npuw::pyramid::Axis;
using ov::npuw::pyramid::Callbacks;
using ov::npuw::pyramid::Levels;
using ov::npuw::pyramid::Pyramid;

std::shared_ptr<ov::Model> make_model() {
    auto first = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 8});
    auto second = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 8});
    auto sum = std::make_shared<ov::op::v1::Add>(first, second);
    return std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{first, second});
}

ov::Tensor tensor(const ov::Shape& shape, float offset = 0.0f) {
    ov::Tensor result(ov::element::f32, shape);
    for (std::size_t index = 0; index < result.get_size(); ++index) {
        result.data<float>()[index] = static_cast<float>(index) + offset;
    }
    return result;
}

Pyramid::Compile cpu_compile(ov::Core& core) {
    return [&core](const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model, "CPU");
    };
}

TEST(PyramidElement, BuildsClonedLevelsAndIncludesRemainder) {
    auto model = make_model();
    std::vector<std::size_t> customized;
    Levels levels(model, {{0, 1}, {1, 1}}, 3, 8, [&](const std::shared_ptr<ov::Model>& level, std::size_t size) {
        customized.push_back(size);
        EXPECT_EQ(level->input(0).get_shape(), (ov::Shape{2, size}));
    });
    EXPECT_EQ(levels.sizes(), (std::vector<std::size_t>{3, 6, 8}));
    EXPECT_EQ(customized, levels.sizes());
    EXPECT_EQ(model->input(0).get_shape(), (ov::Shape{2, 8}));
    EXPECT_NE(model, levels.models().back());
    EXPECT_EQ(levels.select(0), 0);
    EXPECT_EQ(levels.select(3), 0);
    EXPECT_EQ(levels.select(4), 1);
    EXPECT_EQ(levels.select(8), 2);
    EXPECT_THROW(levels.select(9), ov::Exception);
}

TEST(PyramidElement, ValidatesConfiguration) {
    auto model = make_model();
    EXPECT_THROW(Levels(nullptr, {{0, 1}}, 1, 8), ov::Exception);
    EXPECT_THROW(Levels(model, {}, 1, 8), ov::Exception);
    EXPECT_THROW(Levels(model, {{0, 1}}, 0, 8), ov::Exception);
    EXPECT_THROW(Levels(model, {{0, 1}}, 1, 0), ov::Exception);
    EXPECT_THROW(Levels(model, {{2, 1}}, 1, 8), ov::Exception);
    EXPECT_THROW(Levels(model, {{0, 2}}, 1, 8), ov::Exception);
    EXPECT_THROW(Levels(model, {{0, 1}, {0, 1}}, 1, 8), ov::Exception);
    EXPECT_EQ(Levels(model, {{0, 1}, {1, 1}}, 20, 8).sizes(), (std::vector<std::size_t>{8}));
}

TEST(PyramidElement, ExecutesAndCropsAcrossLevels) {
    ov::Core core;
    std::vector<std::size_t> prepared;
    Callbacks callbacks;
    callbacks.prepare_input = [&](std::size_t index, const std::vector<ov::Tensor>& inputs, const ov::Shape& shape) {
        const auto& input = inputs[index];
        prepared.push_back(shape[1]);
        ov::Tensor padded(input.get_element_type(), shape);
        std::fill_n(padded.data<float>(), padded.get_size(), 0.0f);
        ov::Tensor view(padded, ov::Coordinate{0, 0}, ov::Coordinate(input.get_shape()));
        input.copy_to(view);
        return padded;
    };
    Pyramid pyramid(make_model(), {{0, 1}, {1, 1}}, 3, 8, cpu_compile(core), callbacks);
    for (const std::size_t size : {1u, 3u, 4u, 6u, 7u, 8u, 2u}) {
        auto first = tensor({2, size});
        auto second = tensor({2, size}, 10.0f);
        auto result = pyramid.infer({first, second});
        ASSERT_EQ(result.size(), 1);
        EXPECT_EQ(result[0].get_shape(), (ov::Shape{2, size}));
        for (std::size_t index = 0; index < result[0].get_size(); ++index) {
            EXPECT_FLOAT_EQ(result[0].data<float>()[index], first.data<float>()[index] + second.data<float>()[index]);
        }
    }
    EXPECT_EQ(prepared, (std::vector<std::size_t>{3, 3, 3, 3, 6, 6, 6, 6, 8, 8, 8, 8, 3, 3}));
}

TEST(PyramidElement, DefaultPaddingAndOutputOwnership) {
    ov::Core core;
    Pyramid pyramid(make_model(), {{0, 1}, {1, 1}}, 4, 8, cpu_compile(core));
    auto result = pyramid.infer({tensor({2, 3}), tensor({2, 3}, 1.0f)})[0];
    EXPECT_EQ(result.get_shape(), (ov::Shape{2, 3}));
    EXPECT_FLOAT_EQ(result.data<float>()[5], 11.0f);
    pyramid.infer({tensor({2, 7}), tensor({2, 7})});
    EXPECT_FLOAT_EQ(result.data<float>()[5], 11.0f);
}

TEST(PyramidElement, RejectsInvalidInputsAndCallbacks) {
    ov::Core core;
    Pyramid pyramid(make_model(), {{0, 1}, {1, 1}}, 4, 8, cpu_compile(core));
    EXPECT_THROW(pyramid.infer({}), ov::Exception);
    EXPECT_THROW(pyramid.infer({tensor({2, 9}), tensor({2, 9})}), ov::Exception);
    EXPECT_THROW(pyramid.infer({tensor({3, 2}), tensor({3, 2})}), ov::Exception);
    EXPECT_THROW(pyramid.infer({tensor({2, 2}), ov::Tensor(ov::element::i32, {2, 2})}), ov::Exception);
    EXPECT_THROW(pyramid.infer({tensor({2, 2}), tensor({2, 3})}), ov::Exception);
    Callbacks callbacks;
    callbacks.prepare_input = [](std::size_t index, const std::vector<ov::Tensor>& inputs, const ov::Shape&) {
        return inputs[index];
    };
    Pyramid invalid(make_model(), {{0, 1}, {1, 1}}, 4, 8, cpu_compile(core), callbacks);
    EXPECT_THROW(invalid.infer({tensor({2, 2}), tensor({2, 2})}), ov::Exception);
}

TEST(PyramidElement, OutputCallbackCanCorrectPaddingDependentComputation) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 8});
    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(input, axes, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{input});
    ov::Core core;
    bool called = false;
    Callbacks callbacks;
    callbacks.prepare_output = [&](std::size_t index,
                                   const ov::Tensor& output,
                                   const ov::PartialShape& expected,
                                   const std::vector<ov::Tensor>&) {
        called = true;
        EXPECT_EQ(index, 0);
        EXPECT_EQ(expected, ov::PartialShape({2}));
        ov::Tensor result(output.get_element_type(), output.get_shape());
        output.copy_to(result);
        return result;
    };
    Pyramid pyramid(model, {{0, 1}}, 4, 8, cpu_compile(core), callbacks);
    auto output = pyramid.infer({tensor({2, 3})})[0];
    EXPECT_TRUE(called);
    EXPECT_FLOAT_EQ(output.data<float>()[0], 3.0f);
    EXPECT_FLOAT_EQ(output.data<float>()[1], 12.0f);
}

TEST(PyramidElement, MultipleAxesOnOneInputUseTheSmallestFittingLevel) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8, 8});
    auto relu = std::make_shared<ov::op::v0::Relu>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input});
    ov::Core core;
    std::vector<ov::Shape> compiled_shapes;
    Pyramid pyramid(model, {{0, 0}, {0, 1}}, 4, 8, [&](const std::shared_ptr<ov::Model>& level) {
        compiled_shapes.push_back(level->input().get_shape());
        return core.compile_model(level, "CPU");
    });
    EXPECT_EQ(compiled_shapes, (std::vector<ov::Shape>{{4, 4}, {8, 8}}));
    for (const auto& shape : std::vector<ov::Shape>{{2, 3}, {3, 5}, {8, 1}}) {
        auto source = tensor(shape);
        auto output = pyramid.infer({source})[0];
        EXPECT_EQ(output.get_shape(), shape);
        for (std::size_t index = 0; index < output.get_size(); ++index) {
            EXPECT_FLOAT_EQ(output.data<float>()[index], source.data<float>()[index]);
        }
    }
    EXPECT_THROW(pyramid.infer({tensor({2, 9})}), ov::Exception);
}

TEST(PyramidElement, CustomizedShapesAndOutputHandleUnequalAxes) {
    auto first = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8});
    auto second = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 9});
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{first, second}, 1);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{first, second});
    ov::Core core;
    Callbacks callbacks;
    callbacks.customize_shapes = [](std::size_t size, std::map<std::size_t, ov::PartialShape>& shapes) {
        shapes.at(1)[1] = size + 1;
    };
    callbacks.prepare_output = [](std::size_t,
                                  const ov::Tensor& output,
                                  const ov::PartialShape& expected,
                                  const std::vector<ov::Tensor>& inputs) {
        ov::Tensor result(output.get_element_type(), expected.to_shape());
        const auto first_capacity = (output.get_shape()[1] - 1) / 2;
        const auto first_size = inputs[0].get_shape()[1];
        std::copy_n(output.data<const float>(), first_size, result.data<float>());
        std::copy_n(output.data<const float>() + first_capacity,
                    result.get_size() - first_size,
                    result.data<float>() + first_size);
        return result;
    };
    Pyramid pyramid(model, {{0, 1}, {1, 1}}, 4, 8, cpu_compile(core), callbacks);
    for (std::size_t size : {2u, 5u, 8u}) {
        auto source1 = tensor({1, size});
        auto source2 = tensor({1, size + 1}, 100.0f);
        auto output = pyramid.infer({source1, source2})[0];
        ASSERT_EQ(output.get_shape(), (ov::Shape{1, size * 2 + 1}));
        for (std::size_t index = 0; index < size; ++index) {
            EXPECT_FLOAT_EQ(output.data<float>()[index], source1.data<float>()[index]);
        }
        for (std::size_t index = 0; index < size + 1; ++index) {
            EXPECT_FLOAT_EQ(output.data<float>()[size + index], source2.data<float>()[index]);
        }
    }
    EXPECT_THROW(pyramid.infer({tensor({1, 8}), tensor({1, 10})}), ov::Exception);
}

TEST(PyramidElement, DynamicOutputRequiresCallback) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8});
    auto nonzero = std::make_shared<ov::op::v3::NonZero>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{nonzero}, ov::ParameterVector{input});
    ov::Core core;
    Pyramid without_callback(model, {{0, 0}}, 4, 8, cpu_compile(core));
    EXPECT_THROW(without_callback.infer({tensor({3})}), ov::Exception);
    Callbacks callbacks;
    callbacks.prepare_output = [](std::size_t,
                                  const ov::Tensor& output,
                                  const ov::PartialShape&,
                                  const std::vector<ov::Tensor>&) {
        ov::Tensor result(output.get_element_type(), output.get_shape());
        output.copy_to(result);
        return result;
    };
    Pyramid with_callback(model, {{0, 0}}, 4, 8, cpu_compile(core), callbacks);
    auto result = with_callback.infer({tensor({3})})[0];
    EXPECT_EQ(result.get_shape(), (ov::Shape{1, 2}));
    EXPECT_EQ(result.data<int64_t>()[0], 1);
    EXPECT_EQ(result.data<int64_t>()[1], 2);
}

TEST(PyramidElement, RejectsInvalidCompilerAndOutputCallback) {
    ov::Core core;
    auto model = make_model();
    EXPECT_THROW(Pyramid(model, {{0, 1}, {1, 1}}, 4, 8, {}), ov::Exception);
    EXPECT_THROW(Pyramid(model,
                         {{0, 1}, {1, 1}},
                         4,
                         8,
                         [](const std::shared_ptr<ov::Model>&) { return ov::CompiledModel{}; }),
                 ov::Exception);
    Callbacks callbacks;
    callbacks.prepare_output = [](std::size_t,
                                  const ov::Tensor&,
                                  const ov::PartialShape&,
                                  const std::vector<ov::Tensor>&) {
        return ov::Tensor(ov::element::i32, {1});
    };
    Pyramid pyramid(model, {{0, 1}, {1, 1}}, 4, 8, cpu_compile(core), callbacks);
    EXPECT_THROW(pyramid.infer({tensor({2, 2}), tensor({2, 2})}), ov::Exception);
}

TEST(PyramidElement, EmptyInputAndScalarOutput) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8});
    auto relu = std::make_shared<ov::op::v0::Relu>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input});
    ov::Core core;
    Pyramid pyramid(model, {{0, 0}}, 4, 8, cpu_compile(core));
    EXPECT_EQ(pyramid.infer({tensor({0})})[0].get_shape(), (ov::Shape{0}));

    auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(input, axes, false);
    auto scalar_model = std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{input});
    Pyramid scalar(scalar_model, {{0, 0}}, 4, 8, cpu_compile(core));
    auto output = scalar.infer({tensor({3})})[0];
    EXPECT_EQ(output.get_shape(), ov::Shape{});
    EXPECT_FLOAT_EQ(output.data<float>()[0], 3.0f);
}

TEST(PyramidElement, RejectsStatefulAndIncompatibleCompiledModels) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{8});
    auto variable = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape::dynamic(), ov::element::f32, "state"});
    auto read = std::make_shared<ov::op::v6::ReadValue>(input, variable);
    auto assign = std::make_shared<ov::op::v6::Assign>(read, variable);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{read},
                                             ov::SinkVector{assign},
                                             ov::ParameterVector{input});
    ov::Core core;
    EXPECT_THROW(Pyramid(model, {{0, 0}}, 4, 8, cpu_compile(core)), ov::Exception);
    EXPECT_THROW(Pyramid(make_model(),
                         {{0, 1}, {1, 1}},
                         4,
                         8,
                         [&](const std::shared_ptr<ov::Model>&) { return core.compile_model(make_model(), "CPU"); }),
                 ov::Exception);
}

TEST(PyramidElement, PropagatesCustomizationAndCompilationErrors) {
    ov::Core core;
    Callbacks callbacks;
    callbacks.customize_model = [](const std::shared_ptr<ov::Model>&, std::size_t) {
        OPENVINO_THROW("customization failed");
    };
    EXPECT_THROW(Pyramid(make_model(), {{0, 1}, {1, 1}}, 4, 8, cpu_compile(core), callbacks), ov::Exception);
    EXPECT_THROW(Pyramid(make_model(),
                         {{0, 1}, {1, 1}},
                         4,
                         8,
                         [](const std::shared_ptr<ov::Model>&) -> ov::CompiledModel {
                             OPENVINO_THROW("compilation failed");
                         }),
                 ov::Exception);
}

}  // namespace