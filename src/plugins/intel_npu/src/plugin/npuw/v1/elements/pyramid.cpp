// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyramid.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace ov::npuw::pyramid {

Levels::Levels(const std::shared_ptr<ov::Model>& model,
               std::vector<Axis> axes,
               std::size_t step,
               std::size_t maximum,
               const Customize& customize,
               const CustomizeShapes& customize_shapes)
    : m_axes(std::move(axes)) {
    OPENVINO_ASSERT(model, "Pyramid requires a model");
    OPENVINO_ASSERT(!m_axes.empty(), "Pyramid requires at least one axis");
    OPENVINO_ASSERT(step > 0 && maximum > 0, "Pyramid step and maximum must be positive");

    const auto& inputs = model->inputs();
    for (std::size_t i = 0; i < m_axes.size(); ++i) {
        const auto& axis = m_axes[i];
        OPENVINO_ASSERT(axis.input < inputs.size(), "Pyramid input index is out of range");
        const auto& shape = inputs[axis.input].get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_static() && axis.axis < static_cast<std::size_t>(shape.rank().get_length()),
                        "Pyramid axis is out of range or input rank is dynamic");
        for (std::size_t j = 0; j < i; ++j) {
            OPENVINO_ASSERT(m_axes[j].input != axis.input || m_axes[j].axis != axis.axis,
                            "Duplicate pyramid axis");
        }
    }

    for (std::size_t size = std::min(step, maximum);;) {
        auto level = model->clone();
        std::map<std::size_t, ov::PartialShape> shapes;
        for (const auto& axis : m_axes) {
            auto result = shapes.emplace(axis.input, level->input(axis.input).get_partial_shape());
            result.first->second[axis.axis] = size;
        }
        if (customize_shapes) {
            customize_shapes(size, shapes);
        }
        level->reshape(shapes);
        if (customize) {
            customize(level, size);
        }
        m_sizes.push_back(size);
        m_models.push_back(std::move(level));
        if (size == maximum) {
            break;
        }
        size += std::min(step, maximum - size);
    }
}

const std::vector<std::size_t>& Levels::sizes() const {
    return m_sizes;
}

const std::vector<std::shared_ptr<ov::Model>>& Levels::models() const {
    return m_models;
}

const std::vector<Axis>& Levels::axes() const {
    return m_axes;
}

std::size_t Levels::select(std::size_t size) const {
    const auto it = std::lower_bound(m_sizes.begin(), m_sizes.end(), size);
    OPENVINO_ASSERT(it != m_sizes.end(), "Pyramid input exceeds maximum level");
    return static_cast<std::size_t>(std::distance(m_sizes.begin(), it));
}

const std::vector<ov::Output<const ov::Node>>& Pyramid::CompiledLevel::inputs() const {
    return internal_model ? internal_model->inputs() : public_model.inputs();
}

const std::vector<ov::Output<const ov::Node>>& Pyramid::CompiledLevel::outputs() const {
    return internal_model ? internal_model->outputs() : public_model.outputs();
}

Pyramid::Request::Request(const std::shared_ptr<const int>& owner, std::size_t count)
    : m_owner(owner), m_requests(count), m_public_requests(count) {}

Pyramid::Pyramid(const std::shared_ptr<ov::Model>& model,
                 std::vector<Axis> axes,
                 std::size_t step,
                 std::size_t maximum,
                 const Compile& compile,
                 Callbacks callbacks)
    : Pyramid(model,
              std::move(axes),
              step,
              maximum,
              std::function<CompiledLevel(const std::shared_ptr<ov::Model>&)>(
                  [compile](const std::shared_ptr<ov::Model>& level) {
                      OPENVINO_ASSERT(compile, "Pyramid requires a compile callback");
                      return CompiledLevel{compile(level), {}};
                  }),
              std::move(callbacks)) {}

Pyramid::Pyramid(const std::shared_ptr<ov::Model>& model,
                 std::vector<Axis> axes,
                 std::size_t step,
                 std::size_t maximum,
                 const InternalCompile& compile,
                 InternalTag,
                 Callbacks callbacks)
    : Pyramid(model,
              std::move(axes),
              step,
              maximum,
              std::function<CompiledLevel(const std::shared_ptr<ov::Model>&)>(
                  [compile](const std::shared_ptr<ov::Model>& level) {
                      OPENVINO_ASSERT(compile, "Pyramid requires a compile callback");
                      return CompiledLevel{{}, compile(level)};
                  }),
              std::move(callbacks)) {}

Pyramid::Pyramid(const std::shared_ptr<ov::Model>& model,
                 std::vector<Axis> axes,
                 std::size_t step,
                 std::size_t maximum,
                 const std::function<CompiledLevel(const std::shared_ptr<ov::Model>&)>& compile,
                 Callbacks callbacks)
    : m_template(model ? model->clone() : nullptr),
      m_levels(m_template, std::move(axes), step, maximum, callbacks.customize_model, callbacks.customize_shapes),
      m_callbacks(std::move(callbacks)) {
    OPENVINO_ASSERT(compile, "Pyramid requires a compile callback");
    OPENVINO_ASSERT(m_template->get_variables().empty(), "Pyramid does not support stateful models");

    for (const auto& level : m_levels.models()) {
        OPENVINO_ASSERT(level->get_variables().empty(), "Pyramid does not support stateful models");
        OPENVINO_ASSERT(level->inputs().size() == m_template->inputs().size() &&
                            level->outputs().size() == m_template->outputs().size(),
                        "Pyramid customization must preserve input and output counts");
        for (std::size_t index = 0; index < level->inputs().size(); ++index) {
            OPENVINO_ASSERT(level->input(index).get_element_type() == m_template->input(index).get_element_type(),
                            "Pyramid customization must preserve input element types");
        }
        for (std::size_t index = 0; index < level->outputs().size(); ++index) {
            OPENVINO_ASSERT(level->output(index).get_element_type() == m_template->output(index).get_element_type(),
                            "Pyramid customization must preserve output element types");
        }
        for (const auto& axis : m_levels.axes()) {
            const auto& shape = level->input(axis.input).get_partial_shape();
            OPENVINO_ASSERT(shape.rank().is_static() &&
                                axis.axis < static_cast<std::size_t>(shape.rank().get_length()) &&
                                shape[axis.axis].is_static(),
                            "Pyramid level axis must be static and in range");
        }

        m_compiled.push_back(compile(level));
        OPENVINO_ASSERT(m_compiled.back().internal_model || m_compiled.back().public_model,
                        "Pyramid compile callback returned an empty model");
        OPENVINO_ASSERT(m_compiled.back().inputs().size() == level->inputs().size() &&
                            m_compiled.back().outputs().size() == level->outputs().size(),
                        "Pyramid compile callback changed the model ports");
        for (std::size_t index = 0; index < level->inputs().size(); ++index) {
            OPENVINO_ASSERT(m_compiled.back().inputs()[index].get_partial_shape() ==
                                level->input(index).get_partial_shape() &&
                                m_compiled.back().inputs()[index].get_element_type() ==
                                    level->input(index).get_element_type(),
                            "Pyramid compile callback changed an input port");
        }
        for (std::size_t index = 0; index < level->outputs().size(); ++index) {
            OPENVINO_ASSERT(m_compiled.back().outputs()[index].get_element_type() ==
                                level->output(index).get_element_type(),
                            "Pyramid compile callback changed an output element type");
        }
    }
}

const Levels& Pyramid::levels() const {
    return m_levels;
}

std::vector<ov::SoPtr<ov::ICompiledModel>> Pyramid::compiled_models() const {
    std::vector<ov::SoPtr<ov::ICompiledModel>> models;
    for (const auto& level : m_compiled) {
        if (level.internal_model) {
            models.push_back(level.internal_model);
        }
    }
    return models;
}

Pyramid::Request Pyramid::create_infer_request() const {
    return Request(m_request_owner, m_compiled.size());
}

std::vector<ov::ProfilingInfo> Pyramid::get_profiling_info(const Request& request) const {
    OPENVINO_ASSERT(request.m_owner == m_request_owner, "Pyramid request belongs to a different model");
    if (!request.m_has_selected) {
        return {};
    }
    const auto& internal = request.m_requests[request.m_selected];
    return internal ? internal->get_profiling_info()
                    : request.m_public_requests[request.m_selected].get_profiling_info();
}

std::vector<ov::Tensor> Pyramid::infer(const std::vector<ov::Tensor>& inputs) const {
    auto request = create_infer_request();
    return infer(inputs, request);
}

std::vector<ov::Tensor> Pyramid::infer(const std::vector<ov::Tensor>& inputs, Request& pyramid_request) const {
    OPENVINO_ASSERT(pyramid_request.m_owner == m_request_owner, "Pyramid request belongs to a different model");
    OPENVINO_ASSERT(inputs.size() == m_template->inputs().size(), "Incorrect pyramid input count");

    std::map<std::size_t, ov::PartialShape> shapes;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        OPENVINO_ASSERT(inputs[index], "Pyramid input tensor is empty");
        const auto& port = m_template->input(index);
        OPENVINO_ASSERT(inputs[index].get_element_type() == port.get_element_type(),
                        "Incorrect pyramid input element type");
        auto allowed = port.get_partial_shape();
        for (const auto& axis : m_levels.axes()) {
            if (axis.input == index) {
                allowed[axis.axis] = ov::Dimension::dynamic();
            }
        }
        OPENVINO_ASSERT(allowed.compatible(inputs[index].get_shape()), "Incorrect pyramid input shape");
        shapes.emplace(index, inputs[index].get_shape());
    }

    std::vector<std::size_t> fitting_levels;
    for (std::size_t level = 0; level < m_compiled.size(); ++level) {
        bool fits = true;
        for (std::size_t index = 0; fits && index < inputs.size(); ++index) {
            const auto& target = m_compiled[level].inputs()[index].get_partial_shape();
            const auto& actual = inputs[index].get_shape();
            if (target.rank().is_dynamic()) {
                continue;
            }
            if (static_cast<std::size_t>(target.rank().get_length()) != actual.size()) {
                fits = false;
                break;
            }
            for (std::size_t axis = 0; axis < actual.size(); ++axis) {
                const auto& dimension = target[axis];
                if (dimension.is_static() ? actual[axis] > static_cast<std::size_t>(dimension.get_length())
                                          : !dimension.compatible(actual[axis])) {
                    fits = false;
                    break;
                }
            }
        }
        if (fits) {
            fitting_levels.push_back(level);
        }
    }
    OPENVINO_ASSERT(!fitting_levels.empty(), "Pyramid input does not fit any level");

    const auto selected = m_callbacks.select_level ? m_callbacks.select_level(inputs, fitting_levels)
                                                   : fitting_levels.front();
    OPENVINO_ASSERT(std::find(fitting_levels.begin(), fitting_levels.end(), selected) != fitting_levels.end(),
                    "Pyramid dispatch callback selected a level that does not fit");

    std::vector<ov::PartialShape> output_shapes;
    if (m_callbacks.output_shapes) {
        output_shapes = m_callbacks.output_shapes(inputs);
        OPENVINO_ASSERT(output_shapes.size() == m_template->outputs().size(),
                        "Pyramid output shape callback returned an incorrect number of shapes");
    } else {
        auto actual_model = m_template->clone();
        actual_model->reshape(shapes);
        for (const auto& output : actual_model->outputs()) {
            output_shapes.push_back(output.get_partial_shape());
        }
    }

    auto& request = pyramid_request.m_requests[selected];
    auto& public_request = pyramid_request.m_public_requests[selected];
    const auto& compiled = m_compiled[selected];
    if (compiled.internal_model && !request) {
        request = compiled.internal_model->create_infer_request();
        OPENVINO_ASSERT(request, "Pyramid level returned an empty request");
    } else if (!compiled.internal_model && !public_request) {
        auto public_model = compiled.public_model;
        public_request = public_model.create_infer_request();
    }

    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto target = compiled.inputs()[index].get_partial_shape();
        auto target_shape = inputs[index].get_shape();
        if (target.rank().is_static()) {
            for (std::size_t axis = 0; axis < target_shape.size(); ++axis) {
                if (target[axis].is_static()) {
                    target_shape[axis] = static_cast<std::size_t>(target[axis].get_length());
                }
            }
        }
        auto prepared = m_callbacks.prepare_input ? m_callbacks.prepare_input(index, inputs, target_shape)
                                                  : pad_input(inputs[index], target_shape);
        OPENVINO_ASSERT(prepared && prepared.get_element_type() == inputs[index].get_element_type() &&
                            prepared.get_shape() == target_shape,
                        "Pyramid input callback returned an incompatible tensor");
        if (request) {
            request->set_tensor(compiled.inputs()[index], ov::get_tensor_impl(prepared));
        } else {
            public_request.set_input_tensor(index, prepared);
        }
    }

    if (request) {
        request->infer();
    } else {
        public_request.infer();
    }
    pyramid_request.m_selected = selected;
    pyramid_request.m_has_selected = true;

    std::vector<ov::Tensor> outputs;
    for (std::size_t index = 0; index < output_shapes.size(); ++index) {
        auto output = request ? ov::make_tensor(request->get_tensor(compiled.outputs()[index]))
                              : public_request.get_output_tensor(index);
        const auto& expected = output_shapes[index];
        outputs.push_back(m_callbacks.prepare_output ? m_callbacks.prepare_output(index, output, expected, inputs)
                                                     : crop_output(output, expected));
        OPENVINO_ASSERT(outputs.back() && outputs.back().get_element_type() == output.get_element_type() &&
                            expected.compatible(outputs.back().get_shape()),
                        "Pyramid output callback returned an incompatible tensor");
    }
    return outputs;
}

ov::Tensor Pyramid::pad_input(const ov::Tensor& input, const ov::Shape& target) {
    if (input.get_shape() == target) {
        return input;
    }
    OPENVINO_ASSERT(input.get_shape().size() == target.size(), "Pyramid input rank mismatch");
    for (std::size_t axis = 0; axis < target.size(); ++axis) {
        OPENVINO_ASSERT(input.get_shape()[axis] <= target[axis], "Pyramid input does not fit level");
    }
    OPENVINO_ASSERT(input.get_element_type() != ov::element::string,
                    "Pyramid string padding requires an input callback");
    OPENVINO_ASSERT(input.get_element_type().bitwidth() >= 8,
                    "Pyramid packed input padding requires an input callback");

    ov::Tensor padded(input.get_element_type(), target);
    if (padded.get_byte_size()) {
        std::memset(padded.data(), 0, padded.get_byte_size());
    }
    if (input.get_size()) {
        ov::Tensor view(padded, ov::Coordinate(target.size(), 0), ov::Coordinate(input.get_shape()));
        input.copy_to(view);
    }
    return padded;
}

ov::Tensor Pyramid::crop_output(const ov::Tensor& output, const ov::PartialShape& expected) {
    OPENVINO_ASSERT(expected.is_static(), "Pyramid output shape is dynamic; provide an output callback");
    const auto shape = expected.to_shape();
    OPENVINO_ASSERT(shape.size() == output.get_shape().size(), "Pyramid output rank mismatch");
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        OPENVINO_ASSERT(shape[axis] <= output.get_shape()[axis], "Pyramid output does not fit level");
    }

    ov::Tensor result(output.get_element_type(), shape);
    if (shape == output.get_shape()) {
        output.copy_to(result);
    } else if (result.get_size()) {
        OPENVINO_ASSERT(output.get_element_type().bitwidth() >= 8,
                        "Pyramid packed output cropping requires an output callback");
        ov::Tensor view(output, ov::Coordinate(shape.size(), 0), ov::Coordinate(shape));
        view.copy_to(result);
    }
    return result;
}

ov::SoPtr<ov::ICompiledModel> CompiledModel::create(const std::shared_ptr<ov::Model>& model,
                                                    const std::shared_ptr<const ov::IPlugin>& plugin,
                                                    std::vector<Axis> axes,
                                                    std::size_t step,
                                                    std::size_t maximum,
                                                    const Pyramid::InternalCompile& compile,
                                                    Callbacks callbacks) {
    auto dynamic_model = make_dynamic_model(model, axes);
    return {std::make_shared<CompiledModel>(dynamic_model,
                                            plugin,
                                            std::move(axes),
                                            step,
                                            maximum,
                                            compile,
                                            std::move(callbacks)),
            {}};
}

CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             std::vector<Axis> axes,
                             std::size_t step,
                             std::size_t maximum,
                             const Pyramid::InternalCompile& compile,
                             Callbacks callbacks)
    : ov::ICompiledModel(model, plugin),
      m_model(model),
      m_pyramid(model, std::move(axes), step, maximum, compile, Pyramid::InternalTag{}, std::move(callbacks)) {}

std::shared_ptr<ov::Model> CompiledModel::make_dynamic_model(const std::shared_ptr<ov::Model>& model,
                                                             const std::vector<Axis>& axes) {
    OPENVINO_ASSERT(model, "Pyramid requires a model");
    auto dynamic_model = model->clone();
    std::map<std::size_t, ov::PartialShape> shapes;
    for (const auto& axis : axes) {
        OPENVINO_ASSERT(axis.input < dynamic_model->inputs().size(), "Pyramid input index is out of range");
        auto result = shapes.emplace(axis.input, dynamic_model->input(axis.input).get_partial_shape());
        auto& shape = result.first->second;
        OPENVINO_ASSERT(shape.rank().is_static() && axis.axis < static_cast<std::size_t>(shape.rank().get_length()),
                        "Pyramid axis is out of range or input rank is dynamic");
        shape[axis.axis] = ov::Dimension::dynamic();
    }
    dynamic_model->reshape(shapes);
    return dynamic_model;
}

void CompiledModel::export_model(std::ostream&) const {
    OPENVINO_THROW("Pyramid compiled model export is not supported");
}

std::shared_ptr<const ov::Model> CompiledModel::get_runtime_model() const {
    return m_model;
}

void CompiledModel::set_property(const ov::AnyMap& properties) {
    for (const auto& model : m_pyramid.compiled_models()) {
        model->set_property(properties);
    }
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    return m_pyramid.compiled_models().front()->get_property(name);
}

void CompiledModel::release_memory() {
    for (const auto& model : m_pyramid.compiled_models()) {
        model->release_memory();
    }
}

std::vector<ov::SoPtr<ov::ICompiledModel>> CompiledModel::compiled_models() const {
    return m_pyramid.compiled_models();
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

InferRequest::InferRequest(const std::shared_ptr<const CompiledModel>& model)
    : ov::ISyncInferRequest(model),
      m_model(model),
      m_request(model->m_pyramid.create_infer_request()) {
    for (const auto& port_group : {std::make_pair(&get_inputs(), &m_inputs),
                                   std::make_pair(&get_outputs(), &m_outputs)}) {
        const auto& ports = *port_group.first;
        auto& tensors = *port_group.second;
        for (const auto& port : ports) {
            const auto& partial = port.get_partial_shape();
            ov::Shape shape;
            if (partial.rank().is_static()) {
                for (const auto& dimension : partial) {
                    shape.push_back(static_cast<std::size_t>(dimension.get_min_length()));
                }
            }
            tensors.emplace_back(ov::make_tensor(port.get_element_type(), shape), nullptr);
        }
    }
}

ov::SoPtr<ov::ITensor> InferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    auto found = find_port(port);
    OPENVINO_ASSERT(found.found(), "Cannot find pyramid tensor for port ", port);
    return found.is_input() ? m_inputs.at(found.idx) : m_outputs.at(found.idx);
}

void InferRequest::set_tensor(const ov::Output<const ov::Node>& port,
                              const ov::SoPtr<ov::ITensor>& tensor) {
    auto found = find_port(port);
    OPENVINO_ASSERT(found.found(), "Cannot find pyramid tensor for port ", port);
    check_tensor(port, tensor);
    (found.is_input() ? m_inputs : m_outputs).at(found.idx) = tensor;
}

void InferRequest::infer() {
    std::vector<ov::Tensor> inputs;
    inputs.reserve(get_inputs().size());
    for (const auto& port : get_inputs()) {
        inputs.push_back(ov::make_tensor(get_tensor(port)));
    }

    auto outputs = m_model->m_pyramid.infer(inputs, m_request);
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        auto target = get_tensor(get_outputs()[index]);
        OPENVINO_ASSERT(target, "Pyramid output tensor is empty");
        if (target->get_shape() != outputs[index].get_shape()) {
            target->set_shape(outputs[index].get_shape());
        }
        outputs[index].copy_to(ov::make_tensor(target));
    }
}

std::vector<ov::SoPtr<ov::IVariableState>> InferRequest::query_state() const {
    return {};
}

std::vector<ov::ProfilingInfo> InferRequest::get_profiling_info() const {
    return m_model->m_pyramid.get_profiling_info(m_request);
}

void InferRequest::check_tensors() const {
    for (const auto& port : get_inputs()) {
        check_tensor(port, get_tensor(port));
    }
    for (const auto& port : get_outputs()) {
        check_tensor(port, get_tensor(port));
    }
}

void configure(ov::npuw::v1::subgraphs::CompiledPipeline& pipeline, Configuration configuration) {
    OPENVINO_ASSERT(!pipeline.context.contains<Configuration>(), "Pyramid is already configured");
    pipeline.context.put(std::move(configuration));
}

void attach(ov::npuw::v1::subgraphs::CompiledPipeline& pipeline,
            const std::shared_ptr<const ov::IPlugin>& plugin,
            std::vector<Axis> axes,
            std::size_t step,
            std::size_t maximum,
            Callbacks callbacks) {
    OPENVINO_ASSERT(!pipeline.compile_executor, "Pyramid cannot replace an existing compile executor");
    pipeline.compile_executor = [plugin, axes = std::move(axes), step, maximum, callbacks = std::move(callbacks)](
                                    ov::npuw::v1::subgraphs::CompileContext& context) {
        std::size_t index = 0;
        Pyramid::InternalCompile compile = [&](const std::shared_ptr<ov::Model>& model) {
            return context.compile_model(model, "/pyramid_" + std::to_string(index++), context.devices);
        };
        context.compiled_model = CompiledModel::create(context.model, plugin, axes, step, maximum, compile, callbacks);
    };
}

}  // namespace ov::npuw::pyramid
