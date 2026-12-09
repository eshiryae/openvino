#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../subgraph_pipeline.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/so_ptr.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::npuw::pyramid {

struct Axis {
    std::size_t input;
    std::size_t axis;
};

class Levels {
public:
    using Customize = std::function<void(const std::shared_ptr<ov::Model>&, std::size_t)>;
    using CustomizeShapes = std::function<void(std::size_t, std::map<std::size_t, ov::PartialShape>&)>;

    Levels(const std::shared_ptr<ov::Model>& model,
           std::vector<Axis> axes,
           std::size_t step,
           std::size_t maximum,
           const Customize& customize = {},
           const CustomizeShapes& customize_shapes = {});

    const std::vector<std::size_t>& sizes() const;
    const std::vector<std::shared_ptr<ov::Model>>& models() const;
    const std::vector<Axis>& axes() const;
    std::size_t select(std::size_t size) const;

private:
    std::vector<Axis> m_axes;
    std::vector<std::size_t> m_sizes;
    std::vector<std::shared_ptr<ov::Model>> m_models;
};

struct Callbacks {
    Levels::Customize customize_model;
    Levels::CustomizeShapes customize_shapes;
    std::function<std::vector<ov::PartialShape>(const std::vector<ov::Tensor>&)> output_shapes;
    std::function<std::size_t(const std::vector<ov::Tensor>&, const std::vector<std::size_t>&)> select_level;
    std::function<ov::Tensor(std::size_t, const std::vector<ov::Tensor>&, const ov::Shape&)> prepare_input;
    std::function<ov::Tensor(std::size_t, const ov::Tensor&, const ov::PartialShape&, const std::vector<ov::Tensor>&)>
        prepare_output;
};

class Pyramid {
    struct CompiledLevel {
        ov::CompiledModel public_model;
        ov::SoPtr<ov::ICompiledModel> internal_model;

        const std::vector<ov::Output<const ov::Node>>& inputs() const;
        const std::vector<ov::Output<const ov::Node>>& outputs() const;
    };

public:
    using Compile = std::function<ov::CompiledModel(const std::shared_ptr<ov::Model>&)>;
    using InternalCompile = std::function<ov::SoPtr<ov::ICompiledModel>(const std::shared_ptr<ov::Model>&)>;
    struct InternalTag {};

    class Request {
    public:
        Request(const Request&) = delete;
        Request& operator=(const Request&) = delete;
        Request(Request&&) = default;
        Request& operator=(Request&&) = default;

    private:
        friend class Pyramid;
        Request(const std::shared_ptr<const int>& owner, std::size_t count);

        std::shared_ptr<const int> m_owner;
        std::vector<std::shared_ptr<ov::IAsyncInferRequest>> m_requests;
        std::vector<ov::InferRequest> m_public_requests;
        std::size_t m_selected = 0;
        bool m_has_selected = false;
    };

    Pyramid(const std::shared_ptr<ov::Model>& model,
            std::vector<Axis> axes,
            std::size_t step,
            std::size_t maximum,
            const Compile& compile,
            Callbacks callbacks = {});

    Pyramid(const std::shared_ptr<ov::Model>& model,
            std::vector<Axis> axes,
            std::size_t step,
            std::size_t maximum,
            const InternalCompile& compile,
            InternalTag,
            Callbacks callbacks = {});

private:
    Pyramid(const std::shared_ptr<ov::Model>& model,
            std::vector<Axis> axes,
            std::size_t step,
            std::size_t maximum,
            const std::function<CompiledLevel(const std::shared_ptr<ov::Model>&)>& compile,
            Callbacks callbacks);

public:
    const Levels& levels() const;
    std::vector<ov::SoPtr<ov::ICompiledModel>> compiled_models() const;
    Request create_infer_request() const;
    std::vector<ov::ProfilingInfo> get_profiling_info(const Request& request) const;
    std::vector<ov::Tensor> infer(const std::vector<ov::Tensor>& inputs) const;
    std::vector<ov::Tensor> infer(const std::vector<ov::Tensor>& inputs, Request& pyramid_request) const;

private:
    static ov::Tensor pad_input(const ov::Tensor& input, const ov::Shape& target);
    static ov::Tensor crop_output(const ov::Tensor& output, const ov::PartialShape& expected);

    std::shared_ptr<ov::Model> m_template;
    Levels m_levels;
    Callbacks m_callbacks;
    std::vector<CompiledLevel> m_compiled;
    std::shared_ptr<const int> m_request_owner = std::make_shared<const int>(0);
};

class InferRequest;

class CompiledModel final : public ov::ICompiledModel {
public:
    static ov::SoPtr<ov::ICompiledModel> create(const std::shared_ptr<ov::Model>& model,
                                                const std::shared_ptr<const ov::IPlugin>& plugin,
                                                std::vector<Axis> axes,
                                                std::size_t step,
                                                std::size_t maximum,
                                                const Pyramid::InternalCompile& compile,
                                                Callbacks callbacks = {});

    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  std::vector<Axis> axes,
                  std::size_t step,
                  std::size_t maximum,
                  const Pyramid::InternalCompile& compile,
                  Callbacks callbacks);

    void export_model(std::ostream&) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;
    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;
    void release_memory() override;
    std::vector<ov::SoPtr<ov::ICompiledModel>> compiled_models() const;
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

private:
    friend class InferRequest;

    static std::shared_ptr<ov::Model> make_dynamic_model(const std::shared_ptr<ov::Model>& model,
                                                          const std::vector<Axis>& axes);

    std::shared_ptr<ov::Model> m_model;
    Pyramid m_pyramid;
};

class InferRequest final : public ov::ISyncInferRequest {
public:
    explicit InferRequest(const std::shared_ptr<const CompiledModel>& model);

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    void infer() override;
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;
    void check_tensors() const override;

private:
    std::shared_ptr<const CompiledModel> m_model;
    Pyramid::Request m_request;
    std::vector<ov::SoPtr<ov::ITensor>> m_inputs;
    std::vector<ov::SoPtr<ov::ITensor>> m_outputs;
};

struct Configuration {
    std::vector<Axis> axes;
    std::size_t step;
    std::size_t maximum;
    Callbacks callbacks;
};

void configure(ov::npuw::v1::subgraphs::CompiledPipeline& pipeline, Configuration configuration);

void attach(ov::npuw::v1::subgraphs::CompiledPipeline& pipeline,
            const std::shared_ptr<const ov::IPlugin>& plugin,
            std::vector<Axis> axes,
            std::size_t step,
            std::size_t maximum,
            Callbacks callbacks = {});

}  // namespace ov::npuw::pyramid