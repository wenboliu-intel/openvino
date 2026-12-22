#include "compiled_model.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "npu_session.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "package.hpp"

namespace intel_npu::dsl {
namespace {

class InferRequest final : public ov::ISyncInferRequest {
public:
    InferRequest(const std::shared_ptr<const ov::ICompiledModel>& model, std::shared_ptr<const Package> package)
        : ov::ISyncInferRequest(model),
          m_package(std::move(package)),
          m_session(m_package->weights_directory()) {
        allocate_tensor(get_inputs().at(0), [](ov::SoPtr<ov::ITensor>& tensor) {
            tensor = ov::make_tensor(ov::element::i64, ov::Shape{1, 1});
        });
        allocate_tensor(get_outputs().at(0), [](ov::SoPtr<ov::ITensor>& tensor) {
            tensor = ov::make_tensor(ov::element::f32, ov::Shape{1, 1, NpuSession::vocabulary()});
        });
    }

    void infer() override {
        check_tensors();
        const auto input = get_tensor(get_inputs().at(0));
        const auto output = get_tensor(get_outputs().at(0));
        const auto& shape = input->get_shape();
        OPENVINO_ASSERT(input->get_element_type() == ov::element::i64 && shape.size() == 2 && shape[0] == 1 &&
                            shape[1] > 0 && shape[1] <= NpuSession::capacity(),
                        "DSL requires i64 input_ids with shape [1, 1..capacity]");
        OPENVINO_ASSERT(input->is_continuous() && output->is_continuous(), "DSL requires contiguous host tensors");
        OPENVINO_ASSERT(output->get_element_type() == ov::element::f32 &&
                            output->get_shape() == ov::Shape({1, 1, NpuSession::vocabulary()}),
                        "DSL requires f32 final-token logits");
        const auto* ids = static_cast<const std::int64_t*>(input->data(ov::element::i64));
        auto* logits = static_cast<float*>(output->data(ov::element::f32));
        std::vector<std::int32_t> tokens;
        tokens.reserve(shape[1]);
        for (std::size_t index = 0; index < shape[1]; ++index) {
            OPENVINO_ASSERT(ids[index] >= 0 && ids[index] < NpuSession::vocabulary(), "DSL token outside vocabulary");
            tokens.push_back(static_cast<std::int32_t>(ids[index]));
        }
        m_session.reset();
        const auto& result = m_session.evaluate(tokens, 0);
        std::copy(result.begin(), result.end(), logits);
    }

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }

    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

    void set_tensors_impl(const ov::Output<const ov::Node>, const std::vector<ov::SoPtr<ov::ITensor>>&) override {
        OPENVINO_THROW("DSL batched tensor lists are unsupported");
    }

private:
    std::shared_ptr<const Package> m_package;
    NpuSession m_session;
};

class CompiledModel final : public ov::ICompiledModel {
public:
    CompiledModel(const std::shared_ptr<const ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  std::shared_ptr<const Package> package)
        : ov::ICompiledModel(model, plugin),
          m_model(model->clone()),
          m_package(std::move(package)) {}

    void export_model(std::ostream&) const override {
        OPENVINO_THROW("DSL model export and caching are unsupported in this PoC");
    }

    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model->clone();
    }

    void set_property(const ov::AnyMap&) override {
        OPENVINO_THROW("DSL compiled-model properties are read-only");
    }

    ov::Any get_property(const std::string& name) const override {
        if (name == ov::supported_properties.name()) {
            return std::vector<ov::PropertyName>{ov::supported_properties,
                                                 ov::model_name,
                                                 ov::execution_devices,
                                                 ov::loaded_from_cache,
                                                 ov::optimal_number_of_infer_requests};
        }
        if (name == ov::model_name.name()) {
            return m_model->get_friendly_name();
        }
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{"NPU"};
        }
        if (name == ov::loaded_from_cache.name()) {
            return false;
        }
        if (name == ov::optimal_number_of_infer_requests.name()) {
            return 1u;
        }
        OPENVINO_THROW("Unsupported DSL compiled-model property: ", name);
    }

protected:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<InferRequest>(shared_from_this(), m_package);
    }

private:
    std::shared_ptr<const ov::Model> m_model;
    std::shared_ptr<const Package> m_package;
};

}  // namespace

std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                  const std::shared_ptr<const ov::IPlugin>& plugin,
                                                  const ov::AnyMap& properties,
                                                  const std::string& architecture) {
    OPENVINO_ASSERT(properties.size() == 1 && properties.count("NPU_DSL_PACKAGE"),
                    "DSL PoC only accepts NPU_DSL_PACKAGE; caching and other compilation options are unsupported");
    OPENVINO_ASSERT(architecture == "5010", "DSL PoC requires NPU 5010, got ", architecture);
    OPENVINO_ASSERT(model && model->inputs().size() == 1 && model->outputs().size() == 1 &&
                        model->get_variables().empty() && model->get_sinks().empty(),
                    "DSL PoC requires the verified stateless final-logit graph");
    OPENVINO_ASSERT(model->input().get_element_type() == ov::element::i64 &&
                        model->output().get_element_type() == ov::element::f32 &&
                        model->output().get_partial_shape() == ov::PartialShape({1, 1, NpuSession::vocabulary()}),
                    "DSL graph tensor contract mismatch");
    const auto path = properties.at("NPU_DSL_PACKAGE").as<std::string>();
    OPENVINO_ASSERT(!path.empty(), "NPU_DSL_PACKAGE must not be empty");
    auto package = std::make_shared<Package>(std::filesystem::path(std::u8string(path.begin(), path.end())));
    package->validate_model(model);
    return std::make_shared<CompiledModel>(model, plugin, std::move(package));
}

}  // namespace intel_npu::dsl