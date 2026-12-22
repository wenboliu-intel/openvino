#pragma once

#include "openvino/runtime/icompiled_model.hpp"

namespace intel_npu::dsl {

std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                  const std::shared_ptr<const ov::IPlugin>& plugin,
                                                  const ov::AnyMap& properties,
                                                  const std::string& architecture);

}