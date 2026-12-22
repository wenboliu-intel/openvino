#pragma once

#include <filesystem>
#include <memory>

#include "openvino/core/model.hpp"

namespace intel_npu::dsl {

class Package {
public:
    explicit Package(const std::filesystem::path& root);
    void validate_model(const std::shared_ptr<const ov::Model>& model) const;
    std::filesystem::path weights_directory() const;

private:
    struct Impl;
    std::shared_ptr<Impl> m_impl;
};

}  // namespace intel_npu::dsl