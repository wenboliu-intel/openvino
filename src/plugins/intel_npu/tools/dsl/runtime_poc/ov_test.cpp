#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/openvino.hpp"

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void rejects(const std::function<void()>& action, const std::string& diagnostic) {
    try {
        action();
    } catch (const std::exception& error) {
        require(std::string(error.what()).find(diagnostic) != std::string::npos,
                "unexpected rejection: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("expected rejection: " + diagnostic);
}

void set_tokens(ov::InferRequest& request, const std::vector<std::int64_t>& tokens) {
    ov::Tensor input(ov::element::i64, {1, tokens.size()});
    std::copy(tokens.begin(), tokens.end(), input.data<std::int64_t>());
    request.set_input_tensor(input);
}

void compare(ov::InferRequest& request, const std::filesystem::path& expected_path) {
    const auto tensor = request.get_output_tensor();
    require(tensor.get_element_type() == ov::element::f32 && tensor.get_shape() == ov::Shape({1, 1, 151936}),
            "unexpected OV logits contract");
    require(std::filesystem::file_size(expected_path) == tensor.get_byte_size(), "reference logits size mismatch");
    std::vector<float> expected(tensor.get_size());
    std::ifstream stream(expected_path, std::ios::binary);
    stream.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(tensor.get_byte_size()));
    require(bool(stream), "cannot read reference logits");
    const auto* actual = tensor.data<const float>();
    for (std::size_t index = 0; index < expected.size(); ++index) {
        require(std::isfinite(actual[index]) && actual[index] == expected[index],
                "OV/DSL logits mismatch at " + std::to_string(index));
    }
}

void default_route() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2});
    auto relu = std::make_shared<ov::op::v0::Relu>(input);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input});
    ov::Core core;
    auto compiled = core.compile_model(model, "NPU");
    auto request = compiled.create_infer_request();
    request.get_input_tensor().data<float>()[0] = -1;
    request.get_input_tensor().data<float>()[1] = 2;
    request.infer();
    const auto* result = request.get_output_tensor().data<const float>();
    require(result[0] == 0 && result[1] == 2, "default NPU route output mismatch");
    std::cout << "PASS: default NPU route without DSL properties\n";
}

void benchmark(const std::string& route,
               const std::filesystem::path& package,
               std::size_t prompt_length,
               std::size_t generated_tokens,
               std::size_t repetitions) {
    require(route == "native" || route == "native-static" || route == "dsl", "unknown benchmark route");
    require(prompt_length > 0 && generated_tokens > 0 && prompt_length <= 2048 &&
                generated_tokens <= 2049 - prompt_length && repetitions > 0 && repetitions <= 100,
            "invalid benchmark dimensions");
    using Clock = std::chrono::steady_clock;
    const auto milliseconds = [](Clock::duration duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
    };
    ov::Core core;
    auto model = core.read_model((package / "ov_reference/model.xml").string());
    ov::AnyMap options;
    if (route == "dsl") {
        options["NPU_DSL_PACKAGE"] = package.string();
    }
    std::vector<ov::InferRequest> requests;
    double compile_ms = 0;
    double request_ms = 0;
    const auto request_count = route == "native-static" ? generated_tokens : 1;
    for (std::size_t step = 0; step < request_count; ++step) {
        auto graph = model->clone();
        if (route == "native-static") {
            graph->reshape(ov::PartialShape{1, static_cast<std::int64_t>(prompt_length + step)});
        }
        const auto start = Clock::now();
        auto compiled = core.compile_model(graph, "NPU", options);
        compile_ms += milliseconds(Clock::now() - start);
        const auto request_start = Clock::now();
        requests.push_back(compiled.create_infer_request());
        request_ms += milliseconds(Clock::now() - request_start);
        require(requests.back().query_state().empty(), "benchmark requires a stateless graph");
    }
    constexpr std::size_t warmup_rounds = 3;
    std::cout << std::setprecision(12) << "# route=" << route << ",compile_ms=" << compile_ms
              << ",request_ms=" << request_ms << ",warmup_rounds=" << warmup_rounds
              << ",measured_rounds=" << repetitions << std::endl;
    std::cout << "route,round,phase,input_tokens,infer_ms,step_ms,token_id" << std::endl;
    for (std::size_t round = 0; round < repetitions + warmup_rounds; ++round) {
        std::vector<std::int64_t> tokens(prompt_length);
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            tokens[index] = static_cast<std::int64_t>(11 + index % 97);
        }
        for (std::size_t step = 0; step < generated_tokens; ++step) {
            auto& request = requests[route == "native-static" ? step : 0];
            const auto start = Clock::now();
            set_tokens(request, tokens);
            const auto infer_start = Clock::now();
            request.infer();
            const auto infer_end = Clock::now();
            const auto output = request.get_output_tensor();
            require(output.get_element_type() == ov::element::f32 && output.get_shape() == ov::Shape{1, 1, 151936},
                    "unexpected benchmark output contract");
            const auto* logits = output.data<const float>();
            require(std::all_of(logits, logits + output.get_size(), [](float value) { return std::isfinite(value); }),
                    "nonfinite benchmark logits");
            const auto token = static_cast<std::int64_t>(std::max_element(logits, logits + output.get_size()) - logits);
            const auto end = Clock::now();
            std::cout << route << ',' << round << ',' << (step == 0 ? "prefill" : "generation_recompute") << ','
                      << tokens.size() << ',' << milliseconds(infer_end - infer_start) << ','
                      << milliseconds(end - start) << ',' << token << std::endl;
            tokens.push_back(token);
        }
    }
}

void dsl_route(const std::filesystem::path& package,
               const std::filesystem::path& golden,
               const std::filesystem::path& work) {
    ov::Core core;
    const ov::AnyMap options{{"NPU_DSL_PACKAGE", package.string()}};
    auto model = core.read_model((package / "ov_reference/model.xml").string());
    const auto fake_input =
        std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, ov::Dimension(1, 2048)});
    const auto fake_output = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 151936}, {0});
    const auto fake_model = std::make_shared<ov::Model>(ov::OutputVector{fake_output}, ov::ParameterVector{fake_input});
    rejects(
        [&] {
            core.compile_model(fake_model, "NPU", options);
        },
        "graph/weights do not match");
    auto masked_model = fake_model->clone();
    masked_model->add_parameters({std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1})});
    rejects(
        [&] {
            core.compile_model(masked_model, "NPU", options);
        },
        "verified stateless final-logit graph");
    const auto full_logits = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 151936}, {0});
    const auto full_output_model =
        std::make_shared<ov::Model>(ov::OutputVector{full_logits}, ov::ParameterVector{fake_input});
    rejects(
        [&] {
            core.compile_model(full_output_model, "NPU", options);
        },
        "tensor contract mismatch");
    rejects(
        [&] {
            core.compile_model(model, "NPU", {{"NPU_DSL_PACKAGE", std::string()}});
        },
        "NPU_DSL_PACKAGE must not be empty");
    auto conflict = options;
    conflict["NPU_USE_NPUW"] = true;
    rejects(
        [&] {
            core.compile_model(model, "NPU", conflict);
        },
        "only accepts NPU_DSL_PACKAGE");
    std::istringstream blob("not a compiled model");
    rejects(
        [&] {
            core.import_model(blob, "NPU", options);
        },
        "DSL import and caching are unsupported");
    auto caching = options;
    caching[ov::cache_dir.name()] = (work / "unsupported_cache").string();
    rejects(
        [&] {
            core.compile_model(model, "NPU", caching);
        },
        "only accepts NPU_DSL_PACKAGE");

    const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
    const auto fixture = work / ("bad_package_" + std::to_string(stamp));
    require(!std::filesystem::exists(fixture), "refusing existing negative fixture");
    std::filesystem::copy(package,
                          fixture,
                          std::filesystem::copy_options::recursive | std::filesystem::copy_options::create_hard_links);
    const auto damaged = fixture / "weights/layer_00.bin";
    std::filesystem::remove(damaged);
    {
        std::ofstream stream(damaged, std::ios::binary);
        stream << "changed weight bytes";
        require(bool(stream), "cannot create changed-weight fixture");
    }
    rejects(
        [&] {
            core.compile_model(model, "NPU", {{"NPU_DSL_PACKAGE", fixture.string()}});
        },
        "artifact SHA-256 mismatch: weights/layer_00.bin");
    std::filesystem::remove_all(fixture);

    auto compiled = core.compile_model(model, "NPU", options);
    auto first = compiled.create_infer_request();
    auto second = compiled.create_infer_request();
    require(first.query_state().empty() && second.query_state().empty(), "stateless model exposed hidden state");
    set_tokens(first, {1, 2, 3});
    first.infer();
    compare(first, golden / "reference_first.f32");
    set_tokens(second, {11, 12, 13});
    second.infer();
    compare(second, golden / "reference_second.f32");
    set_tokens(first, {11, 12, 13, 14});
    first.infer();
    compare(first, golden / "reference_continuation.f32");
    compare(second, golden / "reference_second.f32");
    set_tokens(first, {1, 2, 3});
    first.start_async();
    first.wait();
    compare(first, golden / "reference_first.f32");
    set_tokens(first, {-1});
    rejects(
        [&] {
            first.infer();
        },
        "token outside vocabulary");
    compare(first, golden / "reference_first.f32");
    std::ostringstream exported;
    rejects(
        [&] {
            compiled.export_model(exported);
        },
        "export and caching are unsupported");
    std::cout << "PASS: public OV DSL dispatch, sync/async logits, stateless replay, isolation and negative fixtures\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "default") {
            default_route();
        } else if (argc == 7 && std::string(argv[1]) == "benchmark") {
            benchmark(argv[2], argv[3], std::stoul(argv[4]), std::stoul(argv[5]), std::stoul(argv[6]));
        } else {
            require(argc == 4,
                    "usage: ov_npu_dsl_test default | PACKAGE GOLDEN_LOGITS WORK_DIRECTORY | "
                    "benchmark native|native-static|dsl PACKAGE PROMPT_TOKENS GENERATED_TOKENS REPETITIONS");
            dsl_route(argv[1], argv[2], argv[3]);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
}