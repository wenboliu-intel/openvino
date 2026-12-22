#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "npu_session.hpp"

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void compare(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& label) {
    require(actual.size() == NpuSession::vocabulary() && actual.size() == expected.size(), label + ": logits size");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        require(std::isfinite(actual[index]) && std::isfinite(expected[index]), label + ": nonfinite logits");
        require(actual[index] == expected[index], label + ": logits differ at " + std::to_string(index));
    }
}

std::vector<float> evaluate(NpuSession& session,
                            const std::vector<std::int32_t>& tokens,
                            const std::filesystem::path& trace) {
    session.captureNext(trace);
    return session.evaluate(tokens, session.position());
}

void reject_input(NpuSession& session, const std::vector<std::int32_t>& tokens, std::uint32_t position) {
    const auto launches = session.launches();
    const auto previous_position = session.position();
    bool rejected = false;
    try {
        session.evaluate(tokens, position);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "invalid input was accepted");
    require(session.launches() == launches, "invalid input submitted device work");
    require(session.position() == previous_position, "invalid input advanced state");
}

void save_logits(const std::filesystem::path& path, const std::vector<float>& logits) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(logits.data()),
                 static_cast<std::streamsize>(logits.size() * sizeof(float)));
    stream.close();
    require(!stream.fail(), "failed to save logits: " + path.string());
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: dsl_session_test WEIGHTS TRACE_DIRECTORY");
        require(NpuSession::capacity() >= 4 && NpuSession::vocabulary() > 14, "incompatible test package");
        const auto run_id = std::chrono::system_clock::now().time_since_epoch().count();
        const auto traces = std::filesystem::path(argv[2]) / ("run_" + std::to_string(run_id));
        require(std::filesystem::create_directories(traces), "refusing existing run directory");
        NpuSession first(argv[1]);
        const auto reference_first = evaluate(first, {1, 2, 3}, traces / "reference_first.json");
        save_logits(traces / "reference_first.f32", reference_first);
        require(first.position() == 3, "prefill did not advance position");
        first.reset();
        require(first.position() == 0, "reset did not clear position");
        const auto reference_second = evaluate(first, {11, 12, 13}, traces / "reference_second.json");
        save_logits(traces / "reference_second.f32", reference_second);
        require(reference_first != reference_second, "test sequences must distinguish state contamination");
        first.reset();

        NpuSession second(argv[1]);
        evaluate(first, {1, 2}, traces / "first_prefix.json");
        evaluate(second, {11}, traces / "second_prefix.json");
        compare(evaluate(first, {3}, traces / "first_suffix.json"), reference_first, "first interleaved request");
        compare(evaluate(second, {12, 13}, traces / "second_suffix.json"),
                reference_second,
                "second interleaved request");

        first.reset();
        require(second.position() == 3, "reset affected the other request");
        compare(evaluate(first, {11, 12, 13}, traces / "reset_replay.json"), reference_second, "dirty-state reset");
        const auto continuation = evaluate(first, {14}, traces / "reference_continuation.json");
        save_logits(traces / "reference_continuation.f32", continuation);
        compare(evaluate(second, {14}, traces / "isolated_continuation.json"), continuation, "isolated continuation");

        reject_input(first, {}, first.position());
        reject_input(first, {1}, first.position() + 1);
        reject_input(first, {-1}, first.position());
        reject_input(first, {static_cast<std::int32_t>(NpuSession::vocabulary())}, first.position());
        reject_input(first, std::vector<std::int32_t>(NpuSession::capacity() + 1, 1), first.position());

        std::cout << "PASS: all-logit split-append, reset, interleaved session isolation and five invalid inputs\n"
                  << "model_id=" << NpuSession::modelId() << "\n"
                  << "launches=" << first.launches() + second.launches() << "\n"
                  << "traces=" << traces.string() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
}