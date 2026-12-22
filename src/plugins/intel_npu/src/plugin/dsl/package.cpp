#include "package.hpp"

#include <Windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <streambuf>
#include <vector>

#include "npu_session.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "package_config.hpp"

namespace intel_npu::dsl {
namespace {

class HashBuffer final : public std::streambuf {
public:
    HashBuffer() {
        OPENVINO_ASSERT(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &m_hash, nullptr, 0, nullptr, 0, 0) >= 0,
                        "Cannot create DSL SHA-256 hash");
    }
    ~HashBuffer() override {
        BCryptDestroyHash(m_hash);
    }
    std::string finish() {
        std::array<unsigned char, 32> digest{};
        OPENVINO_ASSERT(BCryptFinishHash(m_hash, digest.data(), static_cast<ULONG>(digest.size()), 0) >= 0,
                        "Cannot finish DSL SHA-256 hash");
        std::ostringstream text;
        for (const auto value : digest) {
            text << std::hex << std::setfill('0') << std::setw(2) << static_cast<unsigned>(value);
        }
        return text.str();
    }

protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        OPENVINO_ASSERT(count >= 0 && count <= std::numeric_limits<std::streamoff>::max() - m_position,
                        "DSL hash stream size overflow");
        auto remaining = count;
        while (remaining > 0) {
            const auto chunk = static_cast<ULONG>(std::min<std::streamsize>(remaining, 1 << 20));
            OPENVINO_ASSERT(
                BCryptHashData(m_hash, reinterpret_cast<unsigned char*>(const_cast<char*>(data)), chunk, 0) >= 0,
                "Cannot hash DSL data");
            remaining -= chunk;
            data += chunk;
        }
        m_position += count;
        return count;
    }
    int_type overflow(int_type value) override {
        if (traits_type::eq_int_type(value, traits_type::eof())) {
            return traits_type::not_eof(value);
        }
        const auto byte = traits_type::to_char_type(value);
        xsputn(&byte, 1);
        return value;
    }
    pos_type seekoff(off_type offset, std::ios_base::seekdir direction, std::ios_base::openmode) override {
        return direction == std::ios_base::cur && offset == 0 ? pos_type(m_position) : pos_type(off_type(-1));
    }

private:
    BCRYPT_HASH_HANDLE m_hash = nullptr;
    std::streamoff m_position = 0;
};

class ReadLock {
public:
    ReadLock(const std::filesystem::path& path, bool directory) {
        m_handle = CreateFileW(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT | (directory ? FILE_FLAG_BACKUP_SEMANTICS : FILE_FLAG_SEQUENTIAL_SCAN),
            nullptr);
        OPENVINO_ASSERT(m_handle != INVALID_HANDLE_VALUE, "Cannot read-lock DSL package path: ", path.string());
        BY_HANDLE_FILE_INFORMATION info{};
        const auto valid = GetFileInformationByHandle(m_handle, &info) &&
                           !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
                           bool(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == directory;
        if (!valid) {
            CloseHandle(m_handle);
            m_handle = INVALID_HANDLE_VALUE;
            OPENVINO_THROW("Invalid or redirected DSL package path: ", path.string());
        }
    }
    ~ReadLock() {
        if (m_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(m_handle);
        }
    }
    ReadLock(const ReadLock&) = delete;
    ReadLock& operator=(const ReadLock&) = delete;

    std::string digest() const {
        HashBuffer hash;
        std::ostream stream(&hash);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        std::vector<char> buffer(1 << 20);
        for (;;) {
            DWORD count = 0;
            OPENVINO_ASSERT(ReadFile(m_handle, buffer.data(), static_cast<DWORD>(buffer.size()), &count, nullptr),
                            "Cannot read DSL package artifact");
            if (count == 0) {
                break;
            }
            stream.write(buffer.data(), count);
        }
        return hash.finish();
    }

private:
    HANDLE m_handle = INVALID_HANDLE_VALUE;
};

std::pair<std::string, std::string> graph_digest(const std::shared_ptr<const ov::Model>& model) {
    HashBuffer xml_hash;
    HashBuffer weights_hash;
    std::ostream xml(&xml_hash);
    std::ostream weights(&weights_hash);
    xml.exceptions(std::ios::badbit | std::ios::failbit);
    weights.exceptions(std::ios::badbit | std::ios::failbit);
    ov::pass::Serialize serializer(xml, weights);
    serializer.run_on_model(model->clone());
    return {xml_hash.finish(), weights_hash.finish()};
}

}  // namespace

struct Package::Impl {
    std::filesystem::path root;
    std::vector<std::unique_ptr<ReadLock>> locks;
};

Package::Package(const std::filesystem::path& root) : m_impl(std::make_shared<Impl>()) {
    m_impl->root = std::filesystem::absolute(root);
    for (const auto& directory : {"", "generated", "weights", "ov_reference"}) {
        m_impl->locks.push_back(std::make_unique<ReadLock>(m_impl->root / directory, true));
    }
    std::set<std::string> expected;
    for (const auto& artifact : package_config::artifacts) {
        const std::string name = artifact.name;
        expected.insert(name);
        auto lock = std::make_unique<ReadLock>(m_impl->root / name, false);
        OPENVINO_ASSERT(lock->digest() == artifact.sha256, "DSL artifact SHA-256 mismatch: ", name);
        m_impl->locks.push_back(std::move(lock));
    }
    for (const auto& directory : {"generated", "weights"}) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(m_impl->root / directory)) {
            OPENVINO_ASSERT(!entry.is_symlink(), "Redirected DSL package entry");
            if (entry.is_regular_file()) {
                const auto name = entry.path().lexically_relative(m_impl->root).generic_string();
                OPENVINO_ASSERT(expected.count(name), "Unexpected DSL artifact: ", name);
            }
        }
    }
    OPENVINO_ASSERT(std::string(NpuSession::modelId()) == package_config::model_id,
                    "DSL compiled ABI model-ID mismatch");
}

void Package::validate_model(const std::shared_ptr<const ov::Model>& model) const {
    ov::Core core;
    const auto reference = core.read_model((m_impl->root / "ov_reference/model.xml").string());
    OPENVINO_ASSERT(graph_digest(model) == graph_digest(reference),
                    "DSL graph/weights do not match the verified OV reference");
}

std::filesystem::path Package::weights_directory() const {
    return m_impl->root / "weights";
}

}  // namespace intel_npu::dsl