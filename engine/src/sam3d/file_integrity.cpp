#include "sam3d/file_integrity.hpp"

#include <openssl/evp.h>

#include <array>
#include <cctype>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace sam3d
{
    namespace
    {
        using DigestContext = std::unique_ptr<
            EVP_MD_CTX,
            decltype(&EVP_MD_CTX_free)
        >;

        std::string normalize_hash(const std::string& hash)
        {
            if (hash.size() != 64)
                throw std::invalid_argument("SHA-256 must contain 64 hex characters");

            std::string result;
            result.reserve(hash.size());

            for (const unsigned char character : hash)
            {
                if (!std::isxdigit(character))
                    throw std::invalid_argument("SHA-256 contains a non-hex character");

                result.push_back(static_cast<char>(std::tolower(character)));
            }

            return result;
        }
    }

    std::string sha256_file(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open file for hashing: " + path.string());

        DigestContext context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!context)
            throw std::runtime_error("Failed to allocate OpenSSL digest context");

        if (EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("Failed to initialize SHA-256");

        std::vector<char> buffer(1024 * 1024);
        while (file)
        {
            file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const auto count = file.gcount();
            if (count > 0 &&
                EVP_DigestUpdate(
                    context.get(), buffer.data(), static_cast<std::size_t>(count)
                ) != 1)
            {
                throw std::runtime_error("Failed to update SHA-256 digest");
            }
        }

        if (!file.eof())
            throw std::runtime_error("Error while reading file for hashing: " + path.string());

        std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
        unsigned int digest_length = 0;

        if (EVP_DigestFinal_ex(context.get(), digest.data(), &digest_length) != 1)
            throw std::runtime_error("Failed to finalize SHA-256 digest");

        static constexpr char hex[] = "0123456789abcdef";
        std::string result;
        result.reserve(digest_length * 2);

        for (unsigned int i = 0; i < digest_length; ++i)
        {
            result.push_back(hex[digest[i] >> 4]);
            result.push_back(hex[digest[i] & 0x0f]);
        }

        return result;
    }

    void verify_file(
        const std::filesystem::path& path,
        std::uint64_t expected_bytes,
        const std::string& expected_sha256
    )
    {
        const auto expected_hash = normalize_hash(expected_sha256);

        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error)
            throw std::runtime_error("Model file is missing or not regular: " + path.string());

        const auto actual_bytes = std::filesystem::file_size(path, error);
        if (error)
            throw std::runtime_error("Cannot read file size: " + path.string());

        if (actual_bytes != expected_bytes)
        {
            throw std::runtime_error(
                "File size mismatch for " + path.string() +
                ": expected " + std::to_string(expected_bytes) +
                ", got " + std::to_string(actual_bytes)
            );
        }

        const auto actual_hash = sha256_file(path);
        if (actual_hash != expected_hash)
        {
            throw std::runtime_error(
                "SHA-256 mismatch for " + path.string() +
                ": expected " + expected_hash +
                ", got " + actual_hash
            );
        }
    }

    void verify_model_bundle(
        const std::filesystem::path& bundle_root,
        const ModelManifest& manifest
    )
    {
        for (const auto& graph : manifest.graphs)
        {
            const auto path = bundle_root / graph.path;
            try
            {
                verify_file(path, graph.bytes, graph.sha256);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(
                    "Graph verification failed [" + graph.role + "]: " + error.what()
                );
            }
        }

        for (const auto& artifact : manifest.artifacts)
        {
            const auto path = bundle_root / artifact.path;
            try
            {
                verify_file(path, artifact.bytes, artifact.sha256);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(
                    "Artifact verification failed [" + artifact.path.string() + "]: " +
                    error.what()
                );
            }
        }
    }

    void verify_model_bundle(
        const std::filesystem::path& bundle_root,
        const ModelManifest& manifest,
        BundleScope scope
    )
    {
        const auto graphs = select_graphs(manifest, scope);
        for (const GraphSpec* graph : graphs)
        {
            const auto path = bundle_root / graph->path;
            try
            {
                verify_file(path, graph->bytes, graph->sha256);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(
                    "Graph verification failed [" + graph->role + "]: " + error.what()
                );
            }
        }

        for (const auto& required_name : required_artifact_names())
        {
            const ArtifactSpec* match = nullptr;
            for (const auto& artifact : manifest.artifacts)
            {
                if (artifact.path.filename().generic_string() == required_name)
                {
                    match = &artifact;
                    break;
                }
            }

            if (!match)
                throw std::runtime_error("Missing required MHR artifact in manifest: " + required_name);

            const auto path = bundle_root / match->path;
            try
            {
                verify_file(path, match->bytes, match->sha256);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(
                    "Artifact verification failed [" + match->path.string() + "]: " +
                    error.what()
                );
            }
        }
    }
}
