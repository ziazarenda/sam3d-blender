#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

namespace sam3d
{
    // The body and detector manifests name their files with relative paths;
    // such a path must not escape the manifest folder through an absolute
    // path or a `..` component.  `label` names the manifest in the error.
    inline std::filesystem::path checked_relative_path(
        const std::string& value,
        const std::string& label = "Manifest"
    )
    {
        const std::filesystem::path path(value);

        if (path.empty() || path.is_absolute())
            throw std::runtime_error(label + " path must be relative");

        for (const auto& part : path)
        {
            if (part == "..")
                throw std::runtime_error(label + " path cannot contain ..");
        }

        return path;
    }
}
