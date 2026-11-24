#pragma once

#include "app/cli_options.hpp"

namespace app
{
    int run_providers();
    int run_verify(const Options& options);
    int run_infer(const Options& options);
    int run_face(const Options& options);
    int run_worker(const Options& options);
}
