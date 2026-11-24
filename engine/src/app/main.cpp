#include "app/cli_options.hpp"
#include "app/commands.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv)
{
    try
    {
        const app::Options options = app::parse_options(argc, argv);

        switch (options.command)
        {
        case app::Command::Help:
            app::print_usage();
            return 0;
        case app::Command::Providers:
            return app::run_providers();
        case app::Command::Verify:
            return app::run_verify(options);
        case app::Command::Infer:
            return app::run_infer(options);
        case app::Command::Face:
            return app::run_face(options);
        case app::Command::Worker:
            return app::run_worker(options);
        case app::Command::None:
        default:
            app::print_usage();
            return 0;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "sam3d-cli: " << error.what() << "\n";
        return 1;
    }
}
