#include "output.hpp"

#include "io_utils.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
class TemporaryDirectory {
  public:
    TemporaryDirectory() {
        const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("sh1d_transaction_tests_" + std::to_string(suffix));
        std::filesystem::create_directory(path_);
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    [[nodiscard]] const std::filesystem::path &path() const { return path_; }

  private:
    std::filesystem::path path_;
};

void write(const std::filesystem::path &path, const std::string &text,
           std::ios::openmode mode = std::ios::out) {
    std::ofstream output(path, mode);
    output << text;
    output.close();
    if (!output)
        throw std::runtime_error("could not write transaction fixture");
}

std::string read(const std::filesystem::path &path) {
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void testOverwritePreservesUnrelatedFiles() {
    TemporaryDirectory temporary;
    Parameters p;
    p.dataDirectory = temporary.path() / "data";
    p.outputDirectory = temporary.path() / "output";
    p.overwriteOutput = true;
    prepareOutput(p, false, 0);
    const auto segment = p.outputDirectory / "segments/segment_00000001";
    std::filesystem::create_directories(segment);
    const auto stale = p.dataDirectory / "checkpoint_00000007.bin.previous";
    write(stale, "old");
    write(segment / "invocation.txt", "old");
    const std::initializer_list<std::filesystem::path> unrelated{
        p.dataDirectory / "notes.tmp", p.dataDirectory / "wavefunction_notes.dat",
        p.dataDirectory / "checkpoint_0000007.bin", p.outputDirectory / "notes.tmp",
        segment / "notes.txt"};
    for (const auto &path : unrelated)
        write(path, "keep");
    prepareOutput(p, false, 0);
    require(!std::filesystem::exists(stale), "stale frame backup survived cleanup");
    require(!std::filesystem::exists(segment / "invocation.txt"),
            "stale segment record survived cleanup");
    for (const auto &path : unrelated)
        require(read(path) == "keep", "overwrite removed an unrelated file");
}

void testMalformedCommitPreservesJournal() {
    TemporaryDirectory temporary;
    Parameters p;
    p.dataDirectory = temporary.path() / "data";
    p.outputDirectory = temporary.path() / "output";
    p.overwriteOutput = true;
    prepareOutput(p, false, 0);
    write(p.dataDirectory / "wavefunction_00000000.dat", "previous");
    beginOutputTransaction(p, 0);
    write(p.dataDirectory / "restart_state.txt",
          "version 1\ntime 0\nframe 0\ncheckpoint checkpoint_00000000.bin\nunexpected\n");
    bool rejected = false;
    try {
        recoverOutputTransaction(p);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "recovery accepted malformed restart metadata");
    require(std::filesystem::exists(p.dataDirectory / "output_transaction.txt"),
            "recovery removed journal");
    require(read(p.dataDirectory / "wavefunction_00000000.dat.previous") == "previous",
            "recovery removed backup");
}

void testCsvRecovery() {
    TemporaryDirectory temporary;
    Parameters p;
    p.dataDirectory = temporary.path() / "data";
    p.outputDirectory = temporary.path() / "output";
    p.writeModeDiagnostics = true;
    prepareOutput(p, false, 0);
    for (const char *name : {"diagnostics.csv", "spectra.csv", "fluxes.csv", "modes.csv"}) {
        const auto path = p.outputDirectory / name;
        const auto header = read(path);
        write(path, "0.1,1,42\n# retained comment\n", std::ios::app);
        const auto committed = read(path);
        write(path, "0.2,2,99\n0.3,3,99\n", std::ios::app);
        prepareOutput(p, true, 1);
        require(read(path) == committed, "streamed CSV recovery lost committed rows");
        const auto sentinel =
            std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
        std::filesystem::last_write_time(path, sentinel);
        prepareOutput(p, true, 1);
        require(std::filesystem::last_write_time(path) == sentinel,
                "clean CSV recovery unnecessarily rewrote the file");
        require(read(path).starts_with(header), "CSV recovery lost its header");
    }
}
} // namespace

int main() {
    try {
        testCsvRecovery();
        testMalformedCommitPreservesJournal();
        testOverwritePreservesUnrelatedFiles();
        TemporaryDirectory temporary;
        Parameters parameters;
        parameters.dataDirectory = temporary.path() / "data";
        parameters.outputDirectory = temporary.path() / "output";
        std::filesystem::create_directory(parameters.dataDirectory);
        std::filesystem::create_directory(parameters.outputDirectory);
        {
            auto output = numericOutput(temporary.path() / "numeric.txt");
            output << 1.0 << '\n';
            closeChecked(output, "could not close numeric output fixture");
        }
        require(read(temporary.path() / "numeric.txt") == "1.00000000000000000e+00\n",
                "numeric text output is not scientific with round-trip precision");
        for (const char *name : {"diagnostics.csv", "spectra.csv", "fluxes.csv"})
            write(parameters.outputDirectory / name, "header\n");

        beginOutputTransaction(parameters, 0);
        write(parameters.outputDirectory / "diagnostics.csv", "partial\n", std::ios::app);
        write(parameters.dataDirectory / "wavefunction_00000000.dat", "partial\n");
        require(recoverOutputTransaction(parameters), "fresh output recovery was not identified");
        require(read(parameters.outputDirectory / "diagnostics.csv") == "header\n",
                "CSV was not rolled back to its committed size");
        require(!std::filesystem::exists(parameters.dataDirectory / "wavefunction_00000000.dat"),
                "uncommitted frame file was not removed");

        beginOutputTransaction(parameters, 0);
        write(parameters.dataDirectory / "wavefunction_00000000.dat", "complete\n");
        write(parameters.dataDirectory / "restart_state.txt",
              "version 1\ntime 0\nframe 0\ncheckpoint checkpoint_00000000.bin\n");
        require(!recoverOutputTransaction(parameters), "committed output was treated as fresh");
        require(read(parameters.dataDirectory / "wavefunction_00000000.dat") == "complete\n",
                "committed frame file was not retained");
        require(!std::filesystem::exists(parameters.dataDirectory / "output_transaction.txt"),
                "committed transaction journal was not removed");

        bool rejectedCommittedFrame = false;
        try {
            beginOutputTransaction(parameters, 0);
        } catch (const std::runtime_error &) {
            rejectedCommittedFrame = true;
        }
        require(rejectedCommittedFrame, "transaction allowed a committed frame to be rewritten");
        std::cout << "output transaction tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
