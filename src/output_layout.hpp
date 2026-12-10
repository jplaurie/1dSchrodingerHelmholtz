#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

struct NumberedName {
    std::string_view prefix, suffix;
    std::string format(std::uint64_t number) const;
    bool matches(std::string_view name) const;
};

inline constexpr NumberedName textFrame{"wavefunction_", ".dat"};
inline constexpr NumberedName checkpointFrame{"checkpoint_", ".bin"};
inline constexpr NumberedName hdf5Frame{"wavefunction_", ".h5"};
// Order is part of the on-disk transaction journal.
inline constexpr std::array frameNames{textFrame, checkpointFrame, hdf5Frame};
inline constexpr NumberedName segmentName{"segment_", ""};
inline constexpr std::array csvNames{"diagnostics.csv", "spectra.csv", "fluxes.csv", "modes.csv"};
inline constexpr std::array runRecordNames{"resolved_parameters.txt", "forcing_summary.csv",
                                           "forcing_spectrum.csv"};

struct RestartMetadata {
    double time;
    std::uint64_t frame;
    std::string checkpoint;
};

std::optional<RestartMetadata> readRestartMetadata(const std::filesystem::path &dataDirectory);
