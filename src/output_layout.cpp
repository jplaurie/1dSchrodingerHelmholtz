#include "output_layout.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

std::string NumberedName::format(std::uint64_t number) const {
    std::ostringstream name;
    name << prefix << std::setw(8) << std::setfill('0') << number << suffix;
    return name.str();
}

bool NumberedName::matches(std::string_view name) const {
    if (!name.starts_with(prefix) || !name.ends_with(suffix) ||
        name.size() < prefix.size() + suffix.size() + 8)
        return false;
    const auto digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
    std::uint64_t number;
    const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), number);
    return error == std::errc{} && end == digits.data() + digits.size() && format(number) == name;
}

std::optional<RestartMetadata> readRestartMetadata(const std::filesystem::path &dataDirectory) {
    const auto path = dataDirectory / "restart_state.txt";
    if (!std::filesystem::exists(path))
        return std::nullopt;
    std::ifstream input(path);
    std::string key;
    unsigned version;
    RestartMetadata metadata{};
    if (!(input >> key >> version) || key != "version" || version != 1 ||
        !(input >> key >> metadata.time) || key != "time" || !std::isfinite(metadata.time) ||
        metadata.time < 0 || !(input >> key >> metadata.frame) || key != "frame" ||
        !(input >> key >> metadata.checkpoint) || key != "checkpoint" ||
        metadata.checkpoint != checkpointFrame.format(metadata.frame) || !(input >> std::ws).eof())
        throw std::runtime_error("invalid restart metadata: " + path.string());
    return metadata;
}
