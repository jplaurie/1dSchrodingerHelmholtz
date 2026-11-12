#include "output.hpp"

#include "io_utils.hpp"
#include "spectral.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
bool finiteValues(const std::vector<double> &values) {
    return std::all_of(values.begin(), values.end(),
                       [](double value) { return std::isfinite(value); });
}

std::ofstream scientificOutput(const std::filesystem::path &path,
                               std::ios::openmode mode = std::ios::out) {
    auto output = numericOutput(path, mode);
    return output;
}

} // namespace

DiagnosticsSample evaluateDiagnostics(const Parameters &parameters,
                                      NonlinearOperator &nonlinearOperator,
                                      const SpectralField &wavefunction) {
    const std::size_t bins = parameters.gridPoints / 2;
    DiagnosticsSample sample;
    auto &spectrum = sample.spectrum;
    auto &quadraticSpectrum = sample.quadraticSpectrum;
    auto &waveTransfer = sample.waveTransfer;
    auto &energyTransfer = sample.energyTransfer;
    for (auto *values : {&spectrum, &quadraticSpectrum, &waveTransfer, &energyTransfer})
        values->resize(bins);
    SpectralField density, nonlinearRhs, wavefunctionDot, densityDot;
    nonlinearOperator.densitySpectrum(wavefunction, density);
    nonlinearOperator.evaluate(wavefunction, nonlinearRhs);
    wavefunctionDot.resize(parameters.gridPoints);

    auto &waveAction = sample.waveAction;
    auto &linearEnergy = sample.linearEnergy;
    auto &chemicalEnergy = sample.chemicalEnergy;
    auto &waveHypo = sample.waveHypo;
    auto &waveHyper = sample.waveHyper;
    auto &energyHypo = sample.energyHypo;
    auto &energyHyper = sample.energyHyper;
    for (std::size_t i = 0; i < parameters.gridPoints; ++i) {
        const long mode = signedWave(i, parameters.gridPoints);
        if (std::abs(mode) >= static_cast<long>(bins))
            continue;
        const std::size_t bin = static_cast<std::size_t>(std::abs(mode));
        const double k = waveNumber(parameters, i), k2 = k * k;
        const double power = std::norm(wavefunction[i]);
        const double hamiltonian =
            -parameters.dispersionCoefficient * k2 + parameters.chemicalPotential;
        waveAction += parameters.domainLength * power;
        linearEnergy += parameters.domainLength * (-parameters.dispersionCoefficient * k2) * power;
        chemicalEnergy += parameters.domainLength * parameters.chemicalPotential * power;
        spectrum[bin] += power;
        quadraticSpectrum[bin] += hamiltonian * power;
        wavefunctionDot[i] = Complex(0.0, -hamiltonian) * wavefunction[i] + nonlinearRhs[i];
        if (parameters.hypoviscosity > 0.0 && (k2 > 0.0 || parameters.hypoviscosityOrder >= 0.0)) {
            const double rate =
                parameters.hypoviscosity * std::pow(k2, parameters.hypoviscosityOrder);
            waveHypo += 2.0 * parameters.domainLength * rate * power;
            energyHypo += 2.0 * parameters.domainLength * rate * hamiltonian * power;
        }
        if (parameters.hyperviscosity > 0.0) {
            const double rate =
                parameters.hyperviscosity * std::pow(k2, parameters.hyperviscosityOrder);
            waveHyper += 2.0 * parameters.domainLength * rate * power;
            energyHyper += 2.0 * parameters.domainLength * rate * hamiltonian * power;
        }
    }
    nonlinearOperator.densityTimeDerivativeSpectrum(wavefunction, wavefunctionDot, densityDot);

    auto &nonlinearEnergy = sample.nonlinearEnergy;
    for (std::size_t i = 0; i < density.size(); ++i) {
        const double k = waveNumber(parameters, i);
        nonlinearEnergy += 0.5 * parameters.nonlinearityCoefficient * parameters.domainLength *
                           densityResponseMultiplier(parameters, k * k) * std::norm(density[i]);
    }

    for (std::size_t i = 0; i < parameters.gridPoints; ++i) {
        const long mode = signedWave(i, parameters.gridPoints);
        if (std::abs(mode) >= static_cast<long>(bins))
            continue;
        const std::size_t bin = static_cast<std::size_t>(std::abs(mode));
        const double k = waveNumber(parameters, i);
        const double wave = -2.0 * parameters.domainLength *
                            std::real(std::conj(wavefunction[i]) * wavefunctionDot[i]);
        const Complex gradient = Complex(0.0, k) * wavefunction[i];
        const Complex gradientDot = Complex(0.0, k) * wavefunctionDot[i];
        const double energy = 2.0 * parameters.dispersionCoefficient * parameters.domainLength *
                                  std::real(gradient * std::conj(gradientDot)) +
                              parameters.chemicalPotential * wave -
                              parameters.nonlinearityCoefficient * parameters.domainLength *
                                  densityResponseMultiplier(parameters, k * k) *
                                  std::real(density[i] * std::conj(densityDot[i]));
        waveTransfer[bin] += wave;
        energyTransfer[bin] += energy;
    }
    for (std::size_t i = 1; i < bins; ++i) {
        waveTransfer[i] += waveTransfer[i - 1];
        energyTransfer[i] += energyTransfer[i - 1];
    }

    sample.totalEnergy = linearEnergy + chemicalEnergy + nonlinearEnergy;
    if (!std::isfinite(sample.totalEnergy) || !std::isfinite(waveAction) ||
        !std::isfinite(linearEnergy) || !std::isfinite(chemicalEnergy) ||
        !std::isfinite(nonlinearEnergy) || !std::isfinite(waveHypo) || !std::isfinite(waveHyper) ||
        !std::isfinite(energyHypo) || !std::isfinite(energyHyper) || !finiteValues(spectrum) ||
        !finiteValues(quadraticSpectrum) || !finiteValues(waveTransfer) ||
        !finiteValues(energyTransfer))
        throw std::runtime_error("diagnostics contain a non-finite value");
    return sample;
}

void accumulateDiagnostics(const DiagnosticsSample &sample, DiagnosticsAverages &averages) {
    const auto bins = sample.spectrum.size();
    if (averages.count == std::numeric_limits<std::uint64_t>::max())
        throw std::runtime_error("diagnostic sample count would overflow");
    if (averages.count == 0) {
        averages.spectrum.assign(bins, 0.0);
        averages.waveFlux.assign(bins, 0.0);
        averages.energyFlux.assign(bins, 0.0);
    }
    if (averages.spectrum.size() != bins || averages.waveFlux.size() != bins ||
        averages.energyFlux.size() != bins || sample.waveTransfer.size() != bins ||
        sample.energyTransfer.size() != bins)
        throw std::runtime_error("invalid diagnostic average size");
    ++averages.count;
    for (std::size_t i = 0; i < bins; ++i) {
        averages.spectrum[i] += sample.spectrum[i];
        averages.waveFlux[i] += sample.waveTransfer[i];
        averages.energyFlux[i] += sample.energyTransfer[i];
    }

    if (!finiteValues(averages.spectrum) || !finiteValues(averages.waveFlux) ||
        !finiteValues(averages.energyFlux))
        throw std::runtime_error("diagnostic averages contain a non-finite value");
}

void appendDiagnostics(const Parameters &parameters, double time, std::uint64_t frame,
                       const SpectralField &wavefunction, const DiagnosticsSample &sample,
                       const DiagnosticsAverages &averages) {
    const auto bins = parameters.gridPoints / 2;
    if (averages.count == 0)
        throw std::runtime_error("cannot write diagnostics without average samples");
    {
        auto out = scientificOutput(parameters.outputDirectory / "diagnostics.csv", std::ios::app);
        out << std::setprecision(17) << time << ',' << frame << ',' << sample.waveAction << ','
            << sample.linearEnergy << ',' << sample.chemicalEnergy << ',' << sample.nonlinearEnergy
            << ',' << sample.totalEnergy << ',' << sample.waveHypo << ',' << sample.waveHyper << ','
            << sample.energyHypo << ',' << sample.energyHyper << '\n';
        closeChecked(out, "failed while writing diagnostics.csv");
    }
    {
        auto out = scientificOutput(parameters.outputDirectory / "spectra.csv", std::ios::app);
        const double dk = 2.0 * sh1dPi / parameters.domainLength;
        for (std::size_t i = 0; i < bins; ++i)
            out << time << ',' << frame << ',' << dk * static_cast<double>(i) << ','
                << sample.spectrum[i] << ',' << sample.quadraticSpectrum[i] << ','
                << averages.spectrum[i] / static_cast<double>(averages.count) << '\n';
        closeChecked(out, "failed while writing spectra.csv");
    }
    {
        auto out = scientificOutput(parameters.outputDirectory / "fluxes.csv", std::ios::app);
        const double dk = 2.0 * sh1dPi / parameters.domainLength;
        for (std::size_t i = 0; i < bins; ++i)
            out << time << ',' << frame << ',' << dk * static_cast<double>(i) << ','
                << sample.waveTransfer[i] << ',' << sample.energyTransfer[i] << ','
                << averages.waveFlux[i] / static_cast<double>(averages.count) << ','
                << averages.energyFlux[i] / static_cast<double>(averages.count) << '\n';
        closeChecked(out, "failed while writing fluxes.csv");
    }
    if (parameters.writeModeDiagnostics) {
        auto out = scientificOutput(parameters.outputDirectory / "modes.csv", std::ios::app);
        for (std::size_t i = 0; i < parameters.gridPoints; ++i)
            out << time << ',' << frame << ',' << signedWave(i, parameters.gridPoints) << ','
                << waveNumber(parameters, i) << ',' << wavefunction[i].real() << ','
                << wavefunction[i].imag() << '\n';
        closeChecked(out, "failed while writing modes.csv");
    }
}
