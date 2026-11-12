#pragma once

#include "fftw_utils.hpp"
#include "nonlinear.hpp"
#include "parameters.hpp"
#include "types.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct DiagnosticsAverages {
    std::uint64_t count = 0;
    std::vector<double> spectrum;
    std::vector<double> waveFlux;
    std::vector<double> energyFlux;
};

struct DiagnosticsSample {
    double waveAction = 0.0, linearEnergy = 0.0, chemicalEnergy = 0.0;
    double nonlinearEnergy = 0.0, totalEnergy = 0.0;
    double waveHypo = 0.0, waveHyper = 0.0;
    double energyHypo = 0.0, energyHyper = 0.0;
    std::vector<double> spectrum, quadraticSpectrum, waveTransfer, energyTransfer;
};

struct RestartState {
    double time = 0.0;
    std::uint64_t frame = 0;
    std::uint64_t randomSeed = 0;
    // Counts steps since a fresh run, or since loading a version-1/2 checkpoint.
    std::uint64_t completedSteps = 0;
    SpectralField wavefunction;
    std::string randomEngineState;
    std::string normalDistributionState;
    DiagnosticsAverages averages;
    bool restarting = false;
};

RestartState readRestartOrInitial(const Parameters &parameters, ComplexTransform &baseTransform);
void prepareOutput(const Parameters &parameters, bool restarting, std::uint64_t committedFrame);
bool recoverOutputTransaction(const Parameters &parameters);
void beginOutputTransaction(const Parameters &parameters, std::uint64_t frame);
void finishOutputTransaction(const Parameters &parameters);
void writeRunRecords(const Parameters &parameters, double startTime, std::uint64_t startFrame,
                     const std::vector<double> &forcingAmplitude, std::size_t forcedModeCount,
                     double waveActionInjectionCoefficient,
                     double quadraticEnergyInjectionCoefficient);
void writeWavefunctionAndRestart(const Parameters &parameters, ComplexTransform &baseTransform,
                                 const RestartState &state, const std::string &randomEngineState,
                                 const std::string &normalDistributionState);
DiagnosticsSample evaluateDiagnostics(const Parameters &parameters,
                                      NonlinearOperator &nonlinearOperator,
                                      const SpectralField &wavefunction);
void accumulateDiagnostics(const DiagnosticsSample &sample, DiagnosticsAverages &averages);
void appendDiagnostics(const Parameters &parameters, double time, std::uint64_t frame,
                       const SpectralField &wavefunction, const DiagnosticsSample &sample,
                       const DiagnosticsAverages &averages);
