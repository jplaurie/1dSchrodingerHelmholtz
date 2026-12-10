#include "solver.hpp"

#include "spectral.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
std::uint64_t resolveRandomSeed(std::uint64_t seed) {
    if (seed != 0)
        return seed;
    return static_cast<std::uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
}

double forcingEnvelope(const Parameters &parameters, std::size_t index) {
    const double k = std::abs(waveNumber(parameters, index));
    if (k == 0.0)
        return 0.0;
    switch (parameters.forcingProfile) {
    case ForcingProfile::annulus:
        return std::abs(k - parameters.forcingWavenumber) < parameters.forcingWidth
                   ? parameters.forcingAmplitude
                   : 0.0;
    case ForcingProfile::gaussian:
        return parameters.forcingAmplitude *
               std::exp(
                   -0.5 *
                   std::pow((k - parameters.forcingWavenumber) / parameters.forcingWidth, 2.0));
    case ForcingProfile::exponential: {
        const double logRatio =
            parameters.forcingShapeOrder * std::log(k / parameters.forcingWavenumber);
        if (!std::isfinite(logRatio) || logRatio > std::log(std::numeric_limits<double>::max()))
            return 0.0;
        const double ratio = std::exp(logRatio);
        return parameters.forcingAmplitude * std::exp(logRatio - ratio);
    }
    case ForcingProfile::logNormal: {
        const double logRatio = std::log(k / parameters.forcingWavenumber);
        return parameters.forcingAmplitude *
               std::exp(-0.5 * std::pow(logRatio / parameters.forcingLogWidth, 2.0));
    }
    case ForcingProfile::singleMode: {
        const long selectedMode =
            std::lround(parameters.forcingWavenumber * parameters.domainLength / (2.0 * sh1dPi));
        return std::abs(signedWave(index, parameters.gridPoints)) == selectedMode
                   ? parameters.forcingAmplitude
                   : 0.0;
    }
    }
    throw std::logic_error("unknown forcing profile");
}
std::vector<double> buildNoiseScales(const SpectralField &linearRates, double h) {
    std::vector<double> scales(linearRates.size());
    for (std::size_t i = 0; i < scales.size(); ++i) {
        const double a = linearRates[i].real(), ah = a * h;
        const double variance =
            std::abs(ah) < 1.e-8 ? h * (1.0 + ah) : std::expm1(2.0 * ah) / (2.0 * a);
        if (!(variance >= 0.0) || !std::isfinite(variance))
            throw std::runtime_error("stochastic integration coefficient is non-finite");
        scales[i] = std::sqrt(variance);
    }
    return scales;
}
} // namespace

Solver::Solver(Parameters parameters)
    : parameters_(std::move(parameters)), baseTransform_(parameters_.gridPoints),
      nonlinearOperator_(parameters_),
      noise_(parameters_.usesStochasticForcing() ? SpectralField(parameters_.gridPoints)
                                                 : SpectralField{}),
      deterministicForcing_(parameters_.usesDeterministicForcing()
                                ? SpectralField(parameters_.gridPoints)
                                : SpectralField{}),
      forcingAmplitude_(parameters_.gridPoints),
      random_(parameters_.randomSeed = resolveRandomSeed(parameters_.randomSeed)) {
    integrationWorkspace_.initialize(parameters_.gridPoints, parameters_.nonlinearStageCount());
    const auto linearRates = buildLinearOperator(parameters_);
    coefficients_ = buildIntegrationCoefficients(parameters_, linearRates);
    if (parameters_.usesStochasticForcing())
        stochasticNoiseScale_ = buildNoiseScales(linearRates, parameters_.timeStep);
    if (parameters_.forcingEnabled)
        buildForcing();
}

void Solver::buildForcing() {
    for (std::size_t i = 0; i < parameters_.gridPoints; ++i) {
        if (!retainedStateMode(parameters_, i))
            continue;
        const double amplitude = forcingEnvelope(parameters_, i);
        if (!std::isfinite(amplitude))
            throw std::runtime_error("forcing profile contains a non-finite value");
        forcingAmplitude_[i] = amplitude;
        if (amplitude != 0.0) {
            forcedIndices_.push_back(i);
            waveActionInjectionCoefficient_ += amplitude * amplitude;
            const double signedK = waveNumber(parameters_, i);
            quadraticEnergyInjectionCoefficient_ +=
                quadraticHamiltonian(parameters_, signedK * signedK) * amplitude * amplitude;
        }
    }
    if (forcedIndices_.empty())
        throw std::runtime_error(
            "forcingEnabled is true, but the selected profile contains no modes");
    if (!(waveActionInjectionCoefficient_ > 0.0) ||
        !std::isfinite(waveActionInjectionCoefficient_) ||
        !std::isfinite(quadraticEnergyInjectionCoefficient_))
        throw std::runtime_error("forcing amplitude produces invalid injection coefficients");
    if (parameters_.targetWaveActionInjectionRate > 0.0) {
        const double scale =
            std::sqrt(parameters_.targetWaveActionInjectionRate / waveActionInjectionCoefficient_);
        if (!(scale > 0.0) || !std::isfinite(scale))
            throw std::runtime_error("targetWaveActionInjectionRate cannot be represented");
        for (double &value : forcingAmplitude_)
            value *= scale;
        waveActionInjectionCoefficient_ = parameters_.targetWaveActionInjectionRate;
        quadraticEnergyInjectionCoefficient_ *= scale * scale;
        if (!std::isfinite(quadraticEnergyInjectionCoefficient_))
            throw std::runtime_error("normalized forcing has a non-finite energy coefficient");
    }
    if (parameters_.usesDeterministicForcing())
        for (std::size_t i = 0; i < parameters_.gridPoints; ++i)
            deterministicForcing_[i] = forcingAmplitude_[i];
}

void Solver::generateNoise() {
    std::fill(noise_.begin(), noise_.end(), Complex{});
    constexpr double circularScale = 0.7071067811865475244;
    for (const std::size_t i : forcedIndices_)
        noise_[i] = forcingAmplitude_[i] * circularScale * stochasticNoiseScale_[i] *
                    Complex(normal_(random_), normal_(random_));
}

void Solver::step(SpectralField &wavefunction) {
    if (!noise_.empty())
        generateNoise();
    const auto rightHandSide = [&](const SpectralField &input, SpectralField &output) {
        nonlinearOperator_.evaluate(input, output);
        if (!deterministicForcing_.empty())
            for (std::size_t i = 0; i < output.size(); ++i)
                output[i] += deterministicForcing_[i];
    };
    advanceHostTimeStep(parameters_, coefficients_, wavefunction, noise_, integrationWorkspace_,
                        rightHandSide,
                        [&](SpectralField &state) { enforceStateConstraints(parameters_, state); });
    requireFinite(wavefunction, "wavefunction");
}

void Solver::writeState(const RestartState &state) {
    std::ostringstream randomState, distributionState;
    randomState << random_;
    distributionState << normal_;
    writeWavefunctionAndRestart(parameters_, baseTransform_, state, randomState.str(),
                                distributionState.str());
}

void Solver::validateRunBounds(const RestartState &state) const {
    const long double finalTime =
        static_cast<long double>(state.time) +
        static_cast<long double>(parameters_.timeStep) * parameters_.numberOfSteps;
    if (finalTime > static_cast<long double>(std::numeric_limits<double>::max()))
        throw std::runtime_error("requested run would overflow simulation time");

    const std::uint64_t scheduledOutputs =
        parameters_.numberOfSteps / parameters_.outputIntervalSteps +
        (parameters_.numberOfSteps % parameters_.outputIntervalSteps != 0 ? 1 : 0);
    if (state.frame > std::numeric_limits<std::uint64_t>::max() - scheduledOutputs)
        throw std::runtime_error("requested run would overflow output frame count");
    if (state.completedSteps >
        std::numeric_limits<std::uint64_t>::max() - parameters_.numberOfSteps)
        throw std::runtime_error("requested run would overflow completed step count");
}

void Solver::restoreRandomState(RestartState &state) {
    if (!state.restarting) {
        state.randomSeed = parameters_.randomSeed;
        return;
    }

    std::istringstream engineState(state.randomEngineState);
    if (!(engineState >> random_))
        throw std::runtime_error("cannot restore random-generator state");
    std::istringstream distributionState(state.normalDistributionState);
    if (!(distributionState >> normal_))
        throw std::runtime_error("cannot restore normal-distribution state");
    parameters_.randomSeed = state.randomSeed;
}

RestartState Solver::prepareRun() {
    std::filesystem::create_directories(parameters_.dataDirectory);
    std::filesystem::create_directories(parameters_.outputDirectory);
    const bool recoveredFresh = recoverOutputTransaction(parameters_);
    RestartState state = readRestartOrInitial(parameters_, baseTransform_);
    validateRunBounds(state);
    restoreRandomState(state);
    if (!recoveredFresh) {
        prepareOutput(parameters_, state.restarting, state.frame);
        writeRunRecords(parameters_, state.time, state.frame, forcingAmplitude_,
                        forcedIndices_.size(), waveActionInjectionCoefficient_,
                        quadraticEnergyInjectionCoefficient_);
    }
    // Seed explicit-cadence averages even when the first stored frame precedes
    // the first sampling interval. Existing checkpoint sums are never sampled twice.
    if (parameters_.diagnosticSampleIntervalSteps != 0 && state.averages.count == 0)
        accumulateDiagnostics(
            evaluateDiagnostics(parameters_, nonlinearOperator_, state.wavefunction),
            state.averages);
    if (!state.restarting) {
        beginOutputTransaction(parameters_, state.frame);
        writeState(state);
        finishOutputTransaction(parameters_);
    }

    std::cout << "backend = CPU/FFTW\nmodel = " << modelName(parameters_.model)
              << "\ngridPoints = " << parameters_.gridPoints
              << " timeStep = " << parameters_.timeStep
              << " numberOfSteps = " << parameters_.numberOfSteps
              << " outputIntervalSteps = " << parameters_.outputIntervalSteps
              << " diagnosticSampleIntervalSteps = " << parameters_.diagnosticSampleIntervalSteps
              << "\nrandom seed = " << parameters_.randomSeed << '\n';
    return state;
}

SpectralField Solver::makeBenchmarkState() const {
    SpectralField wavefunction(parameters_.gridPoints);
    for (std::size_t i = 0; i < wavefunction.size(); ++i) {
        const double mode = static_cast<double>(signedWave(i, parameters_.gridPoints));
        const double amplitude = 0.1 / ((1.0 + mode * mode) * (1.0 + mode * mode));
        const double phase = 0.31 * mode + 0.017 * std::abs(mode);
        wavefunction[i] = amplitude * Complex(std::cos(phase), std::sin(phase));
    }
    enforceStateConstraints(parameters_, wavefunction);
    return wavefunction;
}

double Solver::benchmark(std::uint64_t warmupSteps, std::uint64_t measuredSteps) {
    if (measuredSteps == 0)
        throw std::runtime_error("benchmark requires at least one measured step");
    SpectralField wavefunction = makeBenchmarkState();
    for (std::uint64_t i = 0; i < warmupSteps; ++i)
        step(wavefunction);
    const auto start = std::chrono::steady_clock::now();
    for (std::uint64_t i = 0; i < measuredSteps; ++i)
        step(wavefunction);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double Solver::writeOutputFrame(RestartState &state, const DiagnosticsSample &sample) {
    beginOutputTransaction(parameters_, state.frame);
    appendDiagnostics(parameters_, state.time, state.frame, state.wavefunction, sample,
                      state.averages);
    writeState(state);
    finishOutputTransaction(parameters_);
    return sample.totalEnergy;
}

void Solver::run() {
    RestartState state = prepareRun();
    const auto start = std::chrono::steady_clock::now();
    for (std::uint64_t stepIndex = 0; stepIndex < parameters_.numberOfSteps; ++stepIndex) {
        const std::uint64_t stepNumber = stepIndex + 1;
        step(state.wavefunction);
        state.time += parameters_.timeStep;
        ++state.completedSteps;
        const bool outputDue = stepNumber % parameters_.outputIntervalSteps == 0 ||
                               stepNumber == parameters_.numberOfSteps;
        const auto sampleInterval = parameters_.diagnosticSampleIntervalSteps;
        const bool sampleDue =
            sampleInterval == 0 ? outputDue : state.completedSteps % sampleInterval == 0;
        if (sampleDue || outputDue) {
            const auto sample =
                evaluateDiagnostics(parameters_, nonlinearOperator_, state.wavefunction);
            if (sampleDue)
                accumulateDiagnostics(sample, state.averages);
            if (outputDue) {
                ++state.frame;
                const double energy = writeOutputFrame(state, sample);
                std::cout << "time = " << state.time << " file = " << state.frame
                          << " Energy = " << energy << '\n';
            }
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "time taken for code is = " << elapsed.count() << '\n';
}
