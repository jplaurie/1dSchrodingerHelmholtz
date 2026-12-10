#include "integrator.hpp"
#include "spectral.hpp"

#include <algorithm>
#include <cmath>

namespace {
Complex phi(Complex z, int order) {
    double factorial = 1.0;
    for (int k = 2; k <= order; ++k)
        factorial *= static_cast<double>(k);
    if (std::abs(z) < 2.0) {
        Complex term = 1.0 / factorial;
        Complex sum = term;
        for (int k = 1; k < 96; ++k) {
            term *= z / static_cast<double>(order + k);
            sum += term;
            if (std::abs(term) < 1.e-17 * std::max(1.0, std::abs(sum)))
                break;
        }
        return sum;
    }
    Complex value = (std::exp(z) - 1.0) / z;
    double previousFactorial = 1.0;
    for (int k = 2; k <= order; ++k) {
        value = (value - 1.0 / previousFactorial) / z;
        previousFactorial *= static_cast<double>(k);
    }
    return value;
}
} // namespace

IntegrationCoefficients buildIntegrationCoefficients(const Parameters &parameters,
                                                     const SpectralField &linearRates) {
    IntegrationCoefficients coefficients;
    coefficients.e1.resize(linearRates.size());
    if (parameters.usesEtd()) {
        coefficients.q1.resize(linearRates.size());
        coefficients.f1.resize(linearRates.size());
    }
    if (parameters.integrator == Integrator::etd4) {
        coefficients.e2.resize(linearRates.size());
        coefficients.q2.resize(linearRates.size());
        coefficients.q3.resize(linearRates.size());
        coefficients.q4.resize(linearRates.size());
        coefficients.q5.resize(linearRates.size());
        coefficients.f2.resize(linearRates.size());
        coefficients.f3.resize(linearRates.size());
    }

    const double h = parameters.timeStep;
    for (std::size_t i = 0; i < linearRates.size(); ++i) {
        const Complex z = h * linearRates[i];
        coefficients.e1[i] = std::exp(z);
        if (parameters.integrator == Integrator::etd2) {
            coefficients.q1[i] = h * phi(z, 1);
            coefficients.f1[i] = h * phi(z, 2);
        } else if (parameters.integrator == Integrator::etd4) {
            const Complex p1 = phi(z, 1), p2 = phi(z, 2), p3 = phi(z, 3);
            const Complex halfP1 = phi(0.5 * z, 1);
            const Complex halfP2 = phi(0.5 * z, 2);
            coefficients.e2[i] = std::exp(0.5 * z);
            coefficients.q1[i] = 0.5 * h * halfP1;
            coefficients.q2[i] = h * (0.5 * halfP1 - halfP2);
            coefficients.q3[i] = h * halfP2;
            coefficients.q4[i] = h * (p1 - 2.0 * p2);
            coefficients.q5[i] = 2.0 * h * p2;
            coefficients.f1[i] = h * (p1 - 3.0 * p2 + 4.0 * p3);
            coefficients.f2[i] = h * (p2 - 2.0 * p3);
            coefficients.f3[i] = h * (-p2 + 4.0 * p3);
        }
    }
    for (const SpectralField *values : coefficients.fields())
        requireFinite(*values, "time-integration coefficients");
    return coefficients;
}
