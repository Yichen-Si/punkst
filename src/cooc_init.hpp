#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <random>

namespace cooc_init {

using Product = std::function<Eigen::MatrixXd(const Eigen::MatrixXd&)>;

struct Fit {
    Eigen::MatrixXd profiles;
    Eigen::VectorXd minorityMass;
    int iterations = 0;
    double residual = 0;
    double whiteningResidual = 0;
    bool whiteningHitCap = false;
    bool hitCap = false;
};

Fit nmf(const Product& multiply, Eigen::Index genes, int topics, double maxValue,
    double sum, double squaredNorm, const Eigen::VectorXd& scale,
    double tolerance, int maxIterations, std::mt19937_64& rng);
Fit ica(const Product& multiply, Eigen::Index genes, int topics,
    double tolerance, int maxIterations, std::mt19937_64& rng);

} // namespace cooc_init
