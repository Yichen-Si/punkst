#include "cooc_init.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cooc_init {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

// Block principal pivoting (Kim & Park 2011) for every row of
// min_X ||A X^T - B^T|| with X >= 0, given gram = A^T A and rhs = B A.
// Rows that share a passive set reuse one Cholesky factorization per round.
// Rows still infeasible after 5K rounds keep their last solution clipped at
// zero; their count is added to `unconverged`. With many topics the rows of a
// round are solved in parallel. Each row's arithmetic is the same either way,
// so the result does not depend on the thread count.
constexpr int kParallelNnlsTopics = 48;

MatrixXd nnls(const MatrixXd& gram, const MatrixXd& rhs, const MatrixXd& warm, uint64_t& unconverged) {
    using Passive = std::vector<Index>;
    using Group = std::pair<const Passive, std::vector<Index>>;
    const Index genes = rhs.rows(), topics = rhs.cols();
    const bool parallel = topics >= kParallelNnlsTopics;
    // Row-major so concurrent rows do not share cache lines.
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> result =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>::Zero(genes, topics);
    std::vector<Passive> sets(genes);
    std::vector<Index> best(genes, topics + 1);
    std::vector<int> retries(genes, 3);
    std::vector<char> again(genes, 0);
    std::vector<Index> pending;
    pending.reserve(genes);
    for (Index gene = 0; gene < genes; ++gene) {
        for (Index k = 0; k < topics; ++k) {
            if (warm(gene, k) > 0) sets[gene].push_back(k);
        }
        pending.push_back(gene);
    }
    // Solve one row on its current passive set and pivot if it is infeasible.
    const auto solveRow = [&](Index gene, const Passive& passive, const Eigen::LLT<MatrixXd>& solve) {
        const Index size = static_cast<Index>(passive.size());
        auto x = result.row(gene);
        x.setZero();
        if (size) {
            VectorXd b(size);
            for (Index j = 0; j < size; ++j) b(j) = rhs(gene, passive[j]);
            const VectorXd values = solve.solve(b);
            if (!values.allFinite()) throw std::runtime_error("Nonfinite co-occurrence NNLS solution");
            for (Index j = 0; j < size; ++j) x(passive[j]) = values(j);
        }
        const VectorXd gradient = gram * x.transpose() - rhs.row(gene).transpose();
        const double xTol = 1e-10 * x.cwiseAbs().maxCoeff();
        const double gTol = 1e-10 * rhs.row(gene).cwiseAbs().maxCoeff();
        Passive violations;
        std::vector<bool> inSet(topics, false);
        for (Index k : passive) inSet[k] = true;
        for (Index k = 0; k < topics; ++k) {
            if (inSet[k] ? x(k) < -xTol : gradient(k) < -gTol) violations.push_back(k);
        }
        if (violations.empty()) {
            x = x.cwiseMax(0);
            again[gene] = 0;
            return;
        }
        const Index count = static_cast<Index>(violations.size());
        if (count < best[gene]) {
            best[gene] = count;
            retries[gene] = 3;
        } else if (retries[gene] > 0) {
            --retries[gene];
        } else {
            violations = {violations.back()};
        }
        for (Index k : violations) inSet[k] = !inSet[k];
        auto& next = sets[gene];
        next.clear();
        for (Index k = 0; k < topics; ++k) {
            if (inSet[k]) next.push_back(k);
        }
        again[gene] = 1;
    };
    const auto solveGroup = [&](const Group& group) {
        const auto& [passive, rows] = group;
        const Index size = static_cast<Index>(passive.size());
        MatrixXd system(size, size);
        for (Index i = 0; i < size; ++i) {
            for (Index j = 0; j < size; ++j) system(i, j) = gram(passive[i], passive[j]);
        }
        Eigen::LLT<MatrixXd> solve;
        if (size) {
            solve.compute(system);
            if (solve.info() != Eigen::Success) throw std::runtime_error("Singular co-occurrence NNLS system");
        }
        if (parallel && rows.size() > 64) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, rows.size(), 64), [&](const auto& range) {
                for (size_t i = range.begin(); i != range.end(); ++i) solveRow(rows[i], passive, solve);
            });
        } else {
            for (Index gene : rows) solveRow(gene, passive, solve);
        }
    };
    for (Index round = 0; round <= 5 * topics && !pending.empty(); ++round) {
        std::map<Passive, std::vector<Index>> groups;
        for (Index gene : pending) groups[sets[gene]].push_back(gene);
        std::vector<const Group*> order;
        order.reserve(groups.size());
        for (const auto& group : groups) order.push_back(&group);
        if (parallel) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, order.size()), [&](const auto& range) {
                for (size_t i = range.begin(); i != range.end(); ++i) solveGroup(*order[i]);
            });
        } else {
            for (const Group* group : order) solveGroup(*group);
        }
        pending.clear();
        for (const Group* group : order) {
            for (Index gene : group->second) {
                if (again[gene]) pending.push_back(gene);
            }
        }
    }
    for (Index gene : pending) result.row(gene) = result.row(gene).cwiseMax(0);
    unconverged += pending.size();
    return MatrixXd(result);
}

MatrixXd gaussian(Index rows, Index cols, std::mt19937_64& rng) {
    std::normal_distribution<double> normal;
    MatrixXd matrix(rows, cols);
    for (Index i = 0; i < matrix.size(); ++i) matrix.data()[i] = normal(rng);
    return matrix;
}

MatrixXd orthogonalize(const MatrixXd& matrix) {
    MatrixXd basis(matrix.rows(), matrix.cols());
    const double tolerance = 1e-10 * matrix.colwise().norm().maxCoeff();
    Index accepted = 0;
    for (Index i = 0; i < matrix.cols(); ++i) {
        VectorXd column = matrix.col(i);
        for (int pass = 0; pass < 2; ++pass) {
            for (Index j = 0; j < accepted; ++j) {
                const double projection = basis.col(j).dot(column);
                column.array() -= projection * basis.col(j).array();
            }
        }
        const double norm = column.norm();
        if (norm > tolerance) basis.col(accepted++) = column / norm;
    }
    return basis.leftCols(accepted);
}

MatrixXd centered_samples(const Product& multiply, const MatrixXd& basis, const VectorXd& mean) {
    MatrixXd result = multiply(basis);
    for (Index k = 0; k < basis.cols(); ++k)
        result.col(k).array() -= mean.dot(basis.col(k));
    return result;
}

// Randomized block subspace iteration. Reorthogonalize after each covariance
// product and derive the covariance in the current basis from the centered
// samples directly. This keeps the small eigenproblem positive semidefinite.
MatrixXd whitening(const Product& multiply, Index genes, int topics,
    const VectorXd& mean, std::mt19937_64& rng, Fit& fit) {
    const Index width = std::min<Index>(genes, 3 * static_cast<Index>(topics) + 24);
    constexpr int maxIterations = 80;
    MatrixXd basis = orthogonalize(gaussian(genes, width, rng));
    for (int iteration = 0; iteration <= maxIterations; ++iteration) {
        if (basis.cols() < topics)
            throw std::runtime_error("Co-occurrence covariance rank is smaller than the requested topic count");
        const MatrixXd samples = centered_samples(multiply, basis, mean);
        MatrixXd covarianceImage = multiply(samples) / static_cast<double>(genes);
        for (Index k = 0; k < basis.cols(); ++k)
            covarianceImage.col(k).array() -= mean.array() * (samples.col(k).sum() / genes);
        Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(samples.transpose() * samples / genes);
        if (eigen.info() != Eigen::Success) throw std::runtime_error("Co-occurrence covariance eigensolve failed");
        const auto values = eigen.eigenvalues().tail(topics);
        const auto rotation = eigen.eigenvectors().rightCols(topics);
        const MatrixXd vectors = basis * rotation;
        const MatrixXd residual = covarianceImage * rotation - vectors * values.asDiagonal();
        const double largest = values(topics - 1);
        // Scale by the median kept eigenvalue: the largest is often an outlier
        // (tens of times the median), which would leave weak components loose.
        const double median = topics % 2 ? values(topics / 2) : 0.5 * (values(topics / 2 - 1) + values(topics / 2));
        fit.whiteningResidual = residual.colwise().norm().maxCoeff() / std::max(median, 1e-30);
        // At the iteration cap keep the current eigenpairs; the caller warns.
        fit.whiteningHitCap = iteration == maxIterations && fit.whiteningResidual > 1e-4;
        if (fit.whiteningResidual <= 1e-4 || iteration == maxIterations) {
            if (!(values(0) > largest * 1e-12 && largest > 0))
                throw std::runtime_error("Co-occurrence covariance rank is smaller than the requested topic count");
            return vectors * values.cwiseSqrt().cwiseInverse().asDiagonal();
        }
        basis = orthogonalize(covarianceImage);
    }
    return {};
}

MatrixXd decorrelate(const MatrixXd& rotation) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(rotation.transpose() * rotation);
    if (eigen.info() != Eigen::Success ||
        !(eigen.eigenvalues()(0) > 1e-14 * eigen.eigenvalues().maxCoeff()))
        throw std::runtime_error("FastICA rotation lost rank");
    return rotation * eigen.eigenvectors()
        * eigen.eigenvalues().cwiseSqrt().cwiseInverse().asDiagonal()
        * eigen.eigenvectors().transpose();
}

} // namespace

Fit nmf(const Product& multiply, Index genes, int topics, double maxValue,
    double sum, double squaredNorm, const VectorXd& scale,
    double tolerance, int maxIterations, std::mt19937_64& rng) {
    Fit fit;
    MatrixXd h(genes, topics);
    std::uniform_real_distribution<double> uniform(0, 2 * std::sqrt(sum / genes / genes / topics));
    for (Index i = 0; i < h.size(); ++i) h.data()[i] = uniform(rng);
    MatrixXd w = h, ch = multiply(h);
    const MatrixXd penalty = maxValue * maxValue * MatrixXd::Identity(topics, topics);
    Eigen::VectorXd history(6);
    auto residual = [&] {
        const double error = squaredNorm - 2 * (h.array() * ch.array()).sum()
            + (h.transpose() * h).squaredNorm();
        return std::sqrt(std::max(0.0, error) / squaredNorm);
    };
    history(0) = residual();
    double best = std::numeric_limits<double>::infinity();
    MatrixXd bestH;
    bool converged = false;
    for (int step = 1; step <= maxIterations; ++step) {
        w = nnls(h.transpose() * h + penalty, ch + maxValue * maxValue * h, w, fit.nnlsUnconverged);
        h = nnls(w.transpose() * w + penalty, multiply(w) + maxValue * maxValue * w, h, fit.nnlsUnconverged);
        // Reciprocal rescaling preserves WH^T and minimizes the symmetry
        // penalty along each component's scale direction.
        for (int k = 0; k < topics; ++k) {
            const double wn = w.col(k).norm(), hn = h.col(k).norm();
            if (wn > 0 && hn > 0) {
                const double balance = std::sqrt(hn / wn);
                w.col(k) *= balance;
                h.col(k) /= balance;
            }
        }
        ch = multiply(h);
        const double current = residual();
        if (!std::isfinite(current)) throw std::runtime_error("Nonfinite symmetric NMF residual");
        if (current < best) {
            best = current;
            bestH = h;
        }
        fit.iterations = step;
        if (step >= 5) {
            const double previous = history((step - 5) % 6);
            if (std::abs(previous - current) <= tolerance * std::max(previous, 1e-15)) {
                converged = true;
                break;
            }
        }
        history(step % 6) = current;
    }
    fit.hitCap = !converged;
    fit.residual = best;
    fit.profiles = scale.asDiagonal() * bestH;
    return fit;
}

Fit ica(const Product& multiply, Index genes, int topics, double tolerance,
    int maxIterations, std::mt19937_64& rng) {
    if (topics >= genes) throw std::runtime_error("FastICA needs more active genes than topics");
    const VectorXd mean = multiply(MatrixXd::Ones(genes, 1)).col(0) / genes;
    Fit fit;
    const MatrixXd white = whitening(multiply, genes, topics, mean, rng, fit);
    const MatrixXd z = centered_samples(multiply, white, mean);
    const MatrixXd whitenedCovariance = z.transpose() * z / genes;
    if ((whitenedCovariance - MatrixXd::Identity(topics, topics)).cwiseAbs().maxCoeff() > 1e-6)
        throw std::runtime_error("FastICA whitened covariance differs from identity");
    MatrixXd rotation = orthogonalize(gaussian(topics, topics, rng));
    if (rotation.cols() != topics) throw std::runtime_error("FastICA starting rotation lost rank");
    for (int step = 1; step <= maxIterations; ++step) {
        MatrixXd response = (z * rotation).array().tanh();
        const VectorXd derivative = (1 - response.array().square()).colwise().mean();
        MatrixXd next = decorrelate(z.transpose() * response / genes - rotation * derivative.asDiagonal());
        fit.residual = (1 - (rotation.transpose() * next).diagonal().array().abs()).abs().maxCoeff();
        rotation.swap(next);
        fit.iterations = step;
        if (fit.residual < tolerance) break;
    }
    fit.hitCap = fit.residual >= tolerance;
    const MatrixXd signedProfiles = white * rotation;
    fit.profiles = signedProfiles.cwiseAbs();
    fit.minorityMass.resize(topics);
    for (int k = 0; k < topics; ++k) {
        const double mass = fit.profiles.col(k).sum();
        fit.minorityMass(k) = 0.5 * (1 - std::abs(signedProfiles.col(k).sum()) / mass);
    }
    return fit;
}

} // namespace cooc_init
