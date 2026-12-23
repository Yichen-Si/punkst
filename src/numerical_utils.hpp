#pragma once

#include <vector>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <cassert>
#include <algorithm>
#include <numeric>
#include <array>
#include <type_traits>
#include "error.hpp"

#include "Eigen/Core"
#include "Eigen/Dense"
#include "Eigen/Sparse"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template<typename Scalar>
using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr double TINY = 1e-300;

// Euclidean projection onto {x >= 0, sum(x) = mass}.
inline Eigen::VectorXd project_to_simplex(
    const Eigen::Ref<const Eigen::VectorXd>& values, double mass) {
    if (!std::isfinite(mass) || mass < 0.0 || !values.allFinite()
        || (values.size() == 0 && mass > 0.0)) {
        throw std::invalid_argument("Invalid simplex projection input");
    }
    Eigen::VectorXd result = Eigen::VectorXd::Zero(values.size());
    if (mass == 0.0) return result;
    std::vector<double> ordered(values.data(), values.data() + values.size());
    std::sort(ordered.begin(), ordered.end(), std::greater<double>());
    double cumulative = 0.0, threshold = 0.0;
    for (Eigen::Index j = 0; j < values.size(); ++j) {
        cumulative += ordered[j];
        const double candidate = (cumulative - mass) / static_cast<double>(j + 1);
        if (ordered[j] > candidate) threshold = candidate;
    }
    result = (values.array() - threshold).max(0.0);
    return result;
}

/**
 * Scalar numerical primitives
 */

 double safe_log10(double x);
inline double safe_log(double x) {
    return std::log(std::max(x, TINY));
}

template <typename T>
inline T clamp(T x, T a, T b) {
    return x < a ? a : (x > b ? b : x);
}

template <typename T>
inline T expit(T x) {
    // Handles large |x| without overflow.
    if (x >= T(0)) {
        const T z = std::exp(-x);
        return T(1) / (T(1) + z);
    }
    const T z = std::exp(x);
    return z / (T(1) + z);
}

// exp(z)/(1+exp(z))
inline double sigmoid_stable(double z) {
    if (z >= 0) {
        double ez = std::exp(-z);
        return 1.0 / (1.0 + ez);
    }
    double ez = std::exp(z);
    return ez / (1.0 + ez);

}
inline Eigen::ArrayXd sigmoid_stable(const Eigen::ArrayXd& z) {
    Eigen::ArrayXd result(z.size());
    Eigen::ArrayXd ez = z.exp();
    Eigen::ArrayXd emz= (-z).exp();
    result = (z>=0).select(1.0/(1.0+emz), ez/(1.0+ez));
    return result;
}

// log(1 + exp(z))
inline double softplus_stable(double z) {
    if (z > 40.0) return z; // log(1+exp(z)) ~ z
    if (z < -40.0) return std::exp(z); // ~ exp(z)
    return std::log1p(std::exp(z));
}
inline Eigen::ArrayXd softplus_stable(const Eigen::ArrayXd& z) {
    Eigen::ArrayXd result(z.size());
    const double hi = 40.0;
    const double lo = -40.0;
    result = (z > hi).select(z,
             (z < lo).select(z.exp(), (z.exp() + 1.0).log()));
    return result;
}

// eps + tau * log(1 + exp((x-eps)/tau))
inline double smooth_floor(double x, double eps, double tau, double* slope_out) {
    if (tau <= 0) {
        if (slope_out) *slope_out = (x > eps) ? 1.0 : 0.0;
        return (x > eps) ? x : eps;
    }
    double z = (x - eps) / tau;
    double sp = softplus_stable(z); // log(1+exp(z))
    double s  = sigmoid_stable(z);  // d/dz softplus = sigmoid
    if (slope_out) *slope_out = s;  // d/dx = (1/tau)*tau*s = s
    return eps + tau * sp;
}

double logit(double x);
float logit(float x);
inline double logsumexp(const std::vector<double>& x) {
    double m = *std::max_element(x.begin(), x.end());
    if (!std::isfinite(m)) {
        return m;
    }
    double s = 0.0;
    for (double v : x) {
        s += std::exp(v - m);
    }
    return m + std::log(s);
}

/**
 * Special functions and probability distributions
 */

inline double log_beta_fn(double a, double b) {
    if (!(a > 0.0 && b > 0.0)) {
        throw std::invalid_argument("invalid beta shapes");
    }
    return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
}
inline double log_beta_density(double x, double c, double d) {
    if (!(x > 0.0 && x < 1.0)) {
        return NEG_INF;
    }
    return (c - 1.0) * std::log(x) + (d - 1.0) * std::log1p(-x) - log_beta_fn(c, d);
}

template<typename T>
long double factorial(T n) {
    // Handle invalid input for which factorial is undefined.
    if (n < 0) {
        throw std::domain_error("Factorial is not defined for negative numbers.");
    }

    // --- Lookup Table (n <= 20) ---
    constexpr int PRECOMPUTED_LIMIT = 21;
    static const std::array<unsigned long long, PRECOMPUTED_LIMIT> small_factorials = {
        1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800,
        39916800, 479001600, 6227020800, 87178291200, 1307674368000,
        20922789888000, 355687428096000, 6402373705728000,
        121645100408832000, 2432902008176640000
    };

    if (n < PRECOMPUTED_LIMIT) {
        return static_cast<long double>(small_factorials[(uint32_t) n]);
    }

    // --- Stirling-Ramanujan Approximation (n > 20) ---
    // ln(n!) ≈ n*ln(n) - n + 0.5*ln(2*π*n) + 1/(12n)
    long double n_ld = static_cast<long double>(n);
    long double log_factorial = n_ld * std::log(n_ld) - n_ld +
                                0.5L * std::log(2 * M_PI * n_ld) +
                                1.0L / (12.0L * n_ld);

    return std::exp(log_factorial);
}

template<typename T>
long double log_factorial(T n) {
    // Handle invalid input for which factorial is undefined.
    if (n < 0) {
        throw std::domain_error("Factorial is not defined for negative numbers.");
    }

    // --- Lookup Table (n <= 20) ---
    constexpr int PRECOMPUTED_LIMIT = 21;
    static const std::array<unsigned long long, PRECOMPUTED_LIMIT> small_factorials = {
        1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800,
        39916800, 479001600, 6227020800, 87178291200, 1307674368000,
        20922789888000, 355687428096000, 6402373705728000,
        121645100408832000, 2432902008176640000
    };

    if (n < PRECOMPUTED_LIMIT) {
        return std::log(static_cast<long double>(small_factorials[(uint32_t) n]));
    }

    // --- Stirling-Ramanujan Approximation (n > 20) ---
    // ln(n!) ≈ n*ln(n) - n + 0.5*ln(2*π*n) + 1/(12n)
    long double n_ld = static_cast<long double>(n);
    return n_ld * std::log(n_ld) - n_ld +
           0.5L * std::log(2 * M_PI * n_ld) +
           1.0L / (12.0L * n_ld);
}

// Fixed-order numerical integration in log space.
struct GaussLegendre16 {
    static constexpr int Q = 16;
    static constexpr std::array<double, Q> node = {
        -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
        -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
         0.0950125098376374,  0.2816035507792589,  0.4580167776572274,  0.6178762444026438,
         0.7554044083550030,  0.8656312023878318,  0.9445750230732326,  0.9894009349916499
    };
    static constexpr std::array<double, Q> weight = {
        0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
        0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
        0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
        0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541
    };

    template <class LogF>
    static double log_integrate(LogF logf, double l, double u, int32_t subdivisions = 1) {
        if (!(l < u)) {
            throw std::invalid_argument("invalid integration interval");
        }
        subdivisions = std::max<int32_t>(1, subdivisions);
        std::vector<double> all_terms;
        all_terms.reserve(static_cast<size_t>(subdivisions) * Q);
        const double width = (u - l) / static_cast<double>(subdivisions);
        for (int32_t s = 0; s < subdivisions; ++s) {
            const double a = l + static_cast<double>(s) * width;
            const double b = a + width;
            const double mid = 0.5 * (a + b);
            const double half = 0.5 * (b - a);
            for (int32_t j = 0; j < Q; ++j) {
                const double x = mid + half * node[j];
                all_terms.push_back(std::log(half) + std::log(weight[j]) + logf(x));
            }
        }
        return logsumexp(all_terms);
    }
};

// Psi (digamma) function (not optimized for maximum accuracy)
template<typename T>
T psi(T x) {
    const T EULER = 0.577215664901532860606512090082402431;
    if (x <= 1e-6) {
        // psi(x) ~ -EULER - 1/x when x is very small
        return -EULER - 1.0 / x;
    }
    T result = 0.0;
    // Increment x until it is large enough
    while (x < 6) {
        result -= 1.0 / x;
        x += 1;
    }
    T r = 1.0 / x;
    result += std::log(x) - 0.5 * r;
    r = r * r;
    result -= r * ((1.0/12.0) - r * ((1.0/120.0) - r * (1.0/252.0)));
    return result;
}

// Trigamma function for positive arguments.
template<typename T>
T trigamma(T x) {
    if (!(x > 0) || !std::isfinite(x)) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    T result = 0;
    while (x < 20) {
        result += 1 / (x * x);
        x += 1;
    }
    const T inv = 1 / x;
    const T inv2 = inv * inv;
    result += inv + inv2 / 2
        + inv2 * inv / 6
        - inv2 * inv2 * inv / 30
        + inv2 * inv2 * inv2 * inv / 42
        - inv2 * inv2 * inv2 * inv2 * inv / 30;
    return result;
}

template<typename VectorType>
VectorType expect_log_sticks(const VectorType& alpha, const VectorType& beta) {
    assert(alpha.size() == beta.size() && "alpha and beta must have same length");
    using Scalar = typename VectorType::Scalar;
    const int K = alpha.size();
    // psi(alpha + beta)
    VectorType dig_sum = (alpha.array() + beta.array())
        .unaryExpr([](Scalar s){ return psi(s); });
    // ElogW_j    = psi(α_j) - psi(α_j + β_j)
    // Elog1_W_j  = psi(β_j) - psi(α_j + β_j)
    VectorType ElogW = alpha.array()
        .unaryExpr([](Scalar s){ return psi(s); }) - dig_sum.array();
    VectorType Elog1_W = beta.array()
        .unaryExpr([](Scalar s){ return psi(s); }) - dig_sum.array();
    // ElogSigma_k = ElogW_k + \sum_{l=1}^{k-1} Elog1_W_l
    VectorType result = ElogW;
    Scalar running_sum = 0;
    for (int j = 0; j < K - 1; ++j) {
        running_sum += Elog1_W(j);
        result(j + 1) += running_sum;
    }
    return result;
}

// exp(E[log X]) for X ~ Dir(\alpha), \alpha_0 := \sum_k \alpha_k
// = exp(psi(\alpha_k) - psi(\alpha_0))
template<typename T>
void dirichlet_expectation_1d(std::vector<T>& alpha, std::vector<T>& out, T eps = 1e-6) {
    size_t size = alpha.size();
    T total = 0.0;
    // Add the prior and compute total
    for (size_t i = 0; i < size; i++) {
        alpha[i] += eps;
        total += alpha[i];
    }
    T psi_total = psi(total);
    // Compute the exponentiated psi differences.
    for (size_t i = 0; i < size; i++) {
        out[i] = std::exp(psi(alpha[i]) - psi_total);
    }
}

// Vector version
template<typename Derived>
Derived dirichlet_expectation_1d(const Eigen::MatrixBase<Derived>& alpha,
                                 double eps = 1e-6) {
    using Scalar = typename Derived::Scalar;
    Derived tmp = alpha.array() + eps;
    Scalar psi_total = psi(tmp.sum());
    tmp = tmp.unaryExpr([](Scalar x) {return psi(x);});
    return (tmp.array() - psi_total).exp();
}

template<typename Derived>
Derived dirichlet_entropy_1d(const Eigen::MatrixBase<Derived>& alpha,
                             double eps = 1e-6) {
    using Scalar = typename Derived::Scalar;
    Derived tmp = alpha.array() + eps;
    Scalar psi_total = psi(tmp.sum());
    tmp = tmp.unaryExpr([](Scalar x) {return psi(x);});
    return tmp.array() - psi_total;
}

// exp(E[log X]) for X ~ Dir(\alpha), \alpha_0 := \sum_k \alpha_k
inline constexpr double dirichlet_expectation_epsilon = 1e-6;

template<typename Derived>
Derived dirichlet_expectation_2d(const Eigen::MatrixBase<Derived>& alpha, bool colwise = false, double eps = dirichlet_expectation_epsilon) {
    using Scalar = typename Derived::Scalar;
    if (colwise) {
        int32_t K = alpha.rows();
        auto psi_totals = (alpha.colwise().sum().array() + eps * K)
                .unaryExpr([](Scalar x){ return psi(x); }).matrix();
        Derived result = (alpha.array() + eps)
                .unaryExpr([](Scalar x){ return psi(x); });
        result.rowwise() -= psi_totals;
        return result.array().exp();
    }
    int32_t K = alpha.cols();
    auto psi_totals = (alpha.rowwise().sum().array() + eps * K)
            .unaryExpr([](Scalar x){ return psi(x); }).matrix();
    Derived result = (alpha.array() + eps)
            .unaryExpr([](Scalar x){ return psi(x); });
    result.colwise() -= psi_totals;
    return result.array().exp();
}

// E[log X] for X ~ Dir(\alpha), \alpha_0 := \sum_k \alpha_k
template<typename Derived>
Derived dirichlet_entropy_2d(const Eigen::MatrixBase<Derived>& alpha, bool colwise = false, double eps = 1e-6) {
    using Scalar = typename Derived::Scalar;
    if (colwise) {
        int32_t K = alpha.rows();
        auto psi_totals = (alpha.colwise().sum().array() + eps * K)
                .unaryExpr([](Scalar x){ return psi(x); }).matrix();
        Derived result = (alpha.array() + eps)
                .unaryExpr([](Scalar x){ return psi(x); });
        result.rowwise() -= psi_totals;
        return result;
    }
    int32_t K = alpha.cols();
    auto psi_totals = (alpha.rowwise().sum().array() + eps * K)
            .unaryExpr([](Scalar x){ return psi(x); }).matrix();
    Derived result = (alpha.array() + eps)
            .unaryExpr([](Scalar x){ return psi(x); });
    result.colwise() -= psi_totals;
    return result;
}

/**
 * Matrix normalization and transformation
 */

 template<typename Derived>
void rowSoftmaxInPlace(Eigen::MatrixBase<Derived>& mat)
{
    using Scalar = typename Derived::Scalar;
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> maxCoeffs = mat.rowwise().maxCoeff();
    mat.colwise() -= maxCoeffs;
    mat = mat.array().exp();
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> row_sums = mat.rowwise().sum();
    // safe inverse
    for (int i = 0; i < row_sums.size(); ++i) {
        if (row_sums(i) < std::numeric_limits<Scalar>::epsilon()) {
            row_sums(i) = Scalar(1);
        } else {
            row_sums(i) = Scalar(1) / row_sums(i);
        }
    }
    mat.array().colwise() *= row_sums.array();
}

template<typename Derived>
void softmaxInPlace(Eigen::MatrixBase<Derived>& vec) {
    using Scalar = typename Derived::Scalar;
    Scalar maxCoeff = vec.maxCoeff();
    vec.array() -= maxCoeff;
    vec = vec.array().exp();
    Scalar sum = vec.sum();
    if (sum <= std::numeric_limits<Scalar>::epsilon()) {
        vec.setConstant(Scalar(1) / vec.size());
    } else {
        vec /= sum;
    }
}

template <typename Scalar>
void rowSoftmaxInPlace(Eigen::SparseMatrix<Scalar, Eigen::RowMajor>& mat) {
    using Real = RealScalar<Scalar>;
    for (int i = 0; i < mat.outerSize(); ++i) {
        // First pass: find max for numerical stability
        Real rowMax = -std::numeric_limits<Real>::infinity();
        for (typename Eigen::SparseMatrix<Scalar, Eigen::RowMajor>::InnerIterator it(mat, i); it; ++it) {
            if (it.value() > rowMax) {
                rowMax = it.value();
            }
        }
        // Second pass: compute exponentials and sum
        Real rowSum(0);
        for (typename Eigen::SparseMatrix<Scalar, Eigen::RowMajor>::InnerIterator it(mat, i); it; ++it) {
            double expVal = std::exp(it.value() - rowMax);
            it.valueRef() = Scalar(expVal);
            rowSum += expVal;
        }
        // Third pass: normalize
        if (rowSum > std::numeric_limits<Real>::epsilon()) {
            Real invRowSum = Real(1) / rowSum;
            for (typename Eigen::SparseMatrix<Scalar, Eigen::RowMajor>::InnerIterator it(mat, i); it; ++it) {
                it.valueRef() *= invRowSum;
            }
        }
    }
}

template <typename Scalar, int StorageOrder>
void rowNormalizeInPlace(Eigen::SparseMatrix<Scalar, StorageOrder>& mat, bool nonNeg = true) {
    using Real = RealScalar<Scalar>;
    if constexpr (StorageOrder == Eigen::RowMajor) {
        for (int i = 0; i < mat.outerSize(); ++i) {
            Real rowNormL1(0);
            // First pass: compute L1 norm for row i
            if (nonNeg) {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                    rowNormL1 += it.value();
                }
            } else {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                    rowNormL1 += std::abs(it.value());
                }
            }
            if (rowNormL1 > std::numeric_limits<Real>::epsilon()) {
                Real invRowNormL1 = Real(1) / rowNormL1;
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                    it.valueRef() *= invRowNormL1;
                }
            }
        }
    } else {
        Eigen::Matrix<Real, Eigen::Dynamic, 1> rowNormsL1 = Eigen::Matrix<Real, Eigen::Dynamic, 1>::Zero(mat.rows());
        if (nonNeg) {
            for (int j = 0; j < mat.outerSize(); ++j) {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                    rowNormsL1(it.row()) += it.value();
                }
            }
        } else {
            for (int j = 0; j < mat.outerSize(); ++j) {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                    rowNormsL1(it.row()) += std::abs(it.value());
                }
            }
        }
        Eigen::Matrix<Real, Eigen::Dynamic, 1> invRowNormsL1 = Eigen::Matrix<Real, Eigen::Dynamic, 1>::Zero(mat.rows());
        for (int i = 0; i < mat.rows(); ++i) {
            if (rowNormsL1(i) > std::numeric_limits<Real>::epsilon()) {
                invRowNormsL1(i) = Real(1) / rowNormsL1(i);
            }
        }
        for (int j = 0; j < mat.outerSize(); ++j) {
            for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                it.valueRef() *= invRowNormsL1(it.row());
            }
        }
    }
}

template <typename Derived>
void rowNormalizeInPlace(Eigen::MatrixBase<Derived>& mat, bool nonNeg = true) {
    using Real = RealScalar<typename Derived::Scalar>;
    using RealVector = Eigen::Matrix<Real, Derived::RowsAtCompileTime, 1>;
    RealVector rowNorms;
    if (nonNeg) {
        rowNorms = mat.rowwise().sum();
    } else {
        rowNorms = mat.rowwise().template lpNorm<1>();
    }
    RealVector invRowNorms = rowNorms.array().unaryExpr([](Real v) {
        return (v > std::numeric_limits<Real>::epsilon()) ? (Real(1) / v) : Real(0);
    });
    mat.array().colwise() *= invRowNorms.array();
}

template <typename Derived>
Eigen::Matrix<typename Derived::Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
rowNormalize(const Eigen::MatrixBase<Derived>& X)
{
    using Scalar = typename Derived::Scalar;
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> out(X.rows(), X.cols());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
        Scalar s = X.row(i).sum();
        if (s != Scalar(0)) {
            out.row(i) = X.row(i) / s;
        } else {
            out.row(i).setZero();
        }
    }
    return out;
}

// Column normalization and sparse transform-and-normalize utilities
template <typename Scalar, int StorageOrder>
void colNormalizeInPlace(Eigen::SparseMatrix<Scalar, StorageOrder>& mat, bool nonNeg = true) {
    using Real = RealScalar<Scalar>;
    if constexpr (StorageOrder == Eigen::ColMajor) {
        for (int j = 0; j < mat.outerSize(); ++j) {
            Real colNormL1(0);
            if (nonNeg) {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                    colNormL1 += it.value();
                }
            } else {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                    colNormL1 += std::abs(it.value());
                }
            }
            if (colNormL1 > std::numeric_limits<Real>::epsilon()) {
                Real invColNormL1 = Real(1) / colNormL1;
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                    it.valueRef() *= invColNormL1;
                }
            }
        }
    } else {
        Eigen::Matrix<Real, 1, Eigen::Dynamic> invColNormsL1 = Eigen::Matrix<Real, 1, Eigen::Dynamic>::Zero(mat.cols());
        if (nonNeg) {
            for (int i = 0; i < mat.outerSize(); ++i) {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                    invColNormsL1(it.col()) += it.value();
                }
            }
        } else {
            for (int i = 0; i < mat.outerSize(); ++i) {
                for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                    invColNormsL1(it.col()) += std::abs(it.value());
                }
            }
        }
        for (int j = 0; j < mat.cols(); ++j) {
            if (invColNormsL1(j) > std::numeric_limits<Real>::epsilon()) {
                invColNormsL1(j) = Real(1) / invColNormsL1(j);
            } else {
                invColNormsL1(j) = Real(0);
            }
        }
        for (int i = 0; i < mat.outerSize(); ++i) {
            for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                it.valueRef() *= invColNormsL1(it.col());
            }
        }
    }
}

template <typename Derived>
void colNormalizeInPlace(Eigen::MatrixBase<Derived>& mat, bool nonNeg = true) {
    using Real = RealScalar<typename Derived::Scalar>;
    using RealVector = Eigen::Matrix<Real, Derived::ColsAtCompileTime, 1>;
    RealVector colNorms;
    if (nonNeg) {
        colNorms = mat.colwise().sum();
    } else {
        colNorms = mat.colwise().template lpNorm<1>();
    }
    RealVector invColNorms = colNorms.array().unaryExpr([](Real v) {
        return (v > std::numeric_limits<Real>::epsilon()) ? (Real(1) / v) : Real(0);
    });
    mat.array().rowwise() *= invColNorms.transpose().array();
}

template <typename Scalar, int StorageOrder, typename UnaryOp>
void transformAndRowNormalize(Eigen::SparseMatrix<Scalar, StorageOrder>& mat, UnaryOp&& op) {
    using Real = RealScalar<Scalar>;
    const Real zero(0);
    const Real eps = std::numeric_limits<Real>::min();

    if constexpr (StorageOrder == Eigen::RowMajor) {
        for (int i = 0; i < mat.outerSize(); ++i) {
            Real rowSum = zero;
            for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                Real v = static_cast<Real>(it.value());
                Real transformed = static_cast<Real>(op(v));
                if (!std::isfinite(transformed) || transformed < zero) {
                    transformed = zero;
                }
                it.valueRef() = static_cast<Scalar>(transformed);
                rowSum += transformed;
            }

            // Treat tiny sums as zero to avoid 1 / tiny -> inf
            if (rowSum <= eps) {
                continue;
            }

            const Real invRowSum = Real(1) / rowSum;
            for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, i); it; ++it) {
                Real v = static_cast<Real>(it.value()) * invRowSum;
                if (!std::isfinite(v)) {
                    v = zero; // safety belt
                }
                it.valueRef() = static_cast<Scalar>(v);
            }
        }
    } else {
        Eigen::Matrix<Real, Eigen::Dynamic, 1> rowSum(mat.rows());
        rowSum.setZero();
        for (int j = 0; j < mat.outerSize(); ++j) {
            for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                Real v = static_cast<Real>(it.value());
                Real transformed = static_cast<Real>(op(v));
                if (!std::isfinite(transformed) || transformed < zero) {
                    transformed = zero;
                }
                it.valueRef() = static_cast<Scalar>(transformed);
                rowSum(it.row()) += transformed;
            }
        }
        Eigen::Matrix<Real, Eigen::Dynamic, 1> invRowSum(mat.rows());
        invRowSum.setZero();
        for (int i = 0; i < mat.rows(); ++i) {
            if (rowSum(i) > eps) {
                invRowSum(i) = Real(1) / rowSum(i);
            }
        }
        for (int j = 0; j < mat.outerSize(); ++j) {
            for (typename Eigen::SparseMatrix<Scalar, StorageOrder>::InnerIterator it(mat, j); it; ++it) {
                Real v = static_cast<Real>(it.value()) * invRowSum(it.row());
                if (!std::isfinite(v)) {
                    v = zero;
                }
                it.valueRef() = static_cast<Scalar>(v);
            }
        }
    }
}

// expit + row-normalize wrapper
template <typename Scalar, int StorageOrder>
void expitAndRowNormalize(Eigen::SparseMatrix<Scalar, StorageOrder>& mat) {
    transformAndRowNormalize(mat, [](auto x) {
        using Real = RealScalar<decltype(x)>;
        return expit(static_cast<Real>(x));
    });
}

template <typename Derived>
Eigen::VectorXd rowQuadraticForms(const Eigen::MatrixBase<Derived>& values,
        const Eigen::MatrixXd& gram, Eigen::Index blockRows = 64)
{
    if (values.cols() != gram.rows() || gram.rows() != gram.cols()) {
        throw std::invalid_argument("values/Gram dimensions do not match");
    }
    if (blockRows <= 0) {
        throw std::invalid_argument("quadratic-form block size must be positive");
    }

    const Eigen::Index N = values.rows();
    const Eigen::Index K = values.cols();
    Eigen::VectorXd out = Eigen::VectorXd::Zero(N);
    tbb::parallel_for(tbb::blocked_range<Eigen::Index>(0, N, blockRows),
        [&](const tbb::blocked_range<Eigen::Index>& range) {
            const Eigen::Index nRows = range.end() - range.begin();
            RowMajorMatrixXd projected(nRows, K);
            projected.noalias() =
                values.middleRows(range.begin(), nRows) * gram;
            for (Eigen::Index local = 0; local < nRows; ++local) {
                const Eigen::Index i = range.begin() + local;
                out(i) = projected.row(local).dot(values.row(i));
            }
        });
    return out;
}

/**
 * Compositional data analysis
*/

Eigen::MatrixXd normalized_helmert(int32_t parts);
void normalize_compositions(RowMajorMatrixXd& values,
    double floor = 1e-12);
bool is_normalized_helmert(
    const Eigen::Ref<const Eigen::MatrixXd>& matrix,
    double tolerance = 1e-12);
RowMajorMatrixXd ilr_transform(
    const Eigen::Ref<const RowMajorMatrixXd>& values,
    const Eigen::Ref<const Eigen::MatrixXd>& helmert,
    double floor = 1e-12);

struct EntropyStats {
    Eigen::VectorXd entropy;
    Eigen::VectorXd sh_lcr;
    Eigen::VectorXd sh_q;
};

// Matrix similarity and entropy diagnostics
template <typename Derived>
Eigen::MatrixXd pairwiseCosineSimilarityRows(const Eigen::MatrixBase<Derived>& X)
{
    const Eigen::Index K = X.rows();
    Eigen::MatrixXd sim = Eigen::MatrixXd::Zero(K, K);
    Eigen::VectorXd rowNorms = Eigen::VectorXd::Zero(K);
    for (Eigen::Index k = 0; k < K; ++k) {
        rowNorms(k) = X.row(k).norm();
        sim(k, k) = 1.0;
    }
    for (Eigen::Index k = 0; k < K; ++k) {
        for (Eigen::Index l = k + 1; l < K; ++l) {
            const double denom = rowNorms(k) * rowNorms(l);
            double cosine = 0.0;
            if (denom > 0.0) {
                cosine = X.row(k).dot(X.row(l)) / denom;
                cosine = std::clamp(cosine, 0.0, 1.0);
            }
            sim(k, l) = cosine;
            sim(l, k) = cosine;
        }
    }
    return sim;
}

template <typename Derived>
EntropyStats computeThetaEntropyStats(const Eigen::MatrixBase<Derived>& theta, const Eigen::MatrixXd& similarity, Eigen::Index blockRows = 64)
{
    if (theta.cols() != similarity.rows() || similarity.rows() != similarity.cols()) {
        throw std::invalid_argument("theta/similarity dimensions do not match");
    }
    if (blockRows <= 0) {
        throw std::invalid_argument("entropy block size must be positive");
    }

    const Eigen::Index N = theta.rows();
    const Eigen::Index K = theta.cols();
    EntropyStats stats;
    stats.entropy = Eigen::VectorXd::Zero(N);
    stats.sh_lcr = Eigen::VectorXd::Zero(N);
    stats.sh_q = Eigen::VectorXd::Zero(N);

    tbb::parallel_for(tbb::blocked_range<Eigen::Index>(0, N, blockRows),
        [&](const tbb::blocked_range<Eigen::Index>& range) {
            const Eigen::Index nRows = range.end() - range.begin();
            RowMajorMatrixXd projected(nRows, K);
            projected.noalias() =
                theta.middleRows(range.begin(), nRows) * similarity;
            for (Eigen::Index local = 0; local < nRows; ++local) {
                const Eigen::Index i = range.begin() + local;
                const double thetaSum = theta.row(i).sum();
                if (thetaSum <= 0.0) {
                    continue;
                }
                const double inverseSum = 1.0 / thetaSum;
                double entropy = 0.0;
                double shLcr = 0.0;
                double thetaZtheta = 0.0;
                for (Eigen::Index k = 0; k < K; ++k) {
                    const double pk = theta(i, k) * inverseSum;
                    if (pk <= 0.0) {
                        continue;
                    }
                    const double rawZk =
                        projected(local, k) * inverseSum;
                    const double zk = std::max(
                        rawZk,
                        std::numeric_limits<double>::min());
                    entropy -= pk * std::log(pk);
                    shLcr -= pk * std::log(zk);
                    thetaZtheta += pk * rawZk;
                }
                stats.entropy(i) = entropy;
                stats.sh_lcr(i) = shLcr;
                stats.sh_q(i) = 1.0 - thetaZtheta;
            }
        });
    return stats;
}

/**
 * Statistical analysis utilities
 */

// Sample statistics
double median(std::vector<double> v);
double mad(const std::vector<double>& x, double scale = 1.4826);
template <class Derived>
Eigen::Matrix<typename Eigen::NumTraits<typename Derived::Scalar>::Real,
    Eigen::Dynamic, 1> columnMedians(const Eigen::DenseBase<Derived>& X)
{
    using Scalar     = typename Derived::Scalar;
    using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
    using Index      = Eigen::Index;
    // Reject complex types at compile time
    static_assert(!Eigen::NumTraits<Scalar>::IsComplex,
                  "columnMedians: complex types are not supported.");
    const Index nRows = X.rows();
    const Index nCols = X.cols();
    Eigen::Matrix<RealScalar, Eigen::Dynamic, 1> medians(nCols);
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> col(nRows);
    for (Index j = 0; j < nCols; ++j) {
        col = X.col(j);
        std::sort(col.data(), col.data() + nRows);
        if (nRows % 2 == 1) {
            medians(j) = static_cast<RealScalar>(col(nRows / 2));
        } else {
            const Index k = nRows / 2;
            medians(j) = RealScalar(0.5) * (static_cast<RealScalar>(col(k - 1)) + static_cast<RealScalar>(col(k)));
        }
    }
    return medians;
}

// Gaussian, chi-square, and p-value utilities
double normal_sf(double x);
double twosided_p_from_z(double z);
double normal_logsf(double x);
double log_twosided_p_from_z(double z);
double normal_log10sf(double x);
double log10_twosided_p_from_z(double z);
double chisq1_log10p(double chi2);
std::pair<double, double> chisq2x2_log10p(double a, double b, double c, double d, double pseudocount = 1e-8);
double cauchy_combination(const std::vector<double>& pval,
                          const std::vector<double>& weights_in = {},
                          double small_p_approx_thresh = 1e-8);

// Convergence diagnostics
template<typename T>
T mean_change(const std::vector<T>& arr1, const std::vector<T>& arr2) {
    if (arr1.size() != arr2.size()) {
        return std::numeric_limits<T>::max();
    }
    T total = 0.0;
    size_t size = arr1.size();
    for (size_t i = 0; i < size; i++) {
        total += std::fabs(arr1[i] - arr2[i]);
    }
    return total / size;
}
template<typename Derived>
auto mean_max_row_change(const Eigen::MatrixBase<Derived>& arr1,
                         const Eigen::MatrixBase<Derived>& arr2)
    -> typename Derived::Scalar
{
    using Scalar = typename Derived::Scalar;
    if (arr1.rows() != arr2.rows() || arr1.cols() != arr2.cols()) {
        return std::numeric_limits<Scalar>::infinity();
    }
    Scalar total = Scalar(0);
    for (int i = 0; i < arr1.rows(); ++i) {
        total += (arr1.row(i) - arr2.row(i)).cwiseAbs().maxCoeff();
    }
    return total / arr1.rows();
}

// Local regression smoothing
int32_t loess_quadratic_tricube(const std::vector<double>& x,
                                const std::vector<double>& y,
                                std::vector<double>& yhat, double span = 0.3);

// Covariance validation and regularization
Eigen::MatrixXd floor_covariance(
    const Eigen::Ref<const Eigen::MatrixXd>& input, double floor);

/**
 * Constrained matrix factorization
 * Solve for A in:  B ≈ A C^T (A,B,C >=0, C1=1)
 * Objective:
 *   min_{A>=0} ||(A C^T - B) W^{1/2}||_F^2 + lambda ||A||_F^2, W = diag(w).
 *   default lambda = 1e-3 * RMS(B) = 1e-3 * sqrt( ||B||_F^2 / (M*K) )
 */
struct NonnegRidgeResult {
    RowMajorMatrixXd A;
    double lambda_used = 0.0;
    int iters = 0;
    double rel_change = 0.0;
};
NonnegRidgeResult solve_nonneg_weighted_ridge(
    const RowMajorMatrixXd& C,   // KxK
    const Eigen::MatrixXd&  B,   // MxK
    const Eigen::VectorXd&  w0,  // K, nonnegative weights
    double lambda = -1.0, int max_iters = 200, double tol = 1e-5);

template <typename DerivedC, typename DerivedB, typename DerivedW>
NonnegRidgeResult solve_nonneg_weighted_ridge(
    const Eigen::MatrixBase<DerivedC>& C,
    const Eigen::MatrixBase<DerivedB>& B,
    const Eigen::MatrixBase<DerivedW>& w0,
    double lambda = -1.0, int max_iters = 200, double tol = 1e-5)
{
    // Explicit conversion to the required types
    RowMajorMatrixXd C_converted = C.template cast<double>();
    Eigen::MatrixXd B_converted = B.template cast<double>();
    Eigen::VectorXd w0_converted = w0.template cast<double>();
    auto fn = static_cast<NonnegRidgeResult (*)(
        const RowMajorMatrixXd&, const Eigen::MatrixXd&,
        const Eigen::VectorXd&, double, int, double)>(&solve_nonneg_weighted_ridge);
    return fn(C_converted, B_converted, w0_converted, lambda, max_iters, tol);
}

/**
 * Other
 */

// find largest values and indices
template<typename Derived>
void findTopK(Eigen::Matrix<typename Derived::Scalar,
                Eigen::Dynamic,Eigen::Dynamic>& topVals,
    Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic>& topIds,
    const Eigen::MatrixBase<Derived>& mtx, int k, double tieRatio = 1.0)
{
    using Scalar = typename Derived::Scalar;
    int nRows = mtx.rows();
    int nCols = mtx.cols();
    k = std::min(k, nCols);
    topVals.resize(nRows,k);
    topIds.resize(nRows,k);
    const bool breakTies = tieRatio < 1.0;
    for (int i = 0; i < nRows; ++i) {
        const double tieThreshold = breakTies && nCols ? tieRatio * mtx.row(i).maxCoeff() : 0;
        std::vector<std::pair<Scalar,int>> rowData;
        rowData.reserve(nCols);
        for (int j = 0; j < nCols; ++j) {
            rowData.emplace_back(mtx(i,j), j);
        }
        std::partial_sort(rowData.begin(), rowData.begin()+k, rowData.end(),
            [breakTies, tieThreshold](const auto& a, const auto& b) {
                if (breakTies) {
                    if (a.first > b.first) return true;
                    if (a.first < b.first) return false;
                    if (a.first == b.first) return a.first > tieThreshold && a.second < b.second;
                    return !std::isnan(a.first) && std::isnan(b.first);
                }
                return a.first > b.first;
            }
        );
        for (int j = 0; j < k; ++j) {
            topVals(i,j) = rowData[j].first;
            topIds(i,j) = rowData[j].second;
        }
    }
}
