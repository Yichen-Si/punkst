#pragma once

// Exact signs of the 2-D orientation and in-circle determinants for the
// vendored Delaunator (a punkst addition, not part of upstream delaunator-cpp).
//
// The plain floating-point determinants can disagree with each other on
// degenerate input. Grid-snapped coordinates often contain exactly
// co-circular points. When multiply-adds are fused (FMA), the in-circle test
// can then call both diagonals of a quadrilateral illegal, and Delaunator's
// edge flipping never terminates. These predicates return the sign of the exact
// determinant, so co-circular points give 0 and flipping stops.
//
// Method: Shewchuk (1997), "Adaptive Precision Floating-Point Arithmetic and
// Fast Robust Geometric Predicates". A floating-point filter with his error
// bounds settles almost every call; otherwise the determinant is evaluated
// exactly with floating-point expansions. Exact products use std::fma, and
// sums use error-free two-sum, so the result does not depend on whether the
// compiler contracts multiply-adds. Fused operations only remove roundings,
// so the filter bounds stay valid. The expansion routines follow Shewchuk's
// public-domain predicates.c.

#include <cmath>
#include <utility>
#include <vector>

namespace delaunator_predicates {

// Half a unit in the last place of 1.0 (2^-53), Shewchuk's epsilon.
constexpr double kEpsilon = 1.1102230246251565e-16;
constexpr double kOrientBound = (3.0 + 16.0 * kEpsilon) * kEpsilon;
constexpr double kInCircleBound = (10.0 + 96.0 * kEpsilon) * kEpsilon;

// Nonoverlapping components in increasing magnitude, zeros removed (a zero
// value is the single component 0).
using Expansion = std::vector<double>;

inline void two_sum(double a, double b, double& x, double& y) {
    x = a + b;
    const double bVirtual = x - a;
    const double aVirtual = x - bVirtual;
    y = (a - aVirtual) + (b - bVirtual);
}

inline void fast_two_sum(double a, double b, double& x, double& y) {
    x = a + b;
    y = b - (x - a);
}

inline Expansion difference(double a, double b) {
    const double x = a - b;
    const double bVirtual = a - x;
    const double aVirtual = x + bVirtual;
    const double y = (a - aVirtual) + (bVirtual - b);
    if (y == 0) return {x};
    return {y, x};
}

inline Expansion negate(Expansion e) {
    for (double& value : e) value = -value;
    return e;
}

// Shewchuk's fast_expansion_sum_zeroelim.
inline Expansion sum(const Expansion& e, const Expansion& f) {
    Expansion h;
    h.reserve(e.size() + f.size());
    size_t i = 0, j = 0;
    const auto eSmaller = [&] { return (f[j] > e[i]) == (f[j] > -e[i]); };
    double q;
    if (eSmaller()) q = e[i++];
    else q = f[j++];
    double next, error;
    if (i < e.size() && j < f.size()) {
        if (eSmaller()) fast_two_sum(e[i++], q, next, error);
        else fast_two_sum(f[j++], q, next, error);
        q = next;
        if (error != 0) h.push_back(error);
        while (i < e.size() && j < f.size()) {
            if (eSmaller()) two_sum(q, e[i++], next, error);
            else two_sum(q, f[j++], next, error);
            q = next;
            if (error != 0) h.push_back(error);
        }
    }
    for (; i < e.size(); ++i) {
        two_sum(q, e[i], next, error);
        q = next;
        if (error != 0) h.push_back(error);
    }
    for (; j < f.size(); ++j) {
        two_sum(q, f[j], next, error);
        q = next;
        if (error != 0) h.push_back(error);
    }
    if (q != 0 || h.empty()) h.push_back(q);
    return h;
}

// Shewchuk's scale_expansion_zeroelim with an FMA-based exact product.
inline Expansion scale(const Expansion& e, double b) {
    Expansion h;
    h.reserve(2 * e.size());
    double q = e[0] * b;
    double error = std::fma(e[0], b, -q);
    if (error != 0) h.push_back(error);
    for (size_t i = 1; i < e.size(); ++i) {
        const double high = e[i] * b;
        const double low = std::fma(e[i], b, -high);
        double partial;
        two_sum(q, low, partial, error);
        if (error != 0) h.push_back(error);
        fast_two_sum(high, partial, q, error);
        if (error != 0) h.push_back(error);
    }
    if (q != 0 || h.empty()) h.push_back(q);
    return h;
}

inline Expansion product(const Expansion& e, const Expansion& f) {
    Expansion result = scale(e, f[0]);
    for (size_t j = 1; j < f.size(); ++j) result = sum(result, scale(e, f[j]));
    return result;
}

inline double orient2d_exact(double ax, double ay, double bx, double by, double cx, double cy) {
    const Expansion left = product(difference(ax, cx), difference(by, cy));
    const Expansion right = product(difference(ay, cy), difference(bx, cx));
    return sum(left, negate(right)).back();
}

inline double incircle_exact(double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy) {
    const Expansion adx = difference(ax, dx), ady = difference(ay, dy);
    const Expansion bdx = difference(bx, dx), bdy = difference(by, dy);
    const Expansion cdx = difference(cx, dx), cdy = difference(cy, dy);
    const auto lift = [](const Expansion& x, const Expansion& y) { return sum(product(x, x), product(y, y)); };
    const auto minor = [](const Expansion& x1, const Expansion& y2, const Expansion& x2, const Expansion& y1) {
        return sum(product(x1, y2), negate(product(x2, y1)));
    };
    const Expansion a = product(lift(adx, ady), minor(bdx, cdy, cdx, bdy));
    const Expansion b = product(lift(bdx, bdy), minor(cdx, ady, adx, cdy));
    const Expansion c = product(lift(cdx, cdy), minor(adx, bdy, bdx, ady));
    return sum(sum(a, b), c).back();
}

// Positive if a, b, c are counterclockwise, negative if clockwise, zero if
// collinear. Only the sign is meaningful.
inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    const double left = (ax - cx) * (by - cy);
    const double right = (ay - cy) * (bx - cx);
    const double det = left - right;
    double magnitude;
    if (left > 0) {
        if (right <= 0) return det;
        magnitude = left + right;
    } else if (left < 0) {
        if (right >= 0) return det;
        magnitude = -left - right;
    } else {
        return det;
    }
    const double bound = kOrientBound * magnitude;
    if (det >= bound || -det >= bound) return det;
    return orient2d_exact(ax, ay, bx, by, cx, cy);
}

// Positive if d lies inside the circle through counterclockwise a, b, c,
// negative if outside, zero if co-circular. Only the sign is meaningful.
inline double incircle(double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy) {
    const double adx = ax - dx, bdx = bx - dx, cdx = cx - dx;
    const double ady = ay - dy, bdy = by - dy, cdy = cy - dy;
    const double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
    const double cdxady = cdx * ady, adxcdy = adx * cdy;
    const double adxbdy = adx * bdy, bdxady = bdx * ady;
    const double alift = adx * adx + ady * ady;
    const double blift = bdx * bdx + bdy * bdy;
    const double clift = cdx * cdx + cdy * cdy;
    const double det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
    const double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * alift
        + (std::fabs(cdxady) + std::fabs(adxcdy)) * blift
        + (std::fabs(adxbdy) + std::fabs(bdxady)) * clift;
    const double bound = kInCircleBound * permanent;
    if (det > bound || -det > bound) return det;
    return incircle_exact(ax, ay, bx, by, cx, cy, dx, dy);
}

} // namespace delaunator_predicates
