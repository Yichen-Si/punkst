#pragma once

#include "punkst.h"
#include "utils.h"
#include <array>
#include <cinttypes>
#include <fstream>
#include <unordered_map>

/// Compute feature‑by‑feature co‑occurrence within radius r
class Tiles2FeatureCooccurrence {
public:
    using Counts = std::unordered_map<uint32_t, std::unordered_map<uint32_t, double>>;
    using Marginals = std::unordered_map<uint32_t, std::array<uint64_t, 4>>;
    using Names = std::unordered_map<uint32_t, std::string>;

    Tiles2FeatureCooccurrence(const std::string& prefix, bool binary, bool distance, double sparse)
        : outPref_(prefix), weightByDistance_(distance), binaryOutput_(binary), sparsityThreshold_(sparse) {}

    void write(Counts&& counts, Marginals&& marginals, const Names& names) {
        globalCounts_ = std::move(counts);
        globalMargianls_ = std::move(marginals);
        writeToFile(names);
    }

private:
    std::string outPref_;
    bool weightByDistance_, binaryOutput_;
    double sparsityThreshold_;
    Counts globalCounts_;
    Marginals globalMargianls_;

    uint32_t getMatrixDimension() {
        if (globalMargianls_.empty()) {
            return 0;
        }
        uint32_t max_id = 0;
        for (const auto& kv : globalMargianls_) {
            if (kv.first > max_id) {
                max_id = kv.first;
            }
        }
        return max_id + 1;
    }

    void writeToFile(const Names& names) {
        const auto outFile = outPref_ + ".marginals.tsv";
        FILE* ofs = fopen(outFile.c_str(), "w");
        if (!ofs) error("Cannot open output: %s", outFile.c_str());
        const std::map<uint32_t, std::array<uint64_t, 4>> sorted(globalMargianls_.begin(), globalMargianls_.end());
        for (const auto& [id, sums] : sorted) {
            const auto name = names.find(id);
            const auto label = name == names.end() ? std::to_string(id) : name->second;
            fprintf(ofs, "%u\t%s\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n",
                id, label.c_str(), sums[1], sums[0], sums[2], sums[3]);
        }
        fclose(ofs);

        // write matrix
        uint32_t M = getMatrixDimension();
        size_t nnz = 0;
        for (const auto& row_pair : globalCounts_) {
            nnz += row_pair.second.size();
        }
        if (nnz == 0) {
            notice("Matrix is empty");
            return;
        }
        double density = static_cast<double>(nnz) / M / M;
        notice("Co-occurrence matrix density: %.3f (%zu non-zero entries, %ux%u matrix)", density, nnz, M, M);
        if (density > sparsityThreshold_) {
            notice("Matrix is dense (density > %.2f). Writing in dense format.", sparsityThreshold_);
            writeDenseToFile(M);
        } else {
            notice("Matrix is sparse (density <= %.2f). Writing in sparse triplet format.", sparsityThreshold_);
            writeSparseToFile();
        }
    }

    void writeSparseToFile() {
        if (binaryOutput_) {
            std::string outFile = outPref_ + ".mtx.bin";
            std::ofstream ofs(outFile, std::ios::binary);
            if (!ofs) {
                error("Cannot open output: %s", outFile.c_str());
            }
            for (auto &kv : globalCounts_) {
                for (auto &kv2 : kv.second) {
                    uint32_t f1 = kv.first;
                    uint32_t f2 = kv2.first;
                    ofs.write(reinterpret_cast<const char*>(&f1), sizeof(f1));
                    ofs.write(reinterpret_cast<const char*>(&f2), sizeof(f2));
                    if (weightByDistance_) {
                        double w = kv2.second;
                        ofs.write(reinterpret_cast<const char*>(&w), sizeof(w));
                    } else {
                        int64_t c = int64_t(kv2.second);
                        ofs.write(reinterpret_cast<const char*>(&c), sizeof(c));
                    }
                }
            }
        } else {
            std::string outFile = outPref_ + ".mtx.tsv";
            FILE* ofs = fopen(outFile.c_str(), "w");
            if (!ofs) {
                error("Cannot open output: %s", outFile.c_str());
            }
            for (auto &kv : globalCounts_) {
                for (auto &kv2 : kv.second) {
                    uint32_t f1 = kv.first;
                    uint32_t f2 = kv2.first;
                    if (weightByDistance_) {
                        double w = kv2.second;
                        fprintf(ofs, "%u\t%u\t%.2f\n", f1, f2, w);
                    } else {
                        int64_t c = int64_t(kv2.second);
                        fprintf(ofs, "%u\t%u\t%ld\n", f1, f2, c);
                    }
                }
            }
            fclose(ofs);
        }
    }

    void writeDenseToFile(uint32_t M) {
        // Use a different extension for dense files to make format explicit
        std::string extension = binaryOutput_ ? ".dense.bin" : ".dense.tsv";
        std::string outFile = outPref_ + extension;

        if (binaryOutput_) {
            std::ofstream ofs(outFile, std::ios::binary);
            if (!ofs) {
                error("Cannot open output: %s", outFile.c_str());
            }
            // Write dimension M first
            ofs.write(reinterpret_cast<const char*>(&M), sizeof(M));
            // Create a flat dense matrix in memory
            if (weightByDistance_) {
                std::vector<double> denseMatrix(static_cast<size_t>(M) * M, 0.0);
                for (const auto& row_pair : globalCounts_) {
                    uint32_t f1 = row_pair.first;
                    for (const auto& col_pair : row_pair.second) {
                        uint32_t f2 = col_pair.first;
                        denseMatrix[static_cast<size_t>(f1) * M + f2] = col_pair.second;
                    }
                }
                ofs.write(reinterpret_cast<const char*>(denseMatrix.data()), denseMatrix.size() * sizeof(double));
            } else {
                std::vector<int64_t> denseMatrix(static_cast<size_t>(M) * M, 0);
                for (const auto& row_pair : globalCounts_) {
                    uint32_t f1 = row_pair.first;
                    for (const auto& col_pair : row_pair.second) {
                        uint32_t f2 = col_pair.first;
                        denseMatrix[static_cast<size_t>(f1) * M + f2] = static_cast<int64_t>(col_pair.second);
                    }
                }
                ofs.write(reinterpret_cast<const char*>(denseMatrix.data()), denseMatrix.size() * sizeof(int64_t));
            }
        } else { // TSV output
            FILE* ofs = fopen(outFile.c_str(), "w");
            if (!ofs) {
                error("Cannot open output: %s", outFile.c_str());
            }
            // Create a full matrix in memory and write row by row
            if (weightByDistance_) {
                std::vector<double> denseMatrix(static_cast<size_t>(M) * M, 0.0);
                for (const auto& row_pair : globalCounts_) {
                    uint32_t f1 = row_pair.first;
                    for (const auto& col_pair : row_pair.second) {
                        uint32_t f2 = col_pair.first;
                        denseMatrix[static_cast<size_t>(f1) * M + f2] = col_pair.second;
                    }
                }
                for (uint32_t i = 0; i < M; ++i) {
                    for (uint32_t j = 0; j < M; ++j) {
                        fprintf(ofs, "%.2f%c", denseMatrix[static_cast<size_t>(i) * M + j], (j == M - 1) ? '\n' : '\t');
                    }
                }
            } else {
                std::vector<int64_t> denseMatrix(static_cast<size_t>(M) * M, 0);
                 for (const auto& row_pair : globalCounts_) {
                    uint32_t f1 = row_pair.first;
                    for (const auto& col_pair : row_pair.second) {
                        uint32_t f2 = col_pair.first;
                        denseMatrix[static_cast<size_t>(f1) * M + f2] = static_cast<int64_t>(col_pair.second);
                    }
                }
                for (uint32_t i = 0; i < M; ++i) {
                    for (uint32_t j = 0; j < M; ++j) {
                        fprintf(ofs, "%" PRId64 "%c", denseMatrix[static_cast<size_t>(i) * M + j], (j == M - 1) ? '\n' : '\t');
                    }
                }
            }
            fclose(ofs);
        }
    }

};
