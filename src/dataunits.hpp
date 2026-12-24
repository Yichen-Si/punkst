#pragma once

#include "hexgrid.h"
#include "utils.h"
#include "json.hpp"
#include "assert.h"
#include <unordered_set>
#include <unordered_map>
#include <array>
#include <fstream>
#include <memory>
#include "zlib.h"
#include "Eigen/Dense"
#include "Eigen/Sparse"

struct Document {
    std::vector<uint32_t> ids; // Length: number of nonzero words in the doc
    std::vector<double> cnts;
    double ct_tot = -1;
    double raw_ct_tot = -1;
    bool counts_weighted = false;

    inline Eigen::VectorXd to_dense(size_t n) const {
        Eigen::VectorXd y_dense = Eigen::VectorXd::Zero(n);
        for (size_t t = 0; t < ids.size(); ++t) {
            y_dense[ids[t]] = cnts[t];
        }
        return y_dense;
    }
    double get_sum() {
        if (ct_tot < 0) {
            ct_tot = std::accumulate(cnts.begin(), cnts.end(), 0.0);
        }
        return ct_tot;
    }
    double get_raw_sum() {
        if (raw_ct_tot < 0) {
            raw_ct_tot = std::accumulate(cnts.begin(), cnts.end(), 0.0);
        }
        return raw_ct_tot;
    }
    double get_raw_sum() const {
        if (raw_ct_tot >= 0) {
            return raw_ct_tot;
        }
        return std::accumulate(cnts.begin(), cnts.end(), 0.0);
    }
};

class DocumentView {
public:
    DocumentView() : data_(nullptr), size_(0) {}
    explicit DocumentView(const std::vector<Document>& docs)
        : data_(docs.data()), size_(docs.size()) {}
    DocumentView(const Document* data, size_t size)
        : data_(data), size_(size) {}

    const Document& operator[](size_t idx) const { return data_[idx]; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

private:
    const Document* data_;
    size_t size_;
};

struct SparseObs {
    Document doc;
    double c = -1;
    Eigen::VectorXd covar; // covariates
    double ct_tot = -1;

    double get_sum() {
        if (ct_tot < 0) {
            ct_tot = 0;
            for (double v : doc.cnts) ct_tot += v;
        }
        return ct_tot;
    }
};

struct PixelValues {
    double x, y;
    uint32_t feature;
    std::vector<int32_t> intvals;
    PixelValues() {}
    bool writeToFileText(std::ostream& os) const {
        os << x << "\t" << y << "\t" << feature;
        for (const auto& val : intvals) {
            os << "\t" << val;
        }
        os << "\n";
        return os.good();
    }
};

struct PixelValues3D {
    double x, y, z;
    uint32_t feature;
    std::vector<int32_t> intvals;
    PixelValues3D() {}
    bool writeToFileText(std::ostream& os) const {
        os << x << "\t" << y << "\t" << z << "\t" << feature;
        for (const auto& val : intvals) {
            os << "\t" << val;
        }
        os << "\n";
        return os.good();
    }
};

struct UnitValues {
    int32_t nPixel;
    int32_t x, y;
    int32_t label;
    std::vector<std::map<uint32_t, uint32_t>> vals;
    std::vector<uint32_t> valsums;
    UnitValues(int32_t hx, int32_t hy, int32_t n = 0, int32_t l = -1) : nPixel(0), x(hx), y(hy), label(l) {
        if (n > 0) {
            vals.resize(n);
            valsums.resize(n);
            std::fill(valsums.begin(), valsums.end(), 0);
        }
    }
    UnitValues(int32_t hx, int32_t hy, const PixelValues& pixel, int32_t l = -1) : nPixel(1), x(hx), y(hy), label(l) {
        vals.resize(pixel.intvals.size());
        valsums.resize(pixel.intvals.size());
        std::fill(valsums.begin(), valsums.end(), 0);
        for (size_t i = 0; i < pixel.intvals.size(); ++i) {
            if (pixel.intvals[i] > 0) {
                vals[i][pixel.feature] = pixel.intvals[i];
                valsums[i] += pixel.intvals[i];
            }
        }
    }
    void clear() {
        nPixel = 0;
        vals.clear();
        valsums.clear();
    }
    void addPixel(const PixelValues& pixel) {
        ++nPixel;
        if (vals.size() == 0) {
            vals.resize(pixel.intvals.size());
            valsums.resize(pixel.intvals.size());
            std::fill(valsums.begin(), valsums.end(), 0);
        }
        assert(vals.size() == pixel.intvals.size() && "pixel and unit have different number of layers");
        for (size_t i = 0; i < pixel.intvals.size(); ++i) {
            if (pixel.intvals[i] > 0) {
                vals[i][pixel.feature] += pixel.intvals[i];
                valsums[i] += pixel.intvals[i];
            }
        }
    }
    bool mergeUnits(const UnitValues& other) {
        if (x != other.x || y != other.y) {
            return false;
        }
        if ((vals.size() != other.vals.size()) || (valsums.size() != other.valsums.size())) {
            return false;
        }
        nPixel += other.nPixel;
        for (size_t i = 0; i < vals.size(); ++i) {
            for (const auto& entry : other.vals[i]) {
                if (entry.second > 0)
                    vals[i][entry.first] += entry.second;
            }
            valsums[i] += other.valsums[i];
        }
        return true;
    }
    bool writeToFile(std::ostream& os, uint32_t key) const;
    bool readFromLine(const std::string& line, int32_t nModal, bool labeled = false);
};

struct UnitValues3D {
    int32_t nPixel;
    int32_t x, y, z;
    int32_t label;
    std::vector<std::map<uint32_t, uint32_t>> vals;
    std::vector<uint32_t> valsums;
    UnitValues3D(int32_t hx, int32_t hy, int32_t hz, int32_t n = 0, int32_t l = -1) : nPixel(0), x(hx), y(hy), z(hz), label(l) {
        if (n > 0) {
            vals.resize(n);
            valsums.resize(n);
            std::fill(valsums.begin(), valsums.end(), 0);
        }
    }
    UnitValues3D(int32_t hx, int32_t hy, int32_t hz, const PixelValues3D& pixel, int32_t l = -1)
        : nPixel(1), x(hx), y(hy), z(hz), label(l) {
        vals.resize(pixel.intvals.size());
        valsums.resize(pixel.intvals.size());
        std::fill(valsums.begin(), valsums.end(), 0);
        for (size_t i = 0; i < pixel.intvals.size(); ++i) {
            if (pixel.intvals[i] > 0) {
                vals[i][pixel.feature] = pixel.intvals[i];
                valsums[i] += pixel.intvals[i];
            }
        }
    }
    void clear() {
        nPixel = 0;
        vals.clear();
        valsums.clear();
    }
    void addPixel(const PixelValues3D& pixel) {
        ++nPixel;
        if (vals.size() == 0) {
            vals.resize(pixel.intvals.size());
            valsums.resize(pixel.intvals.size());
            std::fill(valsums.begin(), valsums.end(), 0);
        }
        assert(vals.size() == pixel.intvals.size() && "pixel and unit have different number of layers");
        for (size_t i = 0; i < pixel.intvals.size(); ++i) {
            if (pixel.intvals[i] > 0) {
                vals[i][pixel.feature] += pixel.intvals[i];
                valsums[i] += pixel.intvals[i];
            }
        }
    }
    bool mergeUnits(const UnitValues3D& other) {
        if (x != other.x || y != other.y || z != other.z) {
            return false;
        }
        if ((vals.size() != other.vals.size()) || (valsums.size() != other.valsums.size())) {
            return false;
        }
        nPixel += other.nPixel;
        for (size_t i = 0; i < vals.size(); ++i) {
            for (const auto& entry : other.vals[i]) {
                if (entry.second > 0)
                    vals[i][entry.first] += entry.second;
            }
            valsums[i] += other.valsums[i];
        }
        return true;
    }
    bool writeToFile(std::ostream& os, uint32_t key) const;
    bool readFromLine(const std::string& line, int32_t nModal, bool labeled = false);
};

struct UnitFactorResultReadOptions {
    std::string xColName = "x";
    std::string yColName = "y";
    std::string topKColName = "topK";
    std::string topPColName = "topP";
    std::string unitIdColName;
    int32_t factorColBegin = -1;
    int32_t factorColEnd = -1;
    int32_t denseTopK = 3;
    bool requireFactorValues = true;
    bool allowKpColumns = true;
    bool skipCommentRows = true;
    char delimiter = '\t';
    bool autoDetectDelimiter = false;
};

struct UnitTopFactor {
    int32_t k = -1;
    float p = 0.0f;
};

struct UnitFactorResultHeader {
    std::vector<std::string> columns;
    int32_t unitIdCol = -1;
    int32_t xCol = -1;
    int32_t yCol = -1;
    int32_t topKCol = -1;
    int32_t topPCol = -1;
    std::vector<std::pair<int32_t, int32_t>> factorCols;
    std::vector<std::string> factorNames;
    std::vector<std::pair<int32_t, int32_t>> topPairCols;
    int32_t denseTopK = 3;
    bool requireFactorValues = true;

    bool hasUnitId() const {
        return unitIdCol >= 0;
    }
    bool hasCoordinates() const {
        return xCol >= 0 && yCol >= 0;
    }
    bool hasTopFactor() const {
        return topKCol >= 0 && topPCol >= 0;
    }
    bool hasTopPairs() const {
        return !topPairCols.empty();
    }
    size_t nTopFactors() const {
        if (!topPairCols.empty()) {
            return topPairCols.size();
        }
        return denseTopK > 0 ? static_cast<size_t>(denseTopK) : 0;
    }
};

struct UnitFactorResultRow {
    uint64_t rowIndex = 0;
    std::string unitId;
    double x = 0.0;
    double y = 0.0;
    int32_t topK = -1;
    float topP = 0.0f;
    std::vector<float> factorValues;
    std::vector<UnitTopFactor> topFactors;
    bool hasCoordinates = false;
    bool hasTopFactor = false;
};

UnitFactorResultHeader parse_unit_factor_result_header(
    const std::vector<std::string>& header,
    const UnitFactorResultReadOptions& options = {});

void parse_unit_factor_result_row(UnitFactorResultRow& row,
    const std::vector<std::string>& fields,
    const UnitFactorResultHeader& header,
    uint64_t rowIndex = 0);

class UnitFactorResultReader {
public:
    UnitFactorResultReader(const std::string& path,
        const UnitFactorResultReadOptions& options = {});
    UnitFactorResultReader(const std::string& path,
        const std::string& xColName, const std::string& yColName,
        const std::string& topKColName, const std::string& topPColName)
        : UnitFactorResultReader(path, UnitFactorResultReadOptions{
            xColName, yColName, topKColName, topPColName, "", -1, -1}) {}

    const UnitFactorResultHeader& header() const {
        return header_;
    }

    bool next(UnitFactorResultRow& row);

private:
    TextLineReader reader_;
    UnitFactorResultHeader header_;
    UnitFactorResultReadOptions options_;
    uint64_t rowIndex_ = 0;
};

namespace punkst {

bool matches_dense_factor_header(const std::vector<std::string>& header,
    const std::vector<std::string>& topics);

bool parse_dense_factor_proportions(const std::vector<std::string>& fields,
    Eigen::VectorXd& values, double maxValue);

} // namespace punkst

class HexReader {

public:

    int32_t nUnits, nFeatures;
    double hexSize = 0.;
    bool hasCoordinates = false;
    std::vector<std::string> features;
    bool readFullSums = false;

    HexReader() = default;
    HexReader(const std::string &metaFile) {
        readMetadata(metaFile);
    }
    void initFromFeatures(const std::string& featureFile, int32_t n_units = 0);
    void initFromFeatures(const std::vector<std::string>& featureNames, int32_t n_units = 0);
    void readMetadata(const std::string &metaFile);
    bool featureDict(std::unordered_map<std::string, uint32_t>& dict) {
        if (features.empty()) {
            return false;
        }
        for (size_t i = 0; i < features.size(); ++i) {
            dict[features[i]] = i;
        }
        return true;
    }
    int32_t getNmodal() const {
        return nModal;
    }
    int32_t getNlayer() const {
        return nLayer;
    }
    int32_t getOffset() const {
        return offset_data;
    }
    const std::vector<std::string>& getInfoHeaderCols() const {
        return header_info;
    }
    void getInfoHeaderStr(std::string &header) const {
        header.clear();
        for (size_t i = 0; i < header_info.size(); ++i) {
            if (i > 0) {
                header += "\t";
            }
            header += header_info[i];
        }
    }
    int32_t getIndex(const std::string &colname) const {
        for (size_t i = 0; i < header_info.size(); ++i) {
            if (header_info[i] == colname) {
                return static_cast<int32_t>(i);
            }
        }
        return -1; // Not found
    }
    const std::vector<double>& getFeatureSums() const {
        return feature_sums;
    }
    const std::vector<double>& getFeatureSumsRaw() const {
        return feature_sums_raw;
    }

    void setAccumulationStatus(bool v) { accumulate_sums = v; }
    void setFeatureIndexRemap(std::unordered_map<uint32_t, uint32_t>& _idx_remap);
    void setFeatureIndexRemap(std::vector<std::string>& new_features, bool keep_unmapped = false);
    void setFeatureFilter(const std::string& featureFile, int32_t minCount, std::string& include_ftr_regex, std::string& exclude_ftr_regex, bool read_sums = true);
    void setFeatureFilterAndWeights(const std::string& featureFile, int32_t minCount,
        std::string& include_ftr_regex, std::string& exclude_ftr_regex,
        int32_t icolWeight, double defaultWeight_, bool keep_missing_with_default,
        bool read_sums = true);
    std::vector<double> readPositiveFeatureColumn(const std::string& featureFile,
        int32_t valueColumn, const std::string& valueName) const;
    int32_t filterCurrentFeatures(int32_t minCount = 1,
        const std::string& include_ftr_regex = "",
        const std::string& exclude_ftr_regex = "");
    void setFeatureSums(const std::vector<double>& sums, bool read_full = true);
    void readFeatureTotals(const std::string& featureFile,
        bool require_all = false);
    void setWeights(const std::string& weightFile, double defaultWeight_ = 1.0, int32_t icolWeight = 1);
    void setFeatureWeights(const std::vector<double>& featureWeights);
    std::vector<double> getFeatureWeights() const;
    void clearFeatureWeights();
    bool hasFeatureWeights() const { return weightFeatures; }
    void applyWeights(Document& doc) const;
    double rawCountFor(uint32_t feature, double count, bool countWeighted) const;

    int32_t parseLine(Document& doc, const std::string &line, int32_t modal = 0, bool add2sums = true) {
        std::string info;
        return parseLine(doc, info, line, modal, add2sums);
    }
    int32_t parseLine(Document& doc, std::string &info, const std::string &line, int32_t modal = 0, bool add2sums = true);

    int32_t readAll(std::vector<Document>& docs,
        std::vector<std::string>& info, const std::string &inFile,
        int32_t minCount = 1, bool add2sums = true,
        int32_t limit = INT_MAX, int32_t modal = 0);
    int32_t readAll(std::vector<Document>& docs, const std::string &inFile,
        int32_t minCount = 1, bool add2sums = true,
        int32_t limit = INT_MAX, int32_t modal = 0);
    int32_t readAll(Eigen::SparseMatrix<double, Eigen::RowMajor> &X,
        std::vector<std::string>& info, const std::string &inFile,
        int32_t minCount = 1, bool add2sums = true,
        int32_t limit = INT_MAX, int32_t modal = 0);

private:

    int32_t nModal = 1;
    int32_t nLayer = 1;
    int32_t offset_data = -1;
    int32_t icol_layer = -1, icol_x = -1, icol_y = -1, icol_z = -1;
    int32_t mintokens = 0;
    std::vector<double> feature_sums;
    std::vector<double> feature_sums_raw;
    std::vector<double> weights;
    std::vector<std::string> header_info;
    std::unordered_map<uint32_t, uint32_t> idx_remap;
    bool remap = false;
    bool accumulate_sums = true;
    bool weightFeatures = false;
    double defaultWeight;
};

class DGEReader10X {
public:
    struct DatasetInput {
        std::string dataset_id;
        std::string barcodes_file;
        std::string features_file;
        std::string matrix_file;
    };

    int32_t nBarcodes = 0;
    int32_t nFeatures = 0;
    uint64_t nEntries = 0;
    std::vector<std::string> barcodes;
    std::vector<std::string> features;
    std::vector<std::string> feature_ids;
    std::vector<uint64_t> feature_totals;

    DGEReader10X(bool keep_barcodes = false) : keep_barcodes_(keep_barcodes) {}
    DGEReader10X(const std::string &dgeDir, bool keep_barcodes = false) : keep_barcodes_(keep_barcodes) { open(dgeDir); }
    DGEReader10X(const std::vector<std::string> &dgeDirs,
        const std::vector<std::string> &datasetIds = {}, bool keep_barcodes = false) : keep_barcodes_(keep_barcodes) {
        open(dgeDirs, datasetIds);
    }
    DGEReader10X(const std::string &barcodesFile, const std::string &featuresFile, const std::string &matrixFile, bool keep_barcodes = false) : keep_barcodes_(keep_barcodes) {
        open(barcodesFile, featuresFile, matrixFile);
    }
    DGEReader10X(const std::vector<std::string> &barcodesFiles,
        const std::vector<std::string> &featuresFiles,
        const std::vector<std::string> &matrixFiles,
        const std::vector<std::string> &datasetIds = {},
        bool keep_barcodes = false) : keep_barcodes_(keep_barcodes) {
        open(barcodesFiles, featuresFiles, matrixFiles, datasetIds);
    }
    ~DGEReader10X();

    void open(const std::string &dgeDir);
    void open(const std::vector<std::string> &dgeDirs,
        const std::vector<std::string> &datasetIds = {});
    void open(const std::string &barcodesFile, const std::string &featuresFile,
        const std::string &matrixFile);
    void open(const std::vector<std::string> &barcodesFiles,
        const std::vector<std::string> &featuresFiles,
        const std::vector<std::string> &matrixFiles,
        const std::vector<std::string> &datasetIds = {});

    bool next(Document& doc, int32_t* barcode_idx = nullptr,
        std::string* barcode = nullptr);
    void resetStream();
    int32_t readAll(std::vector<Document>& docs, int32_t minCount = 1);
    int32_t readAll(std::vector<Document>& docs, std::vector<std::string>& barcodes_out, int32_t minCount = 1);
    int32_t readAll(std::vector<Document>& docs, std::vector<int32_t>& barcode_idx_out, int32_t minCount = 1);
    bool readMinibatch(std::vector<Document>& docs, std::vector<int32_t>& barcode_idx_out,
        int32_t batchSize, int32_t maxUnits, int32_t minCount = 0);
    int32_t setFeatureIndexRemap(const std::vector<std::string>& new_features,
        bool keep_unmapped = false);
    bool isJointDataset() const { return datasets_.size() > 1; }
    const std::string& getUnitId(int32_t global_unit_idx) const;

private:
    struct DatasetState {
        DatasetInput input;
        int32_t nBarcodes = 0;
        int32_t nRawFeatures = 0;
        uint64_t nEntries = 0;
        std::vector<std::string> local_barcodes;
        std::vector<std::string> feature_ids;
        std::vector<std::string> raw_features;
        std::vector<int32_t> idx_remap;
        gzFile gz_mtx = nullptr;
        std::ifstream mtx_in;
        bool gz_matrix = false;
        bool stream_open = false;
        bool header_read = false;
        bool done = false;
        bool has_buffer = false;
        int32_t buffered_barcode = -1;
        uint32_t buffered_feature = 0;
        uint32_t buffered_count = 0;
        std::array<char, 1 << 16> buf{};
    };

    bool keep_unmapped_ = false;
    bool keep_barcodes_;
    std::vector<std::string> base_features_;
    std::vector<std::string> target_features_;
    std::vector<DatasetState> datasets_;
    std::vector<int32_t> dataset_offsets_;
    size_t current_dataset_ = 0;
    bool stream_initialized_ = false;

    void loadDatasets(const std::vector<DatasetInput>& inputs);
    void readBarcodes(DatasetState& dataset);
    void readFeatures(DatasetState& dataset);
    int32_t applyFeatureIndexRemap();
    void openMatrixStream();
    void closeMatrixStream();
    void openDatasetMatrixStream(size_t dataset_idx);
    void closeDatasetMatrixStream(DatasetState& dataset);
    void readMatrixHeader(DatasetState& dataset);
    bool readMatrixLine(DatasetState& dataset, std::string& line);
    // Read next valid entry from matrix file, record 0-based indices
    bool readNextEntry(size_t dataset_idx, int32_t& barcode_idx, uint32_t& feature_idx, uint32_t& count);
    void resetFeatureTotals();
    void rebuildUnitMetadata();
};

std::vector<DGEReader10X::DatasetInput> resolveDge10XInputs(
    const std::vector<std::string>& dgeDirs,
    const std::vector<std::string>& barcodesFiles,
    const std::vector<std::string>& featuresFiles,
    const std::vector<std::string>& matrixFiles,
    const std::vector<std::string>& datasetIds);

std::unique_ptr<DGEReader10X> makeDGEReader10X(
    const std::vector<std::string>& dgeDirs,
    const std::vector<std::string>& barcodesFiles,
    const std::vector<std::string>& featuresFiles,
    const std::vector<std::string>& matrixFiles,
    const std::vector<std::string>& datasetIds,
    bool keep_barcodes = false);

bool initHexOrDgeInput(
    HexReader& reader,
    std::unique_ptr<DGEReader10X>& dgePtr,
    const std::string& inFile,
    const std::string& metaFile,
    const std::vector<std::string>& dgeDirs,
    const std::vector<std::string>& barcodesFiles,
    const std::vector<std::string>& featuresFiles,
    const std::vector<std::string>& matrixFiles,
    const std::vector<std::string>& datasetIds,
    bool keep_barcodes = false);

struct SparseObsMinibatchReader {
    SparseObsMinibatchReader(const std::string &inFile, HexReader &reader,
        int32_t minCountTrain = 1, double size_factor = 10000, double c = -1,
        int32_t debug_N = 0);

    void set_covariates(const std::string& covarFile,
        std::vector<uint32_t>* covar_idx, std::vector<std::string>* covar_names,
        bool allow_na = false, int32_t label_idx = -1, const std::string& label_na = "",
        std::vector<std::string>* labels = nullptr);

    int32_t readBatch(std::vector<SparseObs> &docs,
        std::vector<std::string> *rnames = nullptr,
        int32_t batch_size = 1024);
    int32_t readBatch(std::vector<Document> &docs,
        std::vector<std::string> *rnames = nullptr,
        int32_t batch_size = 1024);

    int32_t readAll(std::vector<SparseObs> &docs,
        std::vector<std::string> &rnames,
        int32_t batch_size = 1024);

    int32_t nLinesRead() const { return line_idx_; }

private:
    HexReader *reader_;
    std::ifstream inFileStream_;
    std::ifstream covarFileStream_;
    int32_t minCountTrain_;
    double size_factor_;
    double c_;
    bool per_doc_c_;
    bool allow_na_ = false;
    int32_t label_idx_ = -1;
    std::string label_na_;
    std::vector<uint32_t> *covar_idx_ = nullptr;
    std::vector<std::string> *covar_names_ = nullptr;
    std::vector<std::string> *labels_ = nullptr;
    bool has_labels_ = false;
    int32_t debug_N_;
    int32_t n_tokens_ = 0;
    int32_t n_covar_ = 0;
    bool has_covar_ = false;
    bool done_ = false;
    int32_t line_idx_ = 0;
};

template<typename T>
void readCoordRange(const std::string& rangeFile, T& xmin, T& xmax, T& ymin, T& ymax) {
    std::ifstream in(rangeFile);
    if (!in.is_open())
        error("Cannot open range file: %s", rangeFile.c_str());
    std::array<bool,4> seen = {false, false, false, false};
    std::string key;
    T value;
    while (in >> key >> value) {
        if      (key == "xmin") { xmin = value; seen[0] = true; }
        else if (key == "xmax") { xmax = value; seen[1] = true; }
        else if (key == "ymin") { ymin = value; seen[2] = true; }
        else if (key == "ymax") { ymax = value; seen[3] = true; }
        else {
            std::cerr << "Warning: unrecognized key '" << key << "' in "
                      << rangeFile << "\n";
        }
    }
    // Verify that we found them all
    static constexpr const char* names[4] = {"xmin","xmax","ymin","ymax"};
    for (int i = 0; i < 4; ++i) {
        if (!seen[i]) {
            error("Missing %s in range file: %s", names[i], rangeFile.c_str());
        }
    }
}
