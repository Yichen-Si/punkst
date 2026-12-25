#include "punkst.h"

int32_t test(int32_t argc, char** argv);
int32_t cmdPts2TilesTsv(int32_t argc, char** argv);
int32_t cmdPts2TilesBinary(int32_t argc, char** argv);
int32_t cmdTiles2HexTxt(int32_t argc, char** argv);
int32_t cmdTiles2Rois(int32_t argc, char** argv);
int32_t cmdTopicModelSVI(int argc, char** argv);
int32_t cmdGammaPoisFitV1(int argc, char** argv);
int32_t cmdGammaPoisFitMap(int argc, char** argv);
int32_t cmdGammaPoisTransform(int argc, char** argv);
int32_t cmdLeiden(int argc, char** argv);
int32_t cmdLinearEmbed(int argc, char** argv);
int32_t cmdPartitionClassifierFit(int argc, char** argv);
int32_t cmdPartitionClassifierPredict(int argc, char** argv);
int32_t cmdKnnGraph(int argc, char** argv);
int32_t cmdMultiresSelection(int argc, char** argv);
int32_t cmdMultiresScenes(int argc, char** argv);
int32_t cmdMultiresSceneProjections(int argc, char** argv);
int32_t cmdHDPSVI(int argc, char** argv);
int32_t cmdLDATransform(int argc, char** argv);
int32_t cmdLDAProbDot(int argc, char** argv);
int32_t cmdLDAFactorEval(int argc, char** argv);
int32_t cmdLDAFactorEvalNaive(int argc, char** argv);
int32_t cmdReferenceScreen(int argc, char** argv);
int32_t cmdPixelDecode(int32_t argc, char** argv);
int32_t cmdDrawPixelFactors(int32_t argc, char** argv);
int32_t cmdDrawLowresFactors(int32_t argc, char** argv);
int32_t cmdTiles2FeatureCooccurrence(int32_t argc, char** argv);
int32_t cmdCoocInit(int32_t argc, char** argv);
int32_t cmdMergeCooccurrenceMtx(int32_t argc, char** argv);
int32_t cmdQ2Markers(int32_t argc, char** argv);
int32_t cmdConvertDGE(int argc, char** argv);
int32_t cmdConvert10xToHexTSV(int argc, char** argv);
int32_t cmdMultiSample(int32_t argc, char** argv);
int32_t cmdMergeUnits(int32_t argc, char** argv);
int32_t cmdConditionalTestPoisReg(int argc, char** argv);
int32_t cmdConditionalTestNbReg(int argc, char** argv);
int32_t cmdNmfPoisLog1p(int32_t argc, char** argv);
int32_t cmdNmfTransform(int32_t argc, char** argv);
int32_t cmdDrawPixelFeatures(int32_t argc, char** argv);
int32_t cmdFeatureVst(int32_t argc, char** argv);
int32_t cmdGeneBins(int32_t argc, char** argv);
int32_t cmdDeChisq(int argc, char** argv);
int32_t cmdDeconvPseudobulk(int argc, char** argv);
int32_t cmdPseudoBulk(int argc, char** argv);
int32_t cmdManipulateTiles(int32_t argc, char** argv);
int32_t cmdPoly2Pmtiles(int32_t argc, char** argv);
int32_t cmdPoly2PmtilesGeneric(int32_t argc, char** argv);
int32_t cmdCells2Pmtiles(int32_t argc, char** argv);
int32_t cmdTiles2Mono(int32_t argc, char** argv);
int32_t cmdImage2Pmtiles(int32_t argc, char** argv);
int32_t cmdBuildPmtilesPyramid(int32_t argc, char** argv);
int32_t cmdExportPmtiles(int32_t argc, char** argv);
int32_t cmdDeployCartoscope(int32_t argc, char** argv);
int32_t cmdConditionalTest(int32_t argc, char** argv);
int32_t cmdConditionalTestRegionPixel(int32_t argc, char** argv);

int32_t main(int32_t argc, char** argv) {

    CommandList cl;
    cl.add_command("test", "Test", test)
        .add_command("pts2tiles", "Assign points to tiles", cmdPts2TilesTsv)
        .add_command("pts2tiles-binary", "Assign points to tiles in binary format", cmdPts2TilesBinary)
        .add_command("tiles2hex", "Convert points in tiles to hexagons", cmdTiles2HexTxt)
        .add_command("tiles2rois", "Aggregate tiled transcript counts into GeoJSON ROI polygons", cmdTiles2Rois)
        .add_command("lda4hex", "Train LDA model", cmdTopicModelSVI) // backward compatibility
        .add_command("topic-model", "Train LDA model", cmdTopicModelSVI)
        .add_command("gamma-pois-fit", "Train hierarchical Gamma-Poisson topic model", cmdGammaPoisFitV1)
        .add_command("gamma-pois-fit-map", "Train normalized MAP Gamma-Poisson topic model", cmdGammaPoisFitMap)
        .add_command("gamma-pois-transform", "Transform data using fitted Gamma-Poisson topic model state", cmdGammaPoisTransform)
        .add_command("leiden", "Cluster factor embeddings with Leiden", cmdLeiden)
        .add_command("linear-embed", "Embed topic proportions using hard cluster partitions", cmdLinearEmbed)
        .add_command("partition-classifier-fit", "Fit a calibrated classifier for a fixed partition", cmdPartitionClassifierFit)
        .add_command("partition-classifier-predict", "Apply a fitted partition classifier", cmdPartitionClassifierPredict)
        .add_command("knn-graph", "Build a reusable Hellinger kNN graph artifact", cmdKnnGraph)
        .add_command("multires-selection", "Select stable Leiden resolutions on a graph artifact", cmdMultiresSelection)
        .add_command("multires-scenes", "Construct scene cores, halos, and the scene graph", cmdMultiresScenes)
        .add_command("multires-scene-projections", "Build supervised and quartimax-rotated PCA views for every scene", cmdMultiresSceneProjections)
        .add_command("fit-hdp", "Train HDP model", cmdHDPSVI)
        .add_command("lda-transform", "Transform data using fitted LDA model", cmdLDATransform)
        .add_command("lda-prob-dot", "Compute pairwise LDA word-topic probability products", cmdLDAProbDot)
        .add_command("lda-factor-eval", "Evaluate leave-one-out LDA factor contribution", cmdLDAFactorEval)
        .add_command("lda-factor-eval-naive", "Evaluate leave-one-out LDA factor contribution using theta thresholds", cmdLDAFactorEvalNaive)
        .add_command("reference-screen", "Screen reference profiles against fitted LDA factors", cmdReferenceScreen)
        .add_command("pixel-decode", "Decoding pixel-level data", cmdPixelDecode)
        .add_command("draw-pixel-factors", "Draw pixel level factors", cmdDrawPixelFactors)
        .add_command("draw-lowres-factors", "Draw low-resolution factor map", cmdDrawLowresFactors)
        .add_command("cooccurrence", "Compute feature co-occurrence within a given radius", cmdTiles2FeatureCooccurrence)
        .add_command("cooc-init", "Initialize LDA topics from spatial molecule co-occurrence", cmdCoocInit)
        .add_command("merge-mtx", "Merge multiple co-occurrence matrices", cmdMergeCooccurrenceMtx)
        .add_command("coloc2markers", "Select markers from co-occurrence matrix", cmdQ2Markers)
        .add_command("convert-dge", "Convert DGE files to a sginel TSV (to prepare Visium HD input)", cmdConvertDGE)
        .add_command("convert-10X-SC", "Convert 10X Genomics single-cell DGE to customized unit level tsv files", cmdConvert10xToHexTSV)
        .add_command("multisample-prepare", "Process multisample data", cmdMultiSample)
        .add_command("merge-units", "Merge multiple single cell/hexagon files into a single file", cmdMergeUnits)
        .add_command("multi-conditional-de-pois", "Multi-sample cell type specific DE test by Poisson regression (use --link=log|log1p)", cmdConditionalTestPoisReg)
        .add_command("multi-conditional-de-nb", "Multi-sample cell type specific DE test by Poisson regression with over-dispersion (NB) (use --link=log|log1p)", cmdConditionalTestNbReg)
        .add_command("multi-conditional-de-pixel", "Multi-sample cell type specific DE test based on pixel level cell type inference", cmdConditionalTest)
        .add_command("conditional-de-region-pixel", "Conditional DE test between two GeoJSON-defined regions", cmdConditionalTestRegionPixel)
        .add_command("nmf-pois-log1p", "Fit Poisson log1p NMF", cmdNmfPoisLog1p)
        .add_command("nmf-pois-log1p-transform", "Transform data using fitted Poisson log1p NMF model", cmdNmfTransform)
        .add_command("draw-pixel-features", "Draw pixel level features/genes", cmdDrawPixelFeatures)
        .add_command("feature-vst", "Compute feature variance stabilizing stats and select highly variable features", cmdFeatureVst)
        .add_command("gene-bins", "Compute gene-bin JSON from a feature-count TSV", cmdGeneBins)
        .add_command("de-chisq", "Differential expression using Chi-squared test", cmdDeChisq)
        .add_command("deconv-pseudobulk", "Deconvolve pseudobulk matrix using a confusion matrix", cmdDeconvPseudobulk)
        .add_command("pseudo-bulk", "Generate pseudo-bulk matrix", cmdPseudoBulk)
        .add_command("poly2pmtiles", "Write single-zoom polygon MLT/MVT PMTiles from factor TSV and polygon geometry", cmdPoly2Pmtiles)
        .add_command("poly2pmtiles-generic", "Write single-zoom polygon MLT/MVT PMTiles from arbitrary TSV properties and polygon geometry", cmdPoly2PmtilesGeneric)
        .add_command("cells2pmtiles", "Write CartoScope cell centroid and boundary PMTiles from cell factor assignments", cmdCells2Pmtiles)
        .add_command("tiles2mono", "Write monochrome raster PMTiles from pts2tiles output", cmdTiles2Mono)
        .add_command("image2pmtiles", "Write CartoScope image raster PMTiles and basemap asset JSON", cmdImage2Pmtiles)
        .add_command("build-pyramid", "Build multi-zoom MLT/MVT PMTiles pyramids", cmdBuildPmtilesPyramid)
        .add_command("export-pmtiles", "Export MLT/MVT points and polygons from PMTiles", cmdExportPmtiles)
        .add_command("deploy-cartoscope", "Package punkst workflow outputs into a minimal CartoScope deployment", cmdDeployCartoscope)
        .add_command("tile-op", "View/manipulate tiles", cmdManipulateTiles);

    if (argc < 2) {
        std::cerr << "Licensed under the CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/\n\n";
        std::cerr << "To run a specific command      : " << argv[0] << " [command] [options]\n";
        std::cerr << "For detailed instructions, run : " << argv[0] << " --help\n";
        cl.print_help();
        return 1;
    } else if (std::strcmp(argv[1], "--help") == 0) {
        cl.print_help();
        return 0;
    } else {
        return cl.parse(argc, argv);
    }

}
