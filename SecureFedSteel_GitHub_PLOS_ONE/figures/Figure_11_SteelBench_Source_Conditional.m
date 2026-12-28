function Figure_11_SteelBench_Source_Conditional(resultsFile, outputFolder)
% Compare calibration methods within the exploratory source-aware split.
% Bars are five-seed mean test coverage for SecureFedSteel. MATLAB R2018a.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_source_aware_training', 'batch_20261204_103110', ...
        'subgroup_coverage.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select source-aware subgroup_coverage.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_11_SteelBench_HD');
end

results = readtable(resultsFile);
required = {'Seed','Attack','Strength','Malicious_N','Aggregation', ...
    'Calibration_Method','Dimension','Group','N','PICP'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV is missing required source-aware coverage columns.');
results = results(strcmp(results.Dimension, 'Source') & ...
    strcmp(results.Aggregation, 'SecureFedSteel'), :);
sources = {'EMK_spec', 'Kaggle_Carbon_Steel', 'NIMS', 'Kaggle_Stainless_Steel'};
headings = {'(a) EMK spec (n = 128)', '(b) Kaggle carbon steel (n = 32)', ...
    '(c) NIMS (n = 81, global fallback)', '(d) Kaggle stainless steel (n = 10, global fallback)'};
testCounts = [128 32 81 10];
attacks = {'none', 'sign_flip', 'gaussian_noise', 'model_replacement'};
labels = {'Clean', 'Sign-flip', 'GN', 'MR'};
strengths = [0 10 10 10];
malicious = [0 2 2 2];
seeds = [11 21 42 52 62];
methods = {'Global', 'SourceConditional'};
coverage = zeros(numel(attacks), numel(methods), numel(sources));
for source = 1:numel(sources)
    isSource = strcmp(results.Group, sources{source});
    for attack = 1:numel(attacks)
        condition = isSource & strcmp(results.Attack, attacks{attack}) & ...
            results.Strength == strengths(attack) & results.Malicious_N == malicious(attack);
        for method = 1:numel(methods)
            selected = condition & strcmp(results.Calibration_Method, methods{method});
            values = zeros(numel(seeds), 1);
            for run = 1:numel(seeds)
                row = selected & results.Seed == seeds(run);
                assert(nnz(row) == 1 && results.N(row) == testCounts(source), ...
                    'Unexpected test records for %s, %s, %s, seed %g.', ...
                    sources{source}, attacks{attack}, methods{method}, seeds(run));
                values(run) = results.PICP(row);
            end
            assert(all(isfinite(values) & values >= 0 & values <= 1), 'Invalid coverage.');
            coverage(attack, method, source) = 100*mean(values);
        end
    end
end

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
fileNames = {'Figure_11a_EMK_Spec', 'Figure_11b_Kaggle_Carbon', ...
    'Figure_11c_NIMS', 'Figure_11d_Kaggle_Stainless'};
for source = 1:numel(sources)
    fig = figure('Name', headings{source}, 'NumberTitle', 'off', ...
        'MenuBar', 'figure', 'ToolBar', 'figure', 'WindowStyle', 'normal', ...
        'Color', 'w', ...
        'Renderer', 'painters', 'Units', 'centimeters', ...
        'Position', [2+source 2+source 19 11], 'PaperUnits', 'centimeters', ...
        'PaperSize', [19 11], 'PaperPosition', [0 0 19 11], 'InvertHardcopy', 'off');
    position = [0.14 0.17 0.81 0.60];
    ax = axes('Parent', fig, 'Position', position);
    bars = bar(ax, coverage(:, :, source), 'grouped');
    set(bars(1), 'FaceColor', [0.58 0.61 0.65], 'EdgeColor', 'none');
    set(bars(2), 'FaceColor', [0.08 0.35 0.62], 'EdgeColor', 'none');
    hold(ax, 'on');
    target = plot(ax, [0.5 4.5], [90 90], 'k--', 'LineWidth', 1);
    set(ax, 'XLim', [0.5 4.5], 'YLim', [0 105], 'XTick', 1:4, ...
        'XTickLabel', labels, 'YTick', 0:25:100, 'Box', 'off', ...
        'TickDir', 'in', 'FontName', 'Times New Roman', 'FontSize', 11);
    title(ax, headings{source}, 'FontWeight', 'normal', 'FontSize', 11);
    ylabel(ax, 'Test interval coverage (%)');
    legend(ax, [bars(:).' target], {'Global', 'Source-conditional', '90% target'}, ...
        'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off');
    set(ax, 'Position', position);
    output = fullfile(outputFolder, fileNames{source});
    print(fig, [output '.png'], '-dpng', '-r600');
    print(fig, [output '.tif'], '-dtiff', '-r600');
    print(fig, [output '.pdf'], '-dpdf', '-painters');
    savefig(fig, [output '.fig']);
end
fprintf('Figure 11 outputs saved in %s\n', outputFolder);
end

