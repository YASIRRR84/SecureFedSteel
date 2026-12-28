function Figure_13_SteelBench_Overall_Calibration(resultsFile, outputFolder)
% Overall SecureFedSteel calibration on the exploratory source-aware split.
% MATLAB R2018a. Each bar is a five-seed test mean.
if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_source_aware_training', 'batch_20261204_103110', 'scenario_metrics.csv');
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_13_SteelBench_HD');
end
results = readtable(resultsFile);
results = results(strcmp(results.Aggregation, 'SecureFedSteel'), :);
attacks = {'none', 'sign_flip', 'gaussian_noise', 'model_replacement'};
conditions = {'Clean', 'Sign-flip', 'GN', 'MR'};
methods = {'Global', 'Normalized', 'SourceConditional'};
methodLabels = {'Global', 'Normalized', 'Source-conditional'};
strengths = [0 10 10 10];
malicious = [0 2 2 2];
seeds = [11 21 42 52 62];
means = zeros(4, 3, 2);
for attack = 1:numel(attacks)
    scenario = strcmp(results.Attack, attacks{attack}) & ...
        results.Strength == strengths(attack) & results.Malicious_N == malicious(attack);
    for method = 1:numel(methods)
        rows = scenario & strcmp(results.Calibration_Method, methods{method});
        observedSeeds = sort(results.Seed(rows));
        assert(isequal(observedSeeds(:).', seeds), ...
            'Expected one row per seed for %s and %s.', attacks{attack}, methods{method});
        picp = results.PICP(rows);
        mpiw = results.MPIW(rows);
        assert(all(isfinite(picp) & picp >= 0 & picp <= 1) && ...
            all(isfinite(mpiw) & mpiw >= 0), 'Invalid coverage or width.');
        means(attack, method, 1) = 100*mean(picp);
        means(attack, method, 2) = mean(mpiw);
    end
end
if exist(outputFolder, 'dir') ~= 7
    [ok, message] = mkdir(outputFolder);
    assert(ok, 'Cannot create output folder: %s', message);
end
headings = {'(a) Overall test coverage', '(b) Overall interval width'};
yLabels = {'Test interval coverage (%)', 'Mean interval width (MPa)'};
fileNames = {'Figure_13a_Overall_Coverage', 'Figure_13b_Overall_Interval_Width'};
widths = means(:, :, 2);
limits = [105 max(1, 100*ceil(1.1*max(widths(:))/100))];
colors = [0.58 0.61 0.65; 0.68 0.32 0.13; 0.08 0.35 0.62];
for metric = 1:numel(headings)
    fig = figure('Name', headings{metric}, 'NumberTitle', 'off', ...
        'MenuBar', 'figure', 'ToolBar', 'figure', 'WindowStyle', 'normal', ...
        'Color', 'w', 'Renderer', 'painters', 'Units', 'centimeters', ...
        'Position', [3+metric 3+metric 19 11], 'PaperUnits', 'centimeters', ...
        'PaperSize', [19 11], 'PaperPosition', [0 0 19 11], 'InvertHardcopy', 'off');
    position = [0.14 0.17 0.81 0.60];
    ax = axes('Parent', fig, 'Position', position);
    bars = bar(ax, means(:, :, metric), 'grouped');
    for method = 1:numel(methods)
        set(bars(method), 'FaceColor', colors(method, :), 'EdgeColor', 'none');
    end
    handles = bars(:).';
    legendLabels = methodLabels;
    if metric == 1
        hold(ax, 'on');
        target = plot(ax, [0.5 4.5], [90 90], 'k--');
        handles = [handles target];
        legendLabels = [legendLabels {'90% target'}];
    end
    set(ax, 'XLim', [0.5 4.5], 'XTick', 1:4, 'XTickLabel', conditions, ...
        'YLim', [0 limits(metric)], 'FontName', 'Times New Roman', ...
        'FontSize', 11, 'TickDir', 'in', 'Box', 'off');
    ylabel(ax, yLabels{metric});
    title(ax, headings{metric}, 'FontWeight', 'normal');
    legend(ax, handles, legendLabels, 'Location', 'northoutside', ...
        'Orientation', 'horizontal', 'Box', 'off');
    set(ax, 'Position', position);
    output = fullfile(outputFolder, fileNames{metric});
    print(fig, [output '.png'], '-dpng', '-r600');
    print(fig, [output '.tif'], '-dtiff', '-r600');
    print(fig, [output '.pdf'], '-dpdf', '-painters');
    savefig(fig, [output '.fig']);
end
fprintf('Figure 13 outputs saved in %s\n', outputFolder);
end
