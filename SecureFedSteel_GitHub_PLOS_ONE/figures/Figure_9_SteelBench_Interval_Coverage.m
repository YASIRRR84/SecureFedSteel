function Figure_9_SteelBench_Interval_Coverage(resultsFile, outputFolder)
% SteelBench coverage and interval width, MATLAB R2018a.
% Aligned grouped bars compare the two calibration methods.
% Each bar averages five seed-level test results.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_calibration_optimization', 'batch_20261203_111625', ...
        'scenario_metrics.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select calibration scenario_metrics.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_9_SteelBench_HD');
end

results = readtable(resultsFile);
required = {'Configuration','Seed','Attack','Attack_Scale','Malicious_N','Method','PICP','MPIW'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV is missing required calibration columns.');
configs = {'A', 'B'};
methods = {'Global', 'OptimizedNormalized'};
attacks = {'none', 'sign_flip', 'gaussian_noise', 'model_replacement'};
labels = {'Clean', 'Sign-flipping', 'Gaussian noise', 'Model replacement'};
seeds = [11 21 42 52 62];
scales = [0 10 10 10];
maliciousCounts = [0 2 2 2];
coverage = zeros(numel(attacks), numel(methods), numel(configs));
width = coverage;
for config = 1:numel(configs)
    for attack = 1:numel(attacks)
        scenario = strcmp(results.Configuration, configs{config}) & ...
            strcmp(results.Attack, attacks{attack}) & ...
            results.Attack_Scale == scales(attack) & ...
            results.Malicious_N == maliciousCounts(attack);
        for method = 1:numel(methods)
            isMethod = strcmp(results.Method, methods{method});
            measurements = zeros(numel(seeds), 2);
            for run = 1:numel(seeds)
                selected = scenario & isMethod & results.Seed == seeds(run);
                assert(nnz(selected) == 1, ...
                    'Expected one record for %s, %s, %s, seed %g.', ...
                    configs{config}, attacks{attack}, methods{method}, seeds(run));
                measurements(run, :) = [results.PICP(selected), results.MPIW(selected)];
            end
            assert(all(isfinite(measurements(:))) && ...
                all(measurements(:, 1) >= 0 & measurements(:, 1) <= 1) && ...
                all(measurements(:, 2) >= 0), 'Invalid coverage or interval width.');
            coverage(attack, method, config) = 100*mean(measurements(:, 1));
            width(attack, method, config) = mean(measurements(:, 2));
        end
    end
end

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
colors = [0.58 0.61 0.65; 0.08 0.35 0.62];
headings = {'(a) Configuration A', '(b) Configuration B'};
names = {'Figure_9a_SteelBench_Coverage_A', 'Figure_9b_SteelBench_Coverage_B'};
axisLabels = {'Test interval coverage (%)', 'Mean interval width (MPa)'};
positions = [0.13 0.56 0.83 0.29; 0.13 0.15 0.83 0.29];
widthCeiling = 100*ceil(max(width(:))*1.12/100);
for config = 1:numel(configs)
    fig = figure('Name', headings{config}, 'NumberTitle', 'off', ...
        'MenuBar', 'none', 'ToolBar', 'none', ...
        'Color', 'w', 'Renderer', 'painters', 'Units', 'centimeters', ...
        'Position', [2+config 2+config 20 15], 'PaperUnits', 'centimeters', ...
        'PaperSize', [20 15], 'PaperPosition', [0 0 20 15], 'InvertHardcopy', 'off');
    values = {coverage(:, :, config), width(:, :, config)};
    ceilings = [110 widthCeiling];
    formats = {'%.1f', '%.0f'};
    x = 1:numel(attacks);
    offsets = [-0.18 0.18];
    for metric = 1:numel(values)
        ax = axes('Parent', fig, 'Position', positions(metric, :));
        hold(ax, 'on');
        bars = gobjects(1, numel(methods));
        for method = 1:numel(methods)
            y = values{metric}(:, method);
            bars(method) = bar(ax, x+offsets(method), y, 0.34, ...
                'FaceColor', colors(method, :), 'EdgeColor', 'none');
        end
        set(ax, 'XLim', [0.5 numel(attacks)+0.5], 'YLim', [0 ceilings(metric)], ...
            'XTick', x, 'FontName', 'Times New Roman', 'FontSize', 11, ...
            'TickDir', 'in', 'Box', 'off');
        ylabel(ax, axisLabels{metric});
        if metric == 1
            set(ax, 'XTickLabel', [], 'YTick', [0 25 50 75 100]);
            target = plot(ax, [0.5 numel(attacks)+0.5], [90 90], '--', ...
                'Color', [0.28 0.28 0.28], 'LineWidth', 1);
            title(ax, headings{config}, 'FontWeight', 'normal');
            legend(ax, [bars target], {'Global', 'Optimized normalized', '90% target'}, ...
                'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off');
            set(ax, 'Position', positions(metric, :));
        else
            set(ax, 'XTickLabel', labels);
        end
        for method = 1:numel(methods)
            for attack = x
                y = values{metric}(attack, method);
                labelHeight = y + 0.022*ceilings(metric);
                if metric == 1 && abs(labelHeight-90) < 2.5
                    labelHeight = 93;
                end
                text(ax, attack+offsets(method), labelHeight, ...
                    sprintf(formats{metric}, y), 'HorizontalAlignment', 'center', ...
                    'VerticalAlignment', 'bottom', 'FontName', 'Times New Roman', ...
                    'FontSize', 9);
            end
        end
    end

    output = fullfile(outputFolder, names{config});
    print(fig, [output '.png'], '-dpng', '-r600');
    print(fig, [output '.tif'], '-dtiff', '-r600');
    print(fig, [output '.pdf'], '-dpdf', '-painters');
    savefig(fig, [output '.fig']);
end
fprintf('Figure 9 outputs saved in %s\n', outputFolder);
end

