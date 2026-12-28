function Figure_8_SteelBench_Client_Partitions(resultsFile, outputFolder)
% SteelBench test MAE for Median and SecureFedSteel by client partition.
% Attacked conditions use scale 10 and two malicious clients.
% Bars show means of five matched seeds, without whiskers. MATLAB R2018a.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_steelbench', 'batch_20261121_142414', 'final_results.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select the complete SteelBench final_results.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_8_SteelBench_HD');
end

results = readtable(resultsFile);
required = {'Configuration','Seed','Attack','Attack_Scale','Malicious_N','Method','MAE'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV is missing required SteelBench result columns.');
configs = {'A', 'B'};
methods = {'Median', 'SecureFedSteel'};
attacks = {'none', 'sign_flip', 'gaussian_noise', 'model_replacement'};
labels = {'Clean', 'Sign-flip', 'Gaussian noise', 'Model replacement'};
seeds = [11 21 42 52 62];
scales = [0 10 10 10];
maliciousCounts = [0 2 2 2];
average = zeros(numel(attacks), numel(methods), numel(configs));
for config = 1:numel(configs)
    isConfig = strcmp(results.Configuration, configs{config});
    for attack = 1:numel(attacks)
        scenario = isConfig & strcmp(results.Attack, attacks{attack}) & ...
            results.Attack_Scale == scales(attack) & ...
            results.Malicious_N == maliciousCounts(attack);
        for method = 1:numel(methods)
            isMethod = strcmp(results.Method, methods{method});
            values = zeros(numel(seeds), 1);
            for run = 1:numel(seeds)
                selected = results.MAE(scenario & isMethod & results.Seed == seeds(run));
                assert(isscalar(selected) && isfinite(selected) && selected >= 0, ...
                    'Expected one valid MAE for configuration %s, %s, %s, seed %g.', ...
                    configs{config}, attacks{attack}, methods{method}, seeds(run));
                values(run) = selected;
            end
            average(attack, method, config) = mean(values);
        end
    end
end

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
headings = {'(a) Configuration A (source-skewed clients)', ...
    '(b) Configuration B (more balanced client sample counts)'};
fileNames = {'Figure_8a_SteelBench_Configuration_A', ...
    'Figure_8b_SteelBench_Configuration_B'};
plotPosition = [0.13 0.18 0.82 0.58];
upper = 1.15*max(average(:));
for config = 1:numel(configs)
    fig = figure('Name', ['Figure 8' headings{config}(2) ' - SteelBench'], ...
        'NumberTitle', 'off', 'Color', 'w', 'Renderer', 'painters', ...
        'Units', 'centimeters', 'Position', [2+config 2+config 19 11], ...
        'PaperUnits', 'centimeters', 'PaperSize', [19 11], ...
        'PaperPosition', [0 0 19 11], 'InvertHardcopy', 'off');
    ax = axes('Parent', fig, 'Position', plotPosition);
    bars = bar(ax, average(:, :, config), 'grouped');
    set(bars(1), 'FaceColor', [0.54 0.58 0.63]);
    set(bars(2), 'FaceColor', [0.08 0.35 0.62]);
    set(ax, 'XTick', 1:numel(labels), 'XTickLabel', labels, ...
        'YLim', [0 upper], 'FontName', 'Times New Roman', 'FontSize', 11, ...
        'TickDir', 'in', 'Box', 'off');
    ylabel(ax, 'Test MAE (MPa)');
    title(ax, headings{config}, 'FontWeight', 'normal');
    legend(ax, bars, {'Coordinate-wise median', 'SecureFedSteel'}, ...
        'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off');
    set(ax, 'Position', plotPosition);

    output = fullfile(outputFolder, fileNames{config});
    print(fig, [output '.png'], '-dpng', '-r600');
    print(fig, [output '.tif'], '-dtiff', '-r600');
    print(fig, [output '.pdf'], '-dpdf', '-painters');
    savefig(fig, [output '.fig']);
end

fprintf('Figure 8 outputs saved in %s\n', outputFolder);
end
