function Figure_5_NIMS_SecureFedSteel_Robustness(resultsFile, outputFolder)
% Compare NIMS test MAE within the proposed-method experiment (MATLAB R2018a).
% Points and whiskers show mean +/- sample SD across paired seeds.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_proposed', 'batch_20261121_095251', 'final_results.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select final_results.csv from the SecureFedSteel proposed-method batch');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_5_HD');
end

results = readtable(resultsFile);
required = {'Seed', 'Attack_Scale', 'Scenario', 'MAE'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV must contain Seed, Attack_Scale, Scenario, and MAE.');
scenarios = {'Poisoned_FedAvg', 'Poisoned_Median', 'Poisoned_SecureFedSteel'};
poisoned = ismember(results.Scenario, scenarios);
results = results(poisoned, :);
assert(~isempty(results), 'No poisoning results were found.');
assert(all(isfinite(results.Seed) & isfinite(results.Attack_Scale) & ...
    isfinite(results.MAE)), 'Invalid numeric result.');

scales = unique(results.Attack_Scale);
seeds = unique(results.Seed);
assert(numel(seeds) == 5, 'Expected the five NIMS experiment seeds.');

means = zeros(numel(scales), numel(scenarios));
deviations = means;
for method = 1:numel(scenarios)
    for level = 1:numel(scales)
        values = zeros(numel(seeds), 1);
        for run = 1:numel(seeds)
            matches = strcmp(results.Scenario, scenarios{method}) & ...
                results.Attack_Scale == scales(level) & results.Seed == seeds(run);
            assert(nnz(matches) == 1, ...
                'Expected one result for %s, attack scale %g, seed %g.', ...
                scenarios{method}, scales(level), seeds(run));
            values(run) = results.MAE(matches);
        end
        means(level, method) = mean(values);
        deviations(level, method) = std(values);
    end
end

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
fig = figure('Name', 'Figure 5 - NIMS poisoning robustness', ...
    'NumberTitle', 'off', 'Color', 'w', 'Renderer', 'painters', ...
    'Units', 'centimeters', 'Position', [3 3 17 11], ...
    'PaperUnits', 'centimeters', 'PaperSize', [17 11], ...
    'PaperPosition', [0 0 17 11], 'InvertHardcopy', 'off');
ax = axes('Parent', fig, 'Position', [0.15 0.17 0.81 0.77], ...
    'Color', 'w', 'FontName', 'Times New Roman', 'FontSize', 12, ...
    'TickDir', 'in', 'LineWidth', 1, 'Box', 'off');
hold(ax, 'on');
fedAvg = errorbar(ax, scales, means(:, 1), deviations(:, 1), '-o', ...
    'Color', [0.08 0.35 0.62], 'MarkerFaceColor', [0.08 0.35 0.62], ...
    'LineWidth', 1.4, 'MarkerSize', 6);
medianLine = errorbar(ax, scales, means(:, 2), deviations(:, 2), '--s', ...
    'Color', [0.72 0.33 0.09], 'MarkerFaceColor', [0.72 0.33 0.09], ...
    'LineWidth', 1.4, 'MarkerSize', 6);
set(ax, 'XTick', scales, 'XLim', [min(scales)-0.5 max(scales)+0.5]);
xlabel(ax, 'Attack scale');
ylabel(ax, 'Test MAE (MPa, log scale)');
assert(all(means(:) > deviations(:)), 'Log scale requires positive lower error bounds.');
secure = errorbar(ax, scales, means(:, 3), deviations(:, 3), '-.^', ...
    'Color', [0.16 0.47 0.32], 'MarkerFaceColor', [0.16 0.47 0.32], ...
    'LineWidth', 1.4, 'MarkerSize', 6);
set(ax, 'YScale', 'log');
legend(ax, [fedAvg medianLine secure], ...
    {'FedAvg', 'Coordinate-wise median', 'SecureFedSteel'}, ...
    'Location', 'northwest', 'Box', 'off');

output = fullfile(outputFolder, 'Figure_5_NIMS_SecureFedSteel_Robustness');
print(fig, [output '.png'], '-dpng', '-r600');
print(fig, [output '.tif'], '-dtiff', '-r600');
print(fig, [output '.pdf'], '-dpdf', '-painters');
savefig(fig, [output '.fig']);
fprintf('Figure 5 outputs saved in %s\n', outputFolder);
end

