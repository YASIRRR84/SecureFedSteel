function Figure_4_NIMS_Poisoning_Robustness(resultsFile, outputFolder)
% Plot NIMS final-round MAE under poisoning (MATLAB R2018a).
% Points and whiskers show mean +/- sample SD across paired seeds.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'automated_poisoning', 'batch_20261120_130101', 'final_results.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select the NIMS final_results.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_4_HD');
end

results = readtable(resultsFile);
required = {'Seed', 'Attack_Scale', 'Scenario', 'Round', 'MAE'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV must contain Seed, Attack_Scale, Scenario, Round, and MAE.');
scenarios = {'Poisoned_FedAvg', 'Poisoned_Median'};
poisoned = ismember(results.Scenario, scenarios);
results = results(poisoned, :);
assert(~isempty(results), 'No poisoning results were found.');
assert(all(isfinite(results.Seed) & isfinite(results.Attack_Scale) & ...
    isfinite(results.Round) & isfinite(results.MAE)), 'Invalid numeric result.');
assert(numel(unique(results.Round)) == 1, 'Expected a single final round.');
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
fig = figure('Name', 'Figure 4 - NIMS poisoning robustness', ...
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
median = errorbar(ax, scales, means(:, 2), deviations(:, 2), '--s', ...
    'Color', [0.72 0.33 0.09], 'MarkerFaceColor', [0.72 0.33 0.09], ...
    'LineWidth', 1.4, 'MarkerSize', 6);
set(ax, 'XTick', scales, 'XLim', [min(scales)-0.5 max(scales)+0.5]);
xlabel(ax, 'Attack scale');
ylabel(ax, 'Final-round MAE (MPa)');
legend(ax, [fedAvg median], {'FedAvg', 'Coordinate-wise median'}, ...
    'Location', 'northwest', 'Box', 'off');

output = fullfile(outputFolder, 'Figure_4_NIMS_Poisoning_Robustness');
print(fig, [output '.png'], '-dpng', '-r600');
print(fig, [output '.tif'], '-dtiff', '-r600');
print(fig, [output '.pdf'], '-dpdf', '-painters');
savefig(fig, [output '.fig']);
fprintf('Figure 4 outputs saved in %s\n', outputFolder);
end
