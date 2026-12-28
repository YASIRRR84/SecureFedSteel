function Figure_6_NIMS_Ablation_Line(resultsFile, outputFolder)
% Plot paired test MAE differences for the NIMS ablation (MATLAB R2018a).
% Each difference is ablated MAE minus full-model MAE for the same seed
% and attack scale. Positive values favor the full method.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_ablation', 'batch_20261121_101007', 'final_results.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select the NIMS ablation final_results.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_6_NIMS_Line_HD');
end

results = readtable(resultsFile);
required = {'Seed', 'Attack_Scale', 'Condition', 'Method', 'MAE'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The ablation CSV must contain Seed, Attack_Scale, Condition, Method, and MAE.');
methods = {'SecureFedSteel_Full', 'No_Distance', 'No_Temporal', ...
    'No_Reliability', 'No_Clipping'};
keep = strcmp(results.Condition, 'Poisoned') & ismember(results.Method, methods);
results = results(keep, :);
seeds = [11 21 42 52 62];
scales = [1 3 5 7 10];
assert(height(results) == numel(seeds)*numel(scales)*numel(methods), ...
    'Expected the full method and four ablations for each NIMS seed and scale.');

mae = zeros(numel(seeds), numel(scales), numel(methods));
for method = 1:numel(methods)
    isMethod = strcmp(results.Method, methods{method});
    for level = 1:numel(scales)
        isScale = results.Attack_Scale == scales(level);
        for run = 1:numel(seeds)
            match = isMethod & isScale & results.Seed == seeds(run);
            assert(nnz(match) == 1 && isfinite(results.MAE(match)), ...
                'Expected one finite MAE for %s, scale %g, seed %g.', ...
                methods{method}, scales(level), seeds(run));
            mae(run, level, method) = results.MAE(match);
        end
    end
end

differences = bsxfun(@minus, mae(:, :, 2:end), mae(:, :, 1));
% Arithmetic mean of paired differences across the five seeds.
average = squeeze(mean(differences, 1));

fig = figure('Name', 'Figure 6 - NIMS SecureFedSteel ablation', ...
    'NumberTitle', 'off', 'Color', 'w', 'Renderer', 'painters', ...
    'Units', 'centimeters', 'Position', [3 3 18 12], ...
    'PaperUnits', 'centimeters', 'PaperSize', [18 12], ...
    'PaperPosition', [0 0 18 12], 'InvertHardcopy', 'off');
ax = axes('Parent', fig, 'Position', [0.15 0.16 0.80 0.77], ...
    'Color', 'w', 'FontName', 'Times New Roman', 'FontSize', 12, ...
    'TickDir', 'in', 'LineWidth', 1, 'Box', 'off');
hold(ax, 'on');
xLimits = [min(scales)-0.5 max(scales)+0.5];
plot(ax, xLimits, [0 0], ':', 'Color', [0.58 0.58 0.58]);
colors = [0.08 0.35 0.62; 0.65 0.27 0.08; 0.16 0.47 0.32; 0.55 0.28 0.57];
styles = {'-o', '--s', '-.^', '--d'};
labels = {'No distance term', 'No temporal term', ...
    'No reliability weighting', 'No clipping'};
curves = gobjects(1, numel(labels));
for variant = 1:numel(labels)
    curves(variant) = plot(ax, scales, average(:, variant), styles{variant}, ...
        'Color', colors(variant, :), 'MarkerFaceColor', 'w', ...
        'MarkerSize', 6, 'LineWidth', 1.5);
end
lower = min([0; average(:)]);
upper = max([0; average(:)]);
padding = max(1, 0.06*(upper-lower));
set(ax, 'XTick', scales, 'XLim', xLimits, ...
    'YLim', [lower-padding upper+padding]);
xlabel(ax, 'Attack scale');
ylabel(ax, 'Change in test MAE (MPa)');
legend(ax, curves, labels, 'Location', 'northwest', 'Box', 'off');

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
output = fullfile(outputFolder, 'Figure_6_NIMS_Ablation_Line');
print(fig, [output '.png'], '-dpng', '-r600');
print(fig, [output '.tif'], '-dtiff', '-r600');
print(fig, [output '.pdf'], '-dpdf', '-painters');
savefig(fig, [output '.fig']);
fprintf('Figure 6 outputs saved in %s\n', outputFolder);
end


