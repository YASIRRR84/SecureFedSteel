function Figure_10_SteelBench_Source_Coverage(resultsFile, outputFolder)
% SteelBench source-wise test coverage after optimized normalized calibration.
% Cell labels are percentages. Colors are centered on the nominal 90% target.
% Compatible with MATLAB R2018a, using patch graphics for the heatmap.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_calibration_optimization', 'batch_20261203_111625', ...
        'subgroup_coverage.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select calibration subgroup_coverage.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_10_SteelBench_HD');
end

results = readtable(resultsFile);
required = {'Configuration','Seed','Attack','Attack_Scale','Malicious_N', ...
    'Dimension','Group','N','PICP'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV is missing required subgroup coverage columns.');
results = results(strcmp(results.Dimension, 'Source'), :);
configs = {'A', 'B'};
sources = {'EMK_spec', 'NIMS', 'Kaggle_Carbon_Steel', 'Kaggle_Stainless_Steel'};
sourceLabels = {'EMK spec', 'NIMS', 'Kaggle carbon steel', 'Kaggle stainless steel'};
sourceCounts = [113 117 21 19];
attacks = {'none', 'sign_flip', 'gaussian_noise', 'model_replacement'};
attackLabels = {'Clean', 'Sign-flipping', 'GN', 'MR'};
scales = [0 10 10 10];
malicious = [0 2 2 2];
seeds = [11 21 42 52 62];
coverage = zeros(numel(sources), numel(attacks), numel(configs));

for config = 1:numel(configs)
    isConfiguration = strcmp(results.Configuration, configs{config});
    for attack = 1:numel(attacks)
        isScenario = isConfiguration & strcmp(results.Attack, attacks{attack}) & ...
            results.Attack_Scale == scales(attack) & results.Malicious_N == malicious(attack);
        for source = 1:numel(sources)
            isGroup = isScenario & strcmp(results.Group, sources{source});
            seedCoverage = zeros(numel(seeds), 1);
            for run = 1:numel(seeds)
                row = isGroup & results.Seed == seeds(run);
                assert(nnz(row) == 1, 'Expected one row for %s, %s, %s, seed %g.', ...
                    configs{config}, attacks{attack}, sources{source}, seeds(run));
                value = results.PICP(row);
                assert(isfinite(value) && value >= 0 && value <= 1 && ...
                    results.N(row) == sourceCounts(source), 'Invalid subgroup result.');
                seedCoverage(run) = value;
            end
            coverage(source, attack, config) = 100*mean(seedCoverage);
        end
    end
end

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
target = 90;
limit = max(10, 10*ceil(max(abs(coverage(:)-target))/10));
palette = interp1([-1 0 1], [0.69 0.25 0.10; 1 1 1; 0.12 0.37 0.64], ...
    linspace(-1, 1, 257));
for source = 1:numel(sources)
    sourceLabels{source} = sprintf('%s (n = %d)', sourceLabels{source}, sourceCounts(source));
end
headings = {'(a) Configuration A', '(b) Configuration B'};
fileNames = {'Figure_10a_SteelBench_Source_Coverage_A', ...
    'Figure_10b_SteelBench_Source_Coverage_B'};
for config = 1:numel(configs)
    fig = figure('Name', headings{config}, 'NumberTitle', 'off', ...
        'Color', 'w', 'Renderer', 'painters', 'Units', 'centimeters', ...
        'Position', [2+config 2+config 23 12], 'PaperUnits', 'centimeters', ...
        'PaperSize', [23 12], 'PaperPosition', [0 0 23 12], 'InvertHardcopy', 'off');
    position = [0.24 0.20 0.62 0.63];
    ax = axes('Parent', fig, 'Position', position);
    hold(ax, 'on');
    colormap(fig, palette);
    caxis(ax, [-limit limit]);
    for source = 1:numel(sources)
        for attack = 1:numel(attacks)
            value = coverage(source, attack, config);
            colorIndex = 1 + round((1+(value-target)/limit)*(size(palette, 1)-1)/2);
            fill = palette(colorIndex, :);
            patch('Parent', ax, 'XData', attack+[-0.5 0.5 0.5 -0.5], ...
                'YData', source+[-0.5 -0.5 0.5 0.5], 'FaceColor', fill, ...
                'EdgeColor', [0.86 0.86 0.86]);
            ink = 'k';
            if fill*[0.2126; 0.7152; 0.0722] < 0.55, ink = 'w'; end
            text(ax, attack, source, sprintf('%.1f%%', value), ...
                'HorizontalAlignment', 'center', 'Color', ink, ...
                'FontName', 'Times New Roman', 'FontSize', 11);
        end
    end
    set(ax, 'XTick', 1:numel(attacks), 'XTickLabel', attackLabels, ...
        'YTick', 1:numel(sources), 'YTickLabel', sourceLabels, ...
        'XLim', [0.5 numel(attacks)+0.5], 'YLim', [0.5 numel(sources)+0.5], ...
        'YDir', 'reverse', 'Layer', 'top', 'Box', 'on', 'TickLength', [0 0], ...
        'FontName', 'Times New Roman', 'FontSize', 10);
    title(ax, headings{config}, 'FontWeight', 'normal');
    key = colorbar(ax);
    set(key, 'Position', [0.89 0.20 0.022 0.63], 'Ticks', [-limit 0 limit], ...
        'FontName', 'Times New Roman', 'FontSize', 10);
    key.Label.String = 'Difference from 90% target (percentage points)';
    set(ax, 'Position', position);

    output = fullfile(outputFolder, fileNames{config});
    print(fig, [output '.png'], '-dpng', '-r600');
    print(fig, [output '.tif'], '-dtiff', '-r600');
    print(fig, [output '.pdf'], '-dpdf', '-painters');
    savefig(fig, [output '.fig']);
end
fprintf('Figure 10 outputs saved in %s\n', outputFolder);
end
