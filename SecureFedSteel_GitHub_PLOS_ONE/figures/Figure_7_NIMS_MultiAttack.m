function Figure_7_NIMS_MultiAttack(resultsFile, outputFolder)
% NIMS multi-attack comparison for MATLAB R2018a.
% Each cell is mean paired test MAE (SecureFedSteel minus Median), in MPa.
% Negative values favor SecureFedSteel. Pairing uses the same random seed.

if nargin < 1 || isempty(resultsFile)
    resultsFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'results', ...
        'securefedsteel_multiattack', 'batch_20261121_104102', 'final_results.csv');
    if exist(resultsFile, 'file') ~= 2
        [name, folder] = uigetfile('*.csv', 'Select the NIMS multi-attack final_results.csv');
        if isequal(name, 0), return; end
        resultsFile = fullfile(folder, name);
    end
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'Figure_7_NIMS_HD');
end

results = readtable(resultsFile);
required = {'Seed', 'Condition', 'Attack', 'Scale', 'Malicious_N', 'Method', 'MAE'};
assert(all(ismember(required, results.Properties.VariableNames)), ...
    'The CSV is missing required multi-attack columns.');
attacks = {'sign_flip', 'gaussian_noise', 'model_replacement'};
headings = {'(a) Sign-flipping', '(b) Gaussian noise', '(c) Model replacement'};
scales = [1 5 10];
clients = [1 2];
seeds = [11 21 42 52 62];
keep = strcmp(results.Condition, 'Poisoned') & ...
    ismember(results.Method, {'SecureFedSteel_Full', 'Median'});
results = results(keep, :);
isProposed = strcmp(results.Method, 'SecureFedSteel_Full');
isMedian = strcmp(results.Method, 'Median');
change = zeros(numel(clients), numel(scales), numel(attacks));
for attack = 1:numel(attacks)
    isAttack = strcmp(results.Attack, attacks{attack});
    for count = 1:numel(clients)
        for level = 1:numel(scales)
            scenario = isAttack & results.Malicious_N == clients(count) & ...
                results.Scale == scales(level);
            paired = zeros(numel(seeds), 1);
            for run = 1:numel(seeds)
                sameSeed = scenario & results.Seed == seeds(run);
                proposed = results.MAE(sameSeed & isProposed);
                baseline = results.MAE(sameSeed & isMedian);
                assert(isscalar(proposed) && isfinite(proposed) && ...
                    isscalar(baseline) && isfinite(baseline), ...
                    'Missing or duplicate pair for %s, %d clients, scale %g, seed %g.', ...
                    attacks{attack}, clients(count), scales(level), seeds(run));
                paired(run) = proposed - baseline;
            end
            change(count, level, attack) = mean(paired);
        end
    end
end

limit = max(1, ceil(max(abs(change(:)))));
colors = interp1([-1 0 1], [0.12 0.36 0.62; 1 1 1; 0.70 0.28 0.07], ...
    linspace(-1, 1, 257));
fig = figure('Name', 'Figure 7 - NIMS multi-attack comparison', ...
    'NumberTitle', 'off', 'Color', 'w', 'Renderer', 'painters', ...
    'Units', 'centimeters', 'Position', [3 3 21 8], ...
    'PaperUnits', 'centimeters', 'PaperSize', [21 8], ...
    'PaperPosition', [0 0 21 8], 'InvertHardcopy', 'off');
positions = [0.11 0.36 0.61];
colormap(fig, colors);
for attack = 1:numel(attacks)
    ax = axes('Parent', fig, 'Position', [positions(attack) 0.25 0.21 0.51]);
    drawPanel(ax, change(:, :, attack), headings{attack}, attack == 1, clients, scales, colors, limit);
end
lastPosition = get(ax, 'Position');
scaleBar = colorbar(ax);
set(scaleBar, 'Position', [0.85 0.25 0.022 0.51], ...
    'Ticks', [-limit 0 limit], 'FontName', 'Times New Roman', 'FontSize', 10);
scaleBar.Label.String = 'SecureFedSteel - Median MAE (MPa)';
set(ax, 'Position', lastPosition);

if exist(outputFolder, 'dir') ~= 7
    [created, message] = mkdir(outputFolder);
    assert(created, 'Cannot create output folder: %s', message);
end
output = fullfile(outputFolder, 'Figure_7_NIMS_MultiAttack');
print(fig, [output '.png'], '-dpng', '-r600');
print(fig, [output '.tif'], '-dtiff', '-r600');
print(fig, [output '.pdf'], '-dpdf', '-painters');
savefig(fig, [output '.fig']);

panelNames = {'Figure_7a_Sign_Flipping', 'Figure_7b_Gaussian_Noise', ...
    'Figure_7c_Model_Replacement'};
for attack = 1:numel(attacks)
    panelFig = figure('Name', headings{attack}, 'NumberTitle', 'off', ...
        'Color', 'w', 'Renderer', 'painters', 'Units', 'centimeters', ...
        'Position', [3+attack 3+attack 13 9], 'PaperUnits', 'centimeters', ...
        'PaperSize', [13 9], 'PaperPosition', [0 0 13 9], 'InvertHardcopy', 'off');
    colormap(panelFig, colors);
    panelAx = axes('Parent', panelFig, 'Position', [0.16 0.22 0.53 0.59]);
    drawPanel(panelAx, change(:, :, attack), headings{attack}, true, clients, scales, colors, limit);
    panelBar = colorbar(panelAx);
    set(panelBar, 'Position', [0.75 0.22 0.035 0.59], ...
        'Ticks', [-limit 0 limit], 'FontName', 'Times New Roman', 'FontSize', 10);
    panelBar.Label.String = 'SecureFedSteel - Median MAE (MPa)';
    set(panelAx, 'Position', [0.16 0.22 0.53 0.59]);
    panelOutput = fullfile(outputFolder, panelNames{attack});
    print(panelFig, [panelOutput '.png'], '-dpng', '-r600');
    print(panelFig, [panelOutput '.tif'], '-dtiff', '-r600');
    print(panelFig, [panelOutput '.pdf'], '-dpdf', '-painters');
    savefig(panelFig, [panelOutput '.fig']);
end
fprintf('Figure 7 outputs saved in %s\n', outputFolder);
end

function drawPanel(ax, values, heading, showClientLabel, clients, scales, colors, limit)
    hold(ax, 'on');
    caxis(ax, [-limit limit]);
    set(ax, 'XTick', 1:numel(scales), 'XTickLabel', {'1', '5', '10'}, ...
        'YTick', 1:numel(clients), 'YTickLabel', {'1', '2'}, ...
        'XLim', [0.5 numel(scales)+0.5], 'YLim', [0.5 numel(clients)+0.5], ...
        'YDir', 'reverse', 'Layer', 'top', 'Box', 'on', ...
        'FontName', 'Times New Roman', 'FontSize', 11, 'TickLength', [0 0]);
    title(ax, heading, 'FontWeight', 'normal');
    xlabel(ax, 'Attack scale');
    if showClientLabel, ylabel(ax, 'Malicious clients'); end
    for count = 1:numel(clients)
        for level = 1:numel(scales)
            value = values(count, level);
            index = 1 + round((value/limit+1)*(size(colors, 1)-1)/2);
            patch('Parent', ax, 'XData', level+[-0.5 0.5 0.5 -0.5], ...
                'YData', count+[-0.5 -0.5 0.5 0.5], ...
                'FaceColor', colors(index, :), 'EdgeColor', 'none');
            luminance = colors(index, :)*[0.2126; 0.7152; 0.0722];
            ink = 'k';
            if luminance < 0.55, ink = 'w'; end
            text(ax, level, count, sprintf('%+.1f', value), ...
                'HorizontalAlignment', 'center', 'Color', ink, ...
                'FontName', 'Times New Roman', 'FontSize', 11);
        end
    end
end
