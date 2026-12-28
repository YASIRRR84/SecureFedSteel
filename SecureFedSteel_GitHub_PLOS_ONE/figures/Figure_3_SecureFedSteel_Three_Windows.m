function Figure_3_SecureFedSteel_Three_Windows
% FIGURE 3 — NIMS BASELINES (REVISED SCIENTIFIC PRESENTATION)
% R2016b+ compatible: no tiledlayout, nexttile, exportgraphics or sgtitle.
% Three large metric panels instead of six small axes.
% SOURCE: Original centralized RF logs (values entered below) and
% SecureFedSteel_Results.xlsx / Final_Results, Clean_FedAvg, unique seeds.
% IMPORTANT: RF and FedAvg are DIFFERENT train/test protocols. Their dots
% are descriptive reference values, NOT matched head-to-head comparisons.
% Only FedAvg has observed multi-seed SD; no invented RF uncertainty.
%
% Outputs: 600-dpi opaque WHITE PNG, TIFF, vector PDF, editable FIG,
%          extracted metrics CSV, and accompanying verification TXT.

close all; clc;

%% A. USER SETTINGS
workbookOverride = ''; % Optional full path to SecureFedSteel_Results.xlsx
% Enter original RF baseline measurements from prior experiment logs:
rfRandom  = [29.9893, 36.3986, 0.9103]; % MAE MPa, RMSE MPa, R2
rfGrouped = [32.6313, 40.6454, 0.9073]; % Composition-disjoint split
rfVerifiedAgainstLogs = false;  % Set true ONLY after independent verification

home = getenv('USERPROFILE');
if isempty(home), home = getenv('HOME'); end
if isempty(home), home = tempdir; end
outDir = fullfile(home,'Documents','SecureFedSteel','Figure_3_HD');
[ok,msg] = mkdir(outDir);
if ~ok && exist(outDir,'dir')~=7
    warning('Documents folder not writable: %s', msg);
    outDir = fullfile(tempdir,'SecureFedSteel_Figure_3_HD');
    [ok,msg] = mkdir(outDir);
    if ~ok && exist(outDir,'dir')~=7, error('Output directory not writable: %s',msg); end
end
fprintf('Output folder: %s\n',outDir);

%% B. LOAD FEDAVG CLEAN RESULTS (FIVE UNIQUE SEEDS)
candidateFiles = {workbookOverride, ...
    fullfile(pwd,'SecureFedSteel_Results.xlsx'), ...
    fullfile(pwd,'results','SecureFedSteel_Results.xlsx'), ...
    fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','automated_poisoning', ...
             'batch_20261120_130101','SecureFedSteel_Results.xlsx')};
workbook='';
for k=1:numel(candidateFiles)
    if ~isempty(candidateFiles{k}) && exist(candidateFiles{k},'file')==2
        workbook=candidateFiles{k}; break;
    end
end
if isempty(workbook)
    [fn,fp]=uigetfile('*.xlsx','Select SecureFedSteel_Results.xlsx');
    if isequal(fn,0), error('Workbook selection cancelled.'); end
    workbook=fullfile(fp,fn);
end
fprintf('Loading: %s\n',workbook);
T=readtable(workbook,'Sheet','Final_Results');
cols={'Seed','Scenario','MAE','RMSE','R2'};
assert(all(ismember(cols,T.Properties.VariableNames)), ...
    'Final_Results must contain Seed, Scenario, MAE, RMSE, R2.');
sc = T.Scenario;
if iscell(sc)
    mask=strcmpi(strtrim(sc),'Clean_FedAvg');
elseif iscategorical(sc)
    mask=strcmpi(cellstr(sc),'Clean_FedAvg');
else
    mask=strcmpi(cellstr(sc),'Clean_FedAvg');
end
clean=T(mask,:);
assert(height(clean)>0,'No Clean_FedAvg rows found.');
seeds=unique(clean.Seed);
seedData=nan(numel(seeds),3);
for i=1:numel(seeds)
    selected=clean(clean.Seed==seeds(i),:);
    M=[selected.MAE selected.RMSE selected.R2];
    assert(all(isfinite(M(:))),'Nonfinite clean baseline metric detected.');
    % Multiple attack-strength listings are not independent clean runs.
    spread=max(M,[],1)-min(M,[],1);
    assert(all(spread <= [0.0001 0.0001 0.000001]), ...
        'Repeated Clean_FedAvg values differ within the same seed.');
    seedData(i,:)=M(1,:);
end
n=numel(seeds);
assert(n>=2,'At least two seeds are required to calculate SD.');
fedMean=mean(seedData,1);
fedSD=std(seedData,0,1);
fprintf('Clean FedAvg: %d seeds %s\n',n,mat2str(seeds'));
fprintf('MAE: %.4f +/- %.4f MPa; RMSE: %.4f +/- %.4f MPa; R2: %.4f +/- %.4f\n', ...
    fedMean(1),fedSD(1),fedMean(2),fedSD(2),fedMean(3),fedSD(3));

%% C. THREE INDEPENDENT FIGURE WINDOWS (ONE METRIC PER WINDOW)
% Each metric has its own figure, displayed in a separate MATLAB window.
% RF and FedAvg are evaluated under DIFFERENT test partitions.
rfColor=[0.33 0.39 0.45];
rfGroupedColor=[0.59 0.62 0.65];
fedColor=[0.08 0.35 0.62];
seedColor=[0.96 0.47 0.14];
Y=[rfRandom;rfGrouped;fedMean];
limits={[24 37], [30 46], [0.875 0.935]};
labels={'MAE (MPa)','RMSE (MPa)','R^{2}'};
headings={'(a) Mean absolute error','(b) Root mean squared error','(c) Coefficient of determination'};
fileNames={'Figure_3a_MAE','Figure_3b_RMSE','Figure_3c_R2'};
x=[1 2 4];

for m=1:3
    % Do not close earlier windows; one window for MAE, RMSE, and R2.
    fig=figure('Name',['Figure 3 - ' labels{m}], 'NumberTitle','off', ...
        'Color',[1 1 1], 'Units','centimeters', ...
        'Position',[2+3*(m-1) 3+2*(m-1) 18 13], ...
        'PaperUnits','centimeters','PaperSize',[18 13], ...
        'PaperPosition',[0 0 18 13], 'InvertHardcopy','on', ...
        'Renderer','painters');
    set(fig,'DefaultAxesColor',[1 1 1]);
    set(fig,'DefaultAxesFontName','Times New Roman');
    set(fig,'DefaultTextFontName','Times New Roman');

    ax=axes('Parent',fig,'Position',[0.14 0.31 0.80 0.48], ...
        'Color',[1 1 1]);
    hold(ax,'on');
    set(ax,'XLim',[0.45 4.55],'YLim',limits{m}, ...
        'XTick',x,'XTickLabel',{'RF random','RF grouped','FedAvg'}, ...
        'FontName','Times New Roman','FontSize',11,'FontWeight','bold', ...
        'TickDir','in','LineWidth',1.0,'Box','off', ...
        'XGrid','off','YGrid','off');
    % The dotted boundary marks the distinct centralized/federated protocol.
    plot(ax,[3 3],limits{m},':','Color',[0.65 0.65 0.65],'LineWidth',1);
    plot(ax,x(1),Y(1,m),'s','MarkerSize',11,'MarkerFaceColor',rfColor, ...
        'MarkerEdgeColor','k','LineWidth',0.8);
    plot(ax,x(2),Y(2,m),'d','MarkerSize',11,'MarkerFaceColor',rfGroupedColor, ...
        'MarkerEdgeColor','k','LineWidth',0.8);
    % Only FedAvg has recorded replication across five unique seeds.
    ylo=fedMean(m)-fedSD(m);
    yhi=fedMean(m)+fedSD(m);
    plot(ax,[x(3) x(3)],[ylo yhi],'-','Color',fedColor,'LineWidth',1.4);
    plot(ax,[x(3)-0.08 x(3)+0.08],[ylo ylo],'-','Color',fedColor,'LineWidth',1.4);
    plot(ax,[x(3)-0.08 x(3)+0.08],[yhi yhi],'-','Color',fedColor,'LineWidth',1.4);
    jitter=linspace(-0.17,0.17,n);
    plot(ax,x(3)+jitter,seedData(:,m)','o','MarkerSize',5.5, ...
        'MarkerFaceColor',seedColor,'MarkerEdgeColor','k','LineWidth',0.6);
    plot(ax,x(3),fedMean(m),'o','MarkerSize',12, ...
        'MarkerFaceColor',fedColor,'MarkerEdgeColor','k','LineWidth',1.2);
    for k=1:3
        if m==3, txt=sprintf('%.4f',Y(k,m));
        else, txt=sprintf('%.2f',Y(k,m)); end
        d=0.055*diff(limits{m});
        if k==3, d=d+fedSD(m); end
        text(ax,x(k),Y(k,m)+d,txt,'HorizontalAlignment','center', ...
            'FontName','Times New Roman','FontWeight','bold','FontSize',11, ...
            'Color',[0.1 0.1 0.1]);
    end
    ylabel(ax,labels{m},'FontName','Times New Roman', ...
        'FontSize',12,'FontWeight','bold');
    title(ax,headings{m},'FontName','Times New Roman', ...
        'FontSize',13,'FontWeight','bold');
    hold(ax,'off');

    annotation(fig,'textbox',[0.09 0.84 0.85 0.10], ...
        'String','NIMS: centralized RF vs clean FedAvg', ...
        'EdgeColor','none','BackgroundColor','w', ...
        'FontName','Times New Roman','FontSize',13, ...
        'FontWeight','bold','HorizontalAlignment','center');
    annotation(fig,'textbox',[0.09 0.18 0.85 0.085], ...
        'String','RF: distinct centralized splits | FedAvg: separate federated test split', ...
        'EdgeColor','none','BackgroundColor','w', ...
        'FontName','Times New Roman','FontSize',9, ...
        'HorizontalAlignment','center');
    annotation(fig,'textbox',[0.09 0.09 0.85 0.09], ...
        'String','FedAvg: blue = mean; whisker = seed SD; orange = seeds (n = 5). No matched-test comparison.', ...
        'EdgeColor','none','BackgroundColor','w', ...
        'FontName','Times New Roman','FontSize',9, ...
        'HorizontalAlignment','center');

    %% D. EXPORT CURRENT WINDOW (WHITE BACKGROUND, HIGH RESOLUTION)
    stem=fullfile(outDir,fileNames{m});
    set(fig,'Color',[1 1 1],'InvertHardcopy','on','PaperPositionMode','manual');
    print(fig,[stem '.png'],'-dpng','-r600');
    % Force any alpha channel to opaque white for image viewers.
    try
        [rgb,map,alpha]=imread([stem '.png']);
        if ~isempty(map), rgb=ind2rgb(rgb,map); end
        if ~isempty(alpha)
            if isinteger(rgb), white=double(intmax(class(rgb))); else, white=1; end
            a=double(alpha)/double(intmax(class(alpha)));
            rgb=double(rgb).*repmat(a,[1 1 3])+white*(1-repmat(a,[1 1 3]));
            if white>1, rgb=uint8(round(rgb)); end
            imwrite(rgb,[stem '.png']);
        end
    catch e
        warning('PNG opacity inspection skipped: %s',e.message);
    end
    print(fig,[stem '.tif'],'-dtiff','-r600');
    print(fig,[stem '.pdf'],'-dpdf','-painters');
    if exist('savefig','file')==2
        savefig(fig,[stem '.fig']);
    else
        hgsave(fig,[stem '.fig']);
    end
    fprintf('Window %d: saved %s (.png/.tif/.pdf/.fig)\n',m,stem);
end

%% E. SAVE COMMON METRICS FILE AND AUDIT NOTES
stem=fullfile(outDir,'Figure_3_NIMS_Baselines');
Data=table({'RF random';'RF grouped';'FedAvg clean'}, ...
    [rfRandom(1);rfGrouped(1);fedMean(1)], ...
    [rfRandom(2);rfGrouped(2);fedMean(2)], ...
    [rfRandom(3);rfGrouped(3);fedMean(3)], ...
    [NaN;NaN;fedSD(1)], [NaN;NaN;fedSD(2)], [NaN;NaN;fedSD(3)], ...
    [1;1;n], ...
    {'Centralized random split';'Centralized composition-grouped split';'Federated distinct test split'}, ...
    'VariableNames',{'Method','MAE','RMSE','R2','MAE_SD','RMSE_SD','IndependentSeeds','Protocol'});
writetable(Data,[stem '_metrics.csv']);
fid=fopen([stem '_README.txt'],'w');
if fid>0
    fprintf(fid,'Figure 3 - three independent MATLAB windows.\n');
    fprintf(fid,'FedAvg workbook: %s\n',workbook);
    fprintf(fid,'FedAvg seeds: %s\n',mat2str(seeds'));
    fprintf(fid,'RF baseline log values verified independently: %d\n',rfVerifiedAgainstLogs);
    fprintf(fid,'RF and FedAvg splits DIFFER; plotted values are descriptive, not matched comparisons.\n');
    fprintf(fid,'RF SD not reported; FedAvg error bars show SD across seeds.\n');
    fclose(fid);
end
if ~rfVerifiedAgainstLogs
    warning('Verify centralized RF measurements against original run logs before journal submission.');
end
fprintf('COMPLETE: Three separate windows remain open: MAE, RMSE and R2.\n');
fprintf('Output folder: %s\n',outDir);
end
