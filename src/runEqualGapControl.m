% runEqualGapControl  Scalar feedback, equal-gap control.
%   The core experiment compares a same-side pair (x_0 = 0.01 and 0.011,
%   initial gap 0.001) with an opposite-side pair (x_0 = 0.01 and -0.01,
%   initial gap 0.02).  Those pairs differ in two ways at once: whether the
%   starts straddle zero, and how far apart they begin.  This control removes
%   the second difference.  The starts -0.0005 and +0.0005 straddle zero with
%   the SAME initial gap, 0.001, as the same-side pair.
%   Runs w = 0.5, 1.5 and -1.5 with b = 0 for 50 steps, prints the numbers
%   docs/results_summary.md quotes (saved as
%   outputs/P1/control_equal_gap_run_log.txt), saves the control runs
%   separately from the nine core runs, and exports one figure.
%
%   Run from this folder:  runEqualGapControl   (or runP1 for everything)

clear; close all; clc

here    = fileparts(mfilename('fullpath'));
addpath(here)
outDir  = fullfile(here,'..','outputs','P1');
dataDir = fullfile(here,'..','data','control_equal_gap');
if ~exist(outDir,'dir'),  mkdir(outDir),  end
if ~exist(dataDir,'dir'), mkdir(dataDir), end

logFile = fullfile(outDir,'control_equal_gap_run_log.txt');
if exist(logFile,'file'), delete(logFile), end
diary(logFile)
fprintf('runEqualGapControl, MATLAB %s, run on %s\n', version, ...
        char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));

%% Parameters
b      = 0;
N      = 50;
t      = 0:N;
wList  = [0.5 1.5 -1.5];
xCtrl  = [-0.0005 0.0005];       % control pair: straddles zero, initial gap 0.001
xSame  = [0.01 0.011];           % core same-side pair, initial gap 0.001
xOpp   = [0.01 -0.01];           % core opposite-side pair, initial gap 0.02
nW     = numel(wList);
fprintf('Model: x_{t+1} = tanh(w x_t + b), b = %g, N = %d steps, w = %s\n', b, N, mat2str(wList));
fprintf('control pair x_0 = %s; compared with the core pairs %s and %s\n', ...
        mat2str(xCtrl), mat2str(xSame), mat2str(xOpp));

%% 1. Analytic predictions (formulas only)
% F is odd, so the run from -x_0 is minus the run from +x_0 and the control
% gap is 2 |x_t(0.0005)|.  It therefore behaves like the state itself:
% it shrinks by |w| per step when |w| < 1, and when |w| > 1 it grows by
% about |w| per step and then levels off at 2 x*.
big = abs(wList) > 1;
xs  = zeros(1,nW);
for k = find(big)
    xs(k) = fzero(@(x) tanh(abs(wList(k))*x) - x, [1e-3 1]);
end
slopeS  = abs(wList).*(1 - xs.^2);
xc      = NaN(1,nW);
xc(big) = atanh(sqrt(1 - 1./abs(wList(big))))./abs(wList(big));
gap0    = xCtrl(2) - xCtrl(1);

fprintf('\n1. ANALYTIC PREDICTIONS\n');
for k = 1:nW
    a = abs(wList(k));
    if ~big(k)
        fprintf('   w = %+.1f: control gap / gap(0) <= %g^t -> 0, the same decay as the same-side pair\n', wList(k), a);
    else
        fprintf('   w = %+.1f: control gap -> 2 x* = %.10f, which is %.1f times gap(0); it never comes back down\n', ...
                wList(k), 2*xs(k), 2*xs(k)/gap0);
        fprintf('             linear estimate: |x_t| first exceeds xc = %.6f at t = %d\n', ...
                xc(k), ceil(log(xc(k)/xCtrl(2))/log(a)));
        fprintf('             rough step count to come within 1e-6 of the limit: %.1f; within 1e-12: %.1f\n', ...
                log(xs(k)/xCtrl(2))/log(a) + log(1e-6)/log(slopeS(k)), ...
                log(xs(k)/xCtrl(2))/log(a) + log(1e-12)/log(slopeS(k)));
    end
end

%% 2. Simulation
XC = zeros(nW,2,N+1);   XS = XC;   XO = XC;   % control, same-side and opposite-side pairs
for k = 1:nW
    for j = 1:2
        XC(k,j,:) = tanhMap(wList(k),b,xCtrl(j),N);
        XS(k,j,:) = tanhMap(wList(k),b,xSame(j),N);
        XO(k,j,:) = tanhMap(wList(k),b,xOpp(j),N);
    end
end
gapC = abs(reshape(XC(:,2,:) - XC(:,1,:),nW,N+1));
gapS = abs(reshape(XS(:,2,:) - XS(:,1,:),nW,N+1));
gapO = abs(reshape(XO(:,2,:) - XO(:,1,:),nW,N+1));
nC = gapC./gapC(:,1);   nS = gapS./gapS(:,1);   nO = gapO./gapO(:,1);   % normalised by the initial gap

%% 3. Measurements next to the predictions
fprintf('\n2. CONTROL RUNS\n');
for k = 1:nW
    for j = 1:2
        x    = reshape(XC(k,j,:),1,[]);
        lim  = sign(xCtrl(j))*xs(k);
        if wList(k) < 0, lim = lim*(-1).^t; end
        err  = abs(x - lim);
        fprintf('   w = %+.1f, x0 = %+.4f: x_49 = %+.10e, x_50 = %+.10e; within 1e-6 of its predicted limit from t = %d, within 1e-12 from t = %d\n', ...
                wList(k), xCtrl(j), x(N), x(N+1), settleStep(err,1e-6), settleStep(err,1e-12));
    end
    fprintf('             largest |x_t(-0.0005) + x_t(0.0005)| over t = %.1e\n', max(abs(XC(k,1,:) + XC(k,2,:))));
end
kp = find(wList == 1.5);   km = find(wList == -1.5);
fprintf('   largest |x_t(w=-1.5) - (-1)^t x_t(w=+1.5)| from x0 = 0.0005: %.1e\n', ...
        max(abs(reshape(XC(km,2,:),1,[]) - (-1).^t.*reshape(XC(kp,2,:),1,[]))));

fprintf('\n3. GAPS DIVIDED BY THEIR INITIAL GAP\n');
ts = [0 5 10 15 20 30 50];
fprintf('   steps t = %s\n', sprintf('%d ',ts));
for k = 1:nW
    fprintf('   w = %+.1f\n', wList(k));
    fprintf('      same-side pair  (gap(0) = %.4g): %s\n', gapS(k,1), sprintf('%.4e ',nS(k,ts+1)));
    fprintf('      opposite pair   (gap(0) = %.4g): %s\n', gapO(k,1), sprintf('%.4e ',nO(k,ts+1)));
    fprintf('      control pair    (gap(0) = %.4g): %s\n', gapC(k,1), sprintf('%.4e ',nC(k,ts+1)));
    [mS,iS] = max(nS(k,:));   [mO,iO] = max(nO(k,:));   [mC,iC] = max(nC(k,:));
    fprintf('      largest: same-side x%.4g at t = %d; opposite x%.4g at t = %d; control x%.5g at t = %d\n', ...
            mS, iS-1, mO, iO-1, mC, iC-1);
    fprintf('      control gap(50) = %.10e; never decreases: %d; smaller at every step: %d\n', ...
            gapC(k,N+1), all(diff(gapC(k,:)) >= 0), all(diff(gapC(k,:)) < 0));
    if big(k)
        fprintf('      control gap is within 1e-6 of 2 x* from t = %d\n', settleStep(abs(gapC(k,:) - 2*xs(k)),1e-6));
    end
end

%% 4. Save the control runs, separately from the nine core runs
for dest = {fullfile(dataDir,'trajectories.csv'), fullfile(outDir,'equal_gap_control.csv')}
    fid = fopen(dest{1},'w');
    fprintf(fid,'w,x0,t,x\n');
    for k = 1:nW
        for j = 1:2
            fprintf(fid,'%.17g,%.17g,%d,%.17g\n', ...
                    [repmat(wList(k),1,N+1); repmat(xCtrl(j),1,N+1); t; reshape(XC(k,j,:),1,[])]);
        end
    end
    fclose(fid);
end
fid = fopen(fullfile(dataDir,'gaps.csv'),'w');
fprintf(fid,'w,t,gap,gap_over_initial_gap\n');
for k = 1:nW
    fprintf(fid,'%.17g,%d,%.17g,%.17g\n',[repmat(wList(k),1,N+1); t; gapC(k,:); nC(k,:)]);
end
fclose(fid);
fprintf('\nSaved trajectories.csv and gaps.csv in data/control_equal_gap/ and equal_gap_control.csv in outputs/P1/\n');

%% 5. Figure
purple = [0.49 0.18 0.56];                    % not blue, red or green: those mark the core starts
orange = [0.90 0.45 0.00];
ulp    = eps(xs(kp));
panels = [kp 1];                              % w = 1.5, then w = 0.5
ttl    = {{'(a) $w = 1.5$','(the same for $w = -1.5$)'},{'(b) $w = 0.5$',' '}};

fig = figure(1);
fig.Position(3:4) = [960 520];
tl  = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
hp  = gobjects(1,4);
for p = 2:-1:1                                % panel (a) last, so the legend can use its handles
    k  = panels(p);
    ax = nexttile(tl,p);
    hp(1) = semilogy(ax,t,nS(k,:),'-','Color','k','LineWidth',1.4);
    hold(ax,'on')
    hp(2) = semilogy(ax,t,nO(k,:),'--','Color','k','LineWidth',1.4);
    hp(3) = semilogy(ax,t,nC(k,:),'o','Color',purple,'LineWidth',1.2,'MarkerSize',4.5);   % markers only, so curves underneath stay visible
    if p == 1                                 % round-off floor of the same-side pair
        hp(4) = yline(ax,ulp/gapS(k,1),':','Color',orange,'LineWidth',1.6);
    end
    hold(ax,'off')
    grid(ax,'on')
    set(ax,'YMinorGrid','off','YMinorTick','off')
    xlim(ax,[0 N]),  ylim(ax,[1e-16 1e4]),  yticks(ax,10.^(-16:4:4))
    xlabel(ax,'step $t$','Interpreter','latex')
    ylabel(ax,'gap / initial gap','Interpreter','latex')
    title(ax,ttl{p},'Interpreter','latex')
end
lg = legend(ax,hp,{'same side: $x_0 = 0.01,\ 0.011$','opposite: $x_0 = \pm 0.01$', ...
            'control: $x_0 = \pm 0.0005$','round-off floor (same-side pair)'}, ...
            'Interpreter','latex','NumColumns',2);
lg.Layout.Tile = 'south';
figExport(fig,fullfile(outDir,'control_equal_gap.png'));

fprintf('Exported control_equal_gap.png to outputs/P1/\n');
diary off

function n0 = settleStep(v,tol)
%SETTLESTEP  First step t from which every later v(t) is below TOL (v(1) is
%   step 0); NaN if the last value is not below TOL.
last = find(v >= tol,1,'last');
if isempty(last)
    n0 = 0;
elseif last == numel(v)
    n0 = NaN;
else
    n0 = last;                                % index last+1, which is step t = last
end
end
