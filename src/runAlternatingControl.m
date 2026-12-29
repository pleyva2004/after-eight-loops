% runAlternatingControl  Scalar feedback, optional control with w = -0.5.
%   Iterates x_{t+1} = tanh(w x_t + b) with b = 0 and w = -0.5 for 50 steps
%   from x_0 = 0.01 and -0.01.  This case changes sign at every step and
%   still converges to zero, so it is the case the d1/d2 test has to tell
%   apart from the true two-cycle at w = -1.5.  It is kept separate from the
%   three-case core in runCoreExperiment.m.
%   Prints every number docs/results_summary.md quotes for this control
%   (saved as outputs/P1/control_w_neg_half_run_log.txt), saves the data as
%   CSV in data/control_w_neg_half/ and exports one figure.
%
%   Run from this folder:  runAlternatingControl   (or runP1 for everything)

clear; close all; clc

here    = fileparts(mfilename('fullpath'));
addpath(here)
outDir  = fullfile(here,'..','outputs','P1');
dataDir = fullfile(here,'..','data','control_w_neg_half');
if ~exist(outDir,'dir'),  mkdir(outDir),  end
if ~exist(dataDir,'dir'), mkdir(dataDir), end

logFile = fullfile(outDir,'control_w_neg_half_run_log.txt');
if exist(logFile,'file'), delete(logFile), end
diary(logFile)
fprintf('runAlternatingControl, MATLAB %s, run on %s\n', version, ...
        char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));

%% Parameters
b      = 0;
N      = 50;
t      = 0:N;
w      = -0.5;
x0List = [0.01 -0.01];
nX     = numel(x0List);
fprintf('Model: x_{t+1} = tanh(w x_t + b), b = %g, w = %g, N = %d steps, x_0 = %s\n', ...
        b, w, N, mat2str(x0List));

%% 1. Analytic predictions (formulas only)
% F is decreasing, so x = F(x) has the single solution 0.  F'(0) = w = -0.5:
% size below 1 -> stable; negative sign -> the state changes sign every step.
% |tanh(u)| <= |u| gives |x_{t+1}| <= |w| |x_t|, so every orbit goes to 0 and
% both d1 and d2 go to 0.  Close to 0, x_{t+1} ~ w x_t, so
% d1 ~ (1 + |w|) |x_t| and d2 ~ (1 - w^2) |x_t|.
fprintf('\n1. ANALYTIC PREDICTIONS\n');
fprintf('   F''(0) = %+.4f, size below 1 -> origin stable; sign negative -> alternating; only fixed point\n', w);
fprintf('   predicted ratios near 0: x_{t+1}/x_t = %+.4f, d1/|x_t| = %.4f, d2/|x_t| = %.4f; d1 and d2 both -> 0\n', ...
        w, 1 + abs(w), 1 - w^2);

%% 2. Simulation
X = zeros(nX,N+1);
for j = 1:nX
    X(j,:) = tanhMap(w,b,x0List(j),N);
end
D1 = abs(diff(X,1,2));                        % d1(t) = |x_{t+1} - x_t|, t = 0..N-1
D2 = abs(X(:,3:end) - X(:,1:end-2));          % d2(t) = |x_{t+2} - x_t|, t = 0..N-2
xPlus  = tanhMap(-w,b,x0List(1),N);           % w = +0.5 from the same start, for the sign relation
dCycle = abs(diff(tanhMap(-1.5,b,x0List(1),N)));   % d1 for the two-cycle case, for contrast

%% 3. Measurements next to the predictions
fprintf('\n2. MEASUREMENTS\n');
for j = 1:nX
    x = X(j,:);
    fprintf('   x0 = %+.3f: x_1..x_4 = %s\n', x0List(j), sprintf('%+.6e ',x(2:5)));
    fprintf('               x_49 = %+.10e, x_50 = %+.10e; |x_t| < 1e-6 from t = %d, < 1e-12 from t = %d\n', ...
            x(N), x(N+1), settleStep(abs(x),1e-6), settleStep(abs(x),1e-12));
    fprintf('               sign changes at every step: %d; |x_t| smaller at every step: %d\n', ...
            all(sign(x(2:end)) == -sign(x(1:end-1))), all(diff(abs(x)) < 0));
end
x = X(1,:);
fprintf('   x0 = %+.3f: x_{t+1}/x_t at t = 0, 1, 10, 49: %s (predicted %+.4f)\n', x0List(1), ...
        sprintf('%+.8f ',x([2 3 12 51])./x([1 2 11 50])), w);
fprintf('               d1(49) = %.6e, d2(48) = %.6e\n', D1(1,end), D2(1,end));
fprintf('               d1(t)/|x_t| at t = 0, 10, 49: %s (predicted %.4f)\n', ...
        sprintf('%.8f ',D1(1,[1 11 50])./abs(x([1 11 50]))), 1 + abs(w));
fprintf('               d2(t)/|x_t| at t = 0, 10, 48: %s (predicted %.4f)\n', ...
        sprintf('%.8f ',D2(1,[1 11 49])./abs(x([1 11 49]))), 1 - w^2);
fprintf('   largest |x_t(w=-0.5) - (-1)^t x_t(w=+0.5)| over t = %.1e\n', max(abs(x - (-1).^t.*xPlus)));
fprintf('   largest |x_t(-0.01) + x_t(0.01)| over t = %.1e\n', max(abs(X(2,:) + X(1,:))));
fprintf('   contrast, w = -1.5 from the same start: d1(0) = %.6f, d1(49) = %.6f\n', dCycle(1), dCycle(end));

%% 4. Save the simulated data
fid = fopen(fullfile(dataDir,'trajectories.csv'),'w');
fprintf(fid,'w,x0,t,x\n');
for j = 1:nX
    fprintf(fid,'%.17g,%.17g,%d,%.17g\n',[repmat(w,1,N+1); repmat(x0List(j),1,N+1); t; X(j,:)]);
end
fclose(fid);
fid = fopen(fullfile(dataDir,'differences.csv'),'w');   % d2 is undefined at t = N-1
fprintf(fid,'w,x0,t,d1,d2\n');
for j = 1:nX
    fprintf(fid,'%.17g,%.17g,%d,%.17g,%.17g\n', ...
            [repmat(w,1,N); repmat(x0List(j),1,N); 0:N-1; D1(j,:); [D2(j,:) NaN]]);
end
fclose(fid);
fprintf('\nSaved trajectories.csv and differences.csv in data/control_w_neg_half/\n');

%% 5. Figure
blue  = [0 0.4470 0.7410];
green = [0.13 0.55 0.13];
grey  = [0.45 0.45 0.45];

fig = figure(1);
fig.Position(3:4) = [960 480];
tl  = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');

ax = nexttile(tl);
hold(ax,'on')
plot(ax,t,X(1,:),'-o','Color',blue,'LineWidth',0.8,'MarkerSize',3,'MarkerFaceColor',blue)
plot(ax,t,X(2,:),'-^','Color',green,'LineWidth',0.8,'MarkerSize',3,'MarkerFaceColor',green)
hold(ax,'off')
grid(ax,'on')
xlim(ax,[0 20]),  ylim(ax,[-0.012 0.012])
xlabel(ax,'step $t$','Interpreter','latex')
ylabel(ax,'state $x_t$','Interpreter','latex')
title(ax,{'(a) $w = -0.5$','first 20 steps'},'Interpreter','latex')
legend(ax,{'$x_0 = 0.01$','$x_0 = -0.01$'},'Interpreter','latex','Location','northeast')

ax = nexttile(tl);
semilogy(ax,0:N-1,D1(1,:),'-','Color',blue,'LineWidth',1.6)
hold(ax,'on')
semilogy(ax,0:N-2,D2(1,:),'--','Color','k','LineWidth',1.4)
semilogy(ax,0:N-1,dCycle,'-.','Color',grey,'LineWidth',1.4)
hold(ax,'off')
grid(ax,'on')
set(ax,'YMinorGrid','off','YMinorTick','off')
xlim(ax,[0 N]),  ylim(ax,[1e-18 1e1]),  yticks(ax,10.^(-18:3:0))
xlabel(ax,'step $t$','Interpreter','latex')
ylabel(ax,'difference','Interpreter','latex')
title(ax,{'(b) differences','from $x_0 = 0.01$'},'Interpreter','latex')
legend(ax,{'$d_1$, $w = -0.5$','$d_2$, $w = -0.5$','$d_1$, $w = -1.5$'}, ...
       'Interpreter','latex','Location','southwest')
figExport(fig,fullfile(outDir,'control_w_neg_half.png'));

fprintf('Exported control_w_neg_half.png to outputs/P1/\n');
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
