% runCoreExperiment  Scalar feedback, core experiment (b = 0).
%   Iterates x_{t+1} = tanh(w x_t + b) with b = 0 for w = 0.5, 1.5 and -1.5,
%   50 steps, from x_0 = 0.01, 0.011 and -0.01.
%     same-side pair:      x_0 = 0.01 and 0.011
%     opposite-side pair:  x_0 = 0.01 and -0.01
%   Section 1 computes the analytic predictions from formulas alone, before
%   anything is simulated.  Section 2 simulates.  Section 3 prints the
%   measurements next to the predictions.  Section 4 saves the data as CSV.
%   Section 5 exports the figures.
%   Every number quoted in docs/results_summary.md for the core experiment
%   is printed here; the printout is saved as outputs/P1/core_run_log.txt.
%
%   Run from this folder:  runCoreExperiment   (or runP1 for everything)

clear; close all; clc

here    = fileparts(mfilename('fullpath'));
addpath(here)
outDir  = fullfile(here,'..','outputs','P1');
dataDir = fullfile(here,'..','data','core_experiment');
if ~exist(outDir,'dir'),  mkdir(outDir),  end
if ~exist(dataDir,'dir'), mkdir(dataDir), end

logFile = fullfile(outDir,'core_run_log.txt');
if exist(logFile,'file'), delete(logFile), end
diary(logFile)
fprintf('runCoreExperiment, MATLAB %s, run on %s\n', version, ...
        char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));

%% Parameters
b      = 0;                      % constant input; zero isolates the feedback
N      = 50;                     % iterations: states x_0 ... x_N
t      = 0:N;
wList  = [0.5 1.5 -1.5];         % feedback strengths
x0List = [0.01 0.011 -0.01];     % reference start, same-side partner, opposite-side partner
iRef = 1;  iSame = 2;  iOpp = 3;
nW = numel(wList);  nX = numel(x0List);
kp = find(wList == 1.5);   km = find(wList == -1.5);

fprintf('Model: x_{t+1} = tanh(w x_t + b), b = %g, N = %d steps\n', b, N);
fprintf('w = %s;  x_0 = %s\n', mat2str(wList), mat2str(x0List));

%% 1. Analytic predictions (formulas only; nothing is simulated here)
% F(x) = tanh(w x) and F'(x) = w sech^2(w x) = w (1 - F(x)^2).
% At a fixed point x* = F(x*), so F'(x*) = w (1 - x*^2).
slope0 = wList;                               % F'(0) = w
big    = abs(wList) > 1;
xs     = zeros(1,nW);                         % positive solution of x = tanh(|w| x); 0 if there is none
for k = find(big)
    xs(k) = fzero(@(x) tanh(abs(wList(k))*x) - x, [1e-3 1]);
end
slopeS  = wList.*(1 - xs.^2);                 % F' at +x* and -x*
xc      = NaN(1,nW);                          % |F'(x)| > 1 exactly when |x| < xc
xc(big) = atanh(sqrt(1 - 1./abs(wList(big))))./abs(wList(big));

% predicted long-run state at each step: 0, sign(x_0) x*, or the two-cycle
target = zeros(nW,nX,N+1);
for k = find(big)
    for j = 1:nX
        s = sign(x0List(j))*xs(k);
        if wList(k) > 0
            target(k,j,:) = s;
        else
            target(k,j,:) = s*(-1).^t;        % x_t(-w) = (-1)^t x_t(+w)
        end
    end
end

x0 = x0List(iRef);
fprintf('\n1. ANALYTIC PREDICTIONS (computed before the simulation)\n');
for k = 1:nW
    w = wList(k);
    if ~big(k)
        fprintf('   w = %+.1f: F''(0) = %+.4f, size below 1 -> origin stable; only fixed point; every orbit -> 0\n', ...
                w, slope0(k));
        fprintf('             |x_t| <= %g * %g^t from x0 = %g: below 1e-6 from t = %d, below 1e-12 from t = %d\n', ...
                x0, abs(w), x0, ceil(log(1e-6/x0)/log(abs(w))), ceil(log(1e-12/x0)/log(abs(w))));
        continue
    end
    if w > 0
        fprintf('   w = %+.1f: F''(0) = %+.4f, size above 1 -> origin unstable\n', w, slope0(k));
        fprintf('             nonzero fixed points +-x*, x* = %.10f, F''(x*) = %.10f -> stable, monotone approach\n', ...
                xs(k), slopeS(k));
        fprintf('             fixed-point residual |tanh(w x*) - x*| = %.1e\n', abs(tanh(w*xs(k)) - xs(k)));
    else
        fprintf('   w = %+.1f: F''(0) = %+.4f, size above 1 -> origin unstable; no other fixed point\n', w, slope0(k));
        fprintf('             two-cycle {+p, -p}, p = %.10f, multiplier F''(p) F''(-p) = %.10f -> stable\n', ...
                xs(k), slopeS(k)^2);
        fprintf('             two-cycle residuals |F(p) + p| = %.1e, |F(F(p)) - p| = %.1e\n', ...
                abs(tanh(w*xs(k)) + xs(k)), abs(tanh(w*tanh(w*xs(k))) - xs(k)));
        fprintf('             predicted d1 limit 2p = %.10f, d2 limit 0\n', 2*xs(k));
    end
    fprintf('             |F''(x)| > 1 only for |x| < xc = %.6f: gaps grow there and shrink outside\n', xc(k));
    fprintf('             linear estimate x0 |w|^t first exceeds xc at t = %d (expected step of the largest same-side gap)\n', ...
            ceil(log(xc(k)/x0)/log(abs(w))));
    fprintf('             rough step count ln(x*/x0)/ln|w| + ln(tol)/ln|F''(x*)|: %.1f for tol = 1e-6, %.1f for tol = 1e-12\n', ...
            log(xs(k)/x0)/log(abs(w)) + log(1e-6)/log(abs(slopeS(k))), ...
            log(xs(k)/x0)/log(abs(w)) + log(1e-12)/log(abs(slopeS(k))));
end
fprintf('   example of a misleading finite run: from x0 = 1e-12 with |w| = 1.5, |x_50| is about 1e-12 * 1.5^50 = %.1e\n', ...
        1e-12*1.5^50);

%% 2. Simulation
X = zeros(nW,nX,N+1);                         % X(k,j,t+1) = x_t for w = wList(k), x_0 = x0List(j)
for k = 1:nW
    for j = 1:nX
        X(k,j,:) = tanhMap(wList(k),b,x0List(j),N);
    end
end
D1      = abs(diff(X,1,3));                           % d1(t) = |x_{t+1} - x_t|, t = 0..N-1
D2      = abs(X(:,:,3:end) - X(:,:,1:end-2));         % d2(t) = |x_{t+2} - x_t|, t = 0..N-2
gapSame = abs(reshape(X(:,iSame,:) - X(:,iRef,:),nW,N+1));
gapOpp  = abs(reshape(X(:,iOpp,:)  - X(:,iRef,:),nW,N+1));

%% 3. Measurements next to the predictions
fprintf('\n2. SIMULATED STATES (%d runs)\n', nW*nX);
for k = 1:nW
    for j = 1:nX
        x   = reshape(X(k,j,:),1,[]);
        err = abs(x - reshape(target(k,j,:),1,[]));
        fprintf('   w = %+.1f, x0 = %+.3f: x_49 = %+.10e, x_50 = %+.10e; within 1e-6 of its predicted limit from t = %d, within 1e-12 from t = %d\n', ...
                wList(k), x0List(j), x(N), x(N+1), settleStep(err,1e-6), settleStep(err,1e-12));
    end
end
fprintf('   end-state residuals: w = +1.5: |tanh(w x_50) - x_50| = %.1e;  w = -1.5: |F(F(x_50)) - x_50| = %.1e\n', ...
        abs(tanh(1.5*X(kp,iRef,end)) - X(kp,iRef,end)), ...
        abs(tanh(-1.5*tanh(-1.5*X(km,iRef,end))) - X(km,iRef,end)));

fprintf('\n3. MEASURED RATES AGAINST PREDICTED SLOPES (x0 = %g)\n', x0);
for k = 1:nW
    w = wList(k);
    x = reshape(X(k,iRef,:),1,[]);
    e = x - reshape(target(k,iRef,:),1,[]);   % signed distance to the predicted long-run state
    fprintf('   w = %+.1f: x_{t+1}/x_t at t = 0, 1, 2, 3: %s (predicted F''(0) = %+.4f as x -> 0)\n', ...
            w, sprintf('%+.6f ',x(2:5)./x(1:4)), slope0(k));
    if ~big(k)
        fprintf('             x_{t+1}/x_t at t = 10, 30, 49: %s\n', ...
                sprintf('%+.10f ',x([12 32 51])./x([11 31 50])));
    elseif w > 0
        fprintf('             (x_{t+1}-x*)/(x_t-x*) at t = 15, 20, 25, 30: %s (predicted F''(x*) = %.8f)\n', ...
                sprintf('%.8f ',e([17 22 27 32])./e([16 21 26 31])), slopeS(k));
    else
        fprintf('             two-step ratio e_{t+2}/e_t at t = 14, 20, 24, 30: %s (predicted F''(p)^2 = %.8f)\n', ...
                sprintf('%.8f ',e([17 23 27 33])./e([15 21 25 31])), slopeS(k)^2);
    end
end

fprintf('\n4. ONE-STEP AND TWO-STEP DIFFERENCES (x0 = %g)\n', x0);
for k = 1:nW
    d1 = reshape(D1(k,iRef,:),1,[]);
    d2 = reshape(D2(k,iRef,:),1,[]);
    [m1,i1] = max(d1);
    [m2,i2] = max(d2);
    fprintf('   w = %+.1f: d1(0) = %.6f, d1(49) = %.6e, d2(48) = %.6e; largest d1 = %.6f at t = %d; largest d2 = %.6f at t = %d; exact zeros: %d in d1, %d in d2\n', ...
            wList(k), d1(1), d1(end), d2(end), m1, i1-1, m2, i2-1, nnz(d1 == 0), nnz(d2 == 0));
    if wList(k) < -1
        fprintf('             d1 is within 1e-3 of its limit 2p from t = %d\n', settleStep(abs(d1 - 2*xs(k)),1e-3));
    end
end

fprintf('\n5. PAIRED GAPS (gap(0) is the initial separation; "x" means times gap(0))\n');
for k = 1:nW
    g = gapSame(k,:);
    [gm,im] = max(g);
    fprintf('   same-side, w = %+.1f: gap(0) = %.6e, largest %.6e at t = %d (x%.1f), gap(20) = %.6e (x%.3e), gap(50) = %.6e (x%.3e); smaller at every step: %d; exact zeros: %d\n', ...
            wList(k), g(1), gm, im-1, gm/g(1), g(21), g(21)/g(1), g(N+1), g(N+1)/g(1), all(diff(g) < 0), nnz(g == 0));
end
for k = find(big)
    xa = abs(reshape(X(k,iRef,:),1,[]));
    xb = abs(reshape(X(k,iSame,:),1,[]));
    fprintf('   w = %+.1f: first t with |x_t| > xc = %.6f: t = %d (start 0.01), t = %d (start 0.011)\n', ...
            wList(k), xc(k), find(xa > xc(k),1)-1, find(xb > xc(k),1)-1);
end
for k = 1:nW
    xa = reshape(X(k,iRef,:),1,[]);
    xb = reshape(X(k,iSame,:),1,[]);
    g  = gapSame(k,:);
    % exact identity: tanh(A) - tanh(B) = tanh(A-B) (1 - tanh(A) tanh(B))
    rhs = tanh(abs(wList(k))*g(1:N)).*(1 - xa(2:N+1).*xb(2:N+1));
    ok  = g(2:N+1) > 1e-9;                    % new gap well above round-off
    mis = abs(g(2:N+1) - rhs)./g(2:N+1);
    fprintf('   w = %+.1f: gap(t+1) = tanh(|w| gap(t)) (1 - x_{t+1} x''_{t+1}) holds to relative %.1e over the %d steps with gap(t+1) > 1e-9\n', ...
            wList(k), max(mis(ok)), nnz(ok));
    fac = g(2:N+1)./g(1:N);                   % measured step-to-step gap factor
    lin = abs(wList(k))*(1 - xa(2:N+1).^2);   % small-gap approximation |F'(x_t)|
    dev = abs(fac - lin)./fac;
    dev(~ok) = -Inf;
    [dm,idm] = max(dev);
    ts = [0 5 9 10 15];
    fprintf('             gap(t+1)/gap(t) at t = 0, 5, 9, 10, 15: %s\n', sprintf('%.5f ',fac(ts+1)));
    fprintf('             |F''(x_t)| = |w| (1 - x_{t+1}^2) there:   %s\n', sprintf('%.5f ',lin(ts+1)));
    fprintf('             the two differ by at most %.2f%% of the measured factor over those %d steps (largest at t = %d)\n', ...
            100*dm, nnz(ok), idm-1);
end
for k = 1:nW
    g = gapOpp(k,:);
    % predicted limit: 2 x* where a nonzero x* exists, otherwise 0
    fprintf('   opposite-side, w = %+.1f: gap(0) = %.6e, gap(50) = %.10e (x%.4e), predicted limit %.10f; never decreases: %d; largest |x_t(-0.01) + x_t(0.01)| = %.1e\n', ...
            wList(k), g(1), g(N+1), g(N+1)/g(1), 2*xs(k), all(diff(g) >= 0), max(abs(X(k,iOpp,:) + X(k,iRef,:))));
end

fprintf('\n6. SIGN SYMMETRY BETWEEN w = +1.5 AND w = -1.5\n');
for j = 1:nX
    fprintf('   x0 = %+.3f: largest |x_t(w=-1.5) - (-1)^t x_t(w=+1.5)| over t = %.1e\n', x0List(j), ...
            max(abs(reshape(X(km,j,:),1,[]) - (-1).^t.*reshape(X(kp,j,:),1,[]))));
end

fprintf('\n7. FLOATING-POINT FLOOR\n');
ulp  = eps(xs(kp));                           % spacing of doubles at x*
tEnd = 36:N;
fprintf('   spacing of doubles at x* = %.10f is %.4e; divided by the same-side gap(0) that is %.3e\n', ...
        xs(kp), ulp, ulp/gapSame(kp,1));
fprintf('   same-side gap, w = +1.5, in units of that spacing, t = %d..%d: %s\n', tEnd(1), tEnd(end), ...
        sprintf('%g ',gapSame(kp,tEnd+1)/ulp));
fprintf('   d1, w = +1.5, x0 = 0.01, same units, t = %d..%d: %s\n', tEnd(1), N-1, ...
        sprintf('%g ',reshape(D1(kp,iRef,tEnd(1)+1:N),1,[])/ulp));
fprintf('   d2, w = -1.5, x0 = 0.01, same units, t = %d..%d: %s\n', tEnd(1), N-2, ...
        sprintf('%g ',reshape(D2(km,iRef,tEnd(1)+1:N-1),1,[])/ulp));
fprintf('   first t from which the same-side gap for w = +1.5 stays at or below 4 spacings: t = %d\n', ...
        settleStep(gapSame(kp,:),4.5*ulp));
xEnd = abs(X(1,iRef,end));
fprintf('   w = +0.5: |x_50| = %.4e, spacing of doubles there %.1e -> differences are still resolved\n', ...
        xEnd, eps(xEnd));

%% 4. Save the simulated data
% The reference table goes to data/core_experiment/ and, unchanged, to
% outputs/P1/ (the location PROJECT_PLAN.md names for phase P1).
for dest = {fullfile(dataDir,'trajectories.csv'), fullfile(outDir,'trajectories.csv')}
    fid = fopen(dest{1},'w');
    fprintf(fid,'w,x0,t,x\n');
    for k = 1:nW
        for j = 1:nX
            fprintf(fid,'%.17g,%.17g,%d,%.17g\n', ...
                    [repmat(wList(k),1,N+1); repmat(x0List(j),1,N+1); t; reshape(X(k,j,:),1,[])]);
        end
    end
    fclose(fid);
end

fid = fopen(fullfile(dataDir,'differences.csv'),'w');   % d2 is undefined at t = N-1
fprintf(fid,'w,x0,t,d1,d2\n');
for k = 1:nW
    for j = 1:nX
        fprintf(fid,'%.17g,%.17g,%d,%.17g,%.17g\n', ...
                [repmat(wList(k),1,N); repmat(x0List(j),1,N); 0:N-1; ...
                 reshape(D1(k,j,:),1,[]); [reshape(D2(k,j,:),1,[]) NaN]]);
    end
end
fclose(fid);

fid = fopen(fullfile(dataDir,'gaps.csv'),'w');
fprintf(fid,'w,t,gap_same_side,gap_opposite_side\n');
for k = 1:nW
    fprintf(fid,'%.17g,%d,%.17g,%.17g\n',[repmat(wList(k),1,N+1); t; gapSame(k,:); gapOpp(k,:)]);
end
fclose(fid);

fid = fopen(fullfile(dataDir,'analytic_predictions.csv'),'w');
fprintf(fid,'w,slope_at_origin,x_star,slope_at_x_star,two_step_multiplier,slope_one_boundary\n');
fprintf(fid,'%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',[wList; slope0; xs; slopeS; slopeS.^2; xc]);
fclose(fid);
fprintf('\nSaved trajectories.csv, differences.csv, gaps.csv and analytic_predictions.csv in data/core_experiment/\n');
fprintf('Saved the same trajectories.csv in outputs/P1/\n');

%% 5. Figures
% Colour marks the start (blue 0.01, red 0.011, green -0.01).  Where several
% w share one axes they are told apart by line style, in black and grey.
blue   = [0 0.4470 0.7410];
red    = [0.85 0.15 0.10];
green  = [0.13 0.55 0.13];
grey   = [0.45 0.45 0.45];
orange = [0.90 0.45 0.00];
tagW   = arrayfun(@(w) sprintf('$w = %g$',w),wList,'UniformOutput',false);
abc    = 'abcd';

% Figure 1: state trajectories.  Only the reference run has a connecting
% line; the two partner runs are markers, so the w = -1.5 panel stays legible.
fig = figure(1);
fig.Position(3:4) = [960 800];
tl  = tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
for k = 1:nW
    ax = nexttile(tl);
    hold(ax,'on')
    h1 = plot(ax,t,reshape(X(k,iRef,:),1,[]),'-o','Color',blue,'LineWidth',0.8, ...
              'MarkerSize',3,'MarkerFaceColor',blue);
    h2 = plot(ax,t,reshape(X(k,iSame,:),1,[]),'s','Color',red,'LineWidth',0.8,'MarkerSize',5.5);
    h3 = plot(ax,t,reshape(X(k,iOpp,:),1,[]),'^','Color',green,'MarkerSize',3.5,'MarkerFaceColor',green);
    if big(k)
        h4 = yline(ax,xs(k),'k:','LineWidth',1.3);
        yline(ax,-xs(k),'k:','LineWidth',1.3);
        ylim(ax,[-1 1])
    else
        ylim(ax,[-0.012 0.012])
    end
    hold(ax,'off')
    grid(ax,'on')
    xlim(ax,[0 N])
    xlabel(ax,'step $t$','Interpreter','latex')
    ylabel(ax,'state $x_t$','Interpreter','latex')
    title(ax,sprintf('(%s) $w = %g$',abc(k),wList(k)),'Interpreter','latex')
end
axLast = ax;

ax = nexttile(tl);
semilogy(ax,t,abs(reshape(X(1,iRef,:),1,[])),'-','Color','k','LineWidth',1.4)
hold(ax,'on')
semilogy(ax,t,abs(reshape(X(2,iRef,:),1,[])),'--','Color','k','LineWidth',1.4)
semilogy(ax,t,abs(reshape(X(3,iRef,:),1,[])),'o','Color',grey,'MarkerSize',4)
hold(ax,'off')
logAxes(ax,N,[1e-18 1e1],10.^(-18:6:0))
xlabel(ax,'step $t$','Interpreter','latex')
ylabel(ax,'$|x_t|$','Interpreter','latex')
title(ax,'(d) $|x_t|$ from $x_0 = 0.01$, log scale','Interpreter','latex')
legend(ax,tagW,'Interpreter','latex','Location','southwest')

lg = legend(axLast,[h1 h2 h3 h4],{'$x_0 = 0.01$','$x_0 = 0.011$','$x_0 = -0.01$','$\pm x^*$'}, ...
            'Interpreter','latex','Orientation','horizontal');
lg.Layout.Tile = 'south';
figExport(fig,fullfile(outDir,'core_trajectories.png'));

% Figure 2: gaps between paired runs, divided by the initial gap so the two
% pairs (initial gaps 0.001 and 0.02) can be compared.
fig = figure(2);
fig.Position(3:4) = [960 520];
tl  = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
G   = {gapSame./gapSame(:,1), gapOpp./gapOpp(:,1)};
ttl = {{'(a) same-side pair','$x_0 = 0.01$ and $x_0 = 0.011$'}, ...
       {'(b) opposite-side pair','$x_0 = 0.01$ and $x_0 = -0.01$'}};
hg  = gobjects(1,4);
for p = 2:-1:1                                % panel (a) last, so the legend can use its handles
    ax = nexttile(tl,p);
    g  = G{p};
    g(g == 0) = NaN;                          % an exact zero cannot be drawn on a log axis
    hg(1) = semilogy(ax,t,g(1,:),'-','Color','k','LineWidth',1.4);
    hold(ax,'on')
    hg(2) = semilogy(ax,t,g(2,:),'--','Color','k','LineWidth',1.4);
    hg(3) = semilogy(ax,t,g(3,:),'o','Color',grey,'MarkerSize',4);
    if p == 1                                 % the round-off floor only matters in (a)
        hg(4) = yline(ax,ulp/gapSame(kp,1),':','Color',orange,'LineWidth',1.6);
    end
    hold(ax,'off')
    logAxes(ax,N,[1e-16 1e3],10.^(-15:3:3))
    xlabel(ax,'step $t$','Interpreter','latex')
    ylabel(ax,'gap / initial gap','Interpreter','latex')
    title(ax,ttl{p},'Interpreter','latex')
end
lg = legend(ax,hg,[tagW {'round-off floor for $w = \pm 1.5$'}],'Interpreter','latex', ...
            'Orientation','horizontal');
lg.Layout.Tile = 'south';
figExport(fig,fullfile(outDir,'core_gaps.png'));

% Figure 3: one-step and two-step differences
fig = figure(3);
fig.Position(3:4) = [960 470];
tl  = tiledlayout(fig,1,3,'TileSpacing','compact','Padding','compact');
hd  = gobjects(1,3);
for k = 1:nW
    ax = nexttile(tl);
    d1 = reshape(D1(k,iRef,:),1,[]);   d1(d1 == 0) = NaN;
    d2 = reshape(D2(k,iRef,:),1,[]);   d2(d2 == 0) = NaN;
    hd(1) = semilogy(ax,0:N-1,d1,'-','Color',blue,'LineWidth',1.6);
    hold(ax,'on')
    hd(2) = semilogy(ax,0:N-2,d2,'--','Color','k','LineWidth',1.4);
    if big(k)
        hd(3) = yline(ax,ulp,':','Color',orange,'LineWidth',1.6);
    end
    hold(ax,'off')
    logAxes(ax,N,[1e-18 1e1],10.^(-18:3:0))
    xticks(ax,[0 20 40])
    xlabel(ax,'step $t$','Interpreter','latex')
    if k == 1
        ylabel(ax,'difference','Interpreter','latex')
    else
        yticklabels(ax,{})
    end
    title(ax,sprintf('(%s) $w = %g$',abc(k),wList(k)),'Interpreter','latex')
end
lg = legend(ax,hd,{'$d_1(t) = |x_{t+1} - x_t|$','$d_2(t) = |x_{t+2} - x_t|$', ...
            'spacing of doubles near $x^*$'},'Interpreter','latex','Orientation','horizontal');
lg.Layout.Tile = 'south';
figExport(fig,fullfile(outDir,'core_differences.png'));

% Figure 4: the maps against the diagonal, and cobweb diagrams
fig = figure(4);
fig.Position(3:4) = [900 1010];
tl  = tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
sty = {'-','--',':'};                         % one curve style per w, the same in every panel

ax = nexttile(tl);
xx = linspace(-1,1,801);
hold(ax,'on')
plot(ax,xx,xx,'-','Color',[0.55 0.55 0.55],'LineWidth',1)
for k = 1:nW
    plot(ax,xx,tanh(wList(k)*xx + b),sty{k},'Color','k','LineWidth',1.6)
end
text(ax,0.97, 0.12,tagW{1},'Interpreter','latex','HorizontalAlignment','right')
text(ax,0.60, 0.90,tagW{2},'Interpreter','latex','HorizontalAlignment','right')
text(ax,0.97,-0.35,tagW{3},'Interpreter','latex','HorizontalAlignment','right')
hold(ax,'off')
axis(ax,[-1 1 -1 1]),  axis(ax,'square'),  grid(ax,'on')
xlabel(ax,'$x_t$','Interpreter','latex')
ylabel(ax,'$x_{t+1}$','Interpreter','latex')
title(ax,'(a) the three maps','Interpreter','latex')

lims = [0.012 1 1];
note = {' (zoomed)','',''};
for k = 1:nW
    ax = nexttile(tl);
    if wList(k) > 0
        orbits = [reshape(X(k,iRef,:),1,[]); reshape(X(k,iOpp,:),1,[])];
        cols   = [blue; green];
    else
        orbits = reshape(X(k,iRef,:),1,[]);   % the orbit from -0.01 is its mirror image through the origin
        cols   = blue;
    end
    cobwebTanh(ax,wList(k),b,orbits,lims(k),cols,sty{k});
    hold(ax,'on')
    if big(k)
        plot(ax,0,0,'o','Color','k','MarkerFaceColor','w','MarkerSize',7,'LineWidth',1.2)
        if wList(k) > 0
            plot(ax,[-xs(k) xs(k)],[-xs(k) xs(k)],'o','Color','k','MarkerFaceColor','k','MarkerSize',7)
        else
            plot(ax,[-xs(k) xs(k)],[xs(k) -xs(k)],'s','Color','k','MarkerFaceColor','k','MarkerSize',8)
        end
    else
        plot(ax,0,0,'o','Color','k','MarkerFaceColor','k','MarkerSize',7)
        xticks(ax,[-0.01 0 0.01]),  yticks(ax,[-0.01 0 0.01])
    end
    hold(ax,'off')
    title(ax,sprintf('(%s) cobweb, $w = %g$%s',abc(k+1),wList(k),note{k}),'Interpreter','latex')
end

% the real objects sit in four different axes, so the legend uses proxies
hold(ax,'on')
hL    = gobjects(1,9);
hL(1) = plot(ax,NaN,NaN,'-','Color',[0.55 0.55 0.55],'LineWidth',1);
for k = 1:nW
    hL(1+k) = plot(ax,NaN,NaN,sty{k},'Color','k','LineWidth',1.6);
end
hL(5) = plot(ax,NaN,NaN,'-','Color',blue,'LineWidth',0.9);
hL(6) = plot(ax,NaN,NaN,'-','Color',green,'LineWidth',0.9);
hL(7) = plot(ax,NaN,NaN,'o','Color','k','MarkerFaceColor','k','MarkerSize',7);
hL(8) = plot(ax,NaN,NaN,'o','Color','k','MarkerFaceColor','w','MarkerSize',7,'LineWidth',1.2);
hL(9) = plot(ax,NaN,NaN,'s','Color','k','MarkerFaceColor','k','MarkerSize',8);
hold(ax,'off')
lg = legend(ax,hL, ...
            [{'diagonal'} tagW {'from $x_0 = 0.01$','from $x_0 = -0.01$', ...
             'stable fixed point','unstable fixed point','two-cycle point'}], ...
            'Interpreter','latex','NumColumns',3);
lg.Layout.Tile = 'south';
figExport(fig,fullfile(outDir,'core_cobweb.png'));

fprintf('Exported core_trajectories.png, core_gaps.png, core_differences.png and core_cobweb.png to outputs/P1/\n');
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

function logAxes(ax,N,yl,yt)
%LOGAXES  Shared formatting for the log-scale panels.
grid(ax,'on')
set(ax,'YMinorGrid','off','YMinorTick','off')
xlim(ax,[0 N])
ylim(ax,yl)
yticks(ax,yt)
end
