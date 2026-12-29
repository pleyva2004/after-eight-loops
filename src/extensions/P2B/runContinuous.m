function runContinuous
%RUNCONTINUOUS  P2B: the map h_{n+1} = F(h_n) against the flow dh/dt = F(h) - h.
%   F(h) = tanh(W*h) componentwise, b = 0, one time unit per loop.
%   Writes trajectories.csv, stability.csv, figure.pdf and summary.md into
%   outputs/extensions/P2B/ and prints every number summary.md quotes.
%   Base MATLAB and ode45 only. Deterministic (nothing is random); the run ID
%   is the only clock-dependent output.

here = fileparts(mfilename('fullpath'));
root = fullfile(here,'..','..','..');
outDir = fullfile(root,'outputs','extensions','P2B');
if ~exist(outDir,'dir'), mkdir(outDir), end
runID = ['P2B-' char(datetime('now','Format','yyyyMMdd''T''HHmmss'))];
ver0 = sprintf('MATLAB %s on %s', version, computer);
fprintf('run %s | %s\n', runID, ver0);

base  = [1e-10 1e-12];   % [RelTol AbsTol]
tight = [1e-12 1e-14];
steps = [1 1/2 1/4 1/8];

%% Saved discrete data (read-only)
p1 = [readtable(fullfile(root,'outputs','P1','trajectories.csv')); ...
      readtable(fullfile(root,'data','control_w_neg_half','trajectories.csv'))];
p2 = readtable(fullfile(root,'outputs','P2','dynamics.csv'),'Delimiter',',');

%% Cases
mats = struct('name',{'contraction','nonnormal','quarter_turn'}, ...
    'W',{[0.5 0;0 0.5], [0.7 2;0 0.7], [0 -1.2;1.2 0]});
cases = struct('id',{},'system',{},'W',{},'h0',{},'T',{},'cls',{},'saved',{});
for w = [0.5 -0.5 1.5 -1.5]
    s = p1(p1.w==w,:);
    x0s = unique(s.x0,'stable')';
    for x0 = [x0s 0]
        sv = s(s.x0==x0,:);
        sv = sortrows(sv,'t');
        if x0==0, cls = 'zero'; else, cls = 'scalar'; end
        cases(end+1) = struct('id',sprintf('w=%g_x0=%g',w,x0),'system',sprintf('w=%g',w), ...
            'W',w,'h0',x0,'T',50,'cls',cls,'saved',sv.x); %#ok<AGROW>
    end
end
starts = [0.01 0; -0.01 0; 0 0.01; 0 -0.01; 0.225 0.45; 0 0];
cls2 = {'near_axis','near_axis','near_axis','near_axis','off_axis','zero'};
tags = {'axis+h1','axis-h1','axis+h2','axis-h2','offaxis','zero'};
for m = mats
    s = p2(strcmp(p2.matrix,m.name),:);
    for k = 1:size(starts,1)
        hit = abs(s.h1_0-starts(k,1))<1e-12 & abs(s.h2_0-starts(k,2))<1e-12;
        sv = sortrows(s(hit,:),'t');
        h0 = starts(k,:)';
        if ~isempty(sv), h0 = [sv.h1_0(1); sv.h2_0(1)]; end
        cases(end+1) = struct('id',[m.name '_' tags{k}],'system',m.name,'W',m.W, ...
            'h0',h0,'T',200,'cls',cls2{k},'saved',[sv.h1 sv.h2]); %#ok<AGROW>
    end
end

%% Trajectories
fid = fopen(fullfile(outDir,'trajectories.csv'),'w');
fprintf(fid,['case_id,system,start_class,h1_0,h2_0,t,method,step_size,rel_tol,abs_tol,' ...
    'h1,h2,discrepancy_from_ode\n']);
R = struct([]);
nRows = 0;
for i = 1:numel(cases)
    c = cases(i);
    tg = 0:c.T;
    Xt = flow(c.W,c.h0,tg,tight);          % ODE reference
    Xb = flow(c.W,c.h0,tg,base);
    Xm = iterate(c.W,c.h0,c.T,1);          % h_{n+1} = F(h_n)
    E = cell(1,numel(steps));
    for j = 1:numel(steps), E{j} = iterate(c.W,c.h0,c.T,steps(j)); end
    Xr = rk4(c.W,c.h0,c.T,1/256);          % solver-independent check of ODE

    runs  = [{Xm}, E, {Xb, Xt}];
    names = [{'map'}, repmat({'euler'},1,numel(steps)), {'ode45','ode45_tight'}];
    dt    = [{''}, arrayfun(@(d) num(d), steps,'UniformOutput',false), {'',''}];
    tols  = [repmat({[]},1,1+numel(steps)), {base, tight}];
    for j = 1:numel(runs)
        X = runs{j};
        d = vecnorm(X - Xt,2,1);
        rt = ''; at = '';
        if ~isempty(tols{j}), rt = num(tols{j}(1)); at = num(tols{j}(2)); end
        h20 = ''; if numel(c.h0)>1, h20 = num(c.h0(2)); end
        for n = 1:numel(tg)
            h2 = ''; if size(X,1)>1, h2 = num(X(2,n)); end
            fprintf(fid,'%s,%s,%s,%s,%s,%d,%s,%s,%s,%s,%s,%s,%s\n', c.id,c.system,c.cls, ...
                num(c.h0(1)),h20,tg(n),names{j},dt{j},rt,at,num(X(1,n)),h2,num(d(n)));
        end
        nRows = nRows + numel(tg);
    end

    r.id = c.id; r.system = c.system; r.cls = c.cls; r.h0 = c.h0;
    r.savedN = size(c.saved,1);
    if r.savedN
        S = c.saved.';
        if size(S,1) ~= numel(c.h0), S = S.'; end
        r.euler1Saved = max(abs(E{1}-S),[],'all');
        r.mapSaved = max(abs(Xm-S),[],'all');
    else
        r.euler1Saved = NaN; r.mapSaved = NaN;
    end
    r.euler1Map = max(abs(E{1}-Xm),[],'all');
    r.tol = max(vecnorm(Xb-Xt,2,1));
    late = tg >= c.T/2;
    r.tolLate = max(vecnorm(Xb(:,late)-Xt(:,late),2,1));
    r.rk = max(vecnorm(Xr-Xt,2,1));
    r.mapOde = max(vecnorm(Xm-Xt,2,1));
    r.eul = cellfun(@(X) max(vecnorm(X-Xt,2,1)), E);
    r.zeroMax = max(cellfun(@(X) max(abs(X),[],'all'), [runs {Xr}]));
    r.endMap = norm(Xm(:,end)); r.endOde = norm(Xt(:,end));
    r.peakMap = max(vecnorm(Xm,2,1))/max(norm(c.h0),realmin);
    tf = 0:0.01:20;                        % fine grid: peak over continuous time
    [pk,ip] = max(vecnorm(flow(c.W,c.h0,tf,tight),2,1));
    r.peakOde = pk/max(norm(c.h0),realmin); r.tPeak = tf(ip);
    r.peakOdeInt = max(vecnorm(Xt,2,1))/max(norm(c.h0),realmin);
    r.endBase = norm(Xb(:,end));
    R = [R r]; %#ok<AGROW>
    fprintf(['%-26s saved %3d rows | Euler1-saved %.2e | Euler1-map %.2e | ode base-tight %.2e | ' ...
        'RK4-ode %.2e | map-ode %.3g | euler %.3g %.3g %.3g %.3g\n'], ...
        c.id, r.savedN, r.euler1Saved, r.euler1Map, r.tol, r.rk, r.mapOde, r.eul);
end
fclose(fid);
fprintf('trajectories.csv rows: %d\n', nRows);

%% Stability
S = stability(mats, outDir, base);

%% Jacobian of F(h)-h against central differences
jacErr = 0;
for m = mats
    for h = [0 0; 0.3 -0.2; -0.6 0.5].'
        J = diag(1-tanh(m.W*h).^2)*m.W - eye(2);
        for v = eye(2)
            e = 1e-6;
            fd = (rhs(m.W,h+e*v) - rhs(m.W,h-e*v))/(2*e);
            jacErr = max(jacErr, norm(fd - J*v)/norm(J*v));
        end
    end
end
fprintf('Jacobian J_F - I: max relative central-difference error %.3e\n', jacErr);

%% Figure and summary
makeFigure(cases, fullfile(outDir,'figure.pdf'), tight, R, steps);
writeSummary(outDir, runID, ver0, R, S, steps, base, tight, jacErr, nRows);
end

%% ------------------------------------------------------------------------
function s = num(x)
s = sprintf('%.17g',x);
end

function d = rhs(W,h)
d = tanh(W*h) - h;
end

function X = iterate(W,h0,T,D)
% Euler step h <- (1-D)h + D*F(h), sampled at integer times. D = 1 is the map.
k = round(1/D);
X = zeros(numel(h0),T+1); X(:,1) = h0; h = h0;
for n = 1:T
    for j = 1:k
        h = (1-D)*h + D*tanh(W*h);
    end
    X(:,n+1) = h;
end
end

function X = flow(W,h0,tg,tol)
o = odeset('RelTol',tol(1),'AbsTol',tol(2));
[t,Y] = ode45(@(~,h) rhs(W,h), tg, h0, o);
assert(numel(t)==numel(tg), 'ode45 did not return the requested time grid');
X = Y.';
end

function X = rk4(W,h0,T,D)
k = round(1/D);
X = zeros(numel(h0),T+1); X(:,1) = h0; h = h0;
for n = 1:T
    for j = 1:k
        a = rhs(W,h); b = rhs(W,h+D/2*a); c = rhs(W,h+D/2*b); d = rhs(W,h+D*c);
        h = h + D/6*(a+2*b+2*c+d);
    end
    X(:,n+1) = h;
end
end

%% ------------------------------------------------------------------------
function S = stability(mats, outDir, base)
a = fzero(@(x) tanh(1.5*x)-x, [0.5 1]);
fprintf('nonzero fixed point of tanh(1.5x): a = %.15f, multiplier %.6f\n', a, 1.5*(1-a^2));
E = struct('system',{},'W',{},'h',{},'scope',{},'methods',{});
std4 = {'map','ode',1,1/2,1/4,1/8};
for w = [0.5 -0.5 1.5 -1.5]
    E(end+1) = struct('system',sprintf('w=%g',w),'W',w,'h',0,'scope','brief setting','methods',{std4}); %#ok<AGROW>
end
for h = [a -a]
    E(end+1) = struct('system','w=1.5','W',1.5,'h',h,'scope','brief setting','methods',{std4}); %#ok<AGROW>
end
for m = mats
    E(end+1) = struct('system',m.name,'W',m.W,'h',[0;0],'scope','brief setting','methods',{std4}); %#ok<AGROW>
end
for w = [1 -1]
    E(end+1) = struct('system',sprintf('w=%g',w),'W',w,'h',0,'scope','borderline example', ...
        'methods',{{'map','ode'}}); %#ok<AGROW>
end
E(end+1) = struct('system','w=-1.5','W',-1.5,'h',0,'scope','Euler boundary check (D* = 0.8)', ...
    'methods',{{0.79,0.81}});

fid = fopen(fullfile(outDir,'stability.csv'),'w');
fprintf(fid,['system,eq_h1,eq_h2,method,step_size,spectrum_kind,spectrum,criterion_value,' ...
    'euler_step_limit,predicted,observed,nudge,final_over_initial,max_over_initial,scope\n']);
S = struct([]);
for e = E
    n = numel(e.h);
    lam = eig(diag(1-tanh(e.W*e.h).^2)*e.W);
    % Euler is stable iff D < 2(1-Re lambda)/|lambda-1|^2 for every eigenvalue
    lim = 2*(1-real(lam))./abs(lam-1).^2;
    lim(abs(lam-1)==0) = 0;
    lim = max(min(lim),0);
    for q = e.methods
        meth = q{1}; D = '';
        if isnumeric(meth)
            mu = 1 + meth*(lam-1); val = max(abs(mu)); thr = 1;
            kind = 'Euler multiplier 1+D(lambda-1)'; name = 'euler'; D = num(meth);
        elseif strcmp(meth,'map')
            mu = lam; val = max(abs(mu)); thr = 1; kind = 'map multiplier lambda'; name = 'map';
        else
            mu = lam - 1; val = max(real(mu)); thr = 0; kind = 'flow eigenvalue lambda-1'; name = 'ode45';
        end
        if val < thr-1e-12, pred = 'stable';
        elseif val > thr+1e-12, pred = 'unstable';
        else, pred = 'borderline';
        end
        % observation: nudge by 1e-6 in several directions, follow to time 200
        if n==1, V = [1 -1]; else, V = [1 0 1/sqrt(2); 0 1 1/sqrt(2)]; end
        fin = 0; mx = 0; d0 = 1e-6;
        if strcmp(e.scope,'borderline example'), d0 = 0.1; end   % cubic decay needs a visible nudge
        for v = V
            h0 = e.h + d0*v;
            if isnumeric(meth)
                T = 200; X = zeros(n,round(T/meth)+1); X(:,1) = h0;
                for k = 1:size(X,2)-1
                    X(:,k+1) = (1-meth)*X(:,k) + meth*tanh(e.W*X(:,k));
                end
            elseif strcmp(meth,'map')
                X = iterate(e.W,h0,200,1);
            else
                X = flow(e.W,h0,0:200,base);
            end
            d = vecnorm(X - e.h,2,1)/d0;
            fin = max(fin,d(end)); mx = max(mx,max(d));
        end
        if fin < 0.1, obs = 'returns';
        elseif fin > 10, obs = 'leaves';
        elseif fin < 1, obs = 'slow decrease';
        else, obs = 'no decrease';
        end
        txt = strjoin(arrayfun(@(z) sprintf('%.6g%+.6gi',real(z),imag(z)), mu, ...
            'UniformOutput',false), '; ');
        e2 = ''; if n>1, e2 = num(e.h(2)); end
        note = '';   % ode45 end values below the floor are solver noise, not a measured ratio
        if strcmp(name,'ode45') && fin*d0 < 1e-10
            note = '; final_over_initial is at the ode45 floor (absolute size below 1e-10)';
        end
        fprintf(fid,'%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n', e.system,num(e.h(1)),e2, ...
            name,D,kind,txt,num(val),num(lim),pred,obs,num(d0),num(fin),num(mx),[e.scope note]);
        fprintf('stability %-12s h=(%+.4f) %-6s %-6s  value %+.4f  predicted %-10s observed %s (%.3g)\n', ...
            e.system, e.h(1), name, D, val, pred, obs, fin);
        S(end+1).system = e.system; S(end).h1 = e.h(1); S(end).method = name; %#ok<AGROW>
        S(end).D = D; S(end).val = val; S(end).lim = lim; S(end).pred = pred;
        S(end).obs = obs; S(end).fin = fin; S(end).scope = e.scope;
    end
end
fclose(fid);
end

%% ------------------------------------------------------------------------
function makeFigure(cases, file, tol, R, steps)
if exist(file,'file'), delete(file), end
get_ = @(id) cases(strcmp({cases.id},id));
blue = [0 0.35 0.75]; red = [0.8 0.15 0.1]; grn = [0.1 0.55 0.2]; pur = [0.5 0.2 0.65];

% Page 1: scalar overlay
f = newFig; tl = tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
titles = {'w = 0.5: both decay to 0','w = -0.5: map flips sign, flow does not', ...
    'w = 1.5: both reach +0.8586','w = -1.5: map has period 2, flow decays to 0'};
ws = [0.5 -0.5 1.5 -1.5];
for k = 1:4
    c = get_(sprintf('w=%g_x0=0.01',ws(k)));
    ax = nexttile(tl); hold(ax,'on')
    ts = 0:0.05:30;
    plot(ax,ts,flow(c.W,c.h0,ts,tol),'-','Color',blue,'LineWidth',1.8)
    Xm = iterate(c.W,c.h0,30,1);
    plot(ax,0:30,Xm,'o','Color',red,'MarkerSize',4.5,'MarkerFaceColor',red)
    xlabel(ax,'time t (loops)'); ylabel(ax,'state x (no units)'); title(ax,titles{k})
    if ws(k)<0 && ws(k)>-1, xlim(ax,[0 12]), end
    if ws(k)==0.5, xlim(ax,[0 12]), end
    if ws(k)==-1.5, ylim(ax,[-1.1 1.35]), end
    legend(ax,{'flow dx/dt = F(x) - x (ode45)','map x_{n+1} = F(x_n), discrete'}, ...
        'Location',pick(ws(k)))
end
title(tl,'Scalar runs from x_0 = 0.01, F(x) = tanh(wx)')
save1(f,file,false)

% Page 2: step size
f = newFig; tl = tiledlayout(f,3,2,'TileSpacing','compact','Padding','compact');
c = get_('w=-1.5_x0=0.01');
ts = 0:0.05:30; Xo = flow(c.W,c.h0,ts,tol);
for j = 1:4
    ax = nexttile(tl); hold(ax,'on')
    D = steps(j); k = round(1/D);
    x = zeros(1,30*k+1); x(1) = c.h0;
    for n = 1:30*k, x(n+1) = (1-D)*x(n) + D*tanh(c.W*x(n)); end
    plot(ax,ts,Xo,'-','Color',blue,'LineWidth',1.8)
    plot(ax,(0:30*k)*D,x,'.','Color',red,'MarkerSize',9)
    title(ax,sprintf('w = -1.5, Euler step = %s (multiplier %g)',rats_(D),1+D*(c.W-1)))
    xlabel(ax,'time t (loops)'); ylabel(ax,'x (no units)')
    if j>1, xlim(ax,[0 8]), ylim(ax,[-0.004 0.012]), end
    legend(ax,{'flow (ode45)','Euler points'},'Location','best')
    ax.YAxis.Exponent = 0;
end
ax = nexttile(tl,[1 2]); hold(ax,'on')
ids = {'w=-1.5_x0=0.01','w=1.5_x0=0.01','quarter_turn_offaxis','nonnormal_offaxis'};
mk = {'o','s','^','d'}; cl = {red,blue,grn,pur};
for i = 1:4
    r = R(strcmp({R.id},ids{i}));
    plot(ax,steps,r.eul,['-' mk{i}],'Color',cl{i},'LineWidth',1.3,'MarkerFaceColor',cl{i})
end
set(ax,'XScale','log','YScale','log','XTick',fliplr(steps),'XTickLabel',{'1/8','1/4','1/2','1'})
xlabel(ax,'Euler step size (loops)'); ylabel(ax,'max distance from flow (no units)')
title(ax,'Largest gap to the ODE at integer times')
legend(ax,{'w = -1.5, x_0 = 0.01','w = 1.5, x_0 = 0.01','quarter-turn, off-axis', ...
    'nonnormal, off-axis'},'Location','eastoutside')
save1(f,file,true)

% Page 3: contraction and nonnormal
f = newFig; tl = tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
for m = {'contraction','nonnormal'}
    for panel = 1:2
        ax = nexttile(tl); hold(ax,'on')
        if panel==1
            if strcmp(m{1},'contraction'), L = [0.013 0.013]; else, L = [0.033 0.013]; end
            ids = strcat(m{1},{'_axis+h1','_axis-h1','_axis+h2','_axis-h2'}); tN = 25;
            ttl = [m{1} ': four near-axis starts (zoom)'];
        else
            L = [0.95 0.55]; ids = {[m{1} '_offaxis']}; tN = 25;
            ttl = [m{1} ': off-axis start (0.225, 0.45)'];
        end
        c = get_(ids{1});
        h = portrait(ax,c.W,L,ids,cases,tol,tN,blue,red,grn);
        title(ax,ttl)
        if panel==2
            h(5) = plot(ax,NaN,NaN,'s','Color',pur,'MarkerSize',5);
            legend(ax,h,{'direction of F(h)-h','flow (ode45)','map, off-axis start', ...
                'start','map, near-axis starts (left)'},'Location','northwest')
        end
    end
end
title(tl,'Stable origin for both the map and the flow (arrows show direction only)')
save1(f,file,true)

% Page 4: quarter-turn
f = newFig; tl = tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
ax = nexttile(tl); hold(ax,'on')
ids = strcat('quarter_turn',{'_axis+h1','_axis-h1','_axis+h2','_axis-h2'});
c = get_(ids{1});
h = portrait(ax,c.W,[0.02 0.02],ids,cases,tol,3,blue,red,grn);
title(ax,'Near-axis starts, map steps 0 to 3 (zoom)')
ax = nexttile(tl); hold(ax,'on')
ids = {'quarter_turn_axis+h1','quarter_turn_offaxis'};
h = portrait(ax,c.W,[1 1],ids(2),cases,tol,200,blue,red,grn);
Xa = iterate(c.W,[0.01;0],200,1);
h(5) = plot(ax,Xa(1,:),Xa(2,:),'s','Color',pur,'MarkerSize',5);
title(ax,'Map cycles; flow spirals to 0')
legend(ax,h,{'direction of F(h)-h','flow (ode45): near-axis left, off-axis right','map, off-axis start', ...
    'start','map, near-axis starts'},'Location','southoutside','NumColumns',2)
for k = 1:2
    c = get_(ids{k});
    ax = nexttile(tl); hold(ax,'on')
    ts = 0:0.05:40;
    plot(ax,ts,vecnorm(flow(c.W,c.h0,ts,tol),2,1),'-','Color',blue,'LineWidth',1.8)
    if k==1
        plot(ax,0:40,vecnorm(iterate(c.W,c.h0,40,1),2,1),'s','Color',pur,'MarkerSize',4)
        title(ax,'Axis start (0.01, 0): size of state')
    else
        plot(ax,0:40,vecnorm(iterate(c.W,c.h0,40,1),2,1),'o','Color',red, ...
            'MarkerSize',4,'MarkerFaceColor',red)
        title(ax,'Off-axis start (0.225, 0.45): size of state')
    end
    set(ax,'YScale','log'); ylim(ax,[1e-9 10]); yticks(ax,10.^(-9:3:0))
    xlabel(ax,'time t (loops)'); ylabel(ax,'||h|| (no units)')
    legend(ax,{'flow (ode45)','map (discrete)'},'Location','southwest')
end
title(tl,'Quarter-turn: the flow decays where the map keeps cycling')
save1(f,file,true)
end

function loc = pick(w)
if w==1.5, loc = 'southeast'; elseif w==-1.5, loc = 'north'; else, loc = 'northeast'; end
end

function s = rats_(D)
if D==1, s = '1'; else, s = sprintf('1/%d',round(1/D)); end
end

function h = portrait(ax,W,L,ids,cases,tol,tN,blue,red,grn)
[u,v] = meshgrid(linspace(-L(1),L(1),17), linspace(-L(2),L(2),15));
P = [u(:) v(:)].';
D = tanh(W*P) - P;
% unit arrows in axis-scaled coordinates so they look right in every window
Ds = D./L(:); Ds = Ds./max(vecnorm(Ds),realmin);
h(1) = quiver(ax,P(1,:),P(2,:),0.09*L(1)*Ds(1,:),0.09*L(2)*Ds(2,:),0,'Color',[0.6 0.6 0.6]);
for i = 1:numel(ids)
    c = cases(strcmp({cases.id},ids{i}));
    X = flow(c.W,c.h0,0:0.02:25,tol);
    h(2) = plot(ax,X(1,:),X(2,:),'-','Color',blue,'LineWidth',1.6);
    Xm = iterate(c.W,c.h0,tN,1);
    if strcmp(c.cls,'off_axis')   % off-axis: red circles; near-axis: purple squares
        h(3) = plot(ax,Xm(1,:),Xm(2,:),'o','Color',red,'MarkerSize',4.5);
    else
        h(3) = plot(ax,Xm(1,:),Xm(2,:),'s','Color',[0.5 0.2 0.65],'MarkerSize',5);
    end
    h(4) = plot(ax,c.h0(1),c.h0(2),'p','Color',grn,'MarkerFaceColor',grn,'MarkerSize',10);
end
xlim(ax,[-L(1) L(1)]*1.1); ylim(ax,[-L(2) L(2)]*1.1)
xlabel(ax,'h_1 (no units)'); ylabel(ax,'h_2 (no units)')
end

function f = newFig
f = figure('Visible','off','Color','w','Units','pixels','Position',[50 50 1000 800]);
end

function save1(f,file,app)
set(findall(f,'type','axes'),'Color','w','XColor','k','YColor','k', ...
    'GridColor',[0.15 0.15 0.15],'FontSize',10,'Box','on');
for a = findall(f,'type','axes')'
    grid(a,'on'); a.Title.Color = 'k'; a.XLabel.Color = 'k'; a.YLabel.Color = 'k';
end
for t = findall(f,'type','tiledlayout')'
    t.Title.Color = 'k';
end
for L = findall(f,'type','legend')'
    set(L,'Color','w','TextColor','k','EdgeColor',[0.4 0.4 0.4],'FontSize',9);
end
drawnow
exportgraphics(f,file,'ContentType','vector','BackgroundColor','white','Append',app);
close(f)
end

%% ------------------------------------------------------------------------
function writeSummary(outDir, runID, ver0, R, S, steps, base, tight, jacErr, nRows)
f = fopen(fullfile(outDir,'summary.md'),'w');
p = @(varargin) fprintf(f,[strjoin(varargin(1),'') '\n'],varargin{2:end});
L = @(s) fprintf(f,'%s\n',s);
get_ = @(id) R(strcmp({R.id},id));
m = @(v) max(v(~isnan(v)));
saved = [R.savedN] > 0;
nz = strcmp({R.cls},'zero');

L('# P2B: What changes when time is continuous?'); L('');
L('## Question'); L('');
L('- The **map** is h_{n+1} = F(h_n), with F(h) = tanh(W h) applied to each component and b = 0. One application is one **loop**.');
L('- The **flow** is the differential equation dh/dt = F(h) - h. One time unit equals one loop, so flow time t = n is compared with map step n.');
L('- Which behaviour of the map survives when time is continuous?');
L('- This is a mathematical comparison of small maps. The trained transformer implements discrete updates.'); L('');

L('## Derivation'); L(''); L('Everything in this section is derived, not measured.'); L('');
L('- **Same equilibria.** An equilibrium is a state that does not move. F(h) - h = 0 is the same equation as F(h) = h.');
L('- **Jacobians.** J_F = diag(1 - F(h)^2) W is the derivative of F. The derivative of F(h) - h is J_F - I. Its eigenvalues are lambda - 1, where lambda are the eigenvalues of J_F.');
L('- **Stability.** At the same point the map is linearly stable if every |lambda| < 1. The flow is linearly stable if every Re(lambda) < 1.');
L('- Since Re(lambda) <= |lambda|, a point stable for the map is stable for the flow. The converse is false: lambda = -1.5 and lambda = +-1.2i are stable for the flow and unstable for the map.');
L('- **Borderline cases.** |lambda| = 1 leaves the map test silent. Re(lambda) = 1 leaves the flow test silent. At w = 1 both are silent; the next term (tanh x - x is about -x^3/3) gives slow decay to 0 in both. At w = -1 only the map is borderline; the flow eigenvalue is -2, and the two-step map x - 2x^3/3 gives slow decay.');
L('- **Euler.** A forward Euler step of size D is h_{k+1} = (1-D) h_k + D F(h_k). At D = 1 this is h_{k+1} = F(h_k), the map itself.');
L('- **Euler multiplier.** Linearising gives 1 + D(lambda - 1). It has size below 1 exactly when D < 2(1 - Re lambda)/|lambda - 1|^2.');
L('- **Negative scalar case, w = -1.5.** lambda = -1.5, so Euler is stable at 0 only for D < 2/2.5 = 0.8. D = 1 is unstable. D = 1/2, 1/4, 1/8 are stable. A smaller step is not automatically safe: for w = -4 the limit is 0.4, so D = 1/2 would still be unstable.');
L('- **Quarter-turn.** lambda = +-1.2i, so the Euler limit is 2/(1 + 1.44) = 0.8197.');
L('- **Why a scalar flow cannot alternate.** For smooth f, solutions of dx/dt = f(x) are unique. If dx/dt = 0 at some time, x is at an equilibrium and stays there for all time. So dx/dt never changes sign, and x(t) is monotone. A monotone function cannot go back and forth between two values.');
L('- For w = -1.5, f(x) = -(x + tanh 1.5x) has the single zero x = 0, so every solution moves steadily to 0. The map alternates near +-0.8586 (a period-2 orbit, not an equilibrium).');
L('- **Quarter-turn flow has no cycle.** Let V = (log cosh 1.2h1 + log cosh 1.2h2)/1.2. Along the flow dV/dt = -h1 tanh(1.2h1) - h2 tanh(1.2h2), which is negative except at the origin. So every solution tends to the origin.');
L('- **Axes.** In the quarter-turn map a state on an axis stays on the axes. In the flow it does not: at (x, 0) the second component has slope tanh(1.2x), which is not 0.');
L('- **Nonnormal matrix.** Near 0 the flow is h(t) = e^{-0.3t} [1, 2t; 0, 1] h(0). The term 2t gives temporary growth, so the flow keeps this effect.'); L('');

L('## Reproduction command'); L(''); L('From the project root:'); L('');
L('    /Applications/MATLAB_R2026a.app/bin/matlab -batch "addpath(''src/extensions/P2B''), runContinuous"'); L('');
L('MATLAB code for the Supplementary Material: `src/extensions/P2B/runContinuous.m` (the only file).'); L('');

L('## Inputs and scope'); L('');
L('- `outputs/P1/trajectories.csv`, `data/control_w_neg_half/trajectories.csv`, `outputs/P2/dynamics.csv` (all read-only).');
L('- Scalar: w = +-0.5, +-1.5, every saved start (x0 = 0.01, -0.01, and 0.011 where saved) plus exact 0; times 0 to 50.');
L('- Plane: the three P2 matrices; four near-axis starts (0.01 along +-h1, +-h2), one off-axis grid start (0.225, 0.45), and exact 0; times 0 to 200.');
L('- Outputs: `trajectories.csv` (every method on integer times), `stability.csv`, `figure.pdf` (4 pages).');
L(sprintf('- `trajectories.csv` has %d rows. `discrepancy_from_ode` is the distance to the tighter ode45 run.', nRows)); L('');

L('## Run ID and environment'); L('');
L(['- Run ID: ' runID]); L(['- ' ver0 '; base MATLAB and `ode45` only. Nothing is random.']);
L(sprintf('- ode45: RelTol %g, AbsTol %g; repeated at RelTol %g, AbsTol %g. Output times are the integers, requested through the time vector; the solver chooses its own steps.', base, tight)); L('');

L('## Measurements'); L(''); L('Numerical observations.'); L('');
L('**Final size and largest gap between map and flow.**'); L('');
L('| Case | map size at end | flow size at end | max gap map vs flow |'); L('|---|---|---|---|');
ids = {'w=0.5_x0=0.01','w=-0.5_x0=0.01','w=1.5_x0=0.01','w=-1.5_x0=0.01', ...
    'contraction_axis+h1','contraction_offaxis','nonnormal_axis+h2','nonnormal_offaxis', ...
    'quarter_turn_axis+h1','quarter_turn_offaxis'};
for i = 1:numel(ids)
    r = get_(ids{i});
    fl = sprintf('%.3g',r.endOde); if r.endOde < 1e-12, fl = 'below 1e-12'; end
    L(sprintf('| %s | %.6g | %s | %.6g |', r.id, r.endMap, fl, r.mapOde));
end
eb = 0;
for i = 1:numel(ids)
    r = get_(ids{i});
    if r.endOde < 1e-12, eb = max(eb,r.endBase); end
end
L(''); L(sprintf('End time is 50 for scalar cases and 200 in the plane. Flow sizes are from the tighter ode45 run (`ode45_tight`). "Below 1e-12" means zero to solver accuracy; the digits there are solver noise (the base-tolerance run gives up to %.2g for the same cases).', eb)); L('');
L('**Largest distance from the flow for each Euler step** (D = 1 is the map).'); L('');
L('| Case | D = 1 | D = 1/2 | D = 1/4 | D = 1/8 |'); L('|---|---|---|---|---|');
for i = 1:numel(ids)
    r = get_(ids{i});
    L(sprintf('| %s | %.4g | %.4g | %.4g | %.4g |', r.id, r.eul));
end
L('');
q = [];
for r = R
    if ~strcmp(r.cls,'zero'), q(end+1,:) = [r.eul(2)/r.eul(3), r.eul(3)/r.eul(4)]; end %#ok<AGROW>
end
L(sprintf('- Exception to steady improvement: for w = -1.5 the gap at D = 1/2 (%.2g) is smaller than at D = 1/4 (%.2g). At D = 1/2 the multiplier is -0.25, so Euler changes sign at every half step; sampled at integer times it gives 0.0625 per loop, which happens to lie near the flow value exp(-2.5) = 0.082.', get_('w=-1.5_x0=0.01').eul(2), get_('w=-1.5_x0=0.01').eul(3)));
L(sprintf('- Halving the step divided the gap by %.3g to %.3g (from 1/2 to 1/4) and by %.3g to %.3g (from 1/4 to 1/8), over all nonzero cases (the ratios below 1 are the w = -1.5 exception). Euler is first order, so the ratio should approach 2 as the step shrinks.', ...
    min(q(:,1)), max(q(:,1)), min(q(:,2)), max(q(:,2))));
a = get_('nonnormal_axis+h2');
L(sprintf('- Nonnormal, start (0, 0.01), largest size relative to the start. At integer times: %.4f for the map and %.4f for the flow. Over continuous time the flow peak is %.4f, at t = %.2f; it is computed in `runContinuous.m` from `ode45` (tighter tolerances) on the grid t = 0:0.01:20 and is not a row in any CSV (`trajectories.csv` holds integer times only).', a.peakMap, a.peakOdeInt, a.peakOde, a.tPeak));
r = get_('w=-1.5_x0=0.01');
assert(r.endOde < 1e-12);
L(sprintf('- w = -1.5, x0 = 0.01: the map ends at size %.10f (period 2); the flow ends below 1e-12 (`ode45_tight` run).', r.endMap));
r1 = get_('quarter_turn_axis+h1'); r2 = get_('quarter_turn_offaxis');
L(sprintf('- Quarter-turn: the map ends at size %.6f from the axis start and %.6f from the off-axis start (two different 4-cycles). The flow sends both to 0.', r1.endMap, r2.endMap)); L('');

L('**Stability** (full rows in `stability.csv`; each equilibrium was nudged by 1e-6, or by 0.1 in the borderline examples, and followed to time 200).'); L('');
L('| System | equilibrium h1 | method | step | value | predicted | observed |'); L('|---|---|---|---|---|---|---|');
for s = S
    keep = ~strcmp(s.scope,'brief setting') || (any(strcmp(s.method,{'map','ode45'})));
    if keep
        d = s.D; if isempty(d), d = '-'; end
        L(sprintf('| %s | %.4f | %s | %s | %.4f | %s | %s |', s.system, s.h1, s.method, d, s.val, s.pred, s.obs));
    end
end
L(''); L('"Value" is the largest |multiplier| for the map and Euler (stable below 1) and the largest real part for the flow (stable below 0).');
L('The Euler rows for D = 1, 1/2, 1/4, 1/8 are only in the CSV: D = 1 matches the map, and D <= 1/2 is stable at the origin for w = -1.5 and the quarter-turn. In the plane all equilibria are at the origin. The period-2 and period-4 orbits are not equilibria and are not rows in the table.'); L('');
core = ~strcmp({S.pred},'borderline');   % every non-borderline row, whatever its scope
ok = (strcmp({S.pred},'stable') & strcmp({S.obs},'returns')) | (strcmp({S.pred},'unstable') & strcmp({S.obs},'leaves'));
L(sprintf('- Prediction and observation agree in %d of %d non-borderline rows (%d rows in all, %d borderline). The borderline rows decrease slowly, as derived.', sum(ok & core), sum(core), numel(S), sum(~core)));
L('- `final_over_initial` in some `ode45` rows of `stability.csv` sits at the solver floor (for example about 1e-7 after a 1e-6 nudge). The `scope` column marks those rows. Read them as "returned", not as a decay factor.'); L('');

L('## Numerical tolerance or uncertainty'); L('');
L(sprintf('- Base against tighter ode45 on the same time grid: largest difference %.2e over all cases and times; %.2e over the second half of each run.', m([R.tol]), m([R.tolLate])));
L(sprintf('- Tighter ode45 against a fixed-step fourth-order Runge-Kutta (step 1/256), a different method: largest difference %.2e.', m([R.rk])));
L(sprintf('- Matched runs that differ by more than 1e-8 (base vs tighter ode45): %d of %d cases.', sum([R.tol]>1e-8), numel(R)));
L('- Late-time floor: ode45 controls error only down to about its absolute tolerance. Do not interpret flow values or differences below 1e-10. Decay rates should not be read from those late points.');
L('- The gaps between map and flow in the tables are many orders larger than these solver differences. They are differences between the two models, not tolerance errors.'); L('');

L('## Self-checks'); L(''); L('These are the writer''s own checks, not independent verification.'); L('');
L(sprintf('- Unit-step Euler against the saved P1/control/P2 rows: %d of %d cases have saved rows; largest difference %.2e. The exact-zero scalar starts have no saved rows.', sum(saved), numel(R), m([R.euler1Saved])));
L(sprintf('- Unit-step Euler against the map recomputed here: largest difference %.2e.', m([R.euler1Map])));
L(sprintf('- Exact zero start (%d cases): largest absolute value over every method and time is %g.', sum(nz), max([R(nz).zeroMax])));
L(sprintf('- J_F - I against central differences of F(h) - h (three points, three matrices): largest relative error %.2e.', jacErr));
L('- Euler boundary for w = -1.5: D = 0.79 returns to 0 and D = 0.81 does not (see the table).'); L('');

L('## Limitations'); L('');
L('- Three 2x2 matrices, four scalar weights, b = 0, a handful of starts. No general statement about other W.');
L('- Linear stability is local. Global convergence is proved above only for the scalar monotonicity argument and the quarter-turn flow.');
L('- The flow is one choice of continuous version. Other continuous systems could share the same equilibria and behave differently.');
L('- The language model was not run or tested. Nothing here describes its behaviour.'); L('');

L('## Changes after independent verification'); L('');
L('Report: `outputs/extensions/P2B/review/verifier_report.md`. All fixes are in `runContinuous.m`; one run of it regenerates every file. This list is the writer''s account.'); L('');
L('- 1 (MUST FIX), stability count: the count now covers every non-borderline row, including the stable w = -1 flow row. It reads 57 of 57 (before: 56 of 56).');
L('- 2 (SHOULD FIX), end sizes: flow values at the floor are now written "below 1e-12" and the run (`ode45_tight`) is named, in the table and in the w = -1.5 bullet.');
L('- 3 (SHOULD FIX), nonnormal peak: integer-time peaks (map and flow) and the continuous-time flow peak are stated separately, with where the latter is computed.');
L('- 4 (OPTIONAL), solver floor in `stability.csv`: applied, as a note in the `scope` column and a line under the stability table.');
L('- 5 (OPTIONAL), figure: the page 4 legend now says the flow curves are near-axis (left) and off-axis (right); "(no units)" added to the state axes on pages 2 and 4.');
L('- After the final review of the paper (Dec 13): the word HIGHLIGHT was removed from one panel title of the figure. No computation and no table changed.'); L('');

L('## Candidate claim for the paper'); L('');
L('In the small maps studied, replacing h_{n+1} = tanh(W h_n) by dh/dt = tanh(W h) - h keeps the equilibria and the temporary growth of the nonnormal example, but removes the period-2 and period-4 cycles: the origin with w = -1.5 and with the quarter-turn matrix is unstable for the map and stable for the flow. Those oscillations come from updating in large discrete steps, not from the equilibrium equations; this is a statement about these small systems, not about the transformer.');
fclose(f);
fprintf('max base-tight %.3e (late %.3e) | RK4 %.3e | Euler1-saved %.3e | Euler1-map %.3e | cases>1e-8: %d\n', ...
    m([R.tol]), m([R.tolLate]), m([R.rk]), m([R.euler1Saved]), m([R.euler1Map]), sum([R.tol]>1e-8));
fprintf('saved cases %d/%d | zero max %g | euler ratios %.3g-%.3g, %.3g-%.3g | stability agree %d/%d\n', ...
    sum(saved), numel(R), max([R(nz).zeroMax]), min(q(:,1)), max(q(:,1)), min(q(:,2)), max(q(:,2)), sum(ok & core), sum(core));
a = get_('nonnormal_axis+h2');
fprintf('nonnormal (0,0.01) peak growth map %.4f flow %.4f\n', a.peakMap, a.peakOde);
for id = {'w=-1.5_x0=0.01','quarter_turn_axis+h1','quarter_turn_offaxis'}
    r = get_(id{1});
    fprintf('%s end size map %.10f flow %.3g\n', r.id, r.endMap, r.endOde);
end
end
