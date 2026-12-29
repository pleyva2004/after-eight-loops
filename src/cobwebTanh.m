function h = cobwebTanh(ax,w,b,X,lim,cols,curveStyle)
%COBWEBTANH  Cobweb diagram of the map x_{t+1} = tanh(w x_t + b).
%   H = COBWEBTANH(AX,W,B,X,LIM,COLS) draws on axes AX the diagonal
%   x_{t+1} = x_t, the curve x_{t+1} = tanh(w x_t + b) and one cobweb per row
%   of X, where each row is an orbit [x_0, ..., x_N].  Both axes span
%   [-LIM, LIM].  COLS has one RGB row per orbit.
%   H = [diagonal, curve, cobweb_1, ..., cobweb_n] for a legend.
%   COBWEBTANH(...,CURVESTYLE) sets the line style of the curve (default '-').
%
%   Each cobweb starts on the diagonal at (x_0, x_0), goes vertically to the
%   curve at (x_0, x_1), then horizontally back to the diagonal at
%   (x_1, x_1), and so on.

if nargin < 7, curveStyle = '-'; end

xx = linspace(-lim,lim,801);
hold(ax,'on')
h(1) = plot(ax,xx,xx,'-','Color',[0.55 0.55 0.55],'LineWidth',1);
h(2) = plot(ax,xx,tanh(w*xx + b),curveStyle,'Color','k','LineWidth',1.6);
for r = 1:size(X,1)
    x2 = repelem(X(r,:),2);            % x_0 x_0 x_1 x_1 ... x_N x_N
    h(2+r) = plot(ax,x2(1:end-1),x2(2:end),'-','Color',cols(r,:),'LineWidth',0.9);
end
hold(ax,'off')

axis(ax,[-lim lim -lim lim])
axis(ax,'square')
grid(ax,'on')
xlabel(ax,'$x_t$','Interpreter','latex')
ylabel(ax,'$x_{t+1}$','Interpreter','latex')
end
