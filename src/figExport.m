function figExport(fig,file,onPagePt)
%FIGEXPORT  Save a figure as a light, print-ready PNG for the report.
%   FIGEXPORT(FIG,FILE) writes FILE at 200 dpi with a white background and a
%   font size chosen so the labels land at about 11 pt once the report scales
%   the image to 0.85\textwidth -- i.e. matching the body text.
%   FIGEXPORT(FIG,FILE,PT) targets PT instead of 11.
%
%   Why it is written this way (all R2026a behaviour, found the hard way):
%     * New figures default to a DARK theme.  theme(fig,'light') is not used
%       because it applies on the NEXT draw and resets font sizes; groot
%       defaults do not survive either.  The colours are set on the objects.
%     * Legends, colorbars and sgtitle text are separate object types that
%       keep the dark theme after the axes are lightened, so they are set
%       explicitly.
%     * 'InvertHardcopy' is ignored in R2026a; exportgraphics' BackgroundColor
%       is what actually controls the exported background.
%     * exportgraphics re-lays some figures out much wider than the size they
%       were given, and \includegraphics then shrinks the labels with the
%       image.  Rather than fight it, the export is measured and the font size
%       solved for: on-page size = font * (placed width / natural width).

if nargin < 3, onPagePt = 11; end

dpi    = 200;
placed = 0.85*6.5;     % \includegraphics[width=0.85\textwidth] on a 6.5 in block
fsz    = 13;           % starting guess

for iter = 1:4
    lighten(fig,fsz);
    exportgraphics(fig,file,'BackgroundColor','white','Resolution',dpi);
    natural = imfinfo(file).Width/dpi;
    want    = onPagePt*natural/placed;      % font that lands at onPagePt
    if abs(want-fsz) < 0.4
        break
    end
    fsz = want;
end
end

function lighten(fig,fsz)
%LIGHTEN  Force a light colour scheme and one font size across the figure.
set(fig,'Color','w');
for a = findall(fig,'type','axes')'
    set(a,'Color','w','XColor','k','YColor','k','ZColor','k', ...
          'GridColor',[0.15 0.15 0.15],'FontSize',fsz);
end
set(findall(fig,'type','text'),'Color','k','FontSize',fsz);
set(findall(fig,'type','subplottext'),'Color','k','FontSize',fsz);   % sgtitle
for L = findall(fig,'type','legend')'
    set(L,'Color','w','TextColor','k','EdgeColor',[0.15 0.15 0.15],'FontSize',fsz);
end
for cb = findall(fig,'type','colorbar')'
    set(cb,'Color','k','FontSize',fsz);
end
drawnow
end
