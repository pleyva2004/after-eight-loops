function buildFiguresPdf(pngFiles,pdfFile)
%BUILDFIGURESPDF  Collect exported PNG figures into one PDF, one per page.
%   BUILDFIGURESPDF(PNGFILES,PDFFILE) writes each image named in the cell
%   array PNGFILES as one page of PDFFILE, replacing any existing file.
%   The pages are the exported PNGs themselves, so the PDF shows exactly what
%   figExport produced.

if exist(pdfFile,'file'), delete(pdfFile), end
for i = 1:numel(pngFiles)
    img = imread(pngFiles{i});
    fig = figure('Visible','off','Color','w');
    fig.Position(3:4) = [size(img,2) size(img,1)]/3;   % keeps the aspect ratio and fits on a screen
    ax  = axes(fig,'Position',[0 0 1 1]);
    image(ax,img)
    axis(ax,'image','off')
    exportgraphics(fig,pdfFile,'Append',true,'Resolution',300,'BackgroundColor','white');
    close(fig)
end
end
