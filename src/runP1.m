% runP1  Reproduce every scalar-feedback (phase P1) result with one command.
%   Runs the nine-run core experiment, the equal-gap control and the w = -0.5
%   control, then collects the six exported figures in
%   outputs/P1/figures.pdf.  Each driver can also be run on its own; only
%   this script rebuilds the PDF.
%
%   Run from this folder:  runP1

runCoreExperiment
runEqualGapControl
runAlternatingControl

% the drivers start with CLEAR, so nothing is carried over from above
p1Dir = fullfile(fileparts(mfilename('fullpath')),'..','outputs','P1');
names = {'core_trajectories','core_gaps','core_differences','core_cobweb', ...
         'control_equal_gap','control_w_neg_half'};
buildFiguresPdf(fullfile(p1Dir,strcat(names,'.png')),fullfile(p1Dir,'figures.pdf'));
fprintf('Collected %d figures in outputs/P1/figures.pdf\n', numel(names));
