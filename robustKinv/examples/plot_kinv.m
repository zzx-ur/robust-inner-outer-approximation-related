%% Nominal Contractivity Visualization
% This script visualizes the nominal contractivity result in 2D and shows:
%   1. Original and contracted state constraints
%   2. Original and contracted candidate sets
%   3. A nominal closed-loop trajectory
%   4. A disturbed trajectory with the same control sequence

clear;
close all;
clc;
rng(10);

fprintf('\n=== Loading Nominal Contractivity Results ===\n');
projectRoot = fileparts(fileparts(mfilename('fullpath')));
kinvFile = fullfile(projectRoot, 'results', 'kinv_unicycle_nominal_contractivity.mat');
kinv = nominalcontractivity.KInvariant.load(kinvFile);

ss = kinv.stateSpace;
thetaSlice = 0;
maxSteps = 20;

%% User settings
% Manually set the initial state. It should lie in the nominal reachable set.
x0 = [-1.00; 1.00; 2];

% Disturbance mode for the second trajectory:
%   'positive' : use the upper bound in each disturbance dimension
%   'negative' : use the lower bound in each disturbance dimension
%   'random'   : sample uniformly inside the disturbance box at each step
noiseMode = 'positive';
% bound_w = [-0.05, 0.05; -0.05, 0.05; -0.05, 0.05];
%bound_w = [-0.1, 0.1; -0.1, 0.1; -0.1, 0.1];
bound_w = [-0.013, 0.013; -0.013, 0.013; -0.013, 0.013];
q0 = kinv.stateSpace.coordToState(x0, 0);
if kinv.reachSetNominal(q0) == inf
    error('Initial state is not in the nominal reachable set. Please choose another x0.');
end

% fprintf('Initial state: [%.2f, %.2f, %.2f], steps to contracted candidate: %d\n', ...
%     x0(1), x0(2), x0(3), kinv.getStepsToTarget(x0));
% fprintf('Noise mode: %s\n', noiseMode);

%% Simulate trajectories
trajNominal = kinv.simulate(x0, maxSteps);
trajDisturbed = simulateDisturbedTrajectory(kinv, trajNominal.u, x0, bound_w, noiseMode);

fprintf('Nominal trajectory: %d steps, success = %s\n', ...
    size(trajNominal.x, 2) - 1, mat2str(trajNominal.success));
fprintf('Disturbed trajectory: %d steps, success = %s\n', ...
    size(trajDisturbed.x, 2) - 1, mat2str(trajDisturbed.success));

%% Precompute 2D masks on the selected theta slice
[X1, X2] = meshgrid(linspace(ss.lb(1), ss.ub(1), 220), ...
                    linspace(ss.lb(2), ss.ub(2), 220));
constraintOriginal = evaluateConstraintMask(kinv.stateConstraint, X1, X2, thetaSlice);
constraintContracted = evaluateConstraintMask(kinv.contractedStateConstraint, X1, X2, thetaSlice);
% boundWText = sprintf(['disturbance bound = [%.3f, %.3f;\n' ...
%                       '           %.3f, %.3f;\n' ...
%                       '           %.3f, %.3f]'], ...
%     bound_w(1,1), bound_w(1,2), ...
%     bound_w(2,1), bound_w(2,2), ...
%     bound_w(3,1), bound_w(3,2));

%% Layout
figure('Name', 'Nominal Contractivity Visualization', 'Position', [80, 100, 1400, 560]);

%% Left panel: geometry and trajectories
subplot(1, 2, 1);
hold on;

contourf(X1, X2, double(constraintOriginal), [0.5, 1], ...
    'LineStyle', 'none', 'HandleVisibility', 'off');
colormap(gca, [1 1 1; 0.92 0.92 0.92]);

contour(X1, X2, double(constraintOriginal), [0.5, 0.5], ...
    'Color', [0.55, 0.15, 0.15], 'LineWidth', 1.5, 'HandleVisibility', 'off');
contour(X1, X2, double(constraintContracted), [0.5, 0.5], ...
    'Color', [0.12, 0.45, 0.75], 'LineWidth', 2.0, ...
    'LineStyle', '--', 'HandleVisibility', 'off');

plotBox2D(kinv.candidateRegion, [0.00, 0.20, 0.80], '-', 2.0);
plotBox2D(kinv.contractedCandidateRegion, [0.15, 0.70, 0.90], '--', 2.0);

plot(trajNominal.x(1,:), trajNominal.x(2,:), ...
    'Color', [0.10, 0.55, 0.20], 'LineWidth', 2.0, ...
    'Marker', 'o', 'MarkerSize', 4, ...
    'MarkerFaceColor', [0.10, 0.55, 0.20], 'HandleVisibility', 'off');

plot(trajDisturbed.x(1,:), trajDisturbed.x(2,:), ...
    'Color', [0.75, 0.15, 0.55], 'LineWidth', 2.0, ...
    'Marker', 's', 'MarkerSize', 4, ...
    'MarkerFaceColor', [0.75, 0.15, 0.55], 'HandleVisibility', 'off');

plot(x0(1), x0(2), 'p', ...
    'Color', [0.85, 0.45, 0.05], 'MarkerSize', 12, ...
    'MarkerFaceColor', [0.95, 0.70, 0.10], 'HandleVisibility', 'off');

axis equal;
axis([ss.lb(1), ss.ub(1), ss.lb(2), ss.ub(2)]);
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
ylabel('$y$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
title(sprintf('2D view', thetaSlice), ...
    'Interpreter', 'latex', 'FontSize', 18);
grid on;
hold off;

%% Right panel: legend and settings
subplot(1, 2, 2);
hold on;
axis off;

h_x = patch(nan, nan, [0.92, 0.92, 0.92], 'EdgeColor', 'none');
h_gx = plot(nan, nan, '--', 'Color', [0.12, 0.45, 0.75], 'LineWidth', 2);
h_s = plot(nan, nan, '-', 'Color', [0.00, 0.20, 0.80], 'LineWidth', 2);
h_gs = plot(nan, nan, '--', 'Color', [0.15, 0.70, 0.90], 'LineWidth', 2);
h_nom = plot(nan, nan, '-', 'Color', [0.10, 0.55, 0.20], 'LineWidth', 2, ...
    'Marker', 'o', 'MarkerFaceColor', [0.10, 0.55, 0.20]);
h_dis = plot(nan, nan, '-', 'Color', [0.75, 0.15, 0.55], 'LineWidth', 2, ...
    'Marker', 's', 'MarkerFaceColor', [0.75, 0.15, 0.55]);
h_start = plot(nan, nan, 'p', 'Color', [0.85, 0.45, 0.05], 'MarkerSize', 12, ...
    'MarkerFaceColor', [0.95, 0.70, 0.10]);

set(h_x, 'EdgeColor', [0.55, 0.15, 0.15], 'LineWidth', 1.5);

lgd = legend([h_x, h_gx, h_s, h_gs, h_nom, h_dis, h_start], ...
    {'Original state constraint $\mathcal{X}$', ...
     'Contracted constraint $\gamma_X \mathcal{X}$', ...
     'Original candidate set $S$', ...
     'Contracted candidate set $\gamma_S S$', ...
     'Nominal trajectory', ...
     'Disturbed trajectory with same control', ...
     'Initial state'}, ...
    'Interpreter', 'latex', 'Location', 'northwest', ...
    'FontSize', 18, 'FontWeight', 'bold');
lgd.Box = 'off';
lgd.Position(1) = lgd.Position(1) - 0.06;

text(0.02, 0.30, sprintf('$\\gamma_X = %.2f$', kinv.stateContraction), ...
    'Interpreter', 'latex', 'FontSize', 18, 'Units', 'normalized');
text(0.02, 0.22, sprintf('$\\gamma_S = %.2f$', kinv.candidateContraction), ...
    'Interpreter', 'latex', 'FontSize', 18, 'Units', 'normalized');
text(0.02, 0.16, sprintf('$x_0 = [%.2f,\\ %.2f,\\ %.2f]^\\top$', x0(1), x0(2), x0(3)), ...
    'Interpreter', 'latex', 'FontSize', 16, 'Units', 'normalized');
text(0.02, 0.10, boundWText, ...
    'FontSize', 14, 'Units', 'normalized', 'VerticalAlignment', 'top');

hold off;

fprintf('\n=== Visualization Complete ===\n');
fprintf('Left panel: constraints, candidate sets, and two trajectories\n');
fprintf('Right panel: legend and parameter summary\n');

function mask = evaluateConstraintMask(constraintFcn, X1, X2, thetaValue)
    if isempty(constraintFcn)
        mask = true(size(X1));
        return;
    end
    
    mask = arrayfun(@(x1, x2) constraintFcn([x1; x2; thetaValue]), X1, X2);
end

function plotBox2D(region, color, lineStyle, lineWidth)
    rectangle('Position', [region(1,1), region(2,1), ...
        region(1,2) - region(1,1), region(2,2) - region(2,1)], ...
        'EdgeColor', color, 'LineStyle', lineStyle, ...
        'LineWidth', lineWidth, 'HandleVisibility', 'off');
end

function traj = simulateDisturbedTrajectory(kinv, controlSequence, x0, bound_w, noiseMode)
    traj.x = x0;
    traj.u = [];
    traj.w = [];
    traj.success = false;
    
    x = x0;
    for k = 1:size(controlSequence, 2)
        u = controlSequence(:, k);
        w = sampleDisturbance(bound_w, noiseMode);
        x_next = stepUnicycleWithDisturbance(x, u, w);
        x_next = kinv.stateSpace.correctAngle(x_next);
        
        traj.x = [traj.x, x_next];
        traj.u = [traj.u, u];
        traj.w = [traj.w, w];
        x = x_next;
        
        if kinv.getStepsToTarget(x) == 0
            traj.success = true;
            return;
        end
    end
    
    traj.success = kinv.getStepsToTarget(x) == 0;
end

function w = sampleDisturbance(bound_w, noiseMode)
    switch lower(noiseMode)
        case 'positive'
            w = bound_w(:, 2);
        case 'negative'
            w = bound_w(:, 1);
        case 'random'
            w = bound_w(:, 1) + ...
                (bound_w(:, 2) - bound_w(:, 1)) .* rand(size(bound_w, 1), 1);
        otherwise
            error('Unknown noiseMode: %s. Use positive, negative, or random.', noiseMode);
    end
end

function x_next = stepUnicycleWithDisturbance(x, u, w)
    % The current nominal example uses T = 1 for the unicycle model.
    T = 1;
    x_next = [x(1) + T * u(1) * cos(x(3)) + T * w(1); ...
              x(2) + T * u(1) * sin(x(3)) + T * w(2); ...
              x(3) + T * u(2) + T * w(3)];
end
