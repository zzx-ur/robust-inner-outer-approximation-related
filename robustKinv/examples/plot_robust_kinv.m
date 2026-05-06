%% Robust K-Invariant Set Visualization
% Renamed from plot_kinv.m to keep the robust visualization entry point.
% This script loads the computed K-Invariant set and visualizes:
%   Figure 1: Constraints, candidate set, nominal trajectory, noisy trajectory (2D view)
%   Figure 2: Bound, constraints, robust reachable set, trajectories (3D view)

clear;
close all;
clc;
rng(10);  % Fixed random seed for reproducibility

%% 1. Load computed results from results directory
fprintf('\n=== Loading Results ===\n');
projectRoot = fileparts(fileparts(mfilename('fullpath')));
kinvFile = fullfile(projectRoot, 'results', 'kinv_unicycle_robust.mat');
kinv = symctrl.KInvariant.load(kinvFile);

%% 2. Simulation parameters
% Starting point (MUST be in reachable set but OUTSIDE candidate set)
% Candidate set is [-1,1] x [-1,1] x [-pi,pi], so choose a point outside
x0 = [-1; 1; 3.13];  % Outside candidate set, should be in reachable set

% Verify starting point is valid
q0 = kinv.stateSpace.coordToState(x0, 0);
if kinv.reachSetRobust(q0) == inf
    error('Starting point is not in the reachable set! Choose another point.');
end
if kinv.reachSetRobust(q0) == 0
    warning('Starting point is already in candidate set (0 steps to target). Trajectory will be trivial.');
end
fprintf('Starting point: [%.2f, %.2f, %.2f], steps to target: %d\n', ...
    x0(1), x0(2), x0(3), kinv.reachSetRobust(q0));

% Maximum simulation steps
maxSteps = 20;

%% 3. Simulate trajectories
% Create disturbance functions for positive and negative disturbances
bound_w = kinv.sysModel.bound_w;

% Positive disturbance (all upper bounds)
distFuncPos = @() bound_w(:,2);

% Negative disturbance (all lower bounds)  
distFuncNeg = @() bound_w(:,1);

fprintf('Simulating trajectory with positive disturbance...\n');
trajPos = kinv.simulate(x0, maxSteps, true, distFuncPos);

fprintf('Simulating trajectory with negative disturbance...\n');
trajNeg = kinv.simulate(x0, maxSteps, true, distFuncNeg);

fprintf('Positive disturbance trajectory: %d steps, success = %s\n', size(trajPos.x, 2)-1, mat2str(trajPos.success));
fprintf('Negative disturbance trajectory: %d steps, success = %s\n', size(trajNeg.x, 2)-1, mat2str(trajNeg.success));

%% ==================== Subplot Layout ====================
figure('Name', 'K-Invariant Set Visualization', 'Position', [50, 100, 1600, 500]);

%% ==================== Subplot 1: 2D View ====================
subplot(1, 3, 1);
hold on;

% Plot feasible region (nonlinear constraints)
[X1, X2] = meshgrid(linspace(-3.5, 3.5, 200), linspace(-3.5, 3.5, 200));
constraint1 = X1.^2 - X2.^2 <= 4;       % x1^2 - x2^2 <= 4
constraint2 = 4*X2.^2 - X1.^2 <= 16;    % 4*x2^2 - x1^2 <= 16
feasibleRegion = constraint1 & constraint2;

% Fill feasible region
contourf(X1, X2, double(feasibleRegion), [0.5, 1], 'FaceColor', [0.9, 0.9, 0.9], 'LineStyle', 'none');

% Plot constraint boundaries (dark red solid line)
darkRed = [0.8, 0, 0];  % Darker red color
fimplicit(@(x1,x2) x1.^2 - x2.^2 - 4, [-3.5, 3.5, -3.5, 3.5], 'Color', darkRed, 'LineWidth', 1.5, 'HandleVisibility', 'off');
fimplicit(@(x1,x2) 4*x2.^2 - x1.^2 - 16, [-3.5, 3.5, -3.5, 3.5], 'Color', darkRed, 'LineWidth', 1.5, 'HandleVisibility', 'off');

% Plot candidate set (cyan edge color)
candidateRegion = kinv.candidateRegion;
rectangle('Position', [candidateRegion(1,1), candidateRegion(2,1), ...
           candidateRegion(1,2)-candidateRegion(1,1), candidateRegion(2,2)-candidateRegion(2,1)], ...
           'EdgeColor', 'b', 'LineWidth', 2, 'HandleVisibility', 'off');

% Plot trajectories (2D projection)
plot(trajNeg.x(1,:), trajNeg.x(2,:), 'm-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'HandleVisibility', 'off');
plot(trajPos.x(1,:), trajPos.x(2,:), 'g-o', 'LineWidth', 1.5, 'MarkerSize', 4, 'HandleVisibility', 'off');


axis equal;
axis([-3.5, 3.5, -3.5, 3.5]);
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
ylabel('$y$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
title('2D view', 'FontSize', 18);
grid on;
hold off;

%% ==================== Subplot 2: 3D View ====================
subplot(1, 3, 2);
hold on;

% Plot robust reachable set (red isosurface)
symctrl.visualization.plotReachSet(kinv, ...
    'FaceColor', 'red', 'FaceAlpha', 0.15, ...
    'ViewAngle', [100, 16], 'ShowAxis', false, 'Lighting', false);

% Plot candidate set (cyan edge color - different from 2D)
symctrl.visualization.plotCuboid(kinv.candidateRegion, 'b', 0.5);

% Plot discretization region (black edge color)
symctrl.visualization.plotCuboid(kinv.stateSpace.bound, 'k', 0.03);

% Plot 3D constraint boundaries (dark red solid line - unified with 2D)
ss = kinv.stateSpace;
thetaSlices = [0, pi, -pi];
sliceLabels = {'\theta=0', '\theta=\pi', '\theta=-\pi'};

% Parametric curves for constraints
t = linspace(-2, 2, 300);
% Constraint 1: x1^2 - x2^2 = 4  -->  x1 = ±2*cosh(t), x2 = 2*sinh(t)
c1_x1_pos =  2*cosh(t);  c1_x2 = 2*sinh(t);
c1_x1_neg = -2*cosh(t);
% Constraint 2: 4*x2^2 - x1^2 = 16  -->  x2 = ±2*cosh(t), x1 = 4*sinh(t)
c2_x2_pos =  2*cosh(t);  c2_x1 = 4*sinh(t);
c2_x2_neg = -2*cosh(t);

% Clip to state space bounds
x1_lim = [ss.lb(1), ss.ub(1)];
x2_lim = [ss.lb(2), ss.ub(2)];

for i = 1:length(thetaSlices)
    theta = thetaSlices(i);
    z = theta * ones(size(t));

    % Constraint 1 (both branches) - dark red solid line
    mask1p = c1_x1_pos >= x1_lim(1) & c1_x1_pos <= x1_lim(2) & c1_x2 >= x2_lim(1) & c1_x2 <= x2_lim(2);
    mask1n = c1_x1_neg >= x1_lim(1) & c1_x1_neg <= x1_lim(2) & c1_x2 >= x2_lim(1) & c1_x2 <= x2_lim(2);
    if any(mask1p), plot3(c1_x1_pos(mask1p), c1_x2(mask1p), z(mask1p), 'Color', darkRed, 'LineWidth', 1.5, 'HandleVisibility', 'off'); end
    if any(mask1n), plot3(c1_x1_neg(mask1n), c1_x2(mask1n), z(mask1n), 'Color', darkRed, 'LineWidth', 1.5, 'HandleVisibility', 'off'); end

    % Constraint 2 (both branches) - dark red solid line
    mask2p = c2_x1 >= x1_lim(1) & c2_x1 <= x1_lim(2) & c2_x2_pos >= x2_lim(1) & c2_x2_pos <= x2_lim(2);
    mask2n = c2_x1 >= x1_lim(1) & c2_x1 <= x1_lim(2) & c2_x2_neg >= x2_lim(1) & c2_x2_neg <= x2_lim(2);
    if any(mask2p), plot3(c2_x1(mask2p), c2_x2_pos(mask2p), z(mask2p), 'Color', darkRed, 'LineWidth', 1.5, 'HandleVisibility', 'off'); end
    if any(mask2n), plot3(c2_x1(mask2n), c2_x2_neg(mask2n), z(mask2n), 'Color', darkRed, 'LineWidth', 1.5, 'HandleVisibility', 'off'); end

    % Label
    text(ss.ub(1)-0.5, ss.ub(2)-0.3, theta, sliceLabels{i}, 'FontSize', 14, 'FontWeight', 'bold', 'Color', 'k', 'HandleVisibility', 'off');
end

% Plot trajectories in 3D
plot3(trajPos.x(1,:), trajPos.x(2,:), trajPos.x(3,:), ...
    'g-o', 'LineWidth', 2, 'MarkerSize', 5, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');
plot3(trajNeg.x(1,:), trajNeg.x(2,:), trajNeg.x(3,:), ...
    'm-s', 'LineWidth', 2, 'MarkerSize', 5, 'MarkerFaceColor', 'm', 'HandleVisibility', 'off');

% Set axes
daspect([1, 1, 1]);
view([100, 16]);
axis([ss.lb(1)-0.5, ss.ub(1)+0.5, ss.lb(2)-0.5, ss.ub(2)+0.5, ss.lb(3)-0.2, ss.ub(3)+0.2]);
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
ylabel('$y$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
zlabel('$\theta$', 'Interpreter', 'latex', 'FontSize', 16, 'FontWeight', 'bold');
grid on;

% Add lighting
camlight headlight;
lighting gouraud;

title('3D View, Step 6, inclusion=true', 'Interpreter', 'latex', 'FontSize', 18, 'FontWeight', 'bold');
hold off; 

%% ==================== Subplot 3: Legend ====================
subplot(1, 3, 3);
hold on;
axis off;

% Create dummy handles for unified legend (with updated colors)
h_feas = patch(nan, nan, [0.9, 0.9, 0.9], 'EdgeColor', 'none');
h_con = plot(nan, nan, 'Color', darkRed, 'LineWidth', 2);
h_cand = plot(nan, nan, 'b-', 'LineWidth', 2);
h_reach = patch(nan, nan, [1, 0.6, 0.6], 'EdgeColor', 'r', 'FaceAlpha', 0.3);
h_bound = plot(nan, nan, 'k-', 'LineWidth', 1);
h_pos = plot(nan, nan, 'g-o', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
h_neg = plot(nan, nan, 'm-s', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'm');

lgd = legend([h_feas, h_con, h_cand, h_reach, h_bound, h_pos, h_neg], ...
    {'Feasible region $\mathcal{X}$', ...
     'Constraint boundary', ...
     'Candidate set', ...
     'Robust reachable set', ...
     'Discretization region', ...
     'Positive disturbance trajectory', ...
     'Negative disturbance trajectory'}, ...
    'Interpreter', 'latex', 'Location', 'west', 'FontSize', 16, 'FontWeight', 'bold');
lgd.Box = 'off';

% title('Legend', 'FontSize', 18, 'FontWeight', 'bold');
hold off;

%% Summary
fprintf('\n=== Visualization Complete ===\n');
fprintf('Subplot 1: 2D view with constraints and trajectories\n');
fprintf('Subplot 2: 3D view with robust reachable set and trajectories\n');
fprintf('Subplot 3: Unified legend\n');
