%% ==================== Affine Disturbance Feedback MPC ====================
% This script is a corrected version of script_P4.m with the following changes:
%
% 1. Removed MPT3 dependency:
%    - Eliminated Polyhedron() calls (lines 31, 43, 44 in original)
%    - No LP solver required anymore
%
% 2. Robustification approach:
%    - Uses YALMIP's robustify() 
%    - Cleaner handling of uncertain constraints
%
% 3. Solver:
%    - Uses quadprog (built-in MATLAB) instead of external solvers
%
% 4. Code organization:
%    - All tunable parameters consolidated at the top
%    - Added disturbance plot for visualization
%
% 5. Bug fix in L matrix:
%    - Corrected causality constraint implementation
%    - Original code had index error (used 'i' instead of 'k' in loop)
%
% Dependencies: YALMIP, Control System Toolbox (for dare, dlqr)
% =========================================================================

%% ==================== Parameter Settings ====================
% Modify parameters here only, no need to change the code below
close all; clear all; clc;

% --- System Matrices ---
A = [1 0.2; 0 1];       % State transition matrix
B = [0; 0.2];           % Input matrix
E = [0.01; 0.01];       % Disturbance matrix

% --- MPC Tuning ---
Q = eye(2);             % State weight matrix
R = 0.01;               % Input weight
N = 5;                  % Prediction horizon

% --- Constraints ---
x_lim = 1;              % State constraint: |x| <= x_lim
u_lim = 0.1;            % Input constraint: |u| <= u_lim
w_bound = 1;            % Disturbance bound: |w| <= w_bound

% --- Simulation Parameters ---
tsim = 60;              % Simulation steps
x0_sim = [0.8; 0];      % Initial state (near boundary)
rng_seed = 10;          % Random seed (for reproducibility)

%% ==================== System Initialization ====================
n = size(A, 2);         % State dimension
m = size(B, 2);         % Input dimension
nw = size(E, 2);        % Disturbance dimension

% Constraint matrices
Hx = [eye(n); -eye(n)];
Wx_lim = x_lim * ones(2*n, 1);
Hu = [eye(m); -eye(m)];
Wu_lim = u_lim * ones(2*m, 1);

% Terminal cost (from LQR)
[P, ~, ~] = dare(A, B, Q, R);

%% ==================== Affine Disturbance Feedback MPC ====================
fprintf('Building MPC Controller...\n');

% --- Define Optimization Variables ---
v = sdpvar(m*N, 1);            % Nominal input sequence
L = sdpvar(m*N, nw*N, 'full'); % Feedback gain matrix
x0 = sdpvar(n, 1);             % Initial state (parameter)
w = sdpvar(nw*N, 1);           % Disturbance sequence (uncertainty)

% --- Causality Constraint: L must be strictly lower triangular ---
for r = 1:N
    for c = r:N
        L(m*(r-1)+1 : m*r, nw*(c-1)+1 : nw*c) = 0;
    end
end

% --- Build Dynamics & Constraints ---
constraints = [];
objective = 0;
x_curr = x0;
x_dist = zeros(n,1);

for k = 1:N
    idx_u = (k-1)*m + 1 : k*m;
    
    % Input: u = v + L*w
    u_nom_k = v(idx_u);
    u_feed_k = L(idx_u, :) * w;
    u_total_k = u_nom_k + u_feed_k;
    
    % Input constraints
    constraints = [constraints, Hu * u_total_k <= Wu_lim];
    
    % Objective (nominal cost)
    objective = objective + x_curr' * Q * x_curr + u_nom_k' * R * u_nom_k;
    
    % State propagation
    x_next_nom = A * x_curr + B * u_nom_k;
    w_k = w( (k-1)*nw+1 : k*nw );
    x_next_dist = A * x_dist + B * u_feed_k + E * w_k;
    
    x_curr = x_next_nom;
    x_dist = x_next_dist;
    
    % State constraints
    constraints = [constraints, Hx * (x_curr + x_dist) <= Wx_lim];
end

% Terminal cost
objective = objective + x_curr' * P * x_curr;

% --- Robustification ---
W_set = [ -w_bound <= w <= w_bound ];
ww = uncertain(w);
[F_robust, ~] = robustify(constraints + W_set, [], [], ww);

% --- Create Optimizer ---
ops = sdpsettings('solver', 'quadprog', 'verbose', 0); 
controller_affine = optimizer(F_robust, objective, ops, x0, v(1:m));

%% ==================== LQR Controller (for comparison) ====================
[K_LQR, ~, ~] = dlqr(A, B, Q, R);

%% ==================== Simulation ====================
fprintf('Simulating...\n');

rng(rng_seed);
w_sim = 2*(round(rand(tsim,1))-0.5); % Binary disturbance {-1, 1}

X_mpc = x0_sim;
X_lqr = x0_sim;
traj_MPC.x = X_mpc; traj_MPC.u = [];
traj_LQR.x = X_lqr; traj_LQR.u = [];

for i = 1:tsim
    % MPC control
    [u_mpc_val, errorcode] = controller_affine(X_mpc);
    if errorcode ~= 0
        warning('MPC Infeasible at step %d', i);
        u_mpc_val = zeros(m,1); 
    end
    
    % LQR control
    u_lqr_val = -K_LQR * X_lqr;
    
    % System update
    X_mpc = A * X_mpc + B * u_mpc_val + E * w_sim(i);
    X_lqr = A * X_lqr + B * u_lqr_val + E * w_sim(i);
    
    % Store trajectories
    traj_MPC.x = [traj_MPC.x, X_mpc];
    traj_MPC.u = [traj_MPC.u, u_mpc_val];
    traj_LQR.x = [traj_LQR.x, X_lqr];
    traj_LQR.u = [traj_LQR.u, u_lqr_val];
end

%% ==================== Plotting ====================
figure('Color','w', 'Position', [100 100 800 800]);

% Input comparison
subplot(3,1,1);
stairs(1:tsim, traj_MPC.u(1,:), 'LineWidth', 2, 'DisplayName', 'Affine MPC'); hold on;
stairs(1:tsim, traj_LQR.u(1,:), ':', 'LineWidth', 1.5, 'DisplayName', 'LQR');
yline(u_lim, 'r--', 'Limit'); yline(-u_lim, 'r--');
ylabel('Input (u)'); title('Control Input Comparison');
legend('Location','best'); grid on;
ylim([-u_lim*1.5, u_lim*1.5]);

% State comparison
subplot(3,1,2);
plot(0:tsim, traj_MPC.x(1,:), 'LineWidth', 2, 'DisplayName', 'Affine MPC'); hold on;
plot(0:tsim, traj_LQR.x(1,:), ':', 'LineWidth', 1.5, 'DisplayName', 'LQR');
yline(x_lim, 'k--', 'Limit'); yline(-x_lim, 'k--');
ylabel('State (x_1)'); title('State Regulation & Constraints');
legend('Location','best'); grid on;

% Disturbance
subplot(3,1,3);
stairs(1:tsim, w_sim, 'm-', 'LineWidth', 1.5);
yline(w_bound, 'k--', 'Bound'); yline(-w_bound, 'k--');
ylabel('Disturbance (w)'); title('Actual Disturbance Realization');
xlabel('Time Step (k)');
grid on; ylim([-w_bound*1.5, w_bound*1.5]);
