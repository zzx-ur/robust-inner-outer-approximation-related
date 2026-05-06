close all
clear all

%% 1. 模型定义
A = [1 0.2; 0 1];
B = [0; 0.2];
E = [1; 1]; 
n = size(A, 2);
m = size(B, 2);
nw = 1; % w 的维度

% 预测步长
N = 5; 

barw=0.5;
% 权重
Q = eye(n);
R = 0.01*eye(m);

% 约束
Wx = [1; 1; 1; 1]; Hx = [eye(n); -eye(n)]; % x限制
Wu = [0.1; 0.1];   Hu = [eye(m); -eye(m)]; % u限制

%% 2. 构造 MPC 问题 (L, v, w 都是变量)
% 决策变量
V_vect = sdpvar(repmat(m,1,N), repmat(1,1,N)); % 标称输入 v
X_vect = sdpvar(repmat(n,1,N+1), repmat(1,1,N+1));
W_lazy = sdpvar(1, N); % <--- 优化器可以随意控制这个 W

% --- [关键] 构造 L 矩阵 (下三角块) ---
% L{k, j} 表示：第 j 步的扰动 对 第 k 步输入 的影响 (k > j)
L = cell(N, N);
for k = 1:N
    for j = 1:k-1
        % L 作用在 (E*w) 上，所以维度是 m x n
        L{k,j} = sdpvar(m, n, 'full'); 
    end
end

constraints = [];
objective = 0;

% 初始状态
x0 = [0.9; 0];
constraints = [constraints, X_vect{1} == x0];

for k = 1:N
    % 1. W 的约束 (优化器会在 [-1, 1] 间挑最软的柿子捏)
    constraints = [constraints, -barw <= W_lazy(k) <= barw];

    % 2. 构造放射输入: u_k = v_k + sum(L_{k,j} * E * w_j)
    L_term = 0;
    for j = 1:k-1
        % 这里 L{k,j} * E * W_lazy(j) 是两个变量相乘 -> 非线性！
        L_term = L_term + L{k,j} * (E * W_lazy(j)); 
    end
    u_k = V_vect{k} + L_term;

    % 3. 动力学约束
    constraints = [constraints, X_vect{k+1} == A*X_vect{k} + B*u_k + E*W_lazy(k)];

    % 4. 状态与输入约束
    constraints = [constraints, Hx * X_vect{k+1} <= Wx];
    constraints = [constraints, Hu * u_k <= Wu];

    % 5. 代价函数
    objective = objective + X_vect{k+1}'*Q*X_vect{k+1} + u_k'*R*u_k;
end

% 求解 (必须用 fmincon 处理非线性)
options = sdpsettings('solver', 'fmincon', 'verbose', 0);
sol = optimize(constraints, objective, options);

if sol.problem ~= 0
    warning('求解可能不精确 (fmincon 非凸): %s', sol.info);
end

%% 3. 提取优化得到的 L 和 v
% 这就是你要的：记录计算得到的 L 和 v
v_val = cellfun(@double, V_vect, 'UniformOutput', false);
L_val = cell(N, N);
for k = 1:N
    for j = 1:k-1
        L_val{k,j} = double(L{k,j});
    end
end

% 看看优化器选了什么 W
w_chosen = value(W_lazy);
fprintf('优化器"偷懒"选的 W (通常很小或配合系统): \n');
disp(w_chosen);

%% 4. 验证：用固定的 L 和 v，对抗真实的 W
% 真实的恶劣 W (例如一直推向边界)
w_real = ones(1, N) * barw; 

X_sim = zeros(n, N+1);
X_sim(:,1) = x0;
U_sim = zeros(m, N);
is_violated = false;

for k = 1:N
    % --- 使用记录下来的 L 和 v 计算当前控制 u ---
    L_feedback = 0;
    for j = 1:k-1
        % 使用 w_real (真实历史) 而不是 w_chosen (幻想)
        L_feedback = L_feedback + L_val{k,j} * (E * w_real(j));
    end
    u_k = v_val{k} + L_feedback;
    U_sim(:,k) = u_k;

    % 系统演化
    X_sim(:,k+1) = A * X_sim(:,k) + B * u_k + E * w_real(k);

    % 检查约束
    if any(Hx * X_sim(:,k+1) > Wx + 1e-4)
        is_violated = true;
    end
end

%% 5. 画图
figure;
subplot(2,1,1);
yline(1,'r--'); yline(-1,'r--'); hold on;
% 画出优化器预想的轨迹 (基于 w_chosen)
x_plan = [x0(1)];
for i = 1:N
    x_plan(end+1) = value(X_vect{i+1}(1));
end
plot(0:N, x_plan, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'Optimizer Plan (Cheat W)');
% 画出真实轨迹 (基于 w_real)
plot(0:N, X_sim(1,:), 'k-x', 'LineWidth', 2, 'DisplayName', 'Actual (Real W)');
legend; title('State X_1 Trajectory'); grid on;

subplot(2,1,2);
plot(0:N-1, w_chosen, 'b-o', 'DisplayName', 'Optimizer Chosen W');
hold on; plot(0:N-1, w_real, 'k-x', 'DisplayName', 'Real W');
yline(barw,'r--'); yline(-barw,'r--');  % 显示扰动边界
legend; title('Disturbance W'); grid on;

if is_violated
    sgtitle('L and v are optimised for a specific W, but fail under the actual W.');
else
    sgtitle('结论：当前初值下未失效，但原理已验证(看W图)。');
end