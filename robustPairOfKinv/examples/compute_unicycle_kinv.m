%% 独轮车模型 K-Invariant Set 计算
% 该脚本计算独轮车模型的K-不变集并保存到文件
%
% 作者: Symbolic Control Toolbox

clear;
clc;

%% 1. 系统参数定义
fprintf('=== K-Invariant Set 计算 ===\n\n');

% 采样时间
T = 1;

% 控制约束
bound_u = [0.20, 1;    % 线速度范围
           -1, 1];     % 角速度范围

% 扰动约束
% bound_w = [-0.05, 0.05;   % x方向扰动
%            -0.05, 0.05;   % y方向扰动
%            -0.05, 0.05];  % 角度扰动
bound_w = [-0.1, 0.1;   % x方向扰动
            -0.1, 0.1;   % y方向扰动
            -0.1, 0.1];  % 角度扰动

%% ============== 状态空间离散化参数 ==============
% 状态空间边界 (bound) - 离散化的总区域
bound_x = [-3.5, 3.5;      % x1 范围
           -3.5, 3.5;      % x2 范围
           -pi, pi];   % theta 范围

% 状态空间离散化步长
d_x = [0.1; 0.1; 0.1];

% 控制输入离散化点数
n_u = [3; 5];

%% ============== 缩小比例参数 ==============
% 这两个参数控制区域和约束的缩小程度
% 取值范围 (0, 1]，1表示不缩小，值越小缩小越多

% 区域缩小比例 (用于从 biggerRegion 计算 smallerRegion)
% 只影响 x1, x2 维度，不影响角度 theta
shrinkRatioRegion = 0.8;

% 约束缩小比例 (用于从 stateConstraint 计算 shrunkConstraint)
shrinkRatioConstraint = 0.8;

%% ============== 状态约束定义 ==============
% 不等式约束:
%   x1^2 - x2^2 <= 4
%   4*x2^2 - x1^2 <= 16
stateConstraint = @(x) (x(1)^2 - x(2)^2 <= 4) && (4*x(2)^2 - x(1)^2 <= 16);

% 缩小的约束 (更严格的约束，用于名义转移)
% 通过坐标缩放实现：C(x) -> C(x / shrinkRatio)
shrunkConstraint = symctrl.utils.shrinkConstraint(stateConstraint, shrinkRatioConstraint);

%% 2. 创建系统模型
fprintf('创建独轮车系统模型...\n');
sysModel = symctrl.SystemModel.createUnicycle(T, bound_w, bound_u);

%% 3. 创建状态空间
fprintf('创建离散状态空间...\n');
stateSpace = symctrl.StateSpace(bound_x, d_x);
fprintf('  - 状态维度: %d\n', stateSpace.n_dim);
fprintf('  - 离散化区域 (bound_x):\n');
fprintf('      x1: [%.2f, %.2f]\n', bound_x(1,1), bound_x(1,2));
fprintf('      x2: [%.2f, %.2f]\n', bound_x(2,1), bound_x(2,2));
fprintf('      theta: [%.2f, %.2f]\n', bound_x(3,1), bound_x(3,2));
fprintf('  - 离散化步长: [%.2f, %.2f, %.2f]\n', d_x(1), d_x(2), d_x(3));
fprintf('  - 每维离散点数: [%d, %d, %d]\n', stateSpace.n_x(1), stateSpace.n_x(2), stateSpace.n_x(3));
fprintf('  - 总离散状态数: %d\n', stateSpace.n_states);

%% 4. 生成控制模式
fprintf('生成控制模式...\n');
modes = symctrl.utils.generateModes(bound_u, n_u, true);
fprintf('  - 控制模式数: %d\n', size(modes, 2));

%% 5. 定义五个集合
fprintf('\n定义五个集合...\n');

% 集合 1: Bounding Set (离散化总区域，即 bound_x)
fprintf('  [1] Bounding Set: x1 在 [%.1f,%.1f], x2 在 [%.1f,%.1f], theta 在 [%.2f,%.2f]\n', ...
        bound_x(1,1), bound_x(1,2), bound_x(2,1), bound_x(2,2), ...
        bound_x(3,1), bound_x(3,2));

% 集合 2: biggerRegion - 鲁棒转移的初始目标 (较大)
biggerRegion = [[-1; -1; -pi], [1; 1; pi]];
fprintf('  [2] biggerRegion (鲁棒转移目标，较大): x1 在 [%.1f,%.1f], x2 在 [%.1f,%.1f], theta 在 [%.2f,%.2f]\n', ...
        biggerRegion(1,1), biggerRegion(1,2), biggerRegion(2,1), biggerRegion(2,2), ...
        biggerRegion(3,1), biggerRegion(3,2));

% 集合 3: smallerRegion - 名义转移的初始目标 (较小)
% 通过 shrinkRatioRegion 从 biggerRegion 计算得到
smallerRegion = symctrl.utils.shrinkRegion(biggerRegion, shrinkRatioRegion, [1, 2]);
fprintf('  [3] smallerRegion (名义转移目标，比例=%.2f): x1 在 [%.1f,%.1f], x2 在 [%.1f,%.1f], theta 在 [%.2f,%.2f]\n', ...
        shrinkRatioRegion, ...
        smallerRegion(1,1), smallerRegion(1,2), smallerRegion(2,1), smallerRegion(2,2), ...
        smallerRegion(3,1), smallerRegion(3,2));

% 集合 4: stateConstraint - 鲁棒转移的约束
fprintf('  [4] stateConstraint (鲁棒转移约束): x1^2 - x2^2 <= 4 且 4*x2^2 - x1^2 <= 16\n');

% 集合 5: shrunkConstraint - 名义转移的约束 (更严格)
fprintf('  [5] shrunkConstraint (名义转移约束, 比例=%.2f): 坐标缩放后的约束\n', shrinkRatioConstraint);

%% 6. 计算 K-Invariant Set
fprintf('\n开始计算 K-Invariant Set...\n');
fprintf('(这可能需要几分钟时间)\n\n');

tic;
kinv = symctrl.KInvariant(sysModel, stateSpace, modes, ...
                          biggerRegion, smallerRegion, ...
                          'maxIter', 100, 'verbose', true, ...
                          'stateConstraint', stateConstraint, ...
                          'shrunkConstraint', shrunkConstraint, ...
                          'shrinkRatioConstraint', shrinkRatioConstraint);
computeTime = toc;
fprintf('\n计算完成! 耗时: %.2f 秒\n', computeTime);

%% 7. 显示统计信息
stats = kinv.getStatistics();
fprintf('\n=== 统计信息 ===\n');
fprintf('总离散状态数: %d\n', stats.totalStates);
fprintf('biggerRegion状态数: %d\n', stats.biggerStatesCount);
fprintf('smallerRegion状态数: %d\n', stats.smallerStatesCount);
fprintf('stateConstraint状态数: %d (%.1f%%)\n', stats.constrainedStatesCount, stats.constrainedRatio);
fprintf('shrunkConstraint状态数: %d (%.1f%%)\n', stats.shrunkConstrainedStatesCount, stats.shrunkConstrainedRatio);
fprintf('联合可达状态数: %d\n', stats.jointReachableCount);
fprintf('biggerRegion联合覆盖率: %.1f%%\n', stats.biggerCoverageJoint);
fprintf('迭代次数: %d\n', stats.iterations);
fprintf('收敛状态: %s\n', mat2str(stats.converged));

% 显示五个集合的详细信息
kinv.printSetsInfo();

%% 8. 保存结果
kinvFile = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'kinv_unicycle.mat');
kinv.save(kinvFile);
fprintf('\n结果已保存到: %s\n', kinvFile);

fprintf('\n=== 计算完成 ===\n');
fprintf('运行 visualize_unicycle_kinv.m 查看可视化结果\n');
