%% 独轮车模型 标称收缩 K-Invariant 计算示例
% 该示例演示如何使用 +nominalcontractivity 包计算无扰动模型下的
% 收缩 K-Invariant。状态约束是非线性集合，收缩仅作用于第 1、2 维。

clear;
close all;
clc;

fprintf('=== 标称收缩 K-Invariant 计算 ===\n\n');

%% 1. 系统参数定义
T = 1;

% 控制约束 U = [0.2, 2] x [-1, 1]
bound_u = [0.2, 2; -1, 1];

% 大离散化区域
bound_x = [-3.5, 3.5; -3.5, 3.5; -pi, pi];

% 离散化步长
d_x = [0.1; 0.1; 0.1];

% 控制输入离散化点数
n_u = [3; 5];

% 原始状态约束 X
stateConstraint = @(x) (x(1)^2 - x(2)^2 <= 4) && (4 * x(2)^2 - x(1)^2 <= 16);

% 原始候选集 K
candidateRegion = [[-1; -1; -pi], [1; 1; pi]];

% 两个收缩系数
% 仅收缩第 1、2 维，并按原点缩放；角度维保持不变
stateContraction = 0.80;
candidateContraction = 0.80;

% 结果文件路径
kinvFile = fullfile(fileparts(mfilename('fullpath')), '..', 'results', ...
    'kinv_unicycle_nominal_contractivity.mat');

%% 2. 计算 K-Invariant
fprintf('开始计算标称收缩可达集...\n\n');

sysModel = nominalcontractivity.SystemModel.createUnicycle(T, bound_u);
stateSpace = symctrl.StateSpace(bound_x, d_x);
modes = symctrl.utils.generateModes(bound_u, n_u, true);

tic;
kinv = nominalcontractivity.KInvariant(sysModel, stateSpace, modes, candidateRegion, ...
    'stateConstraint', stateConstraint, ...
    'stateContraction', stateContraction, ...
    'candidateContraction', candidateContraction, ...
    'shrinkDims', [1 2], ...
    'maxIter', 100, ...
    'verbose', true);
computeTime = toc;

fprintf('\n计算完成! 耗时: %.2f 秒\n', computeTime);

kinv.save(kinvFile);

%% 3. 显示统计信息
stats = kinv.getStatistics();
fprintf('\n=== 统计信息 ===\n');
fprintf('总离散状态数: %d\n', stats.totalStates);
fprintf('原始状态约束内状态数: %d\n', stats.constrainedStatesCount);
fprintf('收缩状态约束内状态数: %d\n', stats.contractedConstrainedStatesCount);
fprintf('原始候选集状态数: %d\n', stats.candidateStatesCount);
fprintf('收缩候选集状态数: %d\n', stats.contractedCandidateStatesCount);
fprintf('标称可达状态数: %d\n', stats.reachableNominalCount);
fprintf('未收缩候选集覆盖率: %.1f%%\n', stats.candidateCoverage);
fprintf('收缩候选集覆盖率: %.1f%%\n', stats.contractedCandidateCoverage);
fprintf('状态约束收缩系数: %.2f\n', stats.stateContraction);
fprintf('候选集收缩系数: %.2f\n', stats.candidateContraction);
fprintf('迭代次数: %d\n', stats.iterations);
fprintf('收敛状态: %s\n', mat2str(stats.converged));

fprintf('\n=== 计算部分完成 ===\n');
