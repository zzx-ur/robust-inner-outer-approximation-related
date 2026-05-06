%% 诊断 smallerRegion 和可达步数
% 该脚本用于调试 smallerRegion 数据和名义可达步数的关系

clear;
close all;
clc;

%% 1. 加载结果
fprintf('\n=== 加载结果 ===\n');
projectRoot = fileparts(fileparts(mfilename('fullpath')));
kinvFile = fullfile(projectRoot, 'results', 'kinv_unicycle.mat');

if ~exist(kinvFile, 'file')
    error('未找到结果文件：%s\n请先运行 compute_unicycle_kinv.m', kinvFile);
end

kinv = symctrl.KInvariant.load(kinvFile);
fprintf('结果已加载：%s\n', kinvFile);

%% 2. 提取参数
ss = kinv.stateSpace;
bound = ss.bound;
sets = kinv.getSets();
biggerRegion = sets.biggerRegion;
smallerRegion = sets.smallerRegion;
stateConstraint = sets.stateConstraint;

fprintf('\n=== 区域信息 ===\n');
fprintf('状态空间边界:\n');
fprintf('  x1: [%.4f, %.4f]\n', bound(1,1), bound(1,2));
fprintf('  x2: [%.4f, %.4f]\n', bound(2,1), bound(2,2));
fprintf('  theta: [%.4f, %.4f]\n', bound(3,1), bound(3,2));

fprintf('\nbiggerRegion:\n');
fprintf('  x1: [%.4f, %.4f]\n', biggerRegion(1,1), biggerRegion(1,2));
fprintf('  x2: [%.4f, %.4f]\n', biggerRegion(2,1), biggerRegion(2,2));
fprintf('  theta: [%.4f, %.4f] (全部)\n', bound(3,1), bound(3,2));

fprintf('\nsmallerRegion:\n');
fprintf('  x1: [%.4f, %.4f]\n', smallerRegion(1,1), smallerRegion(1,2));
fprintf('  x2: [%.4f, %.4f]\n', smallerRegion(2,1), smallerRegion(2,2));
fprintf('  theta: [%.4f, %.4f] (全部)\n', bound(3,1), bound(3,2));

fprintf('\n离散化信息:\n');
fprintf('  n_x = [%d, %d, %d]\n', ss.n_x(1), ss.n_x(2), ss.n_x(3));
fprintf('  d_x = [%.4f, %.4f, %.4f]\n', ss.d_x(1), ss.d_x(2), ss.d_x(3));
fprintf('  smallerStates 数量：%d\n', sum(sets.smallerStates(:)));
fprintf('  biggerStates 数量：%d\n', sum(sets.biggerStates(:)));

%% 3. 测试一些点的可达步数
fprintf('\n=== 测试关键点的可达步数 ===\n');

% 测试点列表
testPoints = {
    [0; 0; 0],           % 原点
    [1; 1; 0],           % 常用初始点
    [smallerRegion(1,1); smallerRegion(2,1); 0],  % smallerRegion 左下角
    [smallerRegion(1,2); smallerRegion(2,2); 0],  % smallerRegion 右上角
    [biggerRegion(1,1); biggerRegion(2,1); 0],    % biggerRegion 左下角
    [biggerRegion(1,2); biggerRegion(2,2); 0],    % biggerRegion 右上角
};

for i = 1:length(testPoints)
    x = testPoints{i};
    q = kinv.stateSpace.coordToState(x, 0);  % q 是标量状态索引
    stepsNominal = kinv.reachSetNominal(q);
    stepsRobust = kinv.reachSetRobust(q);
    inSmaller = kinv.controllers(q) > 0 && stepsNominal == 0;
    inBigger = ~isempty(find(sets.biggerStates, 1)) && ismember(q, find(sets.biggerStates));
    
    fprintf('\n点 %d: x = [%.4f, %.4f, %.4f]\n', i, x(1), x(2), x(3));
    fprintf('  状态索引 q = %d\n', q);
    fprintf('  名义可达步数：%d\n', stepsNominal);
    fprintf('  鲁棒可达步数：%d\n', stepsRobust);
    fprintf('  是否在 smallerRegion 内：%s\n', mat2str(inSmaller));
    fprintf('  是否在 biggerRegion 内：%s\n', mat2str(inBigger));
end

%% 4. 绘制 smallerRegion 可视化
fprintf('\n=== 绘制 smallerRegion 诊断图 ===\n');

% 创建网格
nGrid = 200;
[X1, X2] = meshgrid(linspace(bound(1,1), bound(1,2), nGrid), ...
                    linspace(bound(2,1), bound(2,2), nGrid));

% 采样 smallerRegion
smallerMask = false(nGrid, nGrid);
for i = 1:nGrid
    for j = 1:nGrid
        x_test = [X1(i,j); X2(i,j); 0];
        q_test = ss.coordToState(x_test, 0);
        stepsNominal = kinv.reachSetNominal(q_test);
        smallerMask(i,j) = (stepsNominal == 0);
    end
end

figure('Name', 'smallerRegion 诊断', 'Position', [100, 100, 600, 550]);
hold on;

% 绘制名义可达步数为 0 的区域
contourf(X1, X2, double(smallerMask), [0.5, 1], 'FaceColor', [0.9, 0.9, 0.9], 'LineStyle', 'none');
h_smaller_actual = patch(nan, nan, [0.9, 0.9, 0.9], 'EdgeColor', 'none');

% 绘制 smallerRegion 的理论边界（矩形）
rectangle('Position', [smallerRegion(1,1), smallerRegion(2,1), ...
           smallerRegion(1,2)-smallerRegion(1,1), smallerRegion(2,2)-smallerRegion(2,1)], ...
           'EdgeColor', 'r', 'LineWidth', 2, 'LineStyle', '-', 'HandleVisibility', 'off');
h_smaller_theory = plot(nan, nan, 'r-', 'LineWidth', 2);

% 绘制 biggerRegion 的理论边界
rectangle('Position', [biggerRegion(1,1), biggerRegion(2,1), ...
           biggerRegion(1,2)-biggerRegion(1,1), biggerRegion(2,2)-biggerRegion(2,1)], ...
           'EdgeColor', 'b', 'LineWidth', 2, 'LineStyle', '--', 'HandleVisibility', 'off');
h_bigger_theory = plot(nan, nan, 'b--', 'LineWidth', 2);

% 采样约束函数（如果存在）
if ~isempty(stateConstraint)
    constraintMask = false(nGrid, nGrid);
    for i = 1:nGrid
        for j = 1:nGrid
            x_test = [X1(i,j); X2(i,j); 0];
            constraintMask(i,j) = stateConstraint(x_test);
        end
    end
    contour(X1, X2, double(constraintMask), [0.5, 0.5], 'k-', 'LineWidth', 1, 'HandleVisibility', 'off');
    h_constraint = plot(nan, nan, 'k-', 'LineWidth', 1);
end

axis equal;
axis([bound(1,1), bound(1,2), bound(2,1), bound(2,2)]);
xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 12);
title(sprintf('smallerRegion 诊断 (theta=0)\n灰色：名义可达步数=0, 红线：理论 smallerRegion, 蓝线：理论 biggerRegion'), 'FontSize', 12);

legend([h_smaller_actual, h_smaller_theory, h_bigger_theory, h_constraint], ...
    {'Actual: reachSetNominal=0', 'Theory: smallerRegion', 'Theory: biggerRegion', 'State Constraint'}, ...
    'Location', 'best');
grid on;
hold off;

%% 5. 打印诊断结论
fprintf('\n=== 诊断结论 ===\n');
if any(any(smallerMask))
    [rows, cols] = find(smallerMask);
    x1_range = [min(X1(rows,cols)), max(X1(rows,cols))];
    x2_range = [min(X2(rows,cols)), max(X2(rows,cols))];
    fprintf('实际 smallerRegion (reachSetNominal=0) 范围:\n');
    fprintf('  x1: [%.4f, %.4f]\n', x1_range(1), x1_range(2));
    fprintf('  x2: [%.4f, %.4f]\n', x2_range(1), x2_range(2));
    
    fprintf('\n理论 smallerRegion 范围:\n');
    fprintf('  x1: [%.4f, %.4f]\n', smallerRegion(1,1), smallerRegion(1,2));
    fprintf('  x2: [%.4f, %.4f]\n', smallerRegion(2,1), smallerRegion(2,2));
    
    % 检查是否匹配
    tolerance = 0.1;
    x1_match = abs(x1_range(1) - smallerRegion(1,1)) < tolerance && ...
               abs(x1_range(2) - smallerRegion(1,2)) < tolerance;
    x2_match = abs(x2_range(1) - smallerRegion(2,1)) < tolerance && ...
               abs(x2_range(2) - smallerRegion(2,2)) < tolerance;
    
    if x1_match && x2_match
        fprintf('\n✓ 理论 smallerRegion 与实际 reachSetNominal=0 区域匹配良好\n');
    else
        fprintf('\n✗ 警告：理论 smallerRegion 与实际 reachSetNominal=0 区域不匹配!\n');
        fprintf('  这可能说明 smallerRegion 定义有误，或者 reachSetNominal 计算有问题\n');
    end
else
    fprintf('✗ 警告：没有发现任何名义可达步数为 0 的区域!\n');
    fprintf('  请检查 KInvariant 计算过程\n');
end
