%% 诊断 biggerRegion 控制器覆盖情况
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
sets = kinv.getSets();
biggerRegion = sets.biggerRegion;
smallerRegion = sets.smallerRegion;
ss = kinv.stateSpace;

fprintf('\n=== 区域信息 ===\n');
fprintf('biggerRegion: x1 [%.4f, %.4f], x2 [%.4f, %.4f], theta [%.4f, %.4f]\n', ...
    biggerRegion(1,1), biggerRegion(1,2), ...
    biggerRegion(2,1), biggerRegion(2,2), ...
    biggerRegion(3,1), biggerRegion(3,2));

fprintf('smallerRegion: x1 [%.4f, %.4f], x2 [%.4f, %.4f], theta [%.4f, %.4f]\n', ...
    smallerRegion(1,1), smallerRegion(1,2), ...
    smallerRegion(2,1), smallerRegion(2,2), ...
    smallerRegion(3,1), smallerRegion(3,2));

fprintf('\nbiggerStates 数量：%d\n', length(sets.biggerStates));
fprintf('smallerStates 数量：%d\n', length(sets.smallerStates));

%% 3. 检查 biggerRegion 中状态的控制器覆盖情况
fprintf('\n=== 检查 biggerRegion 控制器覆盖 ===\n');
controllersInBigger = kinv.controllers(sets.biggerStates);
nWithCtrl = sum(controllersInBigger ~= 0);
nWithoutCtrl = sum(controllersInBigger == 0);

fprintf('biggerRegion 中有控制器的状态：%d/%d (%.1f%%)\n', nWithCtrl, length(sets.biggerStates), 100*nWithCtrl/length(sets.biggerStates));
fprintf('biggerRegion 中没有控制器的状态：%d/%d (%.1f%%)\n', nWithoutCtrl, length(sets.biggerStates), 100*nWithoutCtrl/length(sets.biggerStates));

if nWithoutCtrl > 0
    fprintf('\n没有控制器的状态示例 (最多显示 10 个):\n');
    noCtrlIndices = find(controllersInBigger == 0);
    nShow = min(10, length(noCtrlIndices));
    for i = 1:nShow
        q = sets.biggerStates(noCtrlIndices(i));
        x_c = ss.stateToCoord(q);
        reachNom = kinv.reachSetNominal(q);
        reachRob = kinv.reachSetRobust(q);
        fprintf('  状态 %d: q=%d, x=[%.4f, %.4f, %.4f], reachNom=%d, reachRob=%d\n', ...
            i, q, x_c(1), x_c(2), x_c(3), reachNom, reachRob);
    end
end

%% 4. 测试特定初始状态
fprintf('\n=== 测试初始状态 ===\n');
x0 = [1; 1; 0.75];
q0_floor = ss.coordToState(x0, 0);
q0_ceil = ss.coordToState(x0, 1);

fprintf('初始状态 x0 = [%.4f, %.4f, %.4f]\n', x0(1), x0(2), x0(3));
fprintf('floor 离散化: q = %d\n', q0_floor);
fprintf('  controllers(q) = %d\n', kinv.controllers(q0_floor));
fprintf('  reachSetNominal(q) = %d\n', kinv.reachSetNominal(q0_floor));
fprintf('  reachSetRobust(q) = %d\n', kinv.reachSetRobust(q0_floor));

fprintf('ceil 离散化：q = %d\n', q0_ceil);
fprintf('  controllers(q) = %d\n', kinv.controllers(q0_ceil));
fprintf('  reachSetNominal(q) = %d\n', kinv.reachSetNominal(q0_ceil));
fprintf('  reachSetRobust(q) = %d\n', kinv.reachSetRobust(q0_ceil));

% 检查是否在 biggerRegion 内
inBigger = all(x0(1:2) >= biggerRegion(1:2,1)) && all(x0(1:2) <= biggerRegion(1:2,2));
inSmaller = all(x0(1:2) >= smallerRegion(1:2,1)) && all(x0(1:2) <= smallerRegion(1:2,2));
fprintf('\n是否在 biggerRegion 内：%s\n', mat2str(inBigger));
fprintf('是否在 smallerRegion 内：%s\n', mat2str(inSmaller));

%% 5. 绘制 biggerRegion和控制器覆盖情况 (theta=0 切片)
fprintf('\n=== 绘制控制器覆盖图 ===\n');

nGrid = 200;
[X1, X2] = meshgrid(linspace(ss.bound(1,1), ss.bound(1,2), nGrid), ...
                    linspace(ss.bound(2,1), ss.bound(2,2), nGrid));

% 采样控制器覆盖
ctrlMask = false(nGrid, nGrid);
for i = 1:nGrid
    for j = 1:nGrid
        x_test = [X1(i,j); X2(i,j); 0];  % theta=0
        q_test = ss.coordToState(x_test, 0);
        ctrlMask(i,j) = (kinv.controllers(q_test) ~= 0);
    end
end

figure('Name', 'biggerRegion 控制器覆盖 (theta=0)', 'Position', [100, 100, 600, 550]);
hold on;

% 绘制有控制器的区域
contourf(X1, X2, double(ctrlMask), [0.5, 1], 'FaceColor', [0.8, 0.9, 1], 'LineStyle', 'none');
h_ctrl = patch(nan, nan, [0.8, 0.9, 1], 'EdgeColor', 'none');

% 绘制 biggerRegion 边界
rectangle('Position', [biggerRegion(1,1), biggerRegion(2,1), ...
           biggerRegion(1,2)-biggerRegion(1,1), biggerRegion(2,2)-biggerRegion(2,1)], ...
           'EdgeColor', 'b', 'LineWidth', 2, 'HandleVisibility', 'off');
h_bigger = plot(nan, nan, 'b-', 'LineWidth', 2);

% 绘制 smallerRegion 边界
rectangle('Position', [smallerRegion(1,1), smallerRegion(2,1), ...
           smallerRegion(1,2)-smallerRegion(1,1), smallerRegion(2,2)-smallerRegion(2,1)], ...
           'EdgeColor', 'r', 'LineWidth', 2, 'LineStyle', '--', 'HandleVisibility', 'off');
h_smaller = plot(nan, nan, 'r--', 'LineWidth', 2);

% 标记初始状态
plot(x0(1), x0(2), 'ko', 'MarkerSize', 10, 'MarkerFaceColor', 'k');
text(x0(1)+0.1, x0(2)+0.1, 'x0', 'FontSize', 12, 'FontWeight', 'bold');

axis equal;
axis([ss.bound(1,1), ss.bound(1,2), ss.bound(2,1), ss.bound(2,2)]);
xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 12);
title(sprintf('biggerRegion 控制器覆盖 (theta=0)\n蓝色：有控制器，白色：无控制器，覆盖率：%.1f%%', ...
    100*nWithCtrl/length(sets.biggerStates)), 'FontSize', 13);

legend([h_ctrl, h_bigger, h_smaller], ...
    {'States with Controller', 'biggerRegion', 'smallerRegion'}, ...
    'Location', 'best');
grid on;
hold off;

%% 6. 总结
fprintf('\n=== 诊断结论 ===\n');
if nWithoutCtrl > 0
    fprintf('警告：biggerRegion 中有 %d 个状态没有控制器！\n', nWithoutCtrl);
    fprintf('这可能导致 KInvariant 算法未完全收敛。\n');
    fprintf('建议：\n');
    fprintf('  1. 增加 KInvariant 的最大迭代次数\n');
    fprintf('  2. 调整 shrinkRatioRegion 或 shrinkRatioConstraint 参数\n');
    fprintf('  3. 增大 biggerRegion 或减小 smallerRegion\n');
else
    fprintf('成功：biggerRegion 中所有状态都有控制器！\n');
end
