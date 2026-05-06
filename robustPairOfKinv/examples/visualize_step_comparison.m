%% 独轮车 K-Invariant Set 单步轨迹对比可视化
% 该脚本在指定仿真步处，对比名义预测轨迹与真实闭环轨迹:
%   Figure 1: 2D 视图 - 名义轨迹 vs 闭环轨迹
%   Figure 2: 3D 视图 - 名义轨迹 vs 闭环轨迹
%   Figure 3: 控制输入对比图
%
% 使用方法:
%   运行脚本后，会提示输入要查看的仿真步数 k
%   脚本将展示从第 k 步开始的名义预测轨迹和实际闭环轨迹
%
% 作者：Symbolic Control Toolbox

clear;
close all;
clc;
rng(10);  % 固定随机种子以保证可重复性

%% 1. 加载结果
fprintf('\n=== 加载结果 ===\n');
projectRoot = fileparts(fileparts(mfilename('fullpath')));
kinvFile = fullfile(projectRoot, 'results', 'kinv_unicycle.mat');

if ~exist(kinvFile, 'file')
    error('未找到结果文件：%s\n请先运行 compute_unicycle_kinv.m', kinvFile);
end

kinv = symctrl.KInvariant.load(kinvFile);
fprintf('结果已加载：%s\n', kinvFile);

%% 2. 从 kinv 中提取所有参数
% 状态空间信息
ss = kinv.stateSpace;
bound = ss.bound;

% 从 kinv 中获取五个集合和参数
sets = kinv.getSets();
biggerRegion = sets.biggerRegion;
smallerRegionOriginal = sets.smallerRegion;  % 保存原始的 smallerRegion
stateConstraint = sets.stateConstraint;

% 将 smallerRegion 的 x 和 y 维度在正负方向都扩大 0.08
expansionAmount = 0.00;
smallerRegion = smallerRegionOriginal;
smallerRegion(1,1) = smallerRegionOriginal(1,1) - expansionAmount;  % x1 负方向扩大
smallerRegion(1,2) = smallerRegionOriginal(1,2) + expansionAmount;  % x1 正方向扩大
smallerRegion(2,1) = smallerRegionOriginal(2,1) - expansionAmount;  % x2 负方向扩大
smallerRegion(2,2) = smallerRegionOriginal(2,2) + expansionAmount;  % x2 正方向扩大

% 系统模型参数
bound_w = kinv.sysModel.bound_w;
bound_u = kinv.sysModel.bound_u;  % 控制输入边界

fprintf('状态空间边界：x1 [%.2f, %.2f], x2 [%.2f, %.2f], theta [%.2f, %.2f]\n', ...
    bound(1,1), bound(1,2), bound(2,1), bound(2,2), bound(3,1), bound(3,2));
fprintf('biggerRegion: x1 [%.2f, %.2f], x2 [%.2f, %.2f]\n', ...
    biggerRegion(1,1), biggerRegion(1,2), biggerRegion(2,1), biggerRegion(2,2));
fprintf('smallerRegion: x1 [%.2f, %.2f], x2 [%.2f, %.2f]\n', ...
    smallerRegion(1,1), smallerRegion(1,2), smallerRegion(2,1), smallerRegion(2,2));

%% 3. 生成完整的闭环轨迹
% 初始状态
x0 = [1; 1; 0.75];
% x0 =[2.3635 ;1.9105;2.5];

% 验证初始状态有效性
q0 = ss.coordToState(x0, 0);
if kinv.controllers(q0) == 0
    error('初始状态不在联合可达集内！请选择其他状态。');
end

% 仿真参数
maxSteps = 20;
continueAfterReach = false;
noiseScale = 1.0;
useMaxDisturbance = true;
maxDisturbanceSign = 'positive';

% 定义扰动生成函数
wMax = abs(bound_w(:,2));
if ischar(maxDisturbanceSign)
    switch lower(maxDisturbanceSign)
        case 'positive'
            signs = ones(size(wMax));
        case 'negative'
            signs = -ones(size(wMax));
        case 'random'
            signs = 2*(rand(size(wMax)) > 0.5) - 1;
        otherwise
            error('未知的 maxDisturbanceSign 选项：%s', maxDisturbanceSign);
    end
elseif isvector(maxDisturbanceSign)
    signs = sign(maxDisturbanceSign(:));
else
    error('maxDisturbanceSign 必须是字符串或向量');
end
distFunc = @() signs .* wMax;

% 生成完整闭环轨迹
fprintf('生成完整闭环轨迹...\n');
trajClosedLoop.x = x0;
trajClosedLoop.u = [];
trajClosedLoop.success = false;
x_current = x0;
for step = 1:maxSteps
    u = kinv.getControl(x_current);
    if isempty(u)
        warning('闭环轨迹在步骤 %d 中断：状态不可达', step);
        break;
    end
    trajClosedLoop.u = [trajClosedLoop.u, u];
    
    w = distFunc();
    x_next = kinv.sysModel.stepWithDisturbance(x_current, u, w);
    x_next = ss.correctAngle(x_next);
    trajClosedLoop.x = [trajClosedLoop.x, x_next];
    x_current = x_next;
    
    if kinv.getStepsToTarget(x_current) == 0
        trajClosedLoop.success = true;
        if ~continueAfterReach
            break;
        end
    end
end

fprintf('闭环轨迹总步数：%d, 成功 = %s\n', size(trajClosedLoop.x, 2)-1, mat2str(trajClosedLoop.success));

%% 4. 用户输入要查看的仿真步
fprintf('\n=== 选择仿真步 ===\n');
fprintf('闭环轨迹范围：0 到 %d\n', size(trajClosedLoop.x, 2)-1);
k = input(sprintf('请输入要查看的仿真步 k (0-%d): ', size(trajClosedLoop.x, 2)-1));

% 验证输入
if ~isscalar(k) || k < 0 || k > size(trajClosedLoop.x, 2)-1 || floor(k) ~= k
    error('无效的步数输入！请输入 0 到 %d 之间的整数', size(trajClosedLoop.x, 2)-1);
end

fprintf('\n=== 分析第 %d 步 ===\n', k);

% 获取第 k 步的状态
x_k = trajClosedLoop.x(:, k+1);  % MATLAB 索引从 1 开始
fprintf('第 %d 步状态：x1=%.4f, x2=%.4f, theta=%.4f\n', k, x_k(1), x_k(2), x_k(3));
fprintf('第 %d 步名义可达步数：%d\n', k, kinv.getStepsToTarget(x_k));

%% 5. 从第 k 步生成名义轨迹（无扰动预测）
fprintf('\n生成从第 %d 步开始的名义轨迹...\n', k);
nominalStepsToTarget = kinv.getStepsToTarget(x_k);  % 使用名义可达步数
if nominalStepsToTarget > 0
    % 根据名义可达步数来仿真，而不是闭环轨迹的剩余步数
    trajNominalFromK = kinv.simulate(x_k, nominalStepsToTarget, false, [], false);
    fprintf('名义轨迹：%d 步，成功 = %s\n', size(trajNominalFromK.x, 2)-1, mat2str(trajNominalFromK.success));
else
    fprintf('第 %d 步已在目标区域（名义可达步数=0），无名义轨迹\n', k);
    trajNominalFromK.x = x_k;
    trajNominalFromK.u = [];
    trajNominalFromK.success = true;
end

%% 6. 提取从第 k 步开始的真实闭环轨迹
fprintf('提取从第 %d 步开始的真实闭环轨迹...\n', k);
trajRealFromK.x = trajClosedLoop.x(:, k+1:end);
if k < size(trajClosedLoop.u, 2)
    trajRealFromK.u = trajClosedLoop.u(:, k+1:end);
else
    trajRealFromK.u = [];
end
trajRealFromK.success = trajClosedLoop.success;
fprintf('真实轨迹：%d 步，成功 = %s\n', size(trajRealFromK.x, 2)-1, mat2str(trajRealFromK.success));

%% 7. 通过采样约束函数生成约束边界数据
nGrid = 200;
[X1, X2] = meshgrid(linspace(bound(1,1), bound(1,2), nGrid), ...
                    linspace(bound(2,1), bound(2,2), nGrid));

if ~isempty(stateConstraint)
    constraintMask = false(nGrid, nGrid);
    for i = 1:nGrid
        for j = 1:nGrid
            x_test = [X1(i,j); X2(i,j); 0];
            constraintMask(i,j) = stateConstraint(x_test);
        end
    end
    hasConstraint = true;
else
    hasConstraint = false;
end

%% ==================== Figure 1: 2D View - Nominal vs Real ====================
figure('Name', sprintf('Step %d: Nominal vs Real Trajectory (2D)', k), 'Position', [50, 100, 600, 550]);
hold on;

% 绘制背景约束
if hasConstraint
    contourf(X1, X2, double(constraintMask), [0.5, 1], 'FaceColor', [0.9, 0.9, 0.9], 'LineStyle', 'none');
    h_feas = patch(nan, nan, [0.9, 0.9, 0.9], 'EdgeColor', 'none');
    contour(X1, X2, double(constraintMask), [0.5, 0.5], 'r-', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    h_con = plot(nan, nan, 'r-', 'LineWidth', 1.5);
end

% 绘制区域
rectangle('Position', [biggerRegion(1,1), biggerRegion(2,1), ...
           biggerRegion(1,2)-biggerRegion(1,1), biggerRegion(2,2)-biggerRegion(2,1)], ...
           'EdgeColor', 'b', 'LineWidth', 2, 'HandleVisibility', 'off');
h_bigger = plot(nan, nan, 'b-', 'LineWidth', 2);

rectangle('Position', [smallerRegion(1,1), smallerRegion(2,1), ...
           smallerRegion(1,2)-smallerRegion(1,1), smallerRegion(2,2)-smallerRegion(2,1)], ...
           'EdgeColor', 'c', 'LineWidth', 2, 'LineStyle', '--', 'HandleVisibility', 'off');
h_smaller = plot(nan, nan, 'c--', 'LineWidth', 2);

% 绘制名义轨迹（从第 k 步开始的预测）
h_nom = plot(trajNominalFromK.x(1,:), trajNominalFromK.x(2,:), 'g-o', ...
    'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'g', 'DisplayName', 'Nominal Prediction');

% 在名义轨迹的每个点附近标注名义可达步数（不显示，但生成日志）
fprintf('\n=== 名义轨迹各点可达步数 ===\n');
for i = 1:size(trajNominalFromK.x, 2)
    x_pt = trajNominalFromK.x(:, i);
    stepsToTarget = kinv.getStepsToTarget(x_pt);
    fprintf('点 %d: x=[%.4f, %.4f, %.4f], 名义可达步数=%d\n', ...
        i, x_pt(1), x_pt(2), x_pt(3), stepsToTarget);
end

% 绘制真实轨迹（从第 k 步开始的实际闭环轨迹）
h_real = plot(trajRealFromK.x(1,:), trajRealFromK.x(2,:), 'r-s', ...
    'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'r', 'DisplayName', 'Real Closed-Loop');

% 特殊标记起点
plot(x_k(1), x_k(2), 'go', 'MarkerSize', 14, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');
text(x_k(1)+0.15, x_k(2)+0.15, 'Start', 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'k');

% 特殊标记终点（如果到达目标）
if trajRealFromK.success || size(trajRealFromK.x, 2) > 1
    x_end = trajRealFromK.x(:, end);
    plot(x_end(1), x_end(2), 'rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
    text(x_end(1)+0.15, x_end(2)-0.2, 'End', 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'r');
end

% 标注名义轨迹终点
if size(trajNominalFromK.x, 2) > 1
    x_nom_end = trajNominalFromK.x(:, end);
    plot(x_nom_end(1), x_nom_end(2), 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');
    text(x_nom_end(1)+0.1, x_nom_end(2)-0.15, 'Nominal End', 'FontSize', 8, 'Color', 'g');
end

% 标注真实轨迹终点
if size(trajRealFromK.x, 2) > 1
    x_real_end = trajRealFromK.x(:, end);
    plot(x_real_end(1), x_real_end(2), 'rs', 'MarkerSize', 10, 'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
    text(x_real_end(1)+0.1, x_real_end(2)-0.15, 'Real End', 'FontSize', 8, 'Color', 'r');
end

axis equal;
axis([bound(1,1), bound(1,2), bound(2,1), bound(2,2)]);
xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 12);
title(sprintf('Step %d: Nominal Prediction vs Real Closed-Loop Trajectory', k), 'FontSize', 13);

% 图例
if hasConstraint
    legend([h_feas, h_con, h_bigger, h_smaller, h_nom, h_real], ...
        {'Feasible Region', 'State Constraint', 'Bigger Region', 'Smaller Region', ...
         'Nominal Prediction', 'Real Closed-Loop'}, ...
        'Location', 'best');
else
    legend([h_bigger, h_smaller, h_nom, h_real], ...
        {'Bigger Region', 'Smaller Region', 'Nominal Prediction', 'Real Closed-Loop'}, ...
        'Location', 'best');
end
grid on;
hold off;

%% ==================== Figure 2: 3D View - Nominal vs Real ====================
figure('Name', sprintf('Step %d: Nominal vs Real Trajectory (3D)', k), 'Position', [700, 100, 700, 550]);
hold on;

% 绘制名义可达集
h_reach = symctrl.visualization.plotReachSet(kinv, 'Type', 'nominal', 'FaceColor', 'blue', 'FaceAlpha', 0.2);

% 绘制区域
h_smaller3d = symctrl.visualization.plotCuboid(smallerRegion, 'c', 0.15);
h_bigger3d = symctrl.visualization.plotCuboid(biggerRegion, 'b', 0.1);
h_bound = symctrl.visualization.plotCuboid(ss.bound, 'k', 0.03);

% 绘制 3D 约束切片
if hasConstraint
    thetaSlices = [0, pi, -pi];
    for i = 1:length(thetaSlices)
        theta = thetaSlices(i);
        constraintSlice = false(nGrid, nGrid);
        for ii = 1:nGrid
            for jj = 1:nGrid
                x_test = [X1(ii,jj); X2(ii,jj); theta];
                constraintSlice(ii,jj) = stateConstraint(x_test);
            end
        end
        
        C_con = contourc(linspace(bound(1,1), bound(1,2), nGrid), ...
                         linspace(bound(2,1), bound(2,2), nGrid), ...
                         double(constraintSlice), [0.5, 0.5]);
        
        idx = 1;
        while idx < size(C_con, 2)
            nPoints = C_con(2, idx);
            x_con = C_con(1, idx+1:idx+nPoints);
            y_con = C_con(2, idx+1:idx+nPoints);
            z_con = theta * ones(size(x_con));
            plot3(x_con, y_con, z_con, '-', 'Color', [0.8,0,0,0.6], 'LineWidth', 1.5, 'HandleVisibility', 'off');
            idx = idx + nPoints + 1;
        end
    end
    h_con3d = plot3(nan, nan, nan, '-', 'Color', [0.8,0,0,0.6], 'LineWidth', 1.5);
end

% 绘制 3D 名义轨迹
h_nom3d = plot3(trajNominalFromK.x(1,:), trajNominalFromK.x(2,:), trajNominalFromK.x(3,:), ...
    'g-o', 'LineWidth', 2, 'MarkerSize', 5, 'MarkerFaceColor', 'g', 'DisplayName', 'Nominal Prediction');

% 在名义轨迹的每个点附近标注名义可达步数（3D 视图，不显示，但生成日志）
for i = 1:size(trajNominalFromK.x, 2)
    x_pt = trajNominalFromK.x(:, i);
    stepsToTarget = kinv.getStepsToTarget(x_pt);
    % 不绘制文字，已在上面打印日志
end

% 绘制 3D 真实轨迹
h_real3d = plot3(trajRealFromK.x(1,:), trajRealFromK.x(2,:), trajRealFromK.x(3,:), ...
    'r-s', 'LineWidth', 2, 'MarkerSize', 5, 'MarkerFaceColor', 'r', 'DisplayName', 'Real Closed-Loop');

% 特殊标记起点
plot3(x_k(1), x_k(2), x_k(3), 'go', 'MarkerSize', 14, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');
text(x_k(1)+0.2, x_k(2)+0.2, x_k(3)+0.1, 'Start', 'FontSize', 10, 'FontWeight', 'bold');

% 特殊标记终点（如果到达目标）
if trajRealFromK.success || size(trajRealFromK.x, 2) > 1
    x_end = trajRealFromK.x(:, end);
    plot3(x_end(1), x_end(2), x_end(3), 'rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
    text(x_end(1)+0.15, x_end(2)-0.2, x_end(3)+0.1, 'End', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'r');
end

daspect([1, 1, 1]);
view([30, 16]);
axis([ss.lb(1)-0.5, ss.ub(1)+0.5, ss.lb(2)-0.5, ss.ub(2)+0.5, ss.lb(3)-0.2, ss.ub(3)+0.2]);
xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 12);
zlabel('$\theta$', 'Interpreter', 'latex', 'FontSize', 12);
grid on;
camlight headlight;
lighting gouraud;
title(sprintf('Step %d: Nominal vs Real Trajectory (3D)', k), 'FontSize', 14);

if hasConstraint
    legend([h_reach, h_smaller3d, h_bigger3d, h_bound, h_con3d, h_nom3d, h_real3d], ...
        {'Nominal Reachable Set', 'Smaller Region', 'Bigger Region', 'State Boundary', ...
         'State Constraint', 'Nominal Prediction', 'Real Closed-Loop'}, 'Location', 'best');
else
    legend([h_reach, h_smaller3d, h_bigger3d, h_bound, h_nom3d, h_real3d], ...
        {'Nominal Reachable Set', 'Smaller Region', 'Bigger Region', 'State Boundary', ...
         'Nominal Prediction', 'Real Closed-Loop'}, 'Location', 'best');
end
hold off;

%% ==================== Figure 3: Control Input Comparison ====================
% figure('Name', sprintf('Step %d: Control Input Comparison', k), 'Position', [100, 50, 800, 500]);
%
% nSteps_nom = size(trajNominalFromK.u, 2);
% nSteps_real = size(trajRealFromK.u, 2);
% nSteps_max = max(nSteps_nom, nSteps_real);
%
% if nSteps_max > 0
%     subplot(2, 1, 1);
%     hold on;
%     
%     if exist('bound_u', 'var') && ~isempty(bound_u)
%         yline(bound_u(1,1), 'r--', 'LineWidth', 1.5, 'DisplayName', 'v_{min}');
%         yline(bound_u(1,2), 'r--', 'LineWidth', 1.5, 'DisplayName', 'v_{max}');
%     end
%     
%     if nSteps_nom > 0
%         stairs(0:nSteps_nom, [trajNominalFromK.u(1,:), trajNominalFromK.u(1,end)], ...
%             'g-', 'LineWidth', 2, 'DisplayName', 'Nominal Prediction');
%     end
%     if nSteps_real > 0
%         stairs(0:nSteps_real, [trajRealFromK.u(1,:), trajRealFromK.u(1,end)], ...
%             'r--', 'LineWidth', 2, 'DisplayName', 'Real Closed-Loop');
%     end
%     
%     xlabel('Time step k (relative to current step)', 'FontSize', 11);
%     ylabel('Linear velocity v', 'FontSize', 11);
%     title(sprintf('Control Input Comparison at Step %d (Nominal: %d steps, Real: %d steps)', ...
%         k, nSteps_nom, nSteps_real), 'FontSize', 12);
%     legend('Location', 'best');
%     grid on;
%     xlim([-0.1, max(nSteps_nom, nSteps_real)]);
%     set(gca, 'XTick', 0:max(nSteps_nom, nSteps_real));
%     hold off;
%     
%     subplot(2, 1, 2);
%     hold on;
%     
%     if exist('bound_u', 'var') && ~isempty(bound_u)
%         yline(bound_u(2,1), 'r--', 'LineWidth', 1.5, 'DisplayName', '\omega_{min}');
%         yline(bound_u(2,2), 'r--', 'LineWidth', 1.5, 'DisplayName', '\omega_{max}');
%     end
%     
%     if nSteps_nom > 0
%         stairs(0:nSteps_nom, [trajNominalFromK.u(2,:), trajNominalFromK.u(2,end)], ...
%             'g-', 'LineWidth', 2, 'DisplayName', 'Nominal Prediction');
%     end
%     if nSteps_real > 0
%         stairs(0:nSteps_real, [trajRealFromK.u(2,:), trajRealFromK.u(2,end)], ...
%             'b--', 'LineWidth', 2, 'DisplayName', 'Real Closed-Loop');
%     end
%     
%     xlabel('Time step k (relative to current step)', 'FontSize', 11);
%     ylabel('Angular velocity \omega', 'FontSize', 11);
%     title(sprintf('Control Input Comparison at Step %d (Nominal: %d steps, Real: %d steps)', ...
%         k, nSteps_nom, nSteps_real), 'FontSize', 12);
%     legend('Location', 'best');
%     grid on;
%     xlim([-0.1, max(nSteps_nom, nSteps_real)]);
%     set(gca, 'XTick', 0:max(nSteps_nom, nSteps_real));
%     hold off;
% else
%     text(0.5, 0.5, '无控制输入数据 (已在目标区域)', 'HorizontalAlignment', 'center', 'FontSize', 14);
% end

%% 保存图片为矢量格式 (PDF)
resultsDir = fullfile(projectRoot, 'results');
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

timestamp = datestr(now, 'yyyymmdd_HHMMSS');
fig1 = figure(1);
exportgraphics(fig1, fullfile(resultsDir, sprintf('Step%d_Nominal_vs_Real_2D_%s.pdf', k, timestamp)), 'ContentType', 'vector');
fprintf('Figure 1 已保存：%s\n', fullfile(resultsDir, sprintf('Step%d_Nominal_vs_Real_2D_%s.pdf', k, timestamp)));

fig2 = figure(2);
set(fig2, 'Renderer', 'painters');
print(fig2, fullfile(resultsDir, sprintf('Step%d_Nominal_vs_Real_3D_%s.pdf', k, timestamp)), '-dpdf');
fprintf('Figure 2 已保存：%s\n', fullfile(resultsDir, sprintf('Step%d_Nominal_vs_Real_3D_%s.pdf', k, timestamp)));

% Figure 3 已注释，不保存
% fig3 = figure(3);
% exportgraphics(fig3, fullfile(resultsDir, sprintf('Step%d_Control_Input_%s.pdf', k, timestamp)), 'ContentType', 'vector');
% fprintf('Figure 3 已保存：%s\n', fullfile(resultsDir, sprintf('Step%d_Control_Input_%s.pdf', k, timestamp)));

%% 总结
fprintf('\n=== 分析完成 ===\n');
fprintf('仿真步 k=%d:\n', k);
fprintf('  状态：x1=%.4f, x2=%.4f, theta=%.4f\n', x_k(1), x_k(2), x_k(3));
fprintf('  名义可达步数：%d\n', kinv.getStepsToTarget(x_k));
fprintf('  名义预测轨迹：%d 步\n', size(trajNominalFromK.x, 2)-1);
fprintf('  真实闭环轨迹：%d 步\n', size(trajRealFromK.x, 2)-1);
fprintf('Figure 1: 2D 对比图\n');
fprintf('Figure 2: 3D 对比图\n');
fprintf('Figure 3: 控制输入对比图\n');
