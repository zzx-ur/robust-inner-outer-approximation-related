%% 独轮车 K-Invariant Set 闭环轨迹可视化
% 该脚本展示闭环控制下的轨迹行为:
%   Figure 2: 3D 视图 - 状态边界、可达集、闭环轨迹
%   Figure 3: 控制输入对比 - 开环 vs 闭环
%   Figure 4: 2D 视图 - 闭环轨迹与名义可达步数标注
%
% 所有数据均从 kinv 对象中提取，无硬编码参数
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
smallerRegion = sets.smallerRegion;
stateConstraint = sets.stateConstraint;

% 系统模型参数
bound_w = kinv.sysModel.bound_w;
bound_u = kinv.sysModel.bound_u;  % 控制输入边界

fprintf('状态空间边界：x1 [%.2f, %.2f], x2 [%.2f, %.2f], theta [%.2f, %.2f]\n', ...
    bound(1,1), bound(1,2), bound(2,1), bound(2,2), bound(3,1), bound(3,2));
fprintf('biggerRegion: x1 [%.2f, %.2f], x2 [%.2f, %.2f]\n', ...
    biggerRegion(1,1), biggerRegion(1,2), biggerRegion(2,1), biggerRegion(2,2));
fprintf('smallerRegion: x1 [%.2f, %.2f], x2 [%.2f, %.2f]\n', ...
    smallerRegion(1,1), smallerRegion(1,2), smallerRegion(2,1), smallerRegion(2,2));

%% 3. 仿真参数
% 初始状态 (应在可达集内)
 x0 = [1; 1; 0.75];
%  x0 =[2.3635 ;1.9105;2.5];

% 验证初始状态有效性
q0 = ss.coordToState(x0, 1);
if kinv.controllers(q0) == 0
    error('初始状态不在联合可达集内！请选择其他状态。');
end
if kinv.reachSetNominal(q0) == 0
    warning('初始状态已在 smallerRegion 内 (0 步到达目标)。轨迹将为空。');
end
fprintf('初始状态：[%.2f, %.2f, %.2f], 名义可达步数：%d\n', ...
    x0(1), x0(2), x0(3), kinv.reachSetNominal(q0));

% 噪声强度系数 (0 = 无噪声，1 = 完整扰动边界)
noiseScale = 1.0;

% 最大仿真步数
maxSteps = 20;

% 到达目标后是否继续仿真
continueAfterReach = false;  % true=到达后继续运行，false=到达即停止

% 扰动模式选项
useMaxDisturbance = true;  % true=始终使用最大扰动，false=随机扰动

% 最大扰动方向设置 (仅当 useMaxDisturbance=true 时有效)
maxDisturbanceSign = 'positive';  % 这里设置扰动方向

fprintf('噪声强度：%.2f\n', noiseScale);
fprintf('到达目标后继续仿真：%s\n', mat2str(continueAfterReach));
fprintf('使用最大扰动：%s\n', mat2str(useMaxDisturbance));
if useMaxDisturbance
    if ischar(maxDisturbanceSign)
        fprintf('最大扰动方向：%s\n', maxDisturbanceSign);
    else
        fprintf('最大扰动方向：custom [%s]\n', num2str(maxDisturbanceSign'));
    end
end

% 定义扰动生成函数
if useMaxDisturbance
    % 始终使用最大扰动，方向由 maxDisturbanceSign 决定
    wMax = abs(bound_w(:,2));  % 各维度的最大绝对值
    
    if ischar(maxDisturbanceSign)
        switch lower(maxDisturbanceSign)
            case 'positive'
                signs = ones(size(wMax));
                fprintf('扰动模式：MAX-POSITIVE (全正向最大扰动)\n');
            case 'negative'
                signs = -ones(size(wMax));
                fprintf('扰动模式：MAX-NEGATIVE (全负向最大扰动)\n');
            case 'random'
                signs = 2*(rand(size(wMax)) > 0.5) - 1;  % 随机生成 +1 或 -1
                fprintf('扰动模式：MAX-RANDOM (随机方向最大扰动)\n');
            otherwise
                error('未知的 maxDisturbanceSign 选项：%s', maxDisturbanceSign);
        end
    elseif isvector(maxDisturbanceSign)
        signs = sign(maxDisturbanceSign(:));
        fprintf('扰动模式：MAX-CUSTOM (自定义方向最大扰动)\n');
    else
        error('maxDisturbanceSign 必须是字符串或向量');
    end
    
    distFunc = @() signs .* wMax;
else
    % 随机扰动
    distFunc = @() noiseScale * (bound_w(:,1) + (bound_w(:,2) - bound_w(:,1)) .* rand(size(bound_w, 1), 1));
    fprintf('扰动模式：RANDOM (随机扰动)\n');
end

%% 4. 仿真轨迹
% 名义轨迹 (无扰动)
fprintf('仿真名义轨迹...\n');
trajNominal = kinv.simulate(x0, maxSteps, false, [], continueAfterReach);

% 扰动轨迹：使用名义轨迹的控制输入，然后添加扰动
fprintf('仿真扰动轨迹（使用名义控制输入 + 扰动）...\n');
if ~isempty(trajNominal.u) && size(trajNominal.u, 2) > 0
    trajNoisy = kinv.simulateWithInput(x0, trajNominal.u, maxSteps, true, distFunc, continueAfterReach);
else
    fprintf('名义轨迹无控制输入，扰动轨迹也将为空\n');
    trajNoisy.x = trajNominal.x;
    trajNoisy.u = trajNominal.u;
    trajNoisy.success = trajNominal.success;
end

% 闭环轨迹：每步加扰动，然后根据新状态重新查找控制器
fprintf('仿真闭环轨迹（每步加扰动 + 重新查找控制器）...\n');
trajClosedLoop.x = x0;
trajClosedLoop.u = [];
trajClosedLoop.success = false;
x_current = x0;
for step = 1:maxSteps
    % 根据当前状态查找控制器
    u = kinv.getControl(x_current);
    if isempty(u)
        warning('闭环轨迹在步骤 %d 中断：状态不可达', step);
        break;
    end
    trajClosedLoop.u = [trajClosedLoop.u, u];
    
    % 加扰动执行状态转移
    w = distFunc();
    fprintf('步骤 %2d: 扰动 w = [%.6f, %.6f, %.6f]\n', step, w(1), w(2), w(3));
    x_next = kinv.sysModel.stepWithDisturbance(x_current, u, w);
    x_next = ss.correctAngle(x_next);
    trajClosedLoop.x = [trajClosedLoop.x, x_next];
    x_current = x_next;
    
    % 检查是否到达目标
    if kinv.getStepsToTarget(x_current) == 0
        trajClosedLoop.success = true;
        if ~continueAfterReach
            break;
        end
    end
end

fprintf('名义轨迹：%d 步，成功 = %s\n', size(trajNominal.x, 2)-1, mat2str(trajNominal.success));
fprintf('扰动轨迹：%d 步，成功 = %s\n', size(trajNoisy.x, 2)-1, mat2str(trajNoisy.success));
fprintf('闭环轨迹：%d 步，成功 = %s\n', size(trajClosedLoop.x, 2)-1, mat2str(trajClosedLoop.success));

%% 打印控制输入
fprintf('\n=== 名义轨迹控制输入 ===\n');
if ~isempty(trajNominal.u)
    for i = 1:size(trajNominal.u, 2)
        fprintf('步骤 %2d: u = [%.4f, %.4f]\n', i-1, trajNominal.u(1,i), trajNominal.u(2,i));
    end
else
    fprintf('无控制输入 (初始状态已在目标区域内)\n');
end

fprintf('\n=== 闭环轨迹控制输入 ===\n');
if ~isempty(trajClosedLoop.u)
    for i = 1:size(trajClosedLoop.u, 2)
        fprintf('步骤 %2d: u = [%.4f, %.4f]\n', i-1, trajClosedLoop.u(1,i), trajClosedLoop.u(2,i));
    end
else
    fprintf('无控制输入 (初始状态已在目标区域内)\n');
end

%% 5. 通过采样约束函数生成约束边界数据
% 创建网格用于采样约束函数
nGrid = 200;
[X1, X2] = meshgrid(linspace(bound(1,1), bound(1,2), nGrid), ...
                    linspace(bound(2,1), bound(2,2), nGrid));

% 采样 stateConstraint 和 shrunkConstraint
if ~isempty(stateConstraint)
    constraintMask = false(nGrid, nGrid);
    for i = 1:nGrid
        for j = 1:nGrid
            x_test = [X1(i,j); X2(i,j); 0];  % theta=0 切片
            constraintMask(i,j) = stateConstraint(x_test);
        end
    end
    hasConstraint = true;
else
    hasConstraint = false;
end

%% ==================== Figure 2: 3D View with Closed-Loop Trajectory ====================
figure('Name', 'K-Invariant Set - 3D View (Closed-Loop)', 'Position', [700, 100, 700, 550]);
hold on;

% 绘制名义可达集
h_reach = symctrl.visualization.plotReachSet(kinv, 'Type', 'nominal', 'FaceColor', 'blue', 'FaceAlpha', 0.2);

% 绘制 smallerRegion
h_smaller3d = symctrl.visualization.plotCuboid(smallerRegion, 'c', 0.15);

% 绘制 biggerRegion
h_bigger3d = symctrl.visualization.plotCuboid(biggerRegion, 'b', 0.1);

% 绘制状态边界
h_bound = symctrl.visualization.plotCuboid(ss.bound, 'k', 0.03);

% 在 theta = 0, pi, -pi 切片绘制 3D 约束边界
if hasConstraint
    thetaSlices = [0, pi, -pi];
    sliceLabels = {'\theta=0', '\theta=\pi', '\theta=-\pi'};
    
    for i = 1:length(thetaSlices)
        theta = thetaSlices(i);
        
        % 为每个 theta 切片采样约束
        constraintSlice = false(nGrid, nGrid);
        for ii = 1:nGrid
            for jj = 1:nGrid
                x_test = [X1(ii,jj); X2(ii,jj); theta];
                constraintSlice(ii,jj) = stateConstraint(x_test);
            end
        end
        
        % 提取轮廓线并绘制 3D
        C_con = contourc(linspace(bound(1,1), bound(1,2), nGrid), ...
                         linspace(bound(2,1), bound(2,2), nGrid), ...
                         double(constraintSlice), [0.5, 0.5]);
        
        % 解析轮廓数据并绘制 - stateConstraint (实线)
        idx = 1;
        while idx < size(C_con, 2)
            nPoints = C_con(2, idx);
            x_con = C_con(1, idx+1:idx+nPoints);
            y_con = C_con(2, idx+1:idx+nPoints);
            z_con = theta * ones(size(x_con));
            plot3(x_con, y_con, z_con, '-', 'Color', [0.8,0,0,0.6], 'LineWidth', 1.5, 'HandleVisibility', 'off');
            idx = idx + nPoints + 1;
        end
        
        % 标签
        text(ss.ub(1)-0.5, ss.ub(2)-0.3, theta, sliceLabels{i}, 'FontSize', 13, 'Color', 'k', 'HandleVisibility', 'off');
    end
    
    % 图例虚拟句柄
    h_con3d = plot3(nan, nan, nan, '-', 'Color', [0.8,0,0,0.6], 'LineWidth', 1.5);
end

% 绘制 3D 闭环轨迹
h_closed3d = plot3(trajClosedLoop.x(1,:), trajClosedLoop.x(2,:), trajClosedLoop.x(3,:), ...
    'k-o', 'LineWidth', 2, 'MarkerSize', 5, 'MarkerFaceColor', 'k');

% 标记起点
plot3(x0(1), x0(2), x0(3), 'go', 'MarkerSize', 12, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');

% 标记终点（如果到达目标）
if trajClosedLoop.success
    x_end = trajClosedLoop.x(:, end);
    plot3(x_end(1), x_end(2), x_end(3), 'rs', 'MarkerSize', 12, 'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
end

% 设置坐标轴
daspect([1, 1, 1]);
view([30, 16]);
axis([ss.lb(1)-0.5, ss.ub(1)+0.5, ss.lb(2)-0.5, ss.ub(2)+0.5, ss.lb(3)-0.2, ss.ub(3)+0.2]);
xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 12);
zlabel('$\theta$', 'Interpreter', 'latex', 'FontSize', 12);
grid on;

% 添加光照
camlight headlight;
lighting gouraud;

title(sprintf('3D View: Closed-Loop Trajectory (Total: %d steps)', size(trajClosedLoop.x, 2)-1), 'FontSize', 18);

% 构建图例
if hasConstraint
    legend([h_reach, h_smaller3d, h_bigger3d, h_bound, h_con3d, h_closed3d], ...
        {'Nominal Reachable Set', 'Smaller Region', 'Bigger Region', 'State Boundary', ...
         'State Constraint', 'Closed-Loop Trajectory'}, 'Location', 'best');
else
    legend([h_reach, h_smaller3d, h_bigger3d, h_bound, h_closed3d], ...
        {'Nominal Reachable Set', 'Smaller Region', 'Bigger Region', 'State Boundary', ...
         'Closed-Loop Trajectory'}, 'Location', 'best');
end
hold off;

%% ==================== Figure 3: Control Input Comparison ====================
% figure('Name', 'Control Input Comparison - Open-loop vs Closed-loop', 'Position', [100, 50, 800, 500]);
%
% % 确定最大步数
% nSteps_nom = size(trajNominal.u, 2);
% nSteps_cl = size(trajClosedLoop.u, 2);
% nSteps_max = max(nSteps_nom, nSteps_cl);
%
% if nSteps_max > 0
%     % Subplot 1: Linear velocity v comparison
%     subplot(2, 1, 1);
%     hold on;
%     
%     % 画出控制输入约束边界（红色虚线）
%     if exist('bound_u', 'var') && ~isempty(bound_u)
%         yline(bound_u(1,1), 'r--', 'LineWidth', 1.5, 'DisplayName', 'v_{min}');
%         yline(bound_u(1,2), 'r--', 'LineWidth', 1.5, 'DisplayName', 'v_{max}');
%     end
%     
%     if nSteps_nom > 0
%         stairs(0:nSteps_nom, [trajNominal.u(1,:), trajNominal.u(1,end)], 'g-', 'LineWidth', 2, 'DisplayName', 'Open-loop nominal trajectory predicted at t=0');
%     end
%     if nSteps_cl > 0
%         stairs(0:nSteps_cl, [trajClosedLoop.u(1,:), trajClosedLoop.u(1,end)], 'b--', 'LineWidth', 2, 'DisplayName', 'Closed-Loop');
%     end
%     xlabel('Time step k', 'FontSize', 11);
%     ylabel('Linear velocity v', 'FontSize', 11);
%     title(sprintf('Control Input Comparison - Linear Velocity v (Open-loop: %d steps, Closed-loop: %d steps)', nSteps_nom, nSteps_cl), 'FontSize', 12);
%     legend('Location', 'best');
%     grid on;
%     xlim([-0.1, max(nSteps_nom, nSteps_cl)]);
%     set(gca, 'XTick', 0:max(nSteps_nom, nSteps_cl));
%     hold off;
%     
%     % Subplot 2: Angular velocity omega comparison
%     subplot(2, 1, 2);
%     hold on;
%     
%     % 画出控制输入约束边界（红色虚线）
%     if exist('bound_u', 'var') && ~isempty(bound_u)
%         yline(bound_u(2,1), 'r--', 'LineWidth', 1.5, 'DisplayName', '\omega_{min}');
%         yline(bound_u(2,2), 'r--', 'LineWidth', 1.5, 'DisplayName', '\omega_{max}');
%     end
%     
%     if nSteps_nom > 0
%         stairs(0:nSteps_nom, [trajNominal.u(2,:), trajNominal.u(2,end)], 'g-', 'LineWidth', 2, 'DisplayName', 'Open-loop nominal trajectory predicted at t=0');
%     end
%     if nSteps_cl > 0
%         stairs(0:nSteps_cl, [trajClosedLoop.u(2,:), trajClosedLoop.u(2,end)], 'b--', 'LineWidth', 2, 'DisplayName', 'Closed-Loop');
%     end
%     xlabel('Time step k', 'FontSize', 11);
%     ylabel('Angular velocity \omega', 'FontSize', 11);
%     title(sprintf('Control Input Comparison - Angular Velocity \omega (Open-loop: %d steps, Closed-loop: %d steps)', nSteps_nom, nSteps_cl), 'FontSize', 12);
%     legend('Location', 'best');
%     grid on;
%     xlim([-0.1, max(nSteps_nom, nSteps_cl)]);
%     set(gca, 'XTick', 0:max(nSteps_nom, nSteps_cl));
%     hold off;
% else
%     text(0.5, 0.5, '无控制输入数据', 'HorizontalAlignment', 'center', 'FontSize', 14);
% end

%% ==================== Figure 4: 2D Closed-Loop Trajectory with Steps ====================
fig4_handle = figure('Name', 'Closed-Loop Trajectory with Reachability Steps', 'Position', [150, 50, 600, 550]);
hold on;

% 绘制可行域 (与 visualize_unicycle_kinv.m 图 1 相同)
if hasConstraint
    contourf(X1, X2, double(constraintMask), [0.5, 1], 'FaceColor', [0.9, 0.9, 0.9], 'LineStyle', 'none');
    h4_feas = patch(nan, nan, [0.9, 0.9, 0.9], 'EdgeColor', 'none');
    contour(X1, X2, double(constraintMask), [0.5, 0.5], 'r-', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    h4_con = plot(nan, nan, 'r-', 'LineWidth', 1.5);
end

% 绘制 biggerRegion
rectangle('Position', [biggerRegion(1,1), biggerRegion(2,1), ...
           biggerRegion(1,2)-biggerRegion(1,1), biggerRegion(2,2)-biggerRegion(2,1)], ...
           'EdgeColor', 'b', 'LineWidth', 2, 'HandleVisibility', 'off');
h4_bigger = plot(nan, nan, 'b-', 'LineWidth', 2);

% 绘制 smallerRegion
rectangle('Position', [smallerRegion(1,1), smallerRegion(2,1), ...
           smallerRegion(1,2)-smallerRegion(1,1), smallerRegion(2,2)-smallerRegion(2,1)], ...
           'EdgeColor', 'c', 'LineWidth', 2, 'LineStyle', '--', 'HandleVisibility', 'off');
h4_smaller = plot(nan, nan, 'c--', 'LineWidth', 2);

% 绘制闭环轨迹
h4_traj = plot(trajClosedLoop.x(1,:), trajClosedLoop.x(2,:), 'k-o', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'k');

% 在每个轨迹点附近标注名义可达步数（不显示，但生成日志）
fprintf('\n=== 闭环轨迹各点可达步数 ===\n');
for i = 1:size(trajClosedLoop.x, 2)
    x_pt = trajClosedLoop.x(:, i);
    q = ss.coordToState(x_pt, 0);
    stepsNominal = kinv.reachSetNominal(q);
    stepsRobust = kinv.reachSetRobust(q);
    fprintf('点 %d: x=[%.4f, %.4f, %.4f], 名义可达步数=%d, 鲁棒可达步数=%d\n', ...
        i, x_pt(1), x_pt(2), x_pt(3), stepsNominal, stepsRobust);
end

% 特殊标记起点
plot(x0(1), x0(2), 'go', 'MarkerSize', 14, 'MarkerFaceColor', 'g', 'HandleVisibility', 'off');

% 特殊标记终点（如果到达目标）
if trajClosedLoop.success
    x_end = trajClosedLoop.x(:, end);
    plot(x_end(1), x_end(2), 'rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
end

axis equal;
axis([bound(1,1), bound(1,2), bound(2,1), bound(2,2)]);
xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 12);
title(sprintf('Closed-Loop Trajectory with Nominal Reachability Steps (Total: %d steps)', size(trajClosedLoop.x, 2)-1), 'FontSize', 13);

% 构建图例
if hasConstraint
    legend([h4_feas, h4_con, h4_bigger, h4_smaller, h4_traj], ...
        {'Feasible Region', 'State Constraint', 'Bigger Region', 'Smaller Region', 'Closed-Loop Trajectory'}, ...
        'Location', 'best');
else
    legend([h4_bigger, h4_smaller, h4_traj], ...
        {'Bigger Region', 'Smaller Region', 'Closed-Loop Trajectory'}, ...
        'Location', 'best');
end
grid on;
hold off;

%% 保存图片为矢量格式 (PDF)
resultsDir = fullfile(projectRoot, 'results');
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

fig2 = figure(2);
% 优化 3D 图形以减小 PDF 文件大小：文字线条用矢量 (高清)，曲面网格自动光栅化 (低分辨率)
set(fig2, 'Renderer', 'painters');  % 使用 painters 渲染器实现混合渲染
print(fig2, fullfile(resultsDir, 'Closed-Loop 3D View.pdf'), '-dpdf');
fprintf('Figure 2 已保存：Closed-Loop 3D View.pdf\n');

% Figure 3 已注释，不保存
% fig3 = figure(3);
% exportgraphics(fig3, fullfile(resultsDir, 'Closed-Loop Control Input Comparison.pdf'), 'ContentType', 'vector');
% fprintf('Figure 3 已保存：Closed-Loop Control Input Comparison.pdf\n');

% 使用 fig4_handle 保存 Figure 4
exportgraphics(fig4_handle, fullfile(resultsDir, 'Closed-Loop Trajectory with Steps.pdf'), 'ContentType', 'vector');
fprintf('Figure 4 已保存：Closed-Loop Trajectory with Steps.pdf\n');

%% 总结
fprintf('\n=== 可视化完成 ===\n');
fprintf('Figure 2: 3D 视图 - 可达集与闭环轨迹\n');
fprintf('Figure 3: 控制输入对比 - Open-loop vs Closed-Loop\n');
fprintf('Figure 4: 2D 视图 - 闭环轨迹与名义可达步数标注\n');
