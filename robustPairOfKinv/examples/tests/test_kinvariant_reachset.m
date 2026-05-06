% test_kinvariant_reachset.m - K-不变集可达性分析测试脚本
%
% 该脚本验证鲁棒可达集与名义可达集的关系:
% reachSetRobust(i) <= reachSetNominal(i) 对所有状态 i 成立
%
% 理论依据:
%   鲁棒可达集考虑扰动，条件更严格，因此步数应该更多或相等
%   即：reachSetRobust(i) >= reachSetNominal(i)
%   (注意：这里比较的是到达目标所需的步数，不是集合大小)

clear; clc; close all;

%% 1. 加载 KInvariant 对象
fprintf('===== 加载 K-Invariant 数据 =====\n');
% 使用 fileparts 获取项目根目录（从脚本路径向上两级）
scriptDir = fileparts(mfilename('fullpath'));  % examples/tests
projectRoot = fileparts(scriptDir);             % examples
projectRoot = fileparts(projectRoot);           % 项目根目录
kinv = symctrl.KInvariant.load(fullfile(projectRoot, 'results', 'kinv_unicycle.mat'));

%% 2. 提取可达集数据
fprintf('\n===== 提取可达集数据 =====\n');
reachRobust = kinv.reachSetRobust;      % 鲁棒可达集 [n_states x 1]
reachNominal = kinv.reachSetNominal;    % 名义可达集 [n_states x 1]

n_states = length(reachRobust);
fprintf('总状态数：%d\n', n_states);

%% 3. 统计分析
fprintf('\n===== 可达性统计 =====\n');

% 鲁棒可达集统计
nReachRobust = sum(isfinite(reachRobust));
pctReachRobust = 100 * nReachRobust / n_states;
fprintf('鲁棒可达状态数：%d (%.1f%%)\n', nReachRobust, pctReachRobust);
if nReachRobust > 0
    fprintf('  - 最小步数：%d\n', min(reachRobust(isfinite(reachRobust))));
    fprintf('  - 最大步数：%d\n', max(reachRobust(isfinite(reachRobust))));
    fprintf('  - 平均步数：%.2f\n', mean(reachRobust(isfinite(reachRobust))));
end

% 名义可达集统计
nReachNominal = sum(isfinite(reachNominal));
pctReachNominal = 100 * nReachNominal / n_states;
fprintf('名义可达状态数：%d (%.1f%%)\n', nReachNominal, pctReachNominal);
if nReachNominal > 0
    fprintf('  - 最小步数：%d\n', min(reachNominal(isfinite(reachNominal))));
    fprintf('  - 最大步数：%d\n', max(reachNominal(isfinite(reachNominal))));
    fprintf('  - 平均步数：%.2f\n', mean(reachNominal(isfinite(reachNominal))));
end

% 联合可达状态数 (两个都可达)
nJointReach = sum(isfinite(reachRobust) & isfinite(reachNominal));
pctJointReach = 100 * nJointReach / n_states;
fprintf('联合可达状态数：%d (%.1f%%)\n', nJointReach, pctJointReach);

%% 4. 验证关系：reachSetRobust(i) <= reachSetNominal(i)
fprintf('\n===== 验证可达集关系 =====\n');
fprintf('检验条件：对于所有状态 i, reachSetRobust(i) <= reachSetNominal(i)\n\n');

% 初始化计数器
nViolations = 0;          % 违反条件的状态数
nEqual = 0;               % 相等的状态数
nRobustLess = 0;          % reachSetRobust < reachSetNominal 的状态数
nRobustGreater = 0;       % reachSetRobust > reachSetNominal 的状态数
nBothInf = 0;             % 两者都为 inf 的状态数

violationIndices = [];    % 违反条件的状态索引

for i = 1:n_states
    rRobust = reachRobust(i);
    rNominal = reachNominal(i);
    
    % 跳过两者都不可达的情况
    if isinf(rRobust) && isinf(rNominal)
        nBothInf = nBothInf + 1;
        continue;
    end
    
    % 只检查至少有一个可达的状态
    if isfinite(rRobust) || isfinite(rNominal)
        if rRobust <= rNominal
            if rRobust == rNominal
                nEqual = nEqual + 1;
            else
                nRobustLess = nRobustLess + 1;
            end
        else
            % rRobust > rNominal，违反条件
            nViolations = nViolations + 1;
            nRobustGreater = nRobustGreater + 1;
            violationIndices = [violationIndices; i];
        end
    end
end

% 打印统计结果
fprintf('统计结果:\n');
fprintf('  - 两者都不可达 (inf): %d (%.1f%%)\n', nBothInf, 100*nBothInf/n_states);
fprintf('  - reachSetRobust <= reachSetNominal: %d (%.1f%%)\n', ...
    nEqual + nRobustLess, 100*(nEqual + nRobustLess)/n_states);
fprintf('    * 相等 (=): %d\n', nEqual);
fprintf('    * 鲁棒更小 (<): %d\n', nRobustLess);
fprintf('  - reachSetRobust > reachSetNominal (违反): %d (%.1f%%)\n', ...
    nViolations, 100*nViolations/n_states);

%% 5. 详细分析违反情况
if nViolations > 0
    fprintf('\n***** 发现违反条件的状态 *****\n');
    fprintf('共有 %d 个状态不满足 reachSetRobust(i) <= reachSetNominal(i)\n\n', nViolations);
    
    % 显示前 20 个违反示例
    nShow = min(20, length(violationIndices));
    fprintf('前 %d 个违反示例:\n', nShow);
    fprintf('%-10s %-15s %-15s %-10s\n', '状态索引', 'reachSetRobust', 'reachSetNominal', '差值');
    fprintf('%s\n', repmat('-', 1, 55));
    
    for k = 1:nShow
        idx = violationIndices(k);
        diffVal = reachRobust(idx) - reachNominal(idx);
        fprintf('%-10d %-15d %-15d %-10d\n', idx, reachRobust(idx), reachNominal(idx), diffVal);
    end
    
    if nViolations > 20
        fprintf('... (还有 %d 个违反状态未显示)\n', nViolations - 20);
    end
    
    % 显示最大差值
    maxDiff = 0;
    maxDiffIdx = 0;
    for k = 1:length(violationIndices)
        idx = violationIndices(k);
        diffVal = reachRobust(idx) - reachNominal(idx);
        if diffVal > maxDiff
            maxDiff = diffVal;
            maxDiffIdx = idx;
        end
    end
    
    fprintf('\n最大差值统计:\n');
    fprintf('  - 状态索引：%d\n', maxDiffIdx);
    fprintf('  - reachSetRobust: %d\n', reachRobust(maxDiffIdx));
    fprintf('  - reachSetNominal: %d\n', reachNominal(maxDiffIdx));
    fprintf('  - 差值：%d\n', maxDiff);
    
    % 坐标信息
    x_max = kinv.stateSpace.stateToCoord(maxDiffIdx);
    fprintf('  - 坐标：[%.3f, %.3f, %.3f]\n', x_max(1), x_max(2), x_max(3));
    
else
    fprintf('\n✓ 验证通过！所有状态都满足 reachSetRobust(i) <= reachSetNominal(i)\n');
end

%% 6. 可视化分析
fprintf('\n===== 生成可视化图表 =====\n');

% 创建对比图
figure('Position', [100, 100, 1200, 600]);

% 子图 1: 验证结果汇总
subplot(1, 2, 1);
categories = {'满足条件\n(Robust <= Nominal)', '违反条件\n(Robust > Nominal)', '两者都不可达'};
counts = [nEqual + nRobustLess, nViolations, nBothInf];
percentages = 100 * counts / n_states;

% 使用不同颜色 bars = bar(counts);
colors = [0.2 0.6 0.8;    % 蓝色 - 满足条件
          0.9 0.3 0.3;    % 红色 - 违反条件
          0.7 0.7 0.7];   % 灰色 - 不可达
bar(counts, 'FaceColor', 'flat');
for i = 1:3
    bars.FaceVertexCData(i,:) = colors(i,:);
end
set(gca, 'XTickLabel', categories, 'TickLabelInterpreter', 'none');
ylabel('状态数');
title('可达集关系验证结果');
grid on;

% 在柱子上标注百分比
for i = 1:3
    text(i, counts(i) + n_states*0.02, sprintf('%.1f%%', percentages(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 10);
end

% 子图 2: 两个集合每一步的状态数量对比
subplot(1, 2, 2);

% 计算每个步数对应的状态数量
maxSteps = max([max(reachRobust(isfinite(reachRobust))), ... 
                max(reachNominal(isfinite(reachNominal)))]);
if isempty(maxSteps) || maxSteps == 0
    maxSteps = 1;  % 防止空数据
end

robustCounts = zeros(maxSteps+1, 1);  % 索引 0 表示初始目标集
nominalCounts = zeros(maxSteps+1, 1);

% 统计每个步数的状态数 (包括 0 步)
for k = 0:maxSteps
    robustCounts(k+1) = sum(reachRobust == k);  % +1 因为 MATLAB 索引从 1 开始
    nominalCounts(k+1) = sum(reachNominal == k);
end

steps = 0:maxSteps;
plot(steps, robustCounts, 'b-o', 'LineWidth', 2, 'MarkerSize', 6, 'DisplayName', '鲁棒可达集');
hold on;
plot(steps, nominalCounts, 'r-s', 'LineWidth', 2, 'MarkerSize', 6, 'DisplayName', '名义可达集');
xlabel('到达目标所需步数');
ylabel('状态数量');
title('可达集状态数量分布');
legend('Location', 'northeast');
grid on;
xlim([-0.5, maxSteps+0.5]);
xticks(steps);

sgtitle('K-不变集可达性分析报告');

% 保存图片
outputDir = fullfile(projectRoot, 'results');
saveas(gcf, fullfile(outputDir, 'reachset_analysis.png'));
fprintf('可视化图表已保存至：%s\n', fullfile(outputDir, 'reachset_analysis.png'));

%% 7. 保存分析结果
fprintf('\n===== 保存分析结果 =====\n');
analysisResult = struct();
analysisResult.timestamp = datetime('now');
analysisResult.n_states = n_states;
analysisResult.nReachRobust = nReachRobust;
analysisResult.nReachNominal = nReachNominal;
analysisResult.nJointReach = nJointReach;
analysisResult.nViolations = nViolations;
analysisResult.nEqual = nEqual;
analysisResult.nRobustLess = nRobustLess;
analysisResult.nRobustGreater = nRobustGreater;
analysisResult.violationIndices = violationIndices;
analysisResult.isValid = (nViolations == 0);

save(fullfile(outputDir, 'reachset_analysis.mat'), 'analysisResult');
fprintf('分析结果已保存至：%s\n', fullfile(outputDir, 'reachset_analysis.mat'));

%% 8. 结论
fprintf('\n===== 分析结论 =====\n');
if nViolations == 0
    fprintf('✓ 验证通过!\n');
    fprintf('  所有 %d 个联合可达状态都满足 reachSetRobust(i) <= reachSetNominal(i)\n', ...
        nJointReach);
    fprintf('这表明鲁棒控制器的性能不劣于名义控制器。\n');
else
    fprintf('✗ 验证失败!\n');
    fprintf('  发现 %d 个状态不满足 reachSetRobust(i) <= reachSetNominal(i)\n', nViolations);
    fprintf('这可能需要进一步检查算法实现或参数设置。\n');
    fprintf('建议:\n');
    fprintf('  1. 检查 buildTransitionModel 中的约束处理逻辑\n');
    fprintf('  2. 验证 shrunkConstraint 的设置是否合理\n');
    fprintf('  3. 检查计算 K-不变集时的迭代收敛条件\n');
end

fprintf('\n测试完成!\n');
