%% 1. 环境准备
clc; clear;
addpath(genpath(pwd)); % 确保能找到类定义

% 定义文件夹和文件名
targetDir = 'results';
matFileName = 'kinv_unicycle.mat';
fullMatPath = fullfile(targetDir, matFileName);

%% 2. 加载数据
if ~exist(fullMatPath, 'file')
    error('错误：在 %s 目录下找不到文件 %s', targetDir, matFileName);
end

fprintf('正在从 %s 加载类实例...\n', fullMatPath);
data = load(fullMatPath);
fields = fieldnames(data);
kinv = data.(fields{1});

%% 3. 提取并保存 CSV 到 results 文件夹
fprintf('正在将数组保存至 %s 文件夹...\n', targetDir);

% 构造 CSV 的完整输出路径
reachPath = fullfile(targetDir, 'reachSetNominal.csv');
ctrlPath  = fullfile(targetDir, 'controllers.csv');
modesPath = fullfile(targetDir, 'modes.csv');
reachPath_backup = fullfile(targetDir, 'reachSetRobust.csv');
% 执行写入
writematrix(kinv.reachSetNominal, reachPath);
writematrix(kinv.reachSetRobust, reachPath_backup);
writematrix(kinv.controllers, ctrlPath);
writematrix(kinv.modes, modesPath);

fprintf('--------------------------------------\n');
fprintf('搞定！所有文件已存入 %s/：\n', targetDir);
fprintf('  - %s\n', reachPath);
fprintf('  - %s\n', ctrlPath);
fprintf('  - %s\n', modesPath);